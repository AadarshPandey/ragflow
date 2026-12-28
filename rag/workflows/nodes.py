"""LangGraph async nodes and routing for fast-path-first, single-rerank agentic RAG."""

from __future__ import annotations

import asyncio
import itertools
import logging
import re
import time
from typing import Any, Literal

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer

from backend.config import Settings
from rag.llm import (
    LLMUnavailableError,
    clone_llm_without_reasoning,
    extract_usage_tokens,
    invoke_chat_model_with_retry,
)
from rag.prompts import (
    CALCULATION_CHECK_PROMPT,
    EVIDENCE_CHECK_PROMPT,
    QA_PROMPT,
    QUERY_PLANNER_PROMPT,
    build_numbered_context,
    format_candidate_previews,
    format_citations,
    format_history_transcript,
    format_offset_hints_section,
    format_verified_calculations_section,
    parse_evidence_check,
    parse_query_plan,
    split_compound_questions,
    trim_chat_history,
)
from rag.reranker import RerankerUnavailableError
from rag.retriever import HybridRerankRetriever, _document_dedup_key, interleave_document_lists
from rag.time_tools import (
    CLOCK_TOOLS,
    CLOCK_TOOLS_BY_NAME,
    ClockOffsetHint,
    extract_clock_offset_hints,
)
from rag.workflows.state import RAGState

logger = logging.getLogger(__name__)

_MULTI_HOP_INTENTS = frozenset({"multi_hop", "comparison"})
# Individual passages in multi-hop or multi-part comparison queries only answer part of the
# compound query, so Amazon Rerank 1.0 scores partial-evidence chunks lower (~0.003-0.04)
# while out-of-domain negatives stay <= 0.00001. Cap threshold cleanly for these intents.
_PARTIAL_EVIDENCE_RERANK_THRESHOLD_CAP = 0.002

_CLOCK_TIME_RE = re.compile(r"\b\d{1,2}[:.]\d{2}\b")
_WORD_TOKEN_RE = re.compile(r"[a-z]+")
_TEMPORAL_QUERY_KEYWORDS = frozenset(
    {
        "time",
        "when",
        "before",
        "after",
        "wrong",
        "log",
        "logger",
        "clock",
        "entered",
        "left",
        "could",
        "been",
        "opened",
        "taken",
        "signed",
        "at the",
        "same time",
    }
)
_MAX_CALCULATION_TOOL_ROUNDS = 4


def _should_run_calculation_check(question: str, context: str) -> bool:
    """Gate the clock-arithmetic pre-pass to temporal questions with clock times present."""
    if not (_CLOCK_TIME_RE.search(question) or _CLOCK_TIME_RE.search(context)):
        return False
    tokens = _WORD_TOKEN_RE.findall(question.lower())
    question_terms = set(tokens) | {f"{a} {b}" for a, b in itertools.pairwise(tokens)}
    return bool(question_terms & _TEMPORAL_QUERY_KEYWORDS)


def _format_tool_call_record(
    name: str,
    args: dict[str, Any],
    result: str,
    *,
    enforced: bool = False,
) -> str:
    rendered_args = ", ".join(f"{k}={v!r}" for k, v in args.items())
    suffix = " [direction enforced from source text]" if enforced else ""
    return f"- {name}({rendered_args}) = {result}{suffix}"


_GLOSS_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "and",
        "or",
        "is",
        "was",
        "were",
        "are",
        "be",
        "about",
        "events",
        "incidents",
        "details",
        "actions",
        "activities",
        "information",
        "taken",
    }
)


def _novel_gloss_tokens(candidate_query: str, base_tokens: set[str]) -> set[str]:
    """Return meaningful non-stopword tokens in candidate_query not already in base_tokens."""
    return set(_WORD_TOKEN_RE.findall(candidate_query.lower())) - base_tokens - _GLOSS_STOPWORDS


def _dedupe_queries(queries: list[str], *, limit: int = 8) -> list[str]:
    """Deduplicate non-empty queries case-insensitively while preserving order up to limit."""
    out: list[str] = []
    seen: set[str] = set()
    for raw_q in queries:
        q = raw_q.strip()
        if not q:
            continue
        key = q.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(q)
        if len(out) >= limit:
            break
    return out


def _rescue_uncovered_sub_query_top1(
    *,
    documents: list[Document],
    candidates: list[Document],
    max_docs: int,
) -> list[Document]:
    """Append missing Qdrant rank-1 sub-query hits for multi-question bundles (0 extra reranks).

    Runs only when at least one chunk already survived Bedrock Rerank so out-of-domain queries
    still short-circuit to no_context cleanly. Never displaces primary reranked documents.
    """
    if not documents or len(documents) >= max_docs:
        return documents

    selected_keys = {_document_dedup_key(d) for d in documents}
    covered_queries: set[int] = set()
    for doc in documents:
        raw_top1 = doc.metadata.get("sub_query_top1_of")
        if isinstance(raw_top1, list):
            covered_queries.update(int(idx) for idx in raw_top1)

    rescued: list[Document] = list(documents)
    for cand in candidates:
        if len(rescued) >= max_docs:
            break
        raw_top1 = cand.metadata.get("sub_query_top1_of")
        if not isinstance(raw_top1, list) or not raw_top1:
            continue
        q_indices = [int(idx) for idx in raw_top1]
        if all(idx in covered_queries for idx in q_indices):
            continue
        key = _document_dedup_key(cand)
        if key in selected_keys:
            covered_queries.update(q_indices)
            continue
        meta = dict(cand.metadata)
        meta["is_sub_query_rescue"] = True
        rescued.append(Document(page_content=cand.page_content, metadata=meta))
        selected_keys.add(key)
        covered_queries.update(q_indices)

    return rescued


def _enforce_clock_tool_direction(
    tool_name: str,
    tool_args: dict[str, Any],
    hints_by_mag: dict[int, list[ClockOffsetHint]],
) -> tuple[dict[str, Any], bool]:
    """Validate and enforce source-text offset sign on clock tool calls before execution."""
    if not hints_by_mag:
        return tool_args, False

    if tool_name == "adjust_clock_reading":
        raw_offset = tool_args.get("offset_minutes")
        if raw_offset is None:
            return tool_args, False
        try:
            mag = int(raw_offset)
        except (TypeError, ValueError):
            return tool_args, False
        matching = hints_by_mag.get(mag)
        if not matching:
            return tool_args, False
        directions = {h.reads for h in matching}
        if len(directions) > 1:
            logger.warning(
                "Ambiguous clock offset hints for %d minutes (%s); skipping direction enforcement",
                mag,
                sorted(directions),
            )
            return tool_args, False
        hint = matching[0]
        behavior = str(tool_args.get("clock_behavior", ""))
        is_ahead = behavior in {"fast", "ahead_of_local"}
        is_behind = behavior in {"slow", "behind_local"}
        if (hint.reads == "ahead" and is_ahead) or (hint.reads == "behind" and is_behind):
            return tool_args, False
        corrected = dict(tool_args)
        corrected["clock_behavior"] = hint.preferred_behavior
        return corrected, True

    if tool_name == "shift_clock_time":
        raw_minutes = tool_args.get("minutes")
        if raw_minutes is None:
            return tool_args, False
        try:
            mins = int(raw_minutes)
        except (TypeError, ValueError):
            return tool_args, False
        mag = abs(mins)
        matching = hints_by_mag.get(mag)
        if mag == 0 or not matching:
            return tool_args, False
        directions = {h.reads for h in matching}
        if len(directions) > 1:
            logger.warning(
                "Ambiguous clock offset hints for %d minutes (%s); skipping direction enforcement",
                mag,
                sorted(directions),
            )
            return tool_args, False
        hint = matching[0]
        expected_mins = -mag if hint.reads == "ahead" else mag
        if mins == expected_mins:
            return tool_args, False
        corrected = dict(tool_args)
        corrected["minutes"] = expected_mins
        return corrected, True

    return tool_args, False


def _emit_custom(payload: dict[str, Any]) -> None:
    """Emit a custom LangGraph stream event when running inside an active stream context."""
    try:
        writer = get_stream_writer()
    except RuntimeError:
        return
    writer(payload)


def make_route_after_retrieval(
    max_hops: int,
) -> Any:
    """Build routing predicate after hybrid_retrieval honoring max_retrieval_hops."""

    def route_after_retrieval(
        state: RAGState,
    ) -> Literal["evidence_check", "rerank", "context_builder", "no_context"]:
        if not state.get("candidates"):
            return "no_context"
        intent = state.get("intent", "direct")
        if intent == "aggregation":
            return "context_builder"
        hop_count = state.get("hop_count", 1)
        if intent in _MULTI_HOP_INTENTS and hop_count < max_hops:
            return "evidence_check"
        return "rerank"

    return route_after_retrieval


def route_after_evidence_check(state: RAGState) -> Literal["hybrid_retrieval", "rerank"]:
    """Loop back to hybrid_retrieval for Hop-2 only when a fresh bridge query was proposed."""
    return "hybrid_retrieval" if state.get("followup_query") else "rerank"


def route_after_rerank(
    state: RAGState,
) -> Literal["response_formatter", "neighbor_expand", "no_context"]:
    """Route errors to response_formatter, surviving docs to neighbor_expand, else no_context."""
    if state.get("errors"):
        return "response_formatter"
    return "neighbor_expand" if state.get("documents") else "no_context"


class RAGWorkflowNodes:
    """Encapsulates dependencies and LangGraph async node callables for the RAG pipeline."""

    def __init__(
        self,
        *,
        settings: Settings,
        retriever: HybridRerankRetriever,
        llm: BaseChatModel,
        helper_llm: BaseChatModel | None = None,
    ) -> None:
        self._settings = settings
        self._retriever = retriever
        self._llm = llm
        self._helper_llm = helper_llm or llm

    async def query_input(self, state: RAGState) -> dict[str, Any]:
        """Validate question, normalize defaults, and trim chat history via LangChain Core."""
        t0 = time.perf_counter()
        question = state.get("question", "").strip()
        if not question:
            raise ValueError("Question must not be empty.")

        trimmed = trim_chat_history(
            state.get("history") or [],
            max_turns=self._settings.history_turns,
            token_budget=self._settings.history_token_budget,
        )
        top_k = state.get("top_k", self._settings.retrieval_top_k)
        threshold = state.get("score_threshold", self._settings.score_threshold)
        return {
            "question": question,
            "trimmed_history": trimmed,
            "intent": "direct",
            "rewritten_query": question,
            "sub_queries": [question],
            "planner_guard_fired": False,
            "hop_count": 0,
            "followup_query": None,
            "bridge_query": None,
            "searched_queries": [],
            "rerank_called": False,
            "rerank_query_count": 0,
            "effective_score_threshold": threshold,
            "effective_top_k": top_k,
            "verified_calculations": "",
            "calculation_check_ran": False,
            "clock_hint_count": 0,
            "clock_corrections": 0,
            "helper_prompt_tokens": 0,
            "helper_completion_tokens": 0,
            "retrieval_candidates": state.get(
                "retrieval_candidates", self._settings.retrieval_candidates
            ),
            "top_k": top_k,
            "score_threshold": threshold,
            "node_timings": {"query_input": round((time.perf_counter() - t0) * 1000, 2)},
        }

    async def query_planner(self, state: RAGState, config: RunnableConfig) -> dict[str, Any]:
        """Classify intent, resolve history, and emit 1-8 sub-queries via Nova Micro."""
        t0 = time.perf_counter()
        question = state["question"]
        history = state.get("trimmed_history") or []
        helper_in = state.get("helper_prompt_tokens", 0)
        helper_out = state.get("helper_completion_tokens", 0)

        _emit_custom(
            {
                "type": "status",
                "stage": "query_planner",
                "message": "Planning query intent and search strategy...",
            }
        )
        try:
            prompt_value = await QUERY_PLANNER_PROMPT.ainvoke(
                {
                    "transcript": format_history_transcript(history),
                    "question": question,
                },
                config=config,
            )
            raw_plan, p_tok, c_tok = await invoke_chat_model_with_retry(
                self._helper_llm,
                prompt_value,
                max_attempts=2,
                timeout_s=min(float(self._settings.llm_timeout_s), 20.0),
                config=config,
            )
            helper_in += p_tok or 0
            helper_out += c_tok or 0
            plan = parse_query_plan(raw_plan, fallback_question=question)
        except Exception as exc:
            logger.warning("Query planner failed; falling back to raw question: %s", exc)
            plan = parse_query_plan("", fallback_question=question)

        rewritten_query = plan.rewritten_query
        sub_queries = list(plan.sub_queries)
        planner_guard_fired = False

        # Deterministic guard: never allow the helper planner to drop sub-questions from a
        # multi-question input (>= 2 '?'). Single follow-up questions remain unaffected.
        parts = split_compound_questions(question)
        q_marks = question.count("?")
        if (
            q_marks >= 2
            and len(parts) >= 2
            and (len(sub_queries) < len(parts) or rewritten_query.count("?") < q_marks)
        ):
            rewritten_query = question
            sub_queries = _dedupe_queries([*parts, *plan.sub_queries], limit=8)
            planner_guard_fired = True
            logger.info(
                "Query planner compound guard preserved %d sub-queries (%d question parts)",
                len(sub_queries),
                len(parts),
            )

        return {
            "intent": plan.intent,
            "rewritten_query": rewritten_query,
            "sub_queries": sub_queries,
            "planner_guard_fired": planner_guard_fired,
            "helper_prompt_tokens": helper_in,
            "helper_completion_tokens": helper_out,
            "node_timings": {"query_planner": round((time.perf_counter() - t0) * 1000, 2)},
        }

    async def hybrid_retrieval(self, state: RAGState) -> dict[str, Any]:
        """Execute parallel hybrid Qdrant RRF search, aggregation sweep, or Hop-2 bridge lookup."""
        hop = state.get("hop_count", 0) + 1
        intent = state.get("intent", "direct")
        kb_ids = state.get("knowledge_base_ids") or []
        metadata_filter = state.get("metadata_filter")
        candidate_k = state.get("retrieval_candidates", self._settings.retrieval_candidates)
        searched = list(state.get("searched_queries") or [])

        if intent == "aggregation" and hop == 1:
            queries = state.get("sub_queries") or [
                state.get("rewritten_query") or state["question"]
            ]
            _emit_custom(
                {
                    "type": "status",
                    "stage": "retrieval",
                    "message": (
                        f"Running chronological aggregation sweep "
                        f"(top {self._settings.aggregation_top_k} chunks)..."
                    ),
                }
            )
            docs, retrieval_ms = await self._retriever.aretrieve_aggregation(
                queries=queries,
                kb_ids=kb_ids,
                limit=self._settings.aggregation_top_k,
                metadata_filter=metadata_filter,
            )
            return {
                "candidates": docs,
                "documents": docs,
                "hop_count": hop,
                "effective_top_k": self._settings.aggregation_top_k,
                "searched_queries": [*searched, *queries],
                "node_timings": {"retrieval": retrieval_ms},
            }

        if hop == 1:
            queries = state.get("sub_queries") or [
                state.get("rewritten_query") or state["question"]
            ]
            _emit_custom(
                {
                    "type": "status",
                    "stage": "retrieval",
                    "message": (
                        f"Searching knowledge base ({len(queries)} hybrid "
                        f"sub-quer{'y' if len(queries) == 1 else 'ies'}, top {candidate_k})..."
                    ),
                }
            )
            candidates, retrieval_ms = await self._retriever.aretrieve_multi_query_candidates(
                queries=queries,
                kb_ids=kb_ids,
                candidate_k=candidate_k,
                metadata_filter=metadata_filter,
            )
            return {
                "candidates": candidates,
                "hop_count": hop,
                "searched_queries": [*searched, *queries],
                "node_timings": {"retrieval": retrieval_ms},
            }

        # Hop 2: fetch bridge evidence and interleave with Hop-1 before single Bedrock Rerank
        followup = (state.get("followup_query") or "").strip()
        if not followup:
            return {"hop_count": hop}

        _emit_custom(
            {
                "type": "status",
                "stage": "retrieval",
                "message": "Running Hop-2 bridge retrieval before reranking...",
            }
        )
        hop2_candidates, hop2_ms = await self._retriever.aretrieve_candidates(
            query=followup,
            kb_ids=kb_ids,
            candidate_k=candidate_k,
            metadata_filter=metadata_filter,
        )
        merged = interleave_document_lists([state.get("candidates") or [], hop2_candidates])
        return {
            "candidates": merged,
            "hop_count": hop,
            "searched_queries": [*searched, followup],
            "node_timings": {"retrieval_hop2": hop2_ms},
        }

    async def evidence_check(self, state: RAGState, config: RunnableConfig) -> dict[str, Any]:
        """Inspect Hop-1 snippets via Nova Micro to decide if one Hop-2 search is needed."""
        t0 = time.perf_counter()
        candidates = state.get("candidates") or []
        searched = state.get("searched_queries") or []
        helper_in = state.get("helper_prompt_tokens", 0)
        helper_out = state.get("helper_completion_tokens", 0)

        _emit_custom(
            {
                "type": "status",
                "stage": "evidence_check",
                "message": "Checking multi-hop evidence completeness...",
            }
        )
        followup: str | None = None
        bridge_query: str | None = None
        try:
            prompt_value = await EVIDENCE_CHECK_PROMPT.ainvoke(
                {
                    "question": state["question"],
                    "searched_queries": ", ".join(searched) or state["question"],
                    "snippets": format_candidate_previews(candidates, max_docs=10, max_chars=400),
                },
                config=config,
            )
            raw_check, p_tok, c_tok = await invoke_chat_model_with_retry(
                self._helper_llm,
                prompt_value,
                max_attempts=2,
                timeout_s=min(float(self._settings.llm_timeout_s), 20.0),
                config=config,
            )
            helper_in += p_tok or 0
            helper_out += c_tok or 0
            check = parse_evidence_check(raw_check)
            bridge_query = check.bridge_query
            already = {q.strip().lower() for q in searched}
            if (
                not check.sufficient
                and check.followup_query
                and check.followup_query.strip().lower() not in already
            ):
                followup = check.followup_query.strip()
        except Exception as exc:
            logger.warning("Evidence check failed; proceeding directly to rerank: %s", exc)
            followup = None
            bridge_query = None

        return {
            "followup_query": followup,
            "bridge_query": bridge_query,
            "helper_prompt_tokens": helper_in,
            "helper_completion_tokens": helper_out,
            "node_timings": {"evidence_check": round((time.perf_counter() - t0) * 1000, 2)},
        }

    async def rerank(self, state: RAGState) -> dict[str, Any]:
        """Rerank merged candidates via Amazon Bedrock Rerank 1.0 with threshold gating."""
        candidates = state.get("candidates") or []
        question = state["question"]
        parts = split_compound_questions(question)
        is_multi_question = question.count("?") >= 2 and len(parts) >= 2
        is_multi_part = len(parts) >= 2

        raw_top_k = state.get("top_k", self._settings.retrieval_top_k)
        effective_top_k = (
            min(max(raw_top_k, len(parts) * 2), self._settings.aggregation_top_k)
            if is_multi_question
            else raw_top_k
        )
        base_query = state.get("rewritten_query") or question
        sub_queries = list(state.get("sub_queries") or [])
        bridge = (state.get("bridge_query") or "").strip()
        followup = (state.get("followup_query") or "").strip()

        use_per_query_rerank = (
            is_multi_question
            and self._retriever.reranker is not None
            and self._settings.rerank_per_sub_query
        )
        rerank_queries: list[str] = []
        if is_multi_part:
            raw_queries = [*([bridge] if bridge else []), *parts, *sub_queries]
            rerank_queries = _dedupe_queries(raw_queries, limit=8)

        if use_per_query_rerank:
            status_msg = (
                f"Reranking {len(candidates)} candidate(s) across {len(rerank_queries)} "
                f"sub-queries via Amazon Bedrock ({self._settings.reranker_model}, "
                f"top {effective_top_k})..."
            )
        else:
            status_msg = (
                f"Reranking {len(candidates)} candidate(s) via Amazon Bedrock "
                f"({self._settings.reranker_model}, top {effective_top_k})..."
            )
        _emit_custom(
            {
                "type": "status",
                "stage": "rerank",
                "message": status_msg,
            }
        )

        # Single-rerank query construction: keep the natural-language question/base_query anchored
        # first (Amazon Rerank 1.0 scores natural language far higher than pipe-joined fragments),
        # while appending distinct keyword translations or bridge terms for paraphrase recall.
        if is_multi_part:
            base_tokens = set(_WORD_TOKEN_RE.findall(question.lower()))
            extra_glosses = [
                q.replace("/", ",")
                for q in sub_queries
                if len(_novel_gloss_tokens(q, base_tokens)) >= 2
            ]
            if bridge and len(_novel_gloss_tokens(bridge, base_tokens)) >= 2:
                extra_glosses.insert(0, bridge)
            if extra_glosses:
                rerank_query = f"{question} ({'; '.join(extra_glosses[:3])})"
            else:
                rerank_query = question
        elif bridge:
            rerank_query = bridge
        elif followup and state.get("hop_count", 1) >= 2:
            rerank_query = f"{base_query} | {followup}"
        elif state.get("planner_guard_fired"):
            rerank_query = question
        elif len(sub_queries) > 1:
            base_tokens = set(_WORD_TOKEN_RE.findall(base_query.lower()))
            extra_gloss = next(
                (
                    q.replace("/", ",")
                    for q in sub_queries
                    if q.strip().lower() != base_query.strip().lower()
                    and len(_novel_gloss_tokens(q, base_tokens)) >= 2
                ),
                None,
            )
            rerank_query = f"{base_query} ({extra_gloss})" if extra_gloss else base_query
        else:
            rerank_query = base_query

        raw_threshold = state.get("score_threshold", self._settings.score_threshold)
        is_compound_query = (
            state.get("intent") in _MULTI_HOP_INTENTS
            or len(state.get("sub_queries") or []) > 1
            or is_multi_part
        )
        effective_threshold = (
            min(raw_threshold, _PARTIAL_EVIDENCE_RERANK_THRESHOLD_CAP)
            if is_compound_query
            else raw_threshold
        )
        t0 = time.perf_counter()
        try:
            if use_per_query_rerank:
                documents, _, rerank_ms = await self._retriever.arerank_per_query(
                    queries=rerank_queries,
                    candidates=candidates,
                    per_query_k=3,
                    top_k=effective_top_k,
                    score_threshold=effective_threshold,
                )
                rerank_query_count = len(rerank_queries)
            else:
                documents, _, rerank_ms = await self._retriever.arerank_documents(
                    query=rerank_query,
                    candidates=candidates,
                    top_k=effective_top_k,
                    score_threshold=effective_threshold,
                )
                if is_multi_part and documents:
                    documents = _rescue_uncovered_sub_query_top1(
                        documents=documents,
                        candidates=candidates,
                        max_docs=effective_top_k,
                    )
                rerank_query_count = 1 if self._retriever.reranker is not None else 0
            return {
                "documents": documents,
                "rerank_called": True,
                "rerank_query_count": rerank_query_count,
                "effective_score_threshold": effective_threshold,
                "effective_top_k": effective_top_k,
                "node_timings": {"rerank": rerank_ms},
            }
        except RerankerUnavailableError as exc:
            err_msg = str(exc)
            logger.error("Bedrock Rerank failed in workflow node: %s", err_msg)
            _emit_custom({"type": "error", "message": err_msg})
            return {
                "documents": [],
                "rerank_called": False,
                "rerank_query_count": 0,
                "effective_score_threshold": effective_threshold,
                "effective_top_k": effective_top_k,
                "answer": err_msg,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "errors": [err_msg],
                "node_timings": {"rerank": round((time.perf_counter() - t0) * 1000, 2)},
            }

    async def neighbor_expand(self, state: RAGState) -> dict[str, Any]:
        """Fetch chunk_index +/- window neighbors in Qdrant for surviving reranked chunks."""
        documents = state.get("documents") or []
        window = self._settings.neighbor_window
        if window <= 0 or not documents:
            return {"node_timings": {"neighbor_expand": 0.0}}

        expanded, expand_ms = await self._retriever.aexpand_neighbors(
            documents=documents,
            kb_ids=state.get("knowledge_base_ids") or [],
            window=window,
            metadata_filter=state.get("metadata_filter"),
        )
        return {
            "documents": expanded,
            "node_timings": {"neighbor_expand": expand_ms},
        }

    async def no_context(self, state: RAGState) -> dict[str, Any]:
        """Return configured not-found message directly without invoking the Answer LLM."""
        del state
        t0 = time.perf_counter()
        return {
            "documents": [],
            "context": "",
            "answer": self._settings.not_found_message,
            "citations": [],
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "node_timings": {"no_context": round((time.perf_counter() - t0) * 1000, 2)},
        }

    async def context_builder(self, state: RAGState) -> dict[str, Any]:
        """Pack surviving Documents into XML-isolated numbered blocks within token budget."""
        t0 = time.perf_counter()
        context, included_docs = build_numbered_context(
            state.get("documents") or [],
            token_budget=self._settings.context_token_budget,
        )
        return {
            "context": context,
            "documents": included_docs,
            "node_timings": {"context_builder": round((time.perf_counter() - t0) * 1000, 2)},
        }

    async def calculation_check(self, state: RAGState) -> dict[str, Any]:
        """Run deterministic clock-arithmetic tools via helper LLM when temporal cues exist."""
        question = state["question"]
        context = state.get("context", "")
        if not context or not _should_run_calculation_check(question, context):
            return {
                "verified_calculations": "",
                "calculation_check_ran": False,
                "clock_hint_count": 0,
                "clock_corrections": 0,
                "node_timings": {"calculation_check": 0.0},
            }

        t0 = time.perf_counter()
        helper_in = state.get("helper_prompt_tokens", 0)
        helper_out = state.get("helper_completion_tokens", 0)
        hints = extract_clock_offset_hints(context)
        hints_by_mag: dict[int, list[ClockOffsetHint]] = {}
        for hint in hints:
            hints_by_mag.setdefault(hint.offset_minutes, []).append(hint)
        clock_corrections = 0

        _emit_custom(
            {
                "type": "status",
                "stage": "calculation_check",
                "message": "Verifying clock arithmetic with deterministic tools...",
            }
        )
        verified_lines: list[str] = []
        try:
            bound_llm = self._helper_llm.bind_tools(CLOCK_TOOLS)
            prompt_value = await CALCULATION_CHECK_PROMPT.ainvoke(
                {
                    "context": context,
                    "offset_hints_section": format_offset_hints_section(hints),
                    "question": question,
                }
            )
            messages: list[BaseMessage] = list(prompt_value.to_messages())
            timeout_s = min(float(self._settings.llm_timeout_s), 20.0)

            for _round in range(_MAX_CALCULATION_TOOL_ROUNDS):
                # Deliberately do NOT pass LangGraph config callbacks so helper tool rounds
                # never emit tokens into the SSE stream.
                response = await asyncio.wait_for(bound_llm.ainvoke(messages), timeout=timeout_s)
                p_tok, c_tok = extract_usage_tokens(response)
                helper_in += p_tok or 0
                helper_out += c_tok or 0

                if not isinstance(response, AIMessage) or not response.tool_calls:
                    break

                messages.append(response)
                for tc in response.tool_calls:
                    tool_name = str(tc.get("name", ""))
                    tool_args = dict(tc.get("args") or {})
                    tool_call_id = str(tc.get("id") or f"call_{len(verified_lines)}")
                    tool_obj = CLOCK_TOOLS_BY_NAME.get(tool_name)
                    if tool_obj is None:
                        messages.append(
                            ToolMessage(
                                content=f"ERROR: Unknown tool '{tool_name}'.",
                                tool_call_id=tool_call_id,
                            )
                        )
                        continue
                    effective_args, enforced = _enforce_clock_tool_direction(
                        tool_name, tool_args, hints_by_mag
                    )
                    if enforced:
                        clock_corrections += 1
                    try:
                        output = str(tool_obj.invoke(effective_args))
                        verified_lines.append(
                            _format_tool_call_record(
                                tool_name, effective_args, output, enforced=enforced
                            )
                        )
                        tool_msg_content = (
                            f"{output} [direction enforced from source text]"
                            if enforced
                            else output
                        )
                        messages.append(
                            ToolMessage(content=tool_msg_content, tool_call_id=tool_call_id)
                        )
                    except Exception as tool_exc:
                        messages.append(
                            ToolMessage(
                                content=f"ERROR: {tool_exc}",
                                tool_call_id=tool_call_id,
                            )
                        )
        except Exception as exc:
            logger.warning("Calculation check skipped after helper error: %s", exc)
            return {
                "verified_calculations": "",
                "calculation_check_ran": False,
                "clock_hint_count": len(hints),
                "clock_corrections": clock_corrections,
                "helper_prompt_tokens": helper_in,
                "helper_completion_tokens": helper_out,
                "node_timings": {"calculation_check": round((time.perf_counter() - t0) * 1000, 2)},
            }

        logger.info(
            "Calculation check completed (hints=%d, corrections=%d, records=%d)",
            len(hints),
            clock_corrections,
            len(verified_lines),
            extra={
                "clock_hint_count": len(hints),
                "clock_corrections": clock_corrections,
                "verified_lines": verified_lines,
            },
        )
        return {
            "verified_calculations": "\n".join(verified_lines),
            "calculation_check_ran": True,
            "clock_hint_count": len(hints),
            "clock_corrections": clock_corrections,
            "helper_prompt_tokens": helper_in,
            "helper_completion_tokens": helper_out,
            "node_timings": {"calculation_check": round((time.perf_counter() - t0) * 1000, 2)},
        }

    async def answer_generation(self, state: RAGState, config: RunnableConfig) -> dict[str, Any]:
        """Invoke Nova 2 Lite with QA_PROMPT; streams only final text tokens (no reasoning)."""
        t0 = time.perf_counter()
        docs = state.get("documents") or []
        _emit_custom(
            {
                "type": "status",
                "stage": "generation",
                "message": (
                    f"Generating grounded answer from {len(docs)} retrieved chunk(s) "
                    f"via Amazon Bedrock ({self._settings.bedrock_model_id})..."
                ),
            }
        )
        verified_section = format_verified_calculations_section(
            state.get("verified_calculations", "")
        )
        prompt_value = await QA_PROMPT.ainvoke(
            {
                "not_found_message": self._settings.not_found_message,
                "history": state.get("trimmed_history") or [],
                "context": state.get("context", ""),
                "verified_calculations_section": verified_section,
                "question": state["question"],
            },
            config=config,
        )
        try:
            answer, prompt_tokens, completion_tokens = await invoke_chat_model_with_retry(
                self._llm,
                prompt_value,
                max_attempts=self._settings.llm_max_retries + 1,
                timeout_s=float(self._settings.llm_timeout_s),
                config=config,
            )
            if not answer.strip():
                logger.warning(
                    "Answer LLM returned empty visible text (prompt_tokens=%s, "
                    "completion_tokens=%s); attempting recovery without extended reasoning",
                    prompt_tokens,
                    completion_tokens,
                )
                fallback_llm = clone_llm_without_reasoning(self._llm)
                if fallback_llm is not None:
                    answer, fb_prompt, fb_completion = await invoke_chat_model_with_retry(
                        fallback_llm,
                        prompt_value,
                        max_attempts=1,
                        timeout_s=float(self._settings.llm_timeout_s),
                        config=config,
                    )
                    prompt_tokens = (prompt_tokens or 0) + (fb_prompt or 0)
                    completion_tokens = (completion_tokens or 0) + (fb_completion or 0)

            if not answer.strip():
                err_msg = (
                    "The language model reached its token limit before generating a visible "
                    "response. Please try asking one question at a time or retrying."
                )
                _emit_custom({"type": "error", "message": err_msg})
                return {
                    "answer": err_msg,
                    "prompt_tokens": prompt_tokens or 0,
                    "completion_tokens": completion_tokens or 0,
                    "errors": [err_msg],
                    "node_timings": {
                        "answer_generation": round((time.perf_counter() - t0) * 1000, 2)
                    },
                }

            return {
                "answer": answer,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "node_timings": {"answer_generation": round((time.perf_counter() - t0) * 1000, 2)},
            }
        except LLMUnavailableError as exc:
            err_msg = str(exc)
            _emit_custom({"type": "error", "message": err_msg})
            return {
                "answer": err_msg,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "errors": [err_msg],
                "node_timings": {"answer_generation": round((time.perf_counter() - t0) * 1000, 2)},
            }

    async def response_formatter(self, state: RAGState) -> dict[str, Any]:
        """Validate [n] markers and build structured citation metadata."""
        t0 = time.perf_counter()
        if state.get("errors"):
            return {
                "citations": [],
                "node_timings": {"response_formatter": round((time.perf_counter() - t0) * 1000, 2)},
            }

        cleaned, citations = format_citations(
            answer=state.get("answer", ""),
            documents=state.get("documents") or [],
            not_found_message=self._settings.not_found_message,
        )
        return {
            "answer": cleaned,
            "citations": citations,
            "node_timings": {"response_formatter": round((time.perf_counter() - t0) * 1000, 2)},
        }
