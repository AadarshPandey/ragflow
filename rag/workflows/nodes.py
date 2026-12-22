"""LangGraph async nodes and routing functions for hybrid retrieval and grounded generation."""

from __future__ import annotations

import logging
import time
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer

from backend.config import Settings
from rag.llm import LLMUnavailableError, invoke_chat_model_with_retry
from rag.prompts import (
    QA_PROMPT,
    REWRITE_PROMPT,
    build_numbered_context,
    format_citations,
    format_history_transcript,
    trim_chat_history,
)
from rag.reranker import RerankerUnavailableError
from rag.retriever import HybridRerankRetriever
from rag.workflows.state import RAGState

logger = logging.getLogger(__name__)


def _emit_custom(payload: dict[str, Any]) -> None:
    """Emit a custom LangGraph stream event when running inside an active stream context."""
    try:
        writer = get_stream_writer()
    except RuntimeError:
        return
    writer(payload)


def route_after_input(state: RAGState) -> Literal["query_rewrite", "hybrid_retrieval"]:
    """Route to query_rewrite only when trimmed conversation history exists."""
    return "query_rewrite" if state.get("trimmed_history") else "hybrid_retrieval"


def route_after_retrieval(state: RAGState) -> Literal["rerank", "no_context"]:
    """Skip Bedrock Rerank ($0) when Qdrant hybrid search returns zero candidates."""
    return "rerank" if state.get("candidates") else "no_context"


def route_after_rerank(
    state: RAGState,
) -> Literal["response_formatter", "context_builder", "no_context"]:
    """Route errors to response_formatter, surviving docs to context_builder, else no_context."""
    if state.get("errors"):
        return "response_formatter"
    return "context_builder" if state.get("documents") else "no_context"


class RAGWorkflowNodes:
    """Encapsulates dependencies and LangGraph async node callables for the RAG pipeline."""

    def __init__(
        self,
        *,
        settings: Settings,
        retriever: HybridRerankRetriever,
        llm: BaseChatModel,
    ) -> None:
        self._settings = settings
        self._retriever = retriever
        self._llm = llm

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
        return {
            "question": question,
            "trimmed_history": trimmed,
            "rewritten_query": question,
            "retrieval_candidates": state.get(
                "retrieval_candidates", self._settings.retrieval_candidates
            ),
            "top_k": state.get("top_k", self._settings.retrieval_top_k),
            "score_threshold": state.get("score_threshold", self._settings.score_threshold),
            "node_timings": {"query_input": round((time.perf_counter() - t0) * 1000, 2)},
        }

    async def query_rewrite(self, state: RAGState, config: RunnableConfig) -> dict[str, Any]:
        """Condense chat history + follow-up question into a standalone search query."""
        t0 = time.perf_counter()
        question = state["question"]
        history = state.get("trimmed_history") or []
        if not history:
            return {
                "rewritten_query": question,
                "node_timings": {"query_rewrite": round((time.perf_counter() - t0) * 1000, 2)},
            }

        _emit_custom(
            {
                "type": "status",
                "stage": "query_rewrite",
                "message": "Analyzing question and chat history...",
            }
        )
        try:
            prompt_value = await REWRITE_PROMPT.ainvoke(
                {
                    "transcript": format_history_transcript(history),
                    "question": question,
                },
                config=config,
            )
            rewritten, _, _ = await invoke_chat_model_with_retry(
                self._llm,
                prompt_value,
                max_attempts=2,
                timeout_s=min(float(self._settings.llm_timeout_s), 20.0),
                config=config,
            )
            effective = rewritten.strip() or question
        except Exception as exc:
            logger.warning("Query rewrite failed; falling back to original question: %s", exc)
            effective = question

        return {
            "rewritten_query": effective,
            "node_timings": {"query_rewrite": round((time.perf_counter() - t0) * 1000, 2)},
        }

    async def hybrid_retrieval(self, state: RAGState) -> dict[str, Any]:
        """Run hybrid Qdrant RRF search (dense + BM25) and normalized text deduplication."""
        candidate_k = state.get("retrieval_candidates", self._settings.retrieval_candidates)
        _emit_custom(
            {
                "type": "status",
                "stage": "retrieval",
                "message": (
                    f"Searching knowledge base (hybrid dense + BM25, top {candidate_k})..."
                ),
            }
        )
        query = state.get("rewritten_query") or state["question"]
        candidates, retrieval_ms = await self._retriever.aretrieve_candidates(
            query=query,
            kb_ids=state.get("knowledge_base_ids") or [],
            candidate_k=candidate_k,
            metadata_filter=state.get("metadata_filter"),
        )
        return {
            "candidates": candidates,
            "node_timings": {"retrieval": retrieval_ms},
        }

    async def rerank(self, state: RAGState) -> dict[str, Any]:
        """Rerank hybrid candidates via LangChain BedrockRerank and apply threshold gating."""
        candidates = state.get("candidates") or []
        top_k = state.get("top_k", self._settings.retrieval_top_k)
        _emit_custom(
            {
                "type": "status",
                "stage": "rerank",
                "message": (
                    f"Reranking {len(candidates)} candidate(s) via Amazon Bedrock "
                    f"({self._settings.reranker_model}, top {top_k})..."
                ),
            }
        )
        query = state.get("rewritten_query") or state["question"]
        t0 = time.perf_counter()
        try:
            documents, _, rerank_ms = await self._retriever.arerank_documents(
                query=query,
                candidates=candidates,
                top_k=top_k,
                score_threshold=state.get("score_threshold", self._settings.score_threshold),
            )
            return {
                "documents": documents,
                "node_timings": {"rerank": rerank_ms},
            }
        except RerankerUnavailableError as exc:
            err_msg = str(exc)
            logger.error("Bedrock Rerank failed in workflow node: %s", err_msg)
            _emit_custom({"type": "error", "message": err_msg})
            return {
                "documents": [],
                "answer": err_msg,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "errors": [err_msg],
                "node_timings": {"rerank": round((time.perf_counter() - t0) * 1000, 2)},
            }

    async def no_context(self, state: RAGState) -> dict[str, Any]:
        """Return configured not-found message directly without invoking Amazon Bedrock."""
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
        """Format surviving Documents into numbered sources within the token budget."""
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

    async def answer_generation(self, state: RAGState, config: RunnableConfig) -> dict[str, Any]:
        """Invoke ChatBedrockConverse with QA_PROMPT; supports live LangGraph message streaming."""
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
        prompt_value = await QA_PROMPT.ainvoke(
            {
                "not_found_message": self._settings.not_found_message,
                "history": state.get("trimmed_history") or [],
                "context": state.get("context", ""),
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
