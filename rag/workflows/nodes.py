"""Async RAG pipeline stages implementing hybrid retrieval and grounded generation."""

from __future__ import annotations

import logging
import time
from typing import Any

from backend.config import Settings
from rag.llm import LLMClientProtocol, LLMUnavailableError, invoke_llm_with_retry
from rag.prompts import (
    build_numbered_context,
    build_qa_messages,
    build_rewrite_messages,
    format_citations,
    trim_chat_history,
)
from rag.retriever import HybridRetriever
from rag.workflows.state import RAGState

logger = logging.getLogger(__name__)


class RAGWorkflowNodes:
    """Encapsulates dependencies and async stage callables for the RAG pipeline."""

    def __init__(
        self,
        *,
        settings: Settings,
        retriever: HybridRetriever,
        llm: LLMClientProtocol,
    ) -> None:
        self._settings = settings
        self._retriever = retriever
        self._llm = llm

    def _record_timing(self, state: RAGState, node_name: str, start: float) -> dict[str, float]:
        timings = dict(state.get("node_timings") or {})
        timings[node_name] = round((time.perf_counter() - start) * 1000, 2)
        return timings

    async def query_input(self, state: RAGState) -> dict[str, Any]:
        """Validate question, normalize defaults, and trim chat history window."""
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
            "errors": list(state.get("errors") or []),
            "node_timings": self._record_timing(state, "query_input", t0),
        }

    async def query_rewrite(self, state: RAGState) -> dict[str, Any]:
        """Condense chat history + follow-up question into a standalone search query."""
        t0 = time.perf_counter()
        question = state["question"]
        history = state.get("trimmed_history") or []
        if not history:
            return {
                "rewritten_query": question,
                "node_timings": self._record_timing(state, "query_rewrite", t0),
            }

        try:
            messages = build_rewrite_messages(question, history)
            rewritten, _, _ = await invoke_llm_with_retry(
                self._llm,
                messages,
                max_attempts=2,
                timeout_s=min(float(self._settings.llm_timeout_s), 20.0),
            )
            effective = rewritten.strip() or question
        except Exception as exc:
            logger.warning("Query rewrite failed; falling back to original question: %s", exc)
            effective = question

        return {
            "rewritten_query": effective,
            "node_timings": self._record_timing(state, "query_rewrite", t0),
        }

    async def retrieve_and_rerank(self, state: RAGState) -> dict[str, Any]:
        """Encode query, run Qdrant hybrid RRF prefetch, dedup, and rerank via HybridRetriever."""
        query = state.get("rewritten_query") or state["question"]
        result = await self._retriever.retrieve_and_rerank(
            query=query,
            kb_ids=state.get("knowledge_base_ids") or [],
            candidate_k=state.get("retrieval_candidates", self._settings.retrieval_candidates),
            top_k=state.get("top_k", self._settings.retrieval_top_k),
            score_threshold=state.get("score_threshold", self._settings.score_threshold),
            metadata_filter=state.get("metadata_filter"),
        )
        timings = dict(state.get("node_timings") or {})
        timings["retrieval"] = result.retrieval_ms
        timings["rerank"] = result.rerank_ms
        return {
            "chunks": result.chunks,
            "node_timings": timings,
        }

    async def no_context(self, state: RAGState) -> dict[str, Any]:
        """Return configured not-found message directly without invoking the LLM."""
        t0 = time.perf_counter()
        return {
            "context": "",
            "answer": self._settings.not_found_message,
            "citations": [],
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "node_timings": self._record_timing(state, "no_context", t0),
        }

    async def context_builder(self, state: RAGState) -> dict[str, Any]:
        """Format surviving chunks into numbered sources within the token budget."""
        t0 = time.perf_counter()
        context, included_chunks = build_numbered_context(
            state.get("chunks") or [],
            token_budget=self._settings.context_token_budget,
        )
        return {
            "context": context,
            "chunks": included_chunks,
            "node_timings": self._record_timing(state, "context_builder", t0),
        }

    async def answer_generation(self, state: RAGState) -> dict[str, Any]:
        """Invoke Amazon Bedrock (google.gemma-3-4b-it) with grounding prompt and retries."""
        t0 = time.perf_counter()
        messages = build_qa_messages(
            question=state["question"],
            context=state.get("context", ""),
            history=state.get("trimmed_history") or [],
            not_found_message=self._settings.not_found_message,
        )
        try:
            answer, prompt_tokens, completion_tokens = await invoke_llm_with_retry(
                self._llm,
                messages,
                max_attempts=self._settings.llm_max_retries + 1,
                timeout_s=float(self._settings.llm_timeout_s),
            )
            return {
                "answer": answer,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "node_timings": self._record_timing(state, "answer_generation", t0),
            }
        except LLMUnavailableError as exc:
            errors = [*list(state.get("errors") or []), str(exc)]
            return {
                "answer": str(exc),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "errors": errors,
                "node_timings": self._record_timing(state, "answer_generation", t0),
            }

    async def response_formatter(self, state: RAGState) -> dict[str, Any]:
        """Validate [n] markers and build structured citation metadata."""
        t0 = time.perf_counter()
        if state.get("errors"):
            return {
                "citations": [],
                "node_timings": self._record_timing(state, "response_formatter", t0),
            }

        cleaned, citations = format_citations(
            answer=state.get("answer", ""),
            chunks=state.get("chunks") or [],
            not_found_message=self._settings.not_found_message,
        )
        return {
            "answer": cleaned,
            "citations": citations,
            "node_timings": self._record_timing(state, "response_formatter", t0),
        }
