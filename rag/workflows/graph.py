"""Unified async RAG pipeline supporting both non-streaming and SSE token streaming."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any, cast

from backend.config import Settings
from rag.llm import LLMClientProtocol, LLMUnavailableError, stream_llm_tokens
from rag.prompts import build_qa_messages
from rag.retriever import HybridRetriever
from rag.workflows.nodes import RAGWorkflowNodes
from rag.workflows.state import RAGState


def _merge_state(state: RAGState, update: dict[str, Any]) -> RAGState:
    merged: dict[str, Any] = dict(state)
    merged.update(update)
    return cast(RAGState, merged)


class RAGWorkflow:
    """Single plain-async RAG orchestrator shared by sync and SSE streaming chat paths."""

    def __init__(
        self,
        *,
        settings: Settings,
        retriever: HybridRetriever,
        llm: LLMClientProtocol,
    ) -> None:
        self._settings = settings
        self._llm = llm
        self._nodes = RAGWorkflowNodes(
            settings=settings,
            retriever=retriever,
            llm=llm,
        )

    async def _prepare_context(self, initial_state: RAGState) -> RAGState:
        """Run shared input, optional rewrite, hybrid retrieval + rerank, and context builder."""
        state = _merge_state(initial_state, await self._nodes.query_input(initial_state))
        if state.get("trimmed_history"):
            state = _merge_state(state, await self._nodes.query_rewrite(state))
        state = _merge_state(state, await self._nodes.retrieve_and_rerank(state))

        if not state.get("chunks"):
            return _merge_state(state, await self._nodes.no_context(state))

        return _merge_state(state, await self._nodes.context_builder(state))

    async def ainvoke(self, initial_state: RAGState) -> RAGState:
        """Execute full RAG pipeline non-streaming."""
        state = await self._prepare_context(initial_state)
        if not state.get("chunks"):
            return state
        state = _merge_state(state, await self._nodes.answer_generation(state))
        return _merge_state(state, await self._nodes.response_formatter(state))

    async def astream_events(self, initial_state: RAGState) -> AsyncIterator[tuple[str, Any]]:
        """Run shared retrieval/rerank stages with live status events, then stream tokens."""
        state = _merge_state(initial_state, await self._nodes.query_input(initial_state))
        if state.get("trimmed_history"):
            yield (
                "status",
                {
                    "stage": "query_rewrite",
                    "message": "Analyzing question and chat history...",
                },
            )
            state = _merge_state(state, await self._nodes.query_rewrite(state))

        yield (
            "status",
            {
                "stage": "retrieval",
                "message": "Searching knowledge base (hybrid dense + BM25) and reranking...",
            },
        )
        state = _merge_state(state, await self._nodes.retrieve_and_rerank(state))

        if not state.get("chunks"):
            state = _merge_state(state, await self._nodes.no_context(state))
            yield "token", {"token": state["answer"]}
            yield "final", state
            return

        state = _merge_state(state, await self._nodes.context_builder(state))
        chunk_count = len(state["chunks"])
        yield (
            "status",
            {
                "stage": "generation",
                "message": (
                    f"Generating grounded answer from {chunk_count} retrieved chunk(s) "
                    f"via Amazon Bedrock ({self._settings.bedrock_model_id})..."
                ),
            },
        )

        messages = build_qa_messages(
            question=state["question"],
            context=state.get("context", ""),
            history=state.get("trimmed_history") or [],
            not_found_message=self._settings.not_found_message,
        )

        t0 = time.perf_counter()
        collected: list[str] = []
        try:
            async for token in stream_llm_tokens(
                self._llm,
                messages,
                timeout_s=float(self._settings.llm_timeout_s),
            ):
                collected.append(token)
                yield "token", {"token": token}
        except LLMUnavailableError as exc:
            err_msg = str(exc)
            timings = dict(state.get("node_timings") or {})
            timings["answer_generation"] = round((time.perf_counter() - t0) * 1000, 2)
            state = _merge_state(
                state,
                {
                    "answer": err_msg,
                    "citations": [],
                    "errors": [*list(state.get("errors") or []), err_msg],
                    "node_timings": timings,
                },
            )
            yield "error", {"message": err_msg}
            yield "final", state
            return

        timings = dict(state.get("node_timings") or {})
        timings["answer_generation"] = round((time.perf_counter() - t0) * 1000, 2)
        state = _merge_state(
            state,
            {
                "answer": "".join(collected).strip(),
                "node_timings": timings,
            },
        )
        state = _merge_state(state, await self._nodes.response_formatter(state))
        yield "final", state
