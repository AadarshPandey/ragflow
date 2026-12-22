"""Compiled LangGraph StateGraph powering unified non-streaming and SSE streaming RAG."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from backend.config import Settings
from rag.llm import extract_message_text
from rag.retriever import HybridRerankRetriever
from rag.workflows.nodes import (
    RAGWorkflowNodes,
    route_after_input,
    route_after_rerank,
    route_after_retrieval,
)
from rag.workflows.state import RAGState


def build_rag_graph(nodes: RAGWorkflowNodes) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Compile the declarative LangGraph StateGraph for the RAG pipeline."""
    builder: StateGraph[RAGState] = StateGraph(RAGState)
    builder.add_node("query_input", nodes.query_input)
    builder.add_node("query_rewrite", nodes.query_rewrite)
    builder.add_node("hybrid_retrieval", nodes.hybrid_retrieval)
    builder.add_node("rerank", nodes.rerank)
    builder.add_node("no_context", nodes.no_context)
    builder.add_node("context_builder", nodes.context_builder)
    builder.add_node("answer_generation", nodes.answer_generation)
    builder.add_node("response_formatter", nodes.response_formatter)

    builder.add_edge(START, "query_input")
    builder.add_conditional_edges(
        "query_input",
        route_after_input,
        {
            "query_rewrite": "query_rewrite",
            "hybrid_retrieval": "hybrid_retrieval",
        },
    )
    builder.add_edge("query_rewrite", "hybrid_retrieval")
    builder.add_conditional_edges(
        "hybrid_retrieval",
        route_after_retrieval,
        {
            "rerank": "rerank",
            "no_context": "no_context",
        },
    )
    builder.add_conditional_edges(
        "rerank",
        route_after_rerank,
        {
            "response_formatter": "response_formatter",
            "context_builder": "context_builder",
            "no_context": "no_context",
        },
    )
    builder.add_edge("no_context", END)
    builder.add_edge("context_builder", "answer_generation")
    builder.add_edge("answer_generation", "response_formatter")
    builder.add_edge("response_formatter", END)
    return builder.compile()


class RAGWorkflow:
    """Unified compiled LangGraph orchestrator shared by sync and SSE streaming chat paths."""

    def __init__(
        self,
        *,
        settings: Settings,
        retriever: HybridRerankRetriever,
        llm: BaseChatModel,
    ) -> None:
        self._settings = settings
        self._nodes = RAGWorkflowNodes(
            settings=settings,
            retriever=retriever,
            llm=llm,
        )
        self._graph = build_rag_graph(self._nodes)

    @property
    def graph(self) -> CompiledStateGraph[Any, Any, Any, Any]:
        """Expose the compiled LangGraph graph for inspection or Mermaid diagram export."""
        return self._graph

    async def ainvoke(self, initial_state: RAGState) -> RAGState:
        """Execute full compiled LangGraph RAG workflow non-streaming."""
        result = await self._graph.ainvoke(initial_state)
        return cast(RAGState, result)

    async def astream_events(self, initial_state: RAGState) -> AsyncIterator[tuple[str, Any]]:
        """Execute the same compiled LangGraph with modern v2 multi-mode streaming.

        Streams ``("status", ...)``, ``("token", ...)``, ``("error", ...)``, and ``("final", ...)``
        events while strictly isolating ``answer_generation`` tokens from ``query_rewrite``.
        """
        final_state: RAGState = dict(initial_state)  # type: ignore[assignment]
        streamed_any_token = False

        async for part in self._graph.astream(
            initial_state,
            stream_mode=["custom", "messages", "values"],
            version="v2",
        ):
            part_type = part["type"]
            data = part["data"]

            if part_type == "custom" and isinstance(data, dict):
                kind = data.get("type")
                if kind == "status":
                    yield (
                        "status",
                        {
                            "stage": str(data.get("stage", "")),
                            "message": str(data.get("message", "")),
                        },
                    )
                elif kind == "error":
                    yield "error", {"message": str(data.get("message", ""))}

            elif part_type == "messages":
                msg_chunk, metadata = data
                if (
                    isinstance(metadata, dict)
                    and metadata.get("langgraph_node") == "answer_generation"
                    and isinstance(msg_chunk, (AIMessageChunk, AIMessage))
                ):
                    token = extract_message_text(msg_chunk)
                    if token:
                        streamed_any_token = True
                        yield "token", {"token": token}

            elif part_type == "values" and isinstance(data, dict):
                final_state = cast(RAGState, data)

        # Short-circuited no_context path (or non-streaming fake model) emits answer as one token
        if not streamed_any_token and not final_state.get("errors"):
            answer_text = final_state.get("answer")
            if answer_text:
                yield "token", {"token": answer_text}

        yield "final", final_state
