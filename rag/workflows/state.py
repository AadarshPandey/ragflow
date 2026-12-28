"""LangGraph state schema for the production complex-reasoning RAG workflow."""

from __future__ import annotations

import operator
import uuid
from collections.abc import Sequence
from typing import Annotated, Any, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage

from rag.prompts import QueryIntent


def _merge_timings(
    left: dict[str, float] | None,
    right: dict[str, float] | None,
) -> dict[str, float]:
    """Reducer merging per-node latency timings across LangGraph steps."""
    return {**(left or {}), **(right or {})}


class RAGState(TypedDict, total=False):
    """Typed LangGraph state flowing through every node of the RAG pipeline."""

    # Inputs
    question: str
    history: Sequence[dict[str, str] | BaseMessage]
    knowledge_base_ids: list[uuid.UUID]
    retrieval_candidates: int
    top_k: int
    score_threshold: float
    metadata_filter: dict[str, Any] | None

    # Planning & multi-hop state
    trimmed_history: list[BaseMessage]
    intent: QueryIntent
    rewritten_query: str
    sub_queries: list[str]
    planner_guard_fired: bool
    hop_count: int
    followup_query: str | None
    bridge_query: str | None
    searched_queries: list[str]
    rerank_called: bool
    rerank_query_count: int
    effective_score_threshold: float
    effective_top_k: int

    # Retrieval & generation artifacts (LangChain native types)
    candidates: list[Document]
    documents: list[Document]
    context: str
    verified_calculations: str
    calculation_check_ran: bool
    clock_hint_count: int
    clock_corrections: int

    # Final outputs & telemetry
    answer: str
    citations: list[dict[str, Any]]
    prompt_tokens: int | None
    completion_tokens: int | None
    helper_prompt_tokens: int
    helper_completion_tokens: int
    node_timings: Annotated[dict[str, float], _merge_timings]
    errors: Annotated[list[str], operator.add]
