"""LangGraph state schema for the production RAG workflow."""

from __future__ import annotations

import operator
import uuid
from collections.abc import Sequence
from typing import Annotated, Any, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage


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

    # Intermediate pipeline artifacts (LangChain native types)
    trimmed_history: list[BaseMessage]
    rewritten_query: str
    candidates: list[Document]
    documents: list[Document]
    context: str

    # Final outputs
    answer: str
    citations: list[dict[str, Any]]
    prompt_tokens: int | None
    completion_tokens: int | None
    node_timings: Annotated[dict[str, float], _merge_timings]
    errors: Annotated[list[str], operator.add]
