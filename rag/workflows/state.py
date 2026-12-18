"""State schema for the production RAG pipeline."""

from __future__ import annotations

import uuid
from typing import Any, TypedDict

from rag.vector_store import RetrievedChunk


class RAGState(TypedDict, total=False):
    """Typed state flowing through every stage of the RAG pipeline."""

    # Inputs
    question: str
    history: list[dict[str, str]]
    knowledge_base_ids: list[uuid.UUID]
    retrieval_candidates: int
    top_k: int
    score_threshold: float
    metadata_filter: dict[str, Any] | None

    # Intermediate pipeline artifacts
    trimmed_history: list[dict[str, str]]
    rewritten_query: str
    chunks: list[RetrievedChunk]
    context: str

    # Final outputs
    answer: str
    citations: list[dict[str, Any]]
    prompt_tokens: int | None
    completion_tokens: int | None
    node_timings: dict[str, float]
    errors: list[str]
