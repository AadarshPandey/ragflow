"""Knowledge base Pydantic schemas."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from database.models import ChunkMethod


class KnowledgeBaseCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str | None = None
    chunk_method: ChunkMethod = ChunkMethod.GENERAL
    chunk_max_tokens: int = Field(default=448, ge=64, le=1024)
    retrieval_candidates: int = Field(default=50, ge=5, le=100)
    retrieval_top_k: int = Field(default=10, ge=1, le=30)
    score_threshold: float = Field(default=0.05, ge=0.0, le=1.0)


class KnowledgeBaseUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = None
    chunk_method: ChunkMethod | None = None
    chunk_max_tokens: int | None = Field(default=None, ge=64, le=1024)
    retrieval_candidates: int | None = Field(default=None, ge=5, le=100)
    retrieval_top_k: int | None = Field(default=None, ge=1, le=30)
    score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class KnowledgeBaseResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    owner_id: uuid.UUID
    name: str
    description: str | None
    embedding_model: str
    chunk_method: ChunkMethod
    chunk_max_tokens: int
    retrieval_candidates: int
    retrieval_top_k: int
    score_threshold: float
    document_count: int
    chunk_count: int
    created_at: datetime
    updated_at: datetime


class RetrievalTestRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    retrieval_candidates: int | None = Field(default=None, ge=5, le=100)
    top_k: int | None = Field(default=None, ge=1, le=30)
    score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    metadata_filter: dict[str, Any] | None = None


class RetrievalTestChunk(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    chunk_index: int
    content: str
    page_numbers: list[int]
    headings: list[str]
    rrf_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class RetrievalTestResponse(BaseModel):
    query: str
    mode: str
    candidates_considered: int
    effective_score_threshold: float
    chunks: list[RetrievalTestChunk]
    retrieval_ms: float
    rerank_ms: float
