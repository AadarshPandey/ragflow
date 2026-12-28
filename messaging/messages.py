"""Shared Pydantic message contracts for Amazon SQS FIFO."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field

from database.models import ChunkMethod, JobTrigger

if TYPE_CHECKING:
    from database.models import Document, IngestionJob, KnowledgeBase


class IngestionRequested(BaseModel):
    """SQS FIFO message contract (v1) sent by FastAPI and consumed by the worker."""

    schema_version: Literal[1] = 1
    job_id: uuid.UUID
    document_id: uuid.UUID
    knowledge_base_id: uuid.UUID
    attempt: int = Field(ge=1)
    trigger: JobTrigger = JobTrigger.UPLOAD
    s3_bucket: str
    s3_key: str
    mime_type: str | None = None
    chunk_method: ChunkMethod = ChunkMethod.GENERAL
    chunk_max_tokens: int = Field(default=448, ge=64, le=1024)
    embedding_model: str = "amazon.titan-embed-text-v2:0"
    requested_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @classmethod
    def from_models(
        cls,
        *,
        job: IngestionJob,
        doc: Document,
        kb: KnowledgeBase,
        s3_bucket: str,
    ) -> IngestionRequested:
        """Build an IngestionRequested contract directly from ORM rows."""
        return cls(
            job_id=job.id,
            document_id=doc.id,
            knowledge_base_id=kb.id,
            attempt=job.attempt,
            trigger=job.trigger,
            s3_bucket=s3_bucket,
            s3_key=doc.s3_original_key,
            mime_type=doc.mime_type,
            chunk_method=kb.chunk_method,
            chunk_max_tokens=kb.chunk_max_tokens,
            embedding_model=kb.embedding_model,
        )
