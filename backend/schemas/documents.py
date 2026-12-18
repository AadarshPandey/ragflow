"""Document & ingestion job Pydantic schemas."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from database.models import DocumentStatus, JobStatus, JobTrigger


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    id: uuid.UUID
    knowledge_base_id: uuid.UUID
    uploaded_by: uuid.UUID | None
    filename: str
    mime_type: str | None
    size_bytes: int
    sha256: str
    status: DocumentStatus
    progress: float
    progress_message: str | None
    page_count: int | None
    chunk_count: int
    is_enabled: bool
    cancel_requested: bool
    error_message: str | None
    metadata: dict[str, Any] = Field(validation_alias="doc_metadata")
    created_at: datetime
    updated_at: datetime
    indexed_at: datetime | None


class DocumentUploadResponse(BaseModel):
    documents: list[DocumentResponse]


class DocumentUpdateRequest(BaseModel):
    is_enabled: bool | None = None
    metadata: dict[str, Any] | None = None
    filename: str | None = Field(default=None, min_length=1, max_length=512)


class ChunkPreviewItem(BaseModel):
    chunk_id: str
    chunk_index: int
    content: str
    page_numbers: list[int]
    headings: list[str]
    is_enabled: bool = True


class IngestionJobEventResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    stage: str
    level: str
    message: str
    created_at: datetime


class IngestionJobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    document_id: uuid.UUID
    attempt: int
    receive_count: int
    sqs_message_id: str | None
    status: JobStatus
    trigger: JobTrigger
    worker_id: str | None
    heartbeat_at: datetime | None
    started_at: datetime | None
    finished_at: datetime | None
    duration_ms: int | None
    error_type: str | None
    error_message: str | None
    stage_timings: dict[str, Any]
    created_at: datetime
    events: list[IngestionJobEventResponse] = Field(default_factory=list)

    @classmethod
    def from_job(cls, job: Any, events: list[Any] | None = None) -> IngestionJobResponse:
        """Build response explicitly without triggering async SQLAlchemy lazy loads."""
        return cls(
            id=job.id,
            document_id=job.document_id,
            attempt=job.attempt,
            receive_count=job.receive_count,
            sqs_message_id=job.sqs_message_id,
            status=job.status,
            trigger=job.trigger,
            worker_id=job.worker_id,
            heartbeat_at=job.heartbeat_at,
            started_at=job.started_at,
            finished_at=job.finished_at,
            duration_ms=job.duration_ms,
            error_type=job.error_type,
            error_message=job.error_message,
            stage_timings=job.stage_timings or {},
            created_at=job.created_at,
            events=[IngestionJobEventResponse.model_validate(e) for e in (events or [])],
        )
