"""Admin API Pydantic schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from database.models import UserRole


class AdminUserUpdateRequest(BaseModel):
    is_active: bool | None = None
    role: UserRole | None = None


class AdminStatsResponse(BaseModel):
    users_total: int
    knowledge_bases_total: int
    documents_by_status: dict[str, int]
    total_chunks: int
    sqs_depths: dict[str, int]


class DLQInspectResponse(BaseModel):
    count: int
    messages: list[dict[str, Any]]


class DLQRedriveRequest(BaseModel):
    max_messages: int = Field(default=10, ge=1, le=50)


class DLQRedriveResponse(BaseModel):
    redriven_count: int
