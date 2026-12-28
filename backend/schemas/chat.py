"""Chat sessions, grounded messages, citations, and feedback schemas."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from database.models import MessageRole


class ChatSessionCreate(BaseModel):
    knowledge_base_ids: list[uuid.UUID] = Field(min_length=1)
    title: str | None = Field(default=None, max_length=200)


class ChatSessionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    user_id: uuid.UUID
    title: str
    knowledge_base_ids: list[uuid.UUID]
    created_at: datetime
    updated_at: datetime


class CitationItem(BaseModel):
    n: int
    document_id: str
    document_name: str
    pages: list[int] = Field(default_factory=list)
    headings: list[str] = Field(default_factory=list)
    chunk_id: str
    score: float
    snippet: str
    cited: bool = True
    is_neighbor: bool = False


class ChatMessageRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    metadata_filter: dict[str, Any] | None = None


class ChatMessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    session_id: uuid.UUID
    role: MessageRole
    content: str
    rewritten_query: str | None = None
    citations: list[CitationItem] | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: int | None = None
    feedback: int | None = None
    created_at: datetime


class ChatTurnResponse(BaseModel):
    message_id: uuid.UUID
    answer: str
    rewritten_query: str | None = None
    citations: list[CitationItem] = Field(default_factory=list)
    latency_ms: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class MessageFeedbackRequest(BaseModel):
    value: Literal[1, -1]
