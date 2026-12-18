"""Chat sessions, grounded Q&A, SSE streaming, and feedback endpoints."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Query, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import Settings
from backend.dependencies import (
    get_app_settings,
    get_current_user,
    get_db_session,
    get_rag_workflow,
)
from backend.schemas import PaginatedResponse
from backend.schemas.chat import (
    ChatMessageRequest,
    ChatMessageResponse,
    ChatSessionCreate,
    ChatSessionResponse,
    ChatTurnResponse,
    CitationItem,
    MessageFeedbackRequest,
)
from backend.services.chat_service import ChatService
from database.models import User
from rag.workflows.graph import RAGWorkflow

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("/sessions", response_model=ChatSessionResponse, status_code=status.HTTP_201_CREATED)
async def create_chat_session(
    payload: ChatSessionCreate,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> ChatSessionResponse:
    service = ChatService(session, settings)
    chat_session = await service.create_session(
        user=user,
        knowledge_base_ids=payload.knowledge_base_ids,
        title=payload.title,
    )
    return ChatSessionResponse.model_validate(chat_session)


@router.get("/sessions", response_model=PaginatedResponse[ChatSessionResponse])
async def list_chat_sessions(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> PaginatedResponse[ChatSessionResponse]:
    service = ChatService(session, settings)
    items, total = await service.list_sessions(user, page=page, page_size=page_size)
    return PaginatedResponse(
        items=[ChatSessionResponse.model_validate(s) for s in items],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/sessions/{session_id}/messages", response_model=list[ChatMessageResponse])
async def list_chat_messages(
    session_id: uuid.UUID,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> list[ChatMessageResponse]:
    service = ChatService(session, settings)
    messages = await service.list_messages(user, session_id)
    return [ChatMessageResponse.model_validate(m) for m in messages]


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_chat_session(
    session_id: uuid.UUID,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> None:
    service = ChatService(session, settings)
    await service.delete_session(user, session_id)


@router.post("/sessions/{session_id}/messages", response_model=ChatTurnResponse)
async def send_chat_message(
    session_id: uuid.UUID,
    payload: ChatMessageRequest,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
    rag_workflow: RAGWorkflow | None = Depends(get_rag_workflow),
) -> ChatTurnResponse:
    service = ChatService(session, settings, rag_workflow=rag_workflow)
    msg = await service.ask(
        user=user,
        session_id=session_id,
        question=payload.question,
        metadata_filter=payload.metadata_filter,
    )
    citations = [CitationItem(**c) for c in (msg.citations or [])]
    return ChatTurnResponse(
        message_id=msg.id,
        answer=msg.content,
        rewritten_query=msg.rewritten_query,
        citations=citations,
        latency_ms=msg.latency_ms or 0,
        prompt_tokens=msg.prompt_tokens,
        completion_tokens=msg.completion_tokens,
    )


@router.post("/sessions/{session_id}/messages/stream")
async def stream_chat_message(
    session_id: uuid.UUID,
    payload: ChatMessageRequest,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
    rag_workflow: RAGWorkflow | None = Depends(get_rag_workflow),
) -> StreamingResponse:
    service = ChatService(session, settings, rag_workflow=rag_workflow)
    event_stream = service.ask_stream(
        user=user,
        session_id=session_id,
        question=payload.question,
        metadata_filter=payload.metadata_filter,
    )
    return StreamingResponse(
        event_stream,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/messages/{message_id}/feedback", response_model=ChatMessageResponse)
async def submit_message_feedback(
    message_id: uuid.UUID,
    payload: MessageFeedbackRequest,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> ChatMessageResponse:
    service = ChatService(session, settings)
    msg = await service.set_feedback(user, message_id, payload.value)
    return ChatMessageResponse.model_validate(msg)
