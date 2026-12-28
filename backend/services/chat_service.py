"""Chat session management and async RAG pipeline service (sync + SSE streaming)."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from fastapi import status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import Settings
from backend.errors import AppError
from database.models import ChatMessage, ChatSession, KnowledgeBase, MessageRole, User, UserRole
from database.repositories import ChatRepository, KnowledgeBaseRepository
from rag.prompts import estimate_tokens
from rag.workflows.graph import RAGWorkflow
from rag.workflows.state import RAGState

logger = logging.getLogger(__name__)

# Amazon Bedrock us-west-2 on-demand rates (USD):
# - Nova 2 Lite: $0.30 / 1M input tokens, $2.50 / 1M output tokens (includes reasoning tokens)
# - Nova Micro (helper): $0.035 / 1M input tokens, $0.14 / 1M output tokens
# - Titan Text Embeddings V2: $0.02 / 1M input tokens
# - Amazon Rerank 1.0: $1.00 / 1,000 queries (up to 100 chunks = 1 query)
_NOVA_2_LITE_INPUT_USD_PER_TOKEN = 0.30 / 1_000_000
_NOVA_2_LITE_OUTPUT_USD_PER_TOKEN = 2.50 / 1_000_000
_NOVA_MICRO_INPUT_USD_PER_TOKEN = 0.035 / 1_000_000
_NOVA_MICRO_OUTPUT_USD_PER_TOKEN = 0.14 / 1_000_000
_TITAN_EMBED_V2_USD_PER_TOKEN = 0.02 / 1_000_000
_BEDROCK_RERANK_USD_PER_QUERY = 1.00 / 1_000


def estimate_query_cost_usd(
    *,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    rerank_called: bool,
    rerank_query_count: int = 1,
    helper_prompt_tokens: int = 0,
    helper_completion_tokens: int = 0,
    embedding_tokens: int = 0,
    answer_model_id: str = "global.amazon.nova-2-lite-v1:0",
) -> float:
    """Estimate per-query AWS Bedrock USD cost across answer LLM, helper LLM, embed, and rerank."""
    if "nova-micro" in answer_model_id:
        ans_in_rate = _NOVA_MICRO_INPUT_USD_PER_TOKEN
        ans_out_rate = _NOVA_MICRO_OUTPUT_USD_PER_TOKEN
    else:
        ans_in_rate = _NOVA_2_LITE_INPUT_USD_PER_TOKEN
        ans_out_rate = _NOVA_2_LITE_OUTPUT_USD_PER_TOKEN

    ans_cost = (
        max(0, prompt_tokens or 0) * ans_in_rate + max(0, completion_tokens or 0) * ans_out_rate
    )
    helper_cost = (
        max(0, helper_prompt_tokens) * _NOVA_MICRO_INPUT_USD_PER_TOKEN
        + max(0, helper_completion_tokens) * _NOVA_MICRO_OUTPUT_USD_PER_TOKEN
    )
    embed_cost = max(0, embedding_tokens) * _TITAN_EMBED_V2_USD_PER_TOKEN
    rerank_units = max(0, rerank_query_count) if rerank_called else 0
    rerank_cost = _BEDROCK_RERANK_USD_PER_QUERY * rerank_units
    return round(ans_cost + helper_cost + embed_cost + rerank_cost, 6)


class ChatService:
    def __init__(
        self,
        session: AsyncSession,
        settings: Settings,
        rag_workflow: RAGWorkflow | None = None,
    ) -> None:
        self._session = session
        self._settings = settings
        self._workflow = rag_workflow
        self._chat = ChatRepository(session)
        self._kbs = KnowledgeBaseRepository(session)

    async def _verify_kbs(self, user: User, kb_ids: list[uuid.UUID]) -> list[KnowledgeBase]:
        unique_ids = list(dict.fromkeys(kb_ids))
        kbs = await self._kbs.get_many_scoped(
            unique_ids,
            owner_id=user.id,
            is_admin=user.role == UserRole.ADMIN,
        )
        if len(kbs) != len(unique_ids):
            raise AppError(
                code="KB_NOT_FOUND",
                message="One or more requested knowledge bases were not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        return kbs

    async def create_session(
        self,
        user: User,
        knowledge_base_ids: list[uuid.UUID],
        title: str | None = None,
    ) -> ChatSession:
        await self._verify_kbs(user, knowledge_base_ids)
        chat_session = await self._chat.create_session(
            user_id=user.id,
            knowledge_base_ids=list(dict.fromkeys(knowledge_base_ids)),
            title=(title or "New Chat").strip() or "New Chat",
        )
        await self._session.commit()
        return chat_session

    async def list_sessions(
        self,
        user: User,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[ChatSession], int]:
        return await self._chat.list_sessions(user.id, page=page, page_size=page_size)

    async def get_session(self, user: User, session_id: uuid.UUID) -> ChatSession:
        chat_session = await self._chat.get_session_scoped(
            session_id=session_id,
            user_id=user.id,
            is_admin=user.role == UserRole.ADMIN,
        )
        if chat_session is None:
            raise AppError(
                code="CHAT_SESSION_NOT_FOUND",
                message="Chat session not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        return chat_session

    async def delete_session(self, user: User, session_id: uuid.UUID) -> None:
        chat_session = await self.get_session(user, session_id)
        await self._chat.delete_session(chat_session)
        await self._session.commit()

    async def list_messages(self, user: User, session_id: uuid.UUID) -> list[ChatMessage]:
        await self.get_session(user, session_id)
        return await self._chat.list_messages(session_id)

    async def _prepare_turn(
        self,
        user: User,
        session_id: uuid.UUID,
        question: str,
        metadata_filter: dict[str, Any] | None = None,
    ) -> tuple[ChatSession, RAGState]:
        if self._workflow is None:
            raise AppError(
                code="RAG_WORKFLOW_UNAVAILABLE",
                message="RAG pipeline models are not loaded on this server.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            )

        chat_session = await self.get_session(user, session_id)
        kbs = await self._kbs.get_many_scoped(
            chat_session.knowledge_base_ids,
            owner_id=user.id,
            is_admin=user.role == UserRole.ADMIN,
        )

        # Derive effective retrieval parameters from KBs (or global defaults)
        candidates = max(
            (kb.retrieval_candidates for kb in kbs), default=self._settings.retrieval_candidates
        )
        top_k = max((kb.retrieval_top_k for kb in kbs), default=self._settings.retrieval_top_k)
        threshold = min((kb.score_threshold for kb in kbs), default=self._settings.score_threshold)

        prior_messages = await self._chat.list_messages(
            session_id,
            limit=self._settings.history_turns * 2,
        )
        history = [{"role": m.role.value, "content": m.content} for m in prior_messages]

        # Persist user message and auto-title on first turn
        if not prior_messages and chat_session.title == "New Chat":
            chat_session.title = question.strip()[:80]
        await self._chat.add_message(
            session_id=chat_session.id,
            role=MessageRole.USER,
            content=question.strip(),
        )
        chat_session.updated_at = datetime.now(UTC)
        await self._session.commit()

        state: RAGState = {
            "question": question.strip(),
            "history": history,
            "knowledge_base_ids": list(chat_session.knowledge_base_ids),
            "retrieval_candidates": candidates,
            "top_k": top_k,
            "score_threshold": threshold,
            "metadata_filter": metadata_filter,
        }
        return chat_session, state

    async def ask(
        self,
        user: User,
        session_id: uuid.UUID,
        question: str,
        metadata_filter: dict[str, Any] | None = None,
    ) -> ChatMessage:
        """Execute non-streaming RAG turn and persist assistant response."""
        t0 = time.perf_counter()
        chat_session, state = await self._prepare_turn(user, session_id, question, metadata_filter)
        assert self._workflow is not None
        final_state = await self._workflow.ainvoke(state)
        latency_ms = int((time.perf_counter() - t0) * 1000)

        retrieved_ids = [
            str(d.metadata.get("chunk_id") or d.metadata.get("_id") or "")
            for d in (final_state.get("documents") or [])
        ]
        assistant_msg = await self._chat.add_message(
            session_id=chat_session.id,
            role=MessageRole.ASSISTANT,
            content=final_state.get("answer", self._settings.not_found_message),
            rewritten_query=final_state.get("rewritten_query"),
            citations=final_state.get("citations") or [],
            retrieved_chunk_ids=retrieved_ids,
            prompt_tokens=final_state.get("prompt_tokens"),
            completion_tokens=final_state.get("completion_tokens"),
            latency_ms=latency_ms,
        )
        chat_session.updated_at = datetime.now(UTC)
        await self._session.commit()
        node_timings = final_state.get("node_timings") or {}
        embed_tokens = sum(
            estimate_tokens(q) for q in (final_state.get("searched_queries") or [question])
        )
        rerank_called = bool(final_state.get("rerank_called", "rerank" in node_timings))
        rerank_query_count = int(final_state.get("rerank_query_count", 1 if rerank_called else 0))
        estimated_cost_usd = estimate_query_cost_usd(
            prompt_tokens=assistant_msg.prompt_tokens,
            completion_tokens=assistant_msg.completion_tokens,
            rerank_called=rerank_called,
            rerank_query_count=rerank_query_count,
            helper_prompt_tokens=int(final_state.get("helper_prompt_tokens") or 0),
            helper_completion_tokens=int(final_state.get("helper_completion_tokens") or 0),
            embedding_tokens=embed_tokens,
            answer_model_id=self._settings.bedrock_model_id,
        )
        logger.info(
            "RAG chat turn completed",
            extra={
                "session_id": str(chat_session.id),
                "stream": False,
                "intent": final_state.get("intent", "direct"),
                "hops": final_state.get("hop_count", 1),
                "effective_score_threshold": final_state.get(
                    "effective_score_threshold", state.get("score_threshold")
                ),
                "effective_top_k": final_state.get("effective_top_k", state.get("top_k")),
                "rerank_query_count": rerank_query_count,
                "planner_guard_fired": bool(final_state.get("planner_guard_fired", False)),
                "calculation_check_ran": bool(final_state.get("calculation_check_ran", False)),
                "clock_hint_count": int(final_state.get("clock_hint_count", 0)),
                "clock_corrections": int(final_state.get("clock_corrections", 0)),
                "latency_ms": latency_ms,
                "chunks_used": len(retrieved_ids),
                "citations_count": len(assistant_msg.citations or []),
                "prompt_tokens": assistant_msg.prompt_tokens,
                "completion_tokens": assistant_msg.completion_tokens,
                "helper_prompt_tokens": final_state.get("helper_prompt_tokens", 0),
                "helper_completion_tokens": final_state.get("helper_completion_tokens", 0),
                "estimated_cost_usd": estimated_cost_usd,
                "node_timings_ms": node_timings,
            },
        )
        return assistant_msg

    async def ask_stream(
        self,
        user: User,
        session_id: uuid.UUID,
        question: str,
        metadata_filter: dict[str, Any] | None = None,
    ) -> AsyncIterator[str]:
        """Yield SSE events (status, token/error, citations) and persist the final message."""
        t0 = time.perf_counter()
        chat_session, state = await self._prepare_turn(user, session_id, question, metadata_filter)
        assert self._workflow is not None

        async for event_type, payload in self._workflow.astream_events(state):
            if event_type == "status":
                yield f"event: status\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
            elif event_type == "token":
                yield f"event: token\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
            elif event_type == "error":
                yield f"event: error\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
            elif event_type == "final":
                latency_ms = int((time.perf_counter() - t0) * 1000)
                retrieved_ids = [
                    str(d.metadata.get("chunk_id") or d.metadata.get("_id") or "")
                    for d in (payload.get("documents") or [])
                ]
                assistant_msg = await self._chat.add_message(
                    session_id=chat_session.id,
                    role=MessageRole.ASSISTANT,
                    content=payload.get("answer", self._settings.not_found_message),
                    rewritten_query=payload.get("rewritten_query"),
                    citations=payload.get("citations") or [],
                    retrieved_chunk_ids=retrieved_ids,
                    prompt_tokens=payload.get("prompt_tokens"),
                    completion_tokens=payload.get("completion_tokens"),
                    latency_ms=latency_ms,
                )
                chat_session.updated_at = datetime.now(UTC)
                await self._session.commit()
                node_timings = payload.get("node_timings") or {}
                embed_tokens = sum(
                    estimate_tokens(q) for q in (payload.get("searched_queries") or [question])
                )
                rerank_called = bool(payload.get("rerank_called", "rerank" in node_timings))
                rerank_query_count = int(
                    payload.get("rerank_query_count", 1 if rerank_called else 0)
                )
                estimated_cost_usd = estimate_query_cost_usd(
                    prompt_tokens=assistant_msg.prompt_tokens,
                    completion_tokens=assistant_msg.completion_tokens,
                    rerank_called=rerank_called,
                    rerank_query_count=rerank_query_count,
                    helper_prompt_tokens=int(payload.get("helper_prompt_tokens") or 0),
                    helper_completion_tokens=int(payload.get("helper_completion_tokens") or 0),
                    embedding_tokens=embed_tokens,
                    answer_model_id=self._settings.bedrock_model_id,
                )
                logger.info(
                    "RAG chat turn completed",
                    extra={
                        "session_id": str(chat_session.id),
                        "stream": True,
                        "intent": payload.get("intent", "direct"),
                        "hops": payload.get("hop_count", 1),
                        "effective_score_threshold": payload.get(
                            "effective_score_threshold", state.get("score_threshold")
                        ),
                        "effective_top_k": payload.get("effective_top_k", state.get("top_k")),
                        "rerank_query_count": rerank_query_count,
                        "planner_guard_fired": bool(payload.get("planner_guard_fired", False)),
                        "calculation_check_ran": bool(payload.get("calculation_check_ran", False)),
                        "clock_hint_count": int(payload.get("clock_hint_count", 0)),
                        "clock_corrections": int(payload.get("clock_corrections", 0)),
                        "latency_ms": latency_ms,
                        "chunks_used": len(retrieved_ids),
                        "citations_count": len(assistant_msg.citations or []),
                        "prompt_tokens": assistant_msg.prompt_tokens,
                        "completion_tokens": assistant_msg.completion_tokens,
                        "helper_prompt_tokens": payload.get("helper_prompt_tokens", 0),
                        "helper_completion_tokens": payload.get("helper_completion_tokens", 0),
                        "estimated_cost_usd": estimated_cost_usd,
                        "node_timings_ms": node_timings,
                    },
                )

                final_event = {
                    "message_id": str(assistant_msg.id),
                    "answer": assistant_msg.content,
                    "rewritten_query": assistant_msg.rewritten_query,
                    "citations": assistant_msg.citations or [],
                    "latency_ms": latency_ms,
                    "estimated_cost_usd": estimated_cost_usd,
                }
                yield f"event: citations\ndata: {json.dumps(final_event, ensure_ascii=False)}\n\n"

    async def set_feedback(
        self,
        user: User,
        message_id: uuid.UUID,
        value: int,
    ) -> ChatMessage:
        msg = await self._chat.get_message_scoped(
            message_id=message_id,
            user_id=user.id,
            is_admin=user.role == UserRole.ADMIN,
        )
        if msg is None:
            raise AppError(
                code="MESSAGE_NOT_FOUND",
                message="Chat message not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        msg.feedback = value
        await self._session.commit()
        await self._session.refresh(msg)
        return msg
