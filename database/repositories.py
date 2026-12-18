"""Repository layer encapsulating ownership-scoped PostgreSQL queries."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from database.models import (
    ChatMessage,
    ChatSession,
    ChunkMethod,
    Document,
    DocumentStatus,
    IngestionJob,
    IngestionJobEvent,
    JobStatus,
    JobTrigger,
    KnowledgeBase,
    MessageRole,
    User,
    UserRole,
)


class UserRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_by_id(self, user_id: uuid.UUID) -> User | None:
        return await self._session.get(User, user_id)

    async def get_by_email(self, email: str) -> User | None:
        stmt = select(User).where(User.email == email.strip().lower())
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def count(self) -> int:
        result = await self._session.execute(select(func.count(User.id)))
        return int(result.scalar_one())

    async def create(
        self,
        email: str,
        password_hash: str,
        full_name: str | None = None,
        role: UserRole = UserRole.USER,
    ) -> User:
        user = User(
            id=uuid.uuid4(),
            email=email.strip().lower(),
            password_hash=password_hash,
            full_name=full_name,
            role=role,
            is_active=True,
        )
        self._session.add(user)
        await self._session.flush()
        return user

    async def list_paginated(self, page: int = 1, page_size: int = 20) -> tuple[list[User], int]:
        total = await self.count()
        stmt = (
            select(User)
            .order_by(User.created_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        rows = list((await self._session.execute(stmt)).scalars().all())
        return rows, total


class KnowledgeBaseRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        owner_id: uuid.UUID,
        name: str,
        description: str | None,
        embedding_model: str,
        chunk_method: ChunkMethod,
        chunk_max_tokens: int,
        retrieval_candidates: int,
        retrieval_top_k: int,
        score_threshold: float,
    ) -> KnowledgeBase:
        kb = KnowledgeBase(
            id=uuid.uuid4(),
            owner_id=owner_id,
            name=name.strip(),
            description=description,
            embedding_model=embedding_model,
            chunk_method=chunk_method,
            chunk_max_tokens=chunk_max_tokens,
            retrieval_candidates=retrieval_candidates,
            retrieval_top_k=retrieval_top_k,
            score_threshold=score_threshold,
        )
        self._session.add(kb)
        await self._session.flush()
        return kb

    async def get_by_owner_and_name(self, owner_id: uuid.UUID, name: str) -> KnowledgeBase | None:
        stmt = select(KnowledgeBase).where(
            KnowledgeBase.owner_id == owner_id,
            KnowledgeBase.name == name.strip(),
        )
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def get_scoped(
        self,
        kb_id: uuid.UUID,
        owner_id: uuid.UUID,
        is_admin: bool = False,
    ) -> KnowledgeBase | None:
        stmt = select(KnowledgeBase).where(KnowledgeBase.id == kb_id)
        if not is_admin:
            stmt = stmt.where(KnowledgeBase.owner_id == owner_id)
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def get_many_scoped(
        self,
        kb_ids: list[uuid.UUID],
        owner_id: uuid.UUID,
        is_admin: bool = False,
    ) -> list[KnowledgeBase]:
        if not kb_ids:
            return []
        stmt = select(KnowledgeBase).where(KnowledgeBase.id.in_(kb_ids))
        if not is_admin:
            stmt = stmt.where(KnowledgeBase.owner_id == owner_id)
        return list((await self._session.execute(stmt)).scalars().all())

    async def list_scoped(
        self,
        owner_id: uuid.UUID,
        is_admin: bool = False,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[KnowledgeBase], int]:
        base = select(KnowledgeBase)
        count_stmt = select(func.count(KnowledgeBase.id))
        if not is_admin:
            base = base.where(KnowledgeBase.owner_id == owner_id)
            count_stmt = count_stmt.where(KnowledgeBase.owner_id == owner_id)

        total = int((await self._session.execute(count_stmt)).scalar_one())
        stmt = (
            base.order_by(KnowledgeBase.created_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        rows = list((await self._session.execute(stmt)).scalars().all())
        return rows, total

    async def refresh_counters(self, kb_id: uuid.UUID) -> None:
        """Recompute document_count and chunk_count from active non-deleting documents."""
        await self._session.flush()
        stmt = select(
            func.count(Document.id),
            func.coalesce(func.sum(Document.chunk_count), 0),
        ).where(
            Document.knowledge_base_id == kb_id,
            Document.status != DocumentStatus.DELETING,
        )
        doc_count, chunk_count = (await self._session.execute(stmt)).one()
        await self._session.execute(
            update(KnowledgeBase)
            .where(KnowledgeBase.id == kb_id)
            .values(
                document_count=int(doc_count),
                chunk_count=int(chunk_count),
                updated_at=datetime.now(UTC),
            )
        )

    async def delete(self, kb: KnowledgeBase) -> None:
        await self._session.delete(kb)
        await self._session.flush()


class DocumentRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        *,
        doc_id: uuid.UUID,
        knowledge_base_id: uuid.UUID,
        uploaded_by: uuid.UUID,
        filename: str,
        mime_type: str | None,
        size_bytes: int,
        sha256: str,
        s3_original_key: str,
        status: DocumentStatus = DocumentStatus.QUEUED,
        doc_metadata: dict[str, Any] | None = None,
    ) -> Document:
        doc = Document(
            id=doc_id,
            knowledge_base_id=knowledge_base_id,
            uploaded_by=uploaded_by,
            filename=filename,
            mime_type=mime_type,
            size_bytes=size_bytes,
            sha256=sha256,
            s3_original_key=s3_original_key,
            status=status,
            progress=0.0,
            progress_message="Queued for ingestion",
            doc_metadata=doc_metadata or {},
        )
        self._session.add(doc)
        await self._session.flush()
        return doc

    async def get_by_id(self, doc_id: uuid.UUID) -> Document | None:
        return await self._session.get(Document, doc_id)

    async def get_scoped(
        self,
        doc_id: uuid.UUID,
        owner_id: uuid.UUID,
        is_admin: bool = False,
        include_deleting: bool = False,
    ) -> Document | None:
        stmt = (
            select(Document)
            .join(KnowledgeBase, Document.knowledge_base_id == KnowledgeBase.id)
            .where(Document.id == doc_id)
        )
        if not is_admin:
            stmt = stmt.where(KnowledgeBase.owner_id == owner_id)
        if not include_deleting:
            stmt = stmt.where(Document.status != DocumentStatus.DELETING)
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def get_by_kb_and_sha256(
        self,
        kb_id: uuid.UUID,
        sha256: str,
    ) -> Document | None:
        stmt = select(Document).where(
            Document.knowledge_base_id == kb_id,
            Document.sha256 == sha256,
            Document.status != DocumentStatus.DELETING,
        )
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def list_by_kb(
        self,
        kb_id: uuid.UUID,
        status_filter: DocumentStatus | None = None,
        query_text: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[Document], int]:
        base = select(Document).where(
            Document.knowledge_base_id == kb_id,
            Document.status != DocumentStatus.DELETING,
        )
        count_stmt = select(func.count(Document.id)).where(
            Document.knowledge_base_id == kb_id,
            Document.status != DocumentStatus.DELETING,
        )
        if status_filter is not None:
            base = base.where(Document.status == status_filter)
            count_stmt = count_stmt.where(Document.status == status_filter)
        if query_text:
            pattern = f"%{query_text.strip()}%"
            base = base.where(Document.filename.ilike(pattern))
            count_stmt = count_stmt.where(Document.filename.ilike(pattern))

        total = int((await self._session.execute(count_stmt)).scalar_one())
        stmt = (
            base.order_by(Document.created_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        rows = list((await self._session.execute(stmt)).scalars().all())
        return rows, total

    async def list_all_admin(
        self,
        status_filter: DocumentStatus | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[Document], int]:
        base = select(Document)
        count_stmt = select(func.count(Document.id))
        if status_filter is not None:
            base = base.where(Document.status == status_filter)
            count_stmt = count_stmt.where(Document.status == status_filter)
        total = int((await self._session.execute(count_stmt)).scalar_one())
        stmt = (
            base.order_by(Document.created_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        rows = list((await self._session.execute(stmt)).scalars().all())
        return rows, total

    async def list_deleting(self, limit: int = 50) -> list[Document]:
        stmt = (
            select(Document)
            .where(Document.status == DocumentStatus.DELETING)
            .order_by(Document.updated_at.asc())
            .limit(limit)
        )
        return list((await self._session.execute(stmt)).scalars().all())

    async def delete(self, doc: Document) -> None:
        await self._session.delete(doc)
        await self._session.flush()


class IngestionJobRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        *,
        document_id: uuid.UUID,
        attempt: int,
        trigger: JobTrigger = JobTrigger.UPLOAD,
        job_id: uuid.UUID | None = None,
    ) -> IngestionJob:
        job = IngestionJob(
            id=job_id or uuid.uuid4(),
            document_id=document_id,
            attempt=attempt,
            status=JobStatus.QUEUED,
            trigger=trigger,
            stage_timings={},
        )
        self._session.add(job)
        await self._session.flush()
        return job

    async def get_by_id(self, job_id: uuid.UUID) -> IngestionJob | None:
        return await self._session.get(IngestionJob, job_id)

    async def get_latest_attempt(self, document_id: uuid.UUID) -> int:
        stmt = select(func.coalesce(func.max(IngestionJob.attempt), 0)).where(
            IngestionJob.document_id == document_id
        )
        return int((await self._session.execute(stmt)).scalar_one())

    async def has_active_job(self, document_id: uuid.UUID) -> bool:
        stmt = select(func.count(IngestionJob.id)).where(
            IngestionJob.document_id == document_id,
            IngestionJob.status.in_([JobStatus.QUEUED, JobStatus.RUNNING]),
        )
        return int((await self._session.execute(stmt)).scalar_one()) > 0

    async def list_by_document(self, document_id: uuid.UUID) -> list[IngestionJob]:
        stmt = (
            select(IngestionJob)
            .where(IngestionJob.document_id == document_id)
            .order_by(IngestionJob.attempt.desc())
        )
        return list((await self._session.execute(stmt)).scalars().all())

    async def add_event(
        self,
        job_id: uuid.UUID,
        stage: str,
        message: str,
        level: str = "INFO",
    ) -> IngestionJobEvent:
        event = IngestionJobEvent(
            id=uuid.uuid4(),
            job_id=job_id,
            stage=stage,
            level=level,
            message=message,
        )
        self._session.add(event)
        await self._session.flush()
        return event

    async def list_events(self, job_id: uuid.UUID) -> list[IngestionJobEvent]:
        stmt = (
            select(IngestionJobEvent)
            .where(IngestionJobEvent.job_id == job_id)
            .order_by(IngestionJobEvent.created_at.asc())
        )
        return list((await self._session.execute(stmt)).scalars().all())

    async def find_stale_running_jobs(self, stale_minutes: int) -> list[IngestionJob]:
        cutoff = datetime.now(UTC) - timedelta(minutes=stale_minutes)
        stmt = select(IngestionJob).where(
            IngestionJob.status == JobStatus.RUNNING,
            IngestionJob.heartbeat_at.is_not(None),
            IngestionJob.heartbeat_at < cutoff,
        )
        return list((await self._session.execute(stmt)).scalars().all())

    async def find_stuck_queued_jobs(self, older_than_minutes: int) -> list[IngestionJob]:
        cutoff = datetime.now(UTC) - timedelta(minutes=older_than_minutes)
        stmt = select(IngestionJob).where(
            IngestionJob.status == JobStatus.QUEUED,
            IngestionJob.created_at < cutoff,
            IngestionJob.sqs_message_id.is_(None),
        )
        return list((await self._session.execute(stmt)).scalars().all())


class ChatRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_session(
        self,
        user_id: uuid.UUID,
        knowledge_base_ids: list[uuid.UUID],
        title: str = "New Chat",
    ) -> ChatSession:
        chat_session = ChatSession(
            id=uuid.uuid4(),
            user_id=user_id,
            title=title[:200],
            knowledge_base_ids=knowledge_base_ids,
        )
        self._session.add(chat_session)
        await self._session.flush()
        return chat_session

    async def get_session_scoped(
        self,
        session_id: uuid.UUID,
        user_id: uuid.UUID,
        is_admin: bool = False,
    ) -> ChatSession | None:
        stmt = select(ChatSession).where(ChatSession.id == session_id)
        if not is_admin:
            stmt = stmt.where(ChatSession.user_id == user_id)
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def list_sessions(
        self,
        user_id: uuid.UUID,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[ChatSession], int]:
        count_stmt = select(func.count(ChatSession.id)).where(ChatSession.user_id == user_id)
        total = int((await self._session.execute(count_stmt)).scalar_one())
        stmt = (
            select(ChatSession)
            .where(ChatSession.user_id == user_id)
            .order_by(ChatSession.updated_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        rows = list((await self._session.execute(stmt)).scalars().all())
        return rows, total

    async def delete_session(self, chat_session: ChatSession) -> None:
        await self._session.delete(chat_session)
        await self._session.flush()

    async def add_message(
        self,
        *,
        session_id: uuid.UUID,
        role: MessageRole,
        content: str,
        rewritten_query: str | None = None,
        citations: list[dict[str, Any]] | None = None,
        retrieved_chunk_ids: list[str] | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        latency_ms: int | None = None,
    ) -> ChatMessage:
        msg = ChatMessage(
            id=uuid.uuid4(),
            session_id=session_id,
            role=role,
            content=content,
            rewritten_query=rewritten_query,
            citations=citations,
            retrieved_chunk_ids=retrieved_chunk_ids,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
        )
        self._session.add(msg)
        await self._session.flush()
        return msg

    async def list_messages(
        self,
        session_id: uuid.UUID,
        limit: int | None = None,
    ) -> list[ChatMessage]:
        stmt = (
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.created_at.asc())
        )
        if limit is not None:
            # Fetch last N messages in chronological order
            sub = (
                select(ChatMessage)
                .where(ChatMessage.session_id == session_id)
                .order_by(ChatMessage.created_at.desc())
                .limit(limit)
            )
            recent = list((await self._session.execute(sub)).scalars().all())
            recent.reverse()
            return recent
        return list((await self._session.execute(stmt)).scalars().all())

    async def get_message_scoped(
        self,
        message_id: uuid.UUID,
        user_id: uuid.UUID,
        is_admin: bool = False,
    ) -> ChatMessage | None:
        stmt = (
            select(ChatMessage)
            .join(ChatSession, ChatMessage.session_id == ChatSession.id)
            .where(ChatMessage.id == message_id)
        )
        if not is_admin:
            stmt = stmt.where(ChatSession.user_id == user_id)
        return (await self._session.execute(stmt)).scalar_one_or_none()
