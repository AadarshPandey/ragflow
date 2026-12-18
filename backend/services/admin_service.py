"""Admin service: user administration, cross-KB inspection, job retries, stats, DLQ ops."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import Settings
from backend.errors import AppError
from backend.schemas.admin import AdminUserUpdateRequest
from backend.services.document_service import DocumentService
from database.models import (
    Document,
    DocumentStatus,
    IngestionJob,
    JobStatus,
    JobTrigger,
    KnowledgeBase,
    User,
)
from database.repositories import (
    DocumentRepository,
    IngestionJobRepository,
    UserRepository,
)
from messaging.sqs_client import SQSClient
from storage.s3_client import S3StorageClient


class AdminService:
    def __init__(
        self,
        session: AsyncSession,
        settings: Settings,
        s3: S3StorageClient,
        sqs: SQSClient | None = None,
        vector_store: Any | None = None,
    ) -> None:
        self._session = session
        self._settings = settings
        self._s3 = s3
        self._sqs = sqs
        self._vector_store = vector_store
        self._users = UserRepository(session)
        self._docs = DocumentRepository(session)
        self._jobs = IngestionJobRepository(session)

    async def list_users(self, page: int = 1, page_size: int = 20) -> tuple[list[User], int]:
        return await self._users.list_paginated(page=page, page_size=page_size)

    async def update_user(
        self,
        acting_admin: User,
        target_user_id: uuid.UUID,
        payload: AdminUserUpdateRequest,
    ) -> User:
        target = await self._users.get_by_id(target_user_id)
        if target is None:
            raise AppError(
                code="USER_NOT_FOUND",
                message="User not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        if target.id == acting_admin.id and payload.is_active is False:
            raise AppError(
                code="CANNOT_DEACTIVATE_SELF",
                message="Administrators cannot deactivate their own account.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )
        if payload.is_active is not None:
            target.is_active = payload.is_active
        if payload.role is not None:
            target.role = payload.role
        await self._session.commit()
        await self._session.refresh(target)
        return target

    async def list_documents(
        self,
        status_filter: DocumentStatus | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[Document], int]:
        return await self._docs.list_all_admin(
            status_filter=status_filter,
            page=page,
            page_size=page_size,
        )

    async def retry_job(self, acting_admin: User, job_id: uuid.UUID) -> IngestionJob:
        job = await self._jobs.get_by_id(job_id)
        if job is None:
            raise AppError(
                code="JOB_NOT_FOUND",
                message="Ingestion job not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        if job.status not in {JobStatus.FAILED, JobStatus.DEAD_LETTERED, JobStatus.CANCELED}:
            raise AppError(
                code="JOB_NOT_RETRYABLE",
                message=f"Job in status '{job.status.value}' cannot be retried.",
                status_code=status.HTTP_409_CONFLICT,
            )
        doc_service = DocumentService(
            session=self._session,
            settings=self._settings,
            s3=self._s3,
            sqs=self._sqs,
            vector_store=self._vector_store,
        )
        return await doc_service.reparse(acting_admin, job.document_id, trigger=JobTrigger.RETRY)

    async def get_stats(self) -> dict[str, Any]:
        users_total = await self._users.count()
        kb_total = int(
            (await self._session.execute(select(func.count(KnowledgeBase.id)))).scalar_one()
        )
        status_rows = (
            await self._session.execute(
                select(Document.status, func.count(Document.id)).group_by(Document.status)
            )
        ).all()
        docs_by_status = {row[0].value: int(row[1]) for row in status_rows}
        total_chunks = int(
            (
                await self._session.execute(
                    select(func.coalesce(func.sum(Document.chunk_count), 0))
                )
            ).scalar_one()
        )
        sqs_depths = (
            await self._sqs.get_queue_depths()
            if self._sqs is not None and self._sqs.queue_url
            else {"visible": 0, "in_flight": 0, "delayed": 0, "dlq_visible": 0}
        )
        return {
            "users_total": users_total,
            "knowledge_bases_total": kb_total,
            "documents_by_status": docs_by_status,
            "total_chunks": total_chunks,
            "sqs_depths": sqs_depths,
        }

    async def inspect_dlq(self, max_messages: int = 10) -> list[dict[str, Any]]:
        if self._sqs is None:
            return []
        return await self._sqs.inspect_dlq(max_messages=max_messages)

    async def redrive_dlq(self, max_messages: int = 10) -> int:
        if self._sqs is None:
            return 0
        return await self._sqs.redrive_dlq(max_messages=max_messages)
