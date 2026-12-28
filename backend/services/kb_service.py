"""Knowledge base business logic with ownership enforcement and cascade cleanup."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from fastapi import status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import Settings
from backend.errors import AppError
from backend.schemas.kb import KnowledgeBaseCreate, KnowledgeBaseUpdate
from database.models import KnowledgeBase, User, UserRole
from database.repositories import KnowledgeBaseRepository
from storage.s3_client import S3StorageClient

logger = logging.getLogger(__name__)


class KnowledgeBaseService:
    def __init__(
        self,
        session: AsyncSession,
        settings: Settings,
        s3: S3StorageClient | None = None,
        vector_store: Any | None = None,
    ) -> None:
        self._session = session
        self._settings = settings
        self._s3 = s3
        self._vector_store = vector_store
        self._repo = KnowledgeBaseRepository(session)

    async def create(self, user: User, payload: KnowledgeBaseCreate) -> KnowledgeBase:
        existing = await self._repo.get_by_owner_and_name(user.id, payload.name)
        if existing is not None:
            raise AppError(
                code="KB_NAME_CONFLICT",
                message=f"Knowledge base '{payload.name}' already exists.",
                status_code=status.HTTP_409_CONFLICT,
            )
        try:
            kb = await self._repo.create(
                owner_id=user.id,
                name=payload.name,
                description=payload.description,
                embedding_model=self._settings.embedding_model,
                chunk_method=payload.chunk_method,
                chunk_max_tokens=payload.chunk_max_tokens,
                retrieval_candidates=payload.retrieval_candidates,
                retrieval_top_k=payload.retrieval_top_k,
                score_threshold=payload.score_threshold,
            )
            await self._session.commit()
        except IntegrityError as exc:
            await self._session.rollback()
            raise AppError(
                code="KB_NAME_CONFLICT",
                message=f"Knowledge base '{payload.name}' already exists.",
                status_code=status.HTTP_409_CONFLICT,
            ) from exc
        return kb

    async def list_for_user(
        self,
        user: User,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[KnowledgeBase], int]:
        return await self._repo.list_scoped(
            owner_id=user.id,
            is_admin=user.role == UserRole.ADMIN,
            page=page,
            page_size=page_size,
        )

    async def get_for_user(self, user: User, kb_id: uuid.UUID) -> KnowledgeBase:
        kb = await self._repo.get_scoped(
            kb_id=kb_id,
            owner_id=user.id,
            is_admin=user.role == UserRole.ADMIN,
        )
        if kb is None:
            raise AppError(
                code="KB_NOT_FOUND",
                message="Knowledge base not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                details={"knowledge_base_id": str(kb_id)},
            )
        return kb

    async def update(
        self,
        user: User,
        kb_id: uuid.UUID,
        payload: KnowledgeBaseUpdate,
    ) -> KnowledgeBase:
        kb = await self.get_for_user(user, kb_id)

        if payload.name is not None and payload.name.strip() != kb.name:
            conflict = await self._repo.get_by_owner_and_name(kb.owner_id, payload.name)
            if conflict is not None and conflict.id != kb.id:
                raise AppError(
                    code="KB_NAME_CONFLICT",
                    message=f"Knowledge base '{payload.name}' already exists.",
                    status_code=status.HTTP_409_CONFLICT,
                )
            kb.name = payload.name.strip()

        if payload.description is not None:
            kb.description = payload.description
        if payload.chunk_method is not None:
            kb.chunk_method = payload.chunk_method
        if payload.chunk_max_tokens is not None:
            kb.chunk_max_tokens = payload.chunk_max_tokens
        if payload.retrieval_candidates is not None:
            kb.retrieval_candidates = payload.retrieval_candidates
        if payload.retrieval_top_k is not None:
            kb.retrieval_top_k = payload.retrieval_top_k
        if payload.score_threshold is not None:
            kb.score_threshold = payload.score_threshold

        # Capture name before commit/rollback (rollback expires ORM attributes)
        target_name = kb.name
        try:
            await self._session.commit()
        except IntegrityError as exc:
            await self._session.rollback()
            raise AppError(
                code="KB_NAME_CONFLICT",
                message=f"Knowledge base '{target_name}' already exists.",
                status_code=status.HTTP_409_CONFLICT,
            ) from exc
        await self._session.refresh(kb)
        return kb

    async def delete(self, user: User, kb_id: uuid.UUID) -> None:
        kb = await self.get_for_user(user, kb_id)

        if self._vector_store is not None:
            try:
                await self._vector_store.delete_by_kb(kb.id)
            except Exception as exc:
                logger.error("Failed deleting Qdrant points for KB %s: %s", kb.id, exc)
                raise AppError(
                    code="VECTOR_STORE_DELETE_FAILED",
                    message="Failed to remove knowledge base vectors; please retry deletion.",
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                ) from exc

        if self._s3 is not None:
            try:
                await self._s3.delete_prefix(S3StorageClient.build_kb_prefix(kb.id))
            except Exception as exc:
                logger.error("Failed deleting S3 prefix for KB %s: %s", kb.id, exc)
                raise AppError(
                    code="STORAGE_DELETE_FAILED",
                    message="Failed to remove knowledge base files from S3; please retry deletion.",
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                ) from exc

        await self._repo.delete(kb)
        await self._session.commit()
