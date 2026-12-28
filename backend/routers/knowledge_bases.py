"""Knowledge base CRUD endpoints."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import Settings
from backend.dependencies import (
    get_app_settings,
    get_current_user,
    get_db_session,
    get_retriever,
    get_s3_client,
    get_vector_store,
)
from backend.errors import AppError
from backend.schemas import PaginatedResponse
from backend.schemas.kb import (
    KnowledgeBaseCreate,
    KnowledgeBaseResponse,
    KnowledgeBaseUpdate,
    RetrievalTestChunk,
    RetrievalTestRequest,
    RetrievalTestResponse,
)
from backend.services.kb_service import KnowledgeBaseService
from database.models import User
from rag.embeddings import EmbeddingUnavailableError
from rag.reranker import RerankerUnavailableError
from rag.retriever import HybridRerankRetriever
from storage.s3_client import S3StorageClient

router = APIRouter(prefix="/knowledge-bases", tags=["knowledge-bases"])


@router.post("", response_model=KnowledgeBaseResponse, status_code=status.HTTP_201_CREATED)
async def create_knowledge_base(
    payload: KnowledgeBaseCreate,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> KnowledgeBaseResponse:
    service = KnowledgeBaseService(session, settings)
    kb = await service.create(user, payload)
    return KnowledgeBaseResponse.model_validate(kb)


@router.get("", response_model=PaginatedResponse[KnowledgeBaseResponse])
async def list_knowledge_bases(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> PaginatedResponse[KnowledgeBaseResponse]:
    service = KnowledgeBaseService(session, settings)
    items, total = await service.list_for_user(user, page=page, page_size=page_size)
    return PaginatedResponse(
        items=[KnowledgeBaseResponse.model_validate(kb) for kb in items],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/{kb_id}", response_model=KnowledgeBaseResponse)
async def get_knowledge_base(
    kb_id: uuid.UUID,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> KnowledgeBaseResponse:
    service = KnowledgeBaseService(session, settings)
    kb = await service.get_for_user(user, kb_id)
    return KnowledgeBaseResponse.model_validate(kb)


@router.patch("/{kb_id}", response_model=KnowledgeBaseResponse)
async def update_knowledge_base(
    kb_id: uuid.UUID,
    payload: KnowledgeBaseUpdate,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> KnowledgeBaseResponse:
    service = KnowledgeBaseService(session, settings)
    kb = await service.update(user, kb_id, payload)
    return KnowledgeBaseResponse.model_validate(kb)


@router.delete("/{kb_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_knowledge_base(
    kb_id: uuid.UUID,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
    s3: S3StorageClient = Depends(get_s3_client),
    vector_store: Any | None = Depends(get_vector_store),
) -> None:
    service = KnowledgeBaseService(session, settings, s3=s3, vector_store=vector_store)
    await service.delete(user, kb_id)


@router.post("/{kb_id}/retrieval-test", response_model=RetrievalTestResponse)
async def retrieval_test(
    kb_id: uuid.UUID,
    payload: RetrievalTestRequest,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
    retriever: HybridRerankRetriever | None = Depends(get_retriever),
) -> RetrievalTestResponse:
    service = KnowledgeBaseService(session, settings)
    kb = await service.get_for_user(user, kb_id)
    if retriever is None:
        raise AppError(
            code="RETRIEVER_UNAVAILABLE",
            message="Retrieval models are not loaded on this server.",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    effective_threshold = (
        kb.score_threshold if payload.score_threshold is None else payload.score_threshold
    )
    try:
        result = await retriever.retrieve_and_rerank(
            query=payload.query,
            kb_ids=[kb.id],
            candidate_k=payload.retrieval_candidates or kb.retrieval_candidates,
            top_k=payload.top_k or kb.retrieval_top_k,
            score_threshold=effective_threshold,
            metadata_filter=payload.metadata_filter,
        )
    except EmbeddingUnavailableError as exc:
        raise AppError(
            code="EMBEDDING_UNAVAILABLE",
            message=str(exc),
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        ) from exc
    except RerankerUnavailableError as exc:
        raise AppError(
            code="RERANKER_UNAVAILABLE",
            message=str(exc),
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        ) from exc
    return RetrievalTestResponse(
        query=result.query,
        mode=result.mode,
        candidates_considered=result.candidates_considered,
        effective_score_threshold=effective_threshold,
        chunks=[
            RetrievalTestChunk(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                document_name=c.document_name,
                chunk_index=c.chunk_index,
                content=c.content,
                page_numbers=c.page_numbers,
                headings=c.headings,
                rrf_rank=c.rrf_rank,
                rrf_score=c.rrf_score,
                rerank_score=c.rerank_score,
            )
            for c in result.chunks
        ],
        retrieval_ms=result.retrieval_ms,
        rerank_ms=result.rerank_ms,
    )
