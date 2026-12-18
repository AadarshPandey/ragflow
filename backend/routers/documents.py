"""Document upload, management, download, chunks, jobs, reparse, cancel, and deletion."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, File, Query, UploadFile, status
from fastapi.responses import RedirectResponse
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import Settings
from backend.dependencies import (
    get_app_settings,
    get_current_user,
    get_db_session,
    get_s3_client,
    get_sqs_client,
    get_vector_store,
)
from backend.schemas import PaginatedResponse
from backend.schemas.documents import (
    ChunkPreviewItem,
    DocumentResponse,
    DocumentUpdateRequest,
    DocumentUploadResponse,
    IngestionJobResponse,
)
from backend.services.document_service import DocumentService
from database.models import DocumentStatus, User
from messaging.sqs_client import SQSClient
from storage.s3_client import S3StorageClient

router = APIRouter(tags=["documents"])


def _build_service(
    session: AsyncSession,
    settings: Settings,
    s3: S3StorageClient,
    sqs: SQSClient | None,
    vector_store: Any | None,
) -> DocumentService:
    return DocumentService(
        session=session,
        settings=settings,
        s3=s3,
        sqs=sqs,
        vector_store=vector_store,
    )


@router.post(
    "/knowledge-bases/{kb_id}/documents",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_documents(
    kb_id: uuid.UUID,
    files: list[UploadFile] = File(...),
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
    s3: S3StorageClient = Depends(get_s3_client),
    sqs: SQSClient | None = Depends(get_sqs_client),
    vector_store: Any | None = Depends(get_vector_store),
) -> DocumentUploadResponse:
    service = _build_service(session, settings, s3, sqs, vector_store)
    docs = await service.upload_files(user, kb_id, files)
    return DocumentUploadResponse(documents=[DocumentResponse.model_validate(d) for d in docs])


@router.get(
    "/knowledge-bases/{kb_id}/documents",
    response_model=PaginatedResponse[DocumentResponse],
)
async def list_documents(
    kb_id: uuid.UUID,
    status_filter: DocumentStatus | None = Query(default=None, alias="status"),
    q: str | None = Query(default=None, max_length=200),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
    s3: S3StorageClient = Depends(get_s3_client),
    sqs: SQSClient | None = Depends(get_sqs_client),
    vector_store: Any | None = Depends(get_vector_store),
) -> PaginatedResponse[DocumentResponse]:
    service = _build_service(session, settings, s3, sqs, vector_store)
    docs, total = await service.list_by_kb(
        user=user,
        kb_id=kb_id,
        status_filter=status_filter,
        query_text=q,
        page=page,
        page_size=page_size,
    )
    return PaginatedResponse(
        items=[DocumentResponse.model_validate(d) for d in docs],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/documents/{doc_id}", response_model=DocumentResponse)
async def get_document(
    doc_id: uuid.UUID,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
    s3: S3StorageClient = Depends(get_s3_client),
    sqs: SQSClient | None = Depends(get_sqs_client),
    vector_store: Any | None = Depends(get_vector_store),
) -> DocumentResponse:
    service = _build_service(session, settings, s3, sqs, vector_store)
    doc = await service.get_for_user(user, doc_id)
    return DocumentResponse.model_validate(doc)


@router.get("/documents/{doc_id}/chunks", response_model=PaginatedResponse[ChunkPreviewItem])
async def get_document_chunks(
    doc_id: uuid.UUID,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
    s3: S3StorageClient = Depends(get_s3_client),
    sqs: SQSClient | None = Depends(get_sqs_client),
    vector_store: Any | None = Depends(get_vector_store),
) -> PaginatedResponse[ChunkPreviewItem]:
    service = _build_service(session, settings, s3, sqs, vector_store)
    chunks, total = await service.list_chunks(user, doc_id, page=page, page_size=page_size)
    return PaginatedResponse(
        items=[ChunkPreviewItem(**chunk) for chunk in chunks],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/documents/{doc_id}/download")
async def download_document(
    doc_id: uuid.UUID,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
    s3: S3StorageClient = Depends(get_s3_client),
    sqs: SQSClient | None = Depends(get_sqs_client),
    vector_store: Any | None = Depends(get_vector_store),
) -> RedirectResponse:
    service = _build_service(session, settings, s3, sqs, vector_store)
    url = await service.get_download_url(user, doc_id)
    return RedirectResponse(url=url, status_code=status.HTTP_307_TEMPORARY_REDIRECT)


@router.patch("/documents/{doc_id}", response_model=DocumentResponse)
async def update_document(
    doc_id: uuid.UUID,
    payload: DocumentUpdateRequest,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
    s3: S3StorageClient = Depends(get_s3_client),
    sqs: SQSClient | None = Depends(get_sqs_client),
    vector_store: Any | None = Depends(get_vector_store),
) -> DocumentResponse:
    service = _build_service(session, settings, s3, sqs, vector_store)
    doc = await service.update(user, doc_id, payload)
    return DocumentResponse.model_validate(doc)


@router.post(
    "/documents/{doc_id}/reparse",
    response_model=IngestionJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def reparse_document(
    doc_id: uuid.UUID,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
    s3: S3StorageClient = Depends(get_s3_client),
    sqs: SQSClient | None = Depends(get_sqs_client),
    vector_store: Any | None = Depends(get_vector_store),
) -> IngestionJobResponse:
    service = _build_service(session, settings, s3, sqs, vector_store)
    job = await service.reparse(user, doc_id)
    return IngestionJobResponse.from_job(job)


@router.post("/documents/{doc_id}/cancel", response_model=DocumentResponse)
async def cancel_document(
    doc_id: uuid.UUID,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
    s3: S3StorageClient = Depends(get_s3_client),
    sqs: SQSClient | None = Depends(get_sqs_client),
    vector_store: Any | None = Depends(get_vector_store),
) -> DocumentResponse:
    service = _build_service(session, settings, s3, sqs, vector_store)
    doc = await service.cancel(user, doc_id)
    return DocumentResponse.model_validate(doc)


@router.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    doc_id: uuid.UUID,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
    s3: S3StorageClient = Depends(get_s3_client),
    sqs: SQSClient | None = Depends(get_sqs_client),
    vector_store: Any | None = Depends(get_vector_store),
) -> None:
    service = _build_service(session, settings, s3, sqs, vector_store)
    await service.delete(user, doc_id)


@router.get("/documents/{doc_id}/jobs", response_model=list[IngestionJobResponse])
async def list_document_jobs(
    doc_id: uuid.UUID,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
    s3: S3StorageClient = Depends(get_s3_client),
    sqs: SQSClient | None = Depends(get_sqs_client),
    vector_store: Any | None = Depends(get_vector_store),
) -> list[IngestionJobResponse]:
    service = _build_service(session, settings, s3, sqs, vector_store)
    job_pairs = await service.list_jobs(user, doc_id)
    return [IngestionJobResponse.from_job(job, events) for job, events in job_pairs]
