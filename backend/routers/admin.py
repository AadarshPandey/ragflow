"""Admin endpoints: users, cross-KB documents, job retry, stats, DLQ inspect/redrive."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import Settings
from backend.dependencies import (
    get_app_settings,
    get_db_session,
    get_s3_client,
    get_sqs_client,
    get_vector_store,
    require_admin,
)
from backend.schemas import PaginatedResponse
from backend.schemas.admin import (
    AdminStatsResponse,
    AdminUserUpdateRequest,
    DLQInspectResponse,
    DLQRedriveRequest,
    DLQRedriveResponse,
)
from backend.schemas.auth import UserResponse
from backend.schemas.documents import DocumentResponse, IngestionJobResponse
from backend.services.admin_service import AdminService
from database.models import DocumentStatus, User
from messaging.sqs_client import SQSClient
from storage.s3_client import S3StorageClient

router = APIRouter(prefix="/admin", tags=["admin"])


def _build_admin_service(
    session: AsyncSession,
    settings: Settings,
    s3: S3StorageClient,
    sqs: SQSClient | None,
    vector_store: Any | None,
) -> AdminService:
    return AdminService(
        session=session,
        settings=settings,
        s3=s3,
        sqs=sqs,
        vector_store=vector_store,
    )


@router.get("/users", response_model=PaginatedResponse[UserResponse])
async def admin_list_users(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    _admin: User = Depends(require_admin),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
    s3: S3StorageClient = Depends(get_s3_client),
    sqs: SQSClient | None = Depends(get_sqs_client),
    vector_store: Any | None = Depends(get_vector_store),
) -> PaginatedResponse[UserResponse]:
    svc = _build_admin_service(session, settings, s3, sqs, vector_store)
    users, total = await svc.list_users(page=page, page_size=page_size)
    return PaginatedResponse(
        items=[UserResponse.model_validate(u) for u in users],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.patch("/users/{user_id}", response_model=UserResponse)
async def admin_update_user(
    user_id: uuid.UUID,
    payload: AdminUserUpdateRequest,
    admin: User = Depends(require_admin),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
    s3: S3StorageClient = Depends(get_s3_client),
    sqs: SQSClient | None = Depends(get_sqs_client),
    vector_store: Any | None = Depends(get_vector_store),
) -> UserResponse:
    svc = _build_admin_service(session, settings, s3, sqs, vector_store)
    updated = await svc.update_user(admin, user_id, payload)
    return UserResponse.model_validate(updated)


@router.get("/documents", response_model=PaginatedResponse[DocumentResponse])
async def admin_list_documents(
    status_filter: DocumentStatus | None = Query(default=None, alias="status"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    _admin: User = Depends(require_admin),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
    s3: S3StorageClient = Depends(get_s3_client),
    sqs: SQSClient | None = Depends(get_sqs_client),
    vector_store: Any | None = Depends(get_vector_store),
) -> PaginatedResponse[DocumentResponse]:
    svc = _build_admin_service(session, settings, s3, sqs, vector_store)
    docs, total = await svc.list_documents(
        status_filter=status_filter,
        page=page,
        page_size=page_size,
    )
    return PaginatedResponse(
        items=[DocumentResponse.model_validate(d) for d in docs],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.post(
    "/jobs/{job_id}/retry",
    response_model=IngestionJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def admin_retry_job(
    job_id: uuid.UUID,
    admin: User = Depends(require_admin),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
    s3: S3StorageClient = Depends(get_s3_client),
    sqs: SQSClient | None = Depends(get_sqs_client),
    vector_store: Any | None = Depends(get_vector_store),
) -> IngestionJobResponse:
    svc = _build_admin_service(session, settings, s3, sqs, vector_store)
    new_job = await svc.retry_job(admin, job_id)
    return IngestionJobResponse.from_job(new_job)


@router.get("/stats", response_model=AdminStatsResponse)
async def admin_stats(
    _admin: User = Depends(require_admin),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
    s3: S3StorageClient = Depends(get_s3_client),
    sqs: SQSClient | None = Depends(get_sqs_client),
    vector_store: Any | None = Depends(get_vector_store),
) -> AdminStatsResponse:
    svc = _build_admin_service(session, settings, s3, sqs, vector_store)
    data = await svc.get_stats()
    return AdminStatsResponse(**data)


@router.get("/dlq", response_model=DLQInspectResponse)
async def admin_inspect_dlq(
    max_messages: int = Query(default=10, ge=1, le=10),
    _admin: User = Depends(require_admin),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
    s3: S3StorageClient = Depends(get_s3_client),
    sqs: SQSClient | None = Depends(get_sqs_client),
    vector_store: Any | None = Depends(get_vector_store),
) -> DLQInspectResponse:
    svc = _build_admin_service(session, settings, s3, sqs, vector_store)
    messages = await svc.inspect_dlq(max_messages=max_messages)
    return DLQInspectResponse(count=len(messages), messages=messages)


@router.post("/dlq/redrive", response_model=DLQRedriveResponse)
async def admin_redrive_dlq(
    payload: DLQRedriveRequest,
    _admin: User = Depends(require_admin),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
    s3: S3StorageClient = Depends(get_s3_client),
    sqs: SQSClient | None = Depends(get_sqs_client),
    vector_store: Any | None = Depends(get_vector_store),
) -> DLQRedriveResponse:
    svc = _build_admin_service(session, settings, s3, sqs, vector_store)
    count = await svc.redrive_dlq(max_messages=payload.max_messages)
    return DLQRedriveResponse(redriven_count=count)
