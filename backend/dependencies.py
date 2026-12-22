"""FastAPI dependency providers (settings, DB sessions, clients, auth)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from fastapi import Depends, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import Settings
from backend.errors import AppError
from backend.services.auth_service import AuthService
from database.connection import DatabaseManager
from database.models import User, UserRole
from messaging.sqs_client import SQSClient
from storage.s3_client import S3StorageClient

if TYPE_CHECKING:
    from rag.retriever import HybridRerankRetriever
    from rag.vector_store import RAGVectorStore
    from rag.workflows.graph import RAGWorkflow

_bearer_scheme = HTTPBearer(auto_error=False)


def get_app_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


async def get_db_session(request: Request) -> AsyncIterator[AsyncSession]:
    db: DatabaseManager = request.app.state.db
    async for session in db.get_session():
        yield session


def get_s3_client(request: Request) -> S3StorageClient:
    s3: S3StorageClient = request.app.state.s3
    return s3


def get_sqs_client(request: Request) -> SQSClient | None:
    sqs: SQSClient | None = getattr(request.app.state, "sqs", None)
    return sqs


def get_vector_store(request: Request) -> RAGVectorStore | None:
    store: RAGVectorStore | None = getattr(request.app.state, "vector_store", None)
    return store


def get_retriever(request: Request) -> HybridRerankRetriever | None:
    retriever: HybridRerankRetriever | None = getattr(request.app.state, "retriever", None)
    return retriever


def get_rag_workflow(request: Request) -> RAGWorkflow | None:
    workflow: RAGWorkflow | None = getattr(request.app.state, "rag_workflow", None)
    return workflow


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> User:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise AppError(
            code="UNAUTHORIZED",
            message="Missing or invalid Authorization header.",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )
    auth_service = AuthService(session, settings)
    return await auth_service.get_user_from_token(credentials.credentials)


async def require_admin(user: User = Depends(get_current_user)) -> User:
    if user.role != UserRole.ADMIN:
        raise AppError(
            code="FORBIDDEN",
            message="Administrator privileges are required.",
            status_code=status.HTTP_403_FORBIDDEN,
        )
    return user
