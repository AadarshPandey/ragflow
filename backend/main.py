"""FastAPI application factory and lifespan management."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import Settings, get_settings
from backend.errors import register_exception_handlers
from backend.logging import configure_logging
from backend.middleware import RateLimitMiddleware, RequestIDMiddleware
from backend.routers import admin, auth, chat, documents, health, knowledge_bases
from backend.services.auth_service import bootstrap_admin_user
from database.connection import DatabaseManager
from messaging.sqs_client import SQSClient
from rag.embeddings import HybridEmbeddingProvider
from rag.llm import build_bedrock_client
from rag.reranker import CrossEncoderReranker
from rag.retriever import HybridRetriever
from rag.vector_store import QdrantVectorStore
from rag.workflows.graph import RAGWorkflow
from storage.s3_client import S3StorageClient

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    app_settings = settings or get_settings()
    app_settings.validate_api_security()
    configure_logging(app_settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = app_settings
        app.state.db = DatabaseManager(app_settings)
        app.state.s3 = S3StorageClient(app_settings)
        app.state.sqs = SQSClient(app_settings)
        app.state.vector_store = (
            None if app_settings.env == "test" else QdrantVectorStore(app_settings)
        )
        app.state.embeddings = None
        app.state.reranker = None
        app.state.retriever = None
        app.state.llm = None
        app.state.rag_workflow = None

        if app_settings.env != "test":
            if app.state.vector_store is not None:
                try:
                    await app.state.vector_store.ensure_collection()
                except Exception as exc:
                    logger.warning("Qdrant collection ensure deferred: %s", exc)

            if app_settings.load_models_on_startup and app.state.vector_store is not None:
                app.state.embeddings = HybridEmbeddingProvider.from_settings(app_settings)
                app.state.reranker = CrossEncoderReranker.from_settings(app_settings)
                app.state.retriever = HybridRetriever(
                    vector_store=app.state.vector_store,
                    embeddings=app.state.embeddings,
                    reranker=app.state.reranker,
                )
                app.state.llm = build_bedrock_client(app_settings)
                app.state.rag_workflow = RAGWorkflow(
                    settings=app_settings,
                    retriever=app.state.retriever,
                    llm=app.state.llm,
                )

            try:
                async with app.state.db.session_factory() as session:
                    await bootstrap_admin_user(session, app_settings)
            except Exception as exc:
                logger.warning("Skipping admin bootstrap (DB may not be migrated yet): %s", exc)

        logger.info(
            "Starting RAG Platform API",
            extra={"env": app_settings.env, "version": app_settings.app_version},
        )
        try:
            yield
        finally:
            logger.info("Shutting down RAG Platform API")
            if app.state.llm is not None:
                await app.state.llm.aclose()
            if app.state.vector_store is not None:
                app.state.vector_store.close()
            await app.state.db.dispose()

    app = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        docs_url=f"{app_settings.api_prefix}/docs",
        openapi_url=f"{app_settings.api_prefix}/openapi.json",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(
        RateLimitMiddleware,
        api_prefix=app_settings.api_prefix,
        auth_rpm=app_settings.auth_rate_limit_rpm,
        chat_rpm=app_settings.chat_rate_limit_rpm,
        enabled=app_settings.rate_limit_enabled and app_settings.env != "test",
    )
    app.add_middleware(RequestIDMiddleware)
    register_exception_handlers(app)

    app.include_router(health.router, prefix=app_settings.api_prefix)
    app.include_router(auth.router, prefix=app_settings.api_prefix)
    app.include_router(knowledge_bases.router, prefix=app_settings.api_prefix)
    app.include_router(documents.router, prefix=app_settings.api_prefix)
    app.include_router(chat.router, prefix=app_settings.api_prefix)
    app.include_router(admin.router, prefix=app_settings.api_prefix)
    return app


app = create_app()
