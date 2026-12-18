"""Unit tests for core backend config, logging, errors, ORM metadata, health, and middleware."""

from __future__ import annotations

import json
import logging
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from backend.config import Settings
from backend.errors import AppError, error_envelope
from backend.logging import JsonFormatter, document_id_ctx, job_id_ctx, request_id_ctx
from backend.main import create_app
from database.models import (
    Base,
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


class _HealthyDB:
    async def check_connection(self) -> bool:
        return True

    async def dispose(self) -> None:
        return None


class _UnhealthyDB:
    async def check_connection(self) -> bool:
        return False

    async def dispose(self) -> None:
        return None


def test_settings_defaults_and_empty_str_normalization() -> None:
    cfg = Settings(
        env="test",
        qdrant_api_key="   ",
        s3_endpoint_url="",
        sqs_endpoint_url=" ",
        bedrock_region="  ",
        max_upload_mb=25,
    )
    assert cfg.qdrant_api_key is None
    assert cfg.s3_endpoint_url is None
    assert cfg.sqs_endpoint_url is None
    assert cfg.bedrock_region is None
    assert cfg.effective_bedrock_region == cfg.aws_region
    assert cfg.bedrock_model_id == "google.gemma-3-4b-it"
    assert cfg.max_upload_bytes == 25 * 1024 * 1024
    assert cfg.embedding_model == "BAAI/bge-small-en-v1.5"
    assert cfg.sparse_model == "Qdrant/bm25"
    assert cfg.reranker_model == "BAAI/bge-reranker-base"


def test_worker_settings_loads_in_aws_without_api_auth_secrets() -> None:
    """Least-privilege non-API processes (worker, CLI) do not receive JWT/admin secrets."""
    worker_cfg = Settings(
        _env_file=None,
        env="aws",
        database_url="postgresql+psycopg://rag:secret@rds.internal:5432/rag",
        qdrant_api_key="prod-qdrant-api-key",
    )
    assert worker_cfg.env == "aws"


def test_api_rejects_insecure_default_secrets_in_aws() -> None:
    default_jwt_cfg = Settings(
        _env_file=None,
        env="aws",
        admin_password="StrongAwsPassword123!",
    )
    with pytest.raises(ValueError, match="RAG_JWT_SECRET"):
        default_jwt_cfg.validate_api_security()
    with pytest.raises(ValueError, match="RAG_JWT_SECRET"):
        create_app(default_jwt_cfg)

    placeholder_jwt_cfg = Settings(
        _env_file=None,
        env="aws",
        jwt_secret="change-me-in-production-use-at-least-32-random-bytes",
        admin_password="StrongAwsPassword123!",
    )
    with pytest.raises(ValueError, match="RAG_JWT_SECRET"):
        placeholder_jwt_cfg.validate_api_security()

    default_admin_cfg = Settings(
        _env_file=None,
        env="aws",
        jwt_secret="prod-jwt-secret-with-more-than-32-chars!!",
    )
    with pytest.raises(ValueError, match="RAG_ADMIN_PASSWORD"):
        default_admin_cfg.validate_api_security()
    with pytest.raises(ValueError, match="RAG_ADMIN_PASSWORD"):
        create_app(default_admin_cfg)

    aws_cfg = Settings(
        _env_file=None,
        env="aws",
        jwt_secret="prod-jwt-secret-with-more-than-32-chars!!",
        admin_password="StrongAwsPassword123!",
    )
    aws_cfg.validate_api_security()
    assert create_app(aws_cfg) is not None


def test_json_formatter_includes_correlation_ids() -> None:
    formatter = JsonFormatter()
    t1 = request_id_ctx.set("req-123")
    t2 = job_id_ctx.set("job-456")
    t3 = document_id_ctx.set("doc-789")
    try:
        record = logging.LogRecord(
            name="test.logger",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="hello world",
            args=(),
            exc_info=None,
        )
        raw = formatter.format(record)
        parsed = json.loads(raw)
        assert parsed["message"] == "hello world"
        assert parsed["request_id"] == "req-123"
        assert parsed["job_id"] == "job-456"
        assert parsed["document_id"] == "doc-789"
    finally:
        request_id_ctx.reset(t1)
        job_id_ctx.reset(t2)
        document_id_ctx.reset(t3)


def test_error_envelope_structure() -> None:
    payload = error_envelope("DOCUMENT_NOT_FOUND", "Document does not exist", {"id": "abc"})
    assert payload == {
        "error": {
            "code": "DOCUMENT_NOT_FOUND",
            "message": "Document does not exist",
            "details": {"id": "abc"},
        }
    }


def test_orm_metadata_contains_all_tables() -> None:
    expected = {
        "users",
        "knowledge_bases",
        "documents",
        "ingestion_jobs",
        "ingestion_job_events",
        "chat_sessions",
        "chat_messages",
    }
    assert expected.issubset(set(Base.metadata.tables.keys()))
    assert UserRole.ADMIN.value == "admin"
    assert ChunkMethod.GENERAL.value == "general"
    assert DocumentStatus.INDEXED.value == "indexed"
    assert JobStatus.DEAD_LETTERED.value == "dead_lettered"
    assert JobTrigger.REAPER.value == "reaper"
    assert MessageRole.ASSISTANT.value == "assistant"
    # Ensure classes import cleanly
    assert all(
        cls is not None
        for cls in (
            User,
            KnowledgeBase,
            Document,
            IngestionJob,
            IngestionJobEvent,
            ChatSession,
            ChatMessage,
        )
    )


@pytest.mark.asyncio
async def test_health_live_and_ready_endpoints() -> None:
    settings = Settings(env="test", load_models_on_startup=False)
    app = create_app(settings)

    @app.get("/api/v1/test-error")
    async def _raise_error() -> dict[str, Any]:
        raise AppError("CUSTOM_ERROR", "Boom", status_code=418, details={"hint": "tea"})

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        app.state.settings = settings
        app.state.db = _HealthyDB()

        live = await client.get("/api/v1/health/live", headers={"X-Request-ID": "trace-abc"})
        assert live.status_code == 200
        assert live.json() == {"status": "live"}
        assert live.headers["X-Request-ID"] == "trace-abc"

        ready = await client.get("/api/v1/health/ready")
        assert ready.status_code == 200
        assert ready.json()["status"] == "ready"
        assert ready.json()["checks"]["postgres"]["status"] == "ok"
        assert ready.json()["checks"]["bedrock"]["status"] == "configured"
        assert ready.json()["checks"]["bedrock"]["model_id"] == "google.gemma-3-4b-it"

        app.state.db = _UnhealthyDB()
        degraded = await client.get("/api/v1/health/ready")
        assert degraded.status_code == 503
        assert degraded.json()["status"] == "degraded"

        err = await client.get("/api/v1/test-error")
        assert err.status_code == 418
        assert err.json()["error"]["code"] == "CUSTOM_ERROR"
        assert err.json()["error"]["details"] == {"hint": "tea"}
        assert err.headers["X-Content-Type-Options"] == "nosniff"
        assert err.headers["X-Frame-Options"] == "SAMEORIGIN"

        alb_trace = await client.get(
            "/api/v1/health/live",
            headers={"X-Amzn-Trace-Id": "Root=1-67890-abcdef"},
        )
        assert alb_trace.headers["X-Request-ID"] == "Root=1-67890-abcdef"


@pytest.mark.asyncio
async def test_rate_limit_middleware_enforces_auth_limit_behind_alb() -> None:
    from fastapi import FastAPI

    from backend.middleware import RateLimitMiddleware

    mini = FastAPI()
    mini.add_middleware(
        RateLimitMiddleware,
        api_prefix="/api/v1",
        auth_rpm=2,
        chat_rpm=5,
        enabled=True,
    )

    @mini.post("/api/v1/auth/login")
    async def _login() -> dict[str, str]:
        return {"ok": "true"}

    async with AsyncClient(transport=ASGITransport(app=mini), base_url="http://test") as client:
        headers = {"X-Forwarded-For": "203.0.113.10, 10.20.1.5"}
        assert (await client.post("/api/v1/auth/login", headers=headers)).status_code == 200
        assert (await client.post("/api/v1/auth/login", headers=headers)).status_code == 200
        limited = await client.post("/api/v1/auth/login", headers=headers)
        assert limited.status_code == 429
        assert limited.json()["error"]["code"] == "RATE_LIMITED"
        assert "Retry-After" in limited.headers
