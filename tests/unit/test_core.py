"""Unit tests for core backend config, logging, errors, ORM metadata, health, and middleware."""

from __future__ import annotations

import json
import logging
from typing import Any

import pytest
from fastapi import FastAPI, Request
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
        bedrock_rerank_region=" ",
        max_upload_mb=25,
    )
    assert cfg.qdrant_api_key is None
    assert cfg.s3_endpoint_url is None
    assert cfg.sqs_endpoint_url is None
    assert cfg.bedrock_region is None
    assert cfg.bedrock_rerank_region is None
    assert cfg.effective_bedrock_region == cfg.aws_region
    assert cfg.effective_bedrock_rerank_region == cfg.effective_bedrock_region
    assert cfg.bedrock_model_id == "us.amazon.nova-micro-v1:0"
    assert cfg.max_upload_bytes == 25 * 1024 * 1024
    assert cfg.embedding_model == "BAAI/bge-small-en-v1.5"
    assert cfg.sparse_model == "Qdrant/bm25"
    assert cfg.reranker_model == "amazon.rerank-v1:0"
    assert cfg.retrieval_candidates == 50
    assert cfg.retrieval_top_k == 5
    assert cfg.score_threshold == 0.05
    assert cfg.db_pool_size == 5
    assert cfg.db_max_overflow == 5

    with pytest.raises(ValueError, match="less than or equal to 100"):
        Settings(_env_file=None, retrieval_candidates=101)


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
        assert ready.json()["checks"]["bedrock"]["model_id"] == "us.amazon.nova-micro-v1:0"
        assert ready.json()["checks"]["bedrock"]["rerank_model_id"] == "amazon.rerank-v1:0"
        assert ready.json()["checks"]["bedrock"]["rerank_region"] == "us-west-2"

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


@pytest.mark.asyncio
async def test_rate_limit_middleware_isolates_users_behind_streamlit_proxy() -> None:
    """Users sharing one Streamlit container IP must not exhaust each other's buckets."""
    import jwt

    from backend.middleware import RateLimitMiddleware

    secret = "test-jwt-secret-key-for-rate-limit-32bytes!"
    token_alice = jwt.encode({"sub": "user-alice"}, secret, algorithm="HS256")
    token_bob = jwt.encode({"sub": "user-bob"}, secret, algorithm="HS256")

    mini = FastAPI()
    mini.add_middleware(
        RateLimitMiddleware,
        api_prefix="/api/v1",
        auth_rpm=2,
        chat_rpm=2,
        enabled=True,
        jwt_secret=secret,
        jwt_algorithm="HS256",
    )

    @mini.post("/api/v1/auth/login")
    async def _login(request: Request) -> dict[str, Any]:
        data: dict[str, Any] = await request.json()
        return {"email": data["email"]}

    @mini.post("/api/v1/chat/sessions/1/messages")
    async def _chat() -> dict[str, str]:
        return {"ok": "true"}

    streamlit_xff = {"X-Forwarded-For": "10.20.1.55"}
    async with AsyncClient(transport=ASGITransport(app=mini), base_url="http://test") as client:
        # 1. /chat/* keyed by verified JWT sub: Alice hits 429, Bob still succeeds on same IP
        alice_h = {**streamlit_xff, "Authorization": f"Bearer {token_alice}"}
        bob_h = {**streamlit_xff, "Authorization": f"Bearer {token_bob}"}
        assert (
            await client.post("/api/v1/chat/sessions/1/messages", headers=alice_h)
        ).status_code == 200
        assert (
            await client.post("/api/v1/chat/sessions/1/messages", headers=alice_h)
        ).status_code == 200
        assert (
            await client.post("/api/v1/chat/sessions/1/messages", headers=alice_h)
        ).status_code == 429
        assert (
            await client.post("/api/v1/chat/sessions/1/messages", headers=bob_h)
        ).status_code == 200

        # 2. /auth/login keyed per (IP, email) & downstream JSON body remains intact
        r1 = await client.post(
            "/api/v1/auth/login", headers=streamlit_xff, json={"email": "Alice@Test.io"}
        )
        assert r1.status_code == 200 and r1.json() == {"email": "Alice@Test.io"}
        r2 = await client.post(
            "/api/v1/auth/login", headers=streamlit_xff, json={"email": "alice@test.io"}
        )
        assert r2.status_code == 200
        r3 = await client.post(
            "/api/v1/auth/login", headers=streamlit_xff, json={"email": "alice@test.io"}
        )
        assert r3.status_code == 429
        r_bob = await client.post(
            "/api/v1/auth/login", headers=streamlit_xff, json={"email": "bob@test.io"}
        )
        assert r_bob.status_code == 200 and r_bob.json() == {"email": "bob@test.io"}


@pytest.mark.asyncio
async def test_api_reaper_loop_runs_and_stops_cleanly() -> None:
    import asyncio

    from backend.main import _run_reaper_loop
    from ingestion.reaper import ReaperReport

    ticks = 0
    stop_event = asyncio.Event()

    class _FakeReaper:
        async def run_once(self) -> ReaperReport:
            nonlocal ticks
            ticks += 1
            stop_event.set()
            return ReaperReport(lock_acquired=True, stale_jobs_recovered=1)

    await _run_reaper_loop(_FakeReaper(), interval_s=0.01, stop_event=stop_event)
    assert ticks == 1


def test_estimate_query_cost_usd() -> None:
    from backend.services.chat_service import estimate_query_cost_usd

    cost = estimate_query_cost_usd(prompt_tokens=1000, completion_tokens=500, rerank_called=True)
    # 1000 * 0.035/1M (0.000035) + 500 * 0.14/1M (0.000070) + rerank (0.001) = 0.001105
    assert cost == pytest.approx(0.001105)
    assert estimate_query_cost_usd(prompt_tokens=0, completion_tokens=0, rerank_called=False) == 0.0
