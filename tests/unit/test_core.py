"""Unit tests for core backend config, logging, errors, ORM metadata, health, and middleware."""

from __future__ import annotations

import json
import logging
from typing import Any

import pytest
from fastapi import FastAPI, Request
from httpx import ASGITransport, AsyncClient, MockTransport, Response

from backend.config import Settings
from backend.errors import AppError, error_envelope
from backend.logging import JsonFormatter, document_id_ctx, job_id_ctx, request_id_ctx
from backend.main import create_app
from database.models import Base
from frontend.api_client import APIClient, APIError
from frontend.formatting import format_superscript_citations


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
        _env_file=None,
        env="test",
        qdrant_api_key="   ",
        s3_endpoint_url="",
        sqs_endpoint_url=" ",
        bedrock_region="  ",
        bedrock_embedding_region=" ",
        bedrock_rerank_region=" ",
        max_upload_mb=25,
    )
    assert cfg.qdrant_api_key is None
    assert cfg.s3_endpoint_url is None
    assert cfg.sqs_endpoint_url is None
    assert cfg.bedrock_region is None
    assert cfg.bedrock_embedding_region is None
    assert cfg.bedrock_rerank_region is None
    assert cfg.aws_region == "us-west-2"
    assert cfg.effective_bedrock_region == cfg.aws_region
    assert cfg.effective_bedrock_embedding_region == cfg.effective_bedrock_region
    assert cfg.effective_bedrock_rerank_region == cfg.effective_bedrock_region
    assert cfg.bedrock_model_id == "global.amazon.nova-2-lite-v1:0"
    assert cfg.bedrock_helper_model_id == "us.amazon.nova-micro-v1:0"
    assert cfg.llm_reasoning_effort == "low"
    assert cfg.llm_max_tokens == 4096
    assert cfg.max_upload_bytes == 25 * 1024 * 1024
    assert cfg.embedding_model == "amazon.titan-embed-text-v2:0"
    assert cfg.embedding_dim == 512
    assert cfg.qdrant_collection == "chunks_titan_v2_512"
    assert cfg.sparse_model == "Qdrant/bm25"
    assert cfg.reranker_model == "amazon.rerank-v1:0"
    assert cfg.retrieval_candidates == 50
    assert cfg.retrieval_top_k == 10
    assert cfg.context_token_budget == 6000
    assert cfg.max_retrieval_hops == 2
    assert cfg.neighbor_window == 1
    assert cfg.aggregation_top_k == 25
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
    assert expected == set(Base.metadata.tables.keys())


@pytest.mark.asyncio
async def test_health_live_and_ready_endpoints() -> None:
    settings = Settings(_env_file=None, env="test", load_models_on_startup=False)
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
        assert ready.json()["checks"]["bedrock"]["model_id"] == "global.amazon.nova-2-lite-v1:0"
        assert ready.json()["checks"]["bedrock"]["helper_model_id"] == "us.amazon.nova-micro-v1:0"
        assert ready.json()["checks"]["bedrock"]["reasoning_effort"] == "low"
        assert (
            ready.json()["checks"]["bedrock"]["embedding_model_id"]
            == "amazon.titan-embed-text-v2:0"
        )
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
async def test_rate_limit_middleware_enforces_auth_limit_and_blocks_xff_spoofing() -> None:
    """Rightmost ALB X-Forwarded-For IP is enforced even when clients spoof the leftmost IP."""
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
        # Attacker rotates fake leftmost IP while AWS ALB appends the real peer IP on the right
        r1 = await client.post(
            "/api/v1/auth/login", headers={"X-Forwarded-For": "1.1.1.1, 203.0.113.10"}
        )
        r2 = await client.post(
            "/api/v1/auth/login", headers={"X-Forwarded-For": "2.2.2.2, 203.0.113.10"}
        )
        limited = await client.post(
            "/api/v1/auth/login", headers={"X-Forwarded-For": "3.3.3.3, 203.0.113.10"}
        )
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert limited.status_code == 429
        assert limited.json()["error"]["code"] == "RATE_LIMITED"
        assert "Retry-After" in limited.headers

    # Verify stale bucket eviction cleans expired keys
    mw = RateLimitMiddleware(mini, auth_rpm=2, chat_rpm=2, enabled=True)
    mw._check_buckets([(("auth", "ip:old"), 2)], now=10.0)
    assert ("auth", "ip:old") in mw._buckets
    mw._prune_stale_buckets(window_start=100.0)
    assert ("auth", "ip:old") not in mw._buckets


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

    @mini.get("/api/v1/chat/sessions/1/messages")
    async def _list_chat_messages() -> list[dict[str, str]]:
        return []

    @mini.post("/api/v1/chat/sessions/1/messages")
    async def _chat() -> dict[str, str]:
        return {"ok": "true"}

    streamlit_xff = {"X-Forwarded-For": "10.20.1.55"}
    async with AsyncClient(transport=ASGITransport(app=mini), base_url="http://test") as client:
        # 1. /chat/* POST keyed by verified JWT sub; GET history reads do not consume LLM quota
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
            await client.get("/api/v1/chat/sessions/1/messages", headers=alice_h)
        ).status_code == 200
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

    # Nova 2 Lite (1000 in * $0.30/1M + 500 out * $2.50/1M = 0.00155) + Nova Micro helper
    # (200 in * $0.035/1M + 100 out * $0.14/1M = 0.000021) + Titan embed (50 * $0.02/1M = 0.000001)
    # + rerank (0.001) = 0.002572
    cost = estimate_query_cost_usd(
        prompt_tokens=1000,
        completion_tokens=500,
        rerank_called=True,
        helper_prompt_tokens=200,
        helper_completion_tokens=100,
        embedding_tokens=50,
    )
    assert cost == pytest.approx(0.002572)

    # Nova Micro override uses Nova Micro rates
    micro_cost = estimate_query_cost_usd(
        prompt_tokens=1000,
        completion_tokens=500,
        rerank_called=True,
        answer_model_id="us.amazon.nova-micro-v1:0",
    )
    assert micro_cost == pytest.approx(0.001105)
    # Multi-query rerank charges per rerank unit; rerank_called=False charges $0 regardless
    multi_rerank_cost = estimate_query_cost_usd(
        prompt_tokens=1000,
        completion_tokens=500,
        rerank_called=True,
        rerank_query_count=4,
    )
    assert multi_rerank_cost == pytest.approx(0.00555)
    assert (
        estimate_query_cost_usd(
            prompt_tokens=0, completion_tokens=0, rerank_called=False, rerank_query_count=4
        )
        == 0.0
    )
    assert estimate_query_cost_usd(prompt_tokens=0, completion_tokens=0, rerank_called=False) == 0.0


def test_chat_citation_formatter_escapes_raw_html_xss() -> None:
    """Raw HTML echoed from untrusted documents must be escaped while preserving <sup>[n]</sup>."""
    raw = 'Policy says <img src=x onerror="alert(1)"> & <script>evil()</script> applies [1][2].'
    formatted = format_superscript_citations(raw)
    assert "<img" not in formatted
    assert "<script>" not in formatted
    assert "&lt;img" in formatted
    assert "&lt;script&gt;" in formatted
    assert "<sup>[1]</sup><sup>[2]</sup>" in formatted


def test_frontend_api_client_sse_streaming_and_errors() -> None:
    """APIClient parses multi-event SSE frames and translates HTTP error envelopes to APIError."""
    sse_body = (
        'event: status\ndata: {"stage":"retrieval","message":"Searching..."}\n\n'
        'event: token\ndata: {"token":"Hello "}\n\n'
        'event: token\ndata: {"token":"world [1]."}\n\n'
        'event: citations\ndata: {"message_id":"m1","answer":"Hello world [1].","citations":[]}\n\n'
    )

    def _handler(request: Any) -> Response:
        if request.url.path.endswith("/messages/stream"):
            assert request.headers["authorization"] == "Bearer test-jwt"
            return Response(200, headers={"content-type": "text/event-stream"}, text=sse_body)
        return Response(
            401,
            json={
                "error": {
                    "code": "TOKEN_EXPIRED",
                    "message": "Access token has expired.",
                    "details": {},
                }
            },
        )

    client = APIClient(
        base_url="http://api.test/api/v1",
        token="test-jwt",
        transport=MockTransport(_handler),
    )
    events = list(client.stream_chat_message("sess-1", "What is up?"))
    assert [name for name, _ in events] == ["status", "token", "token", "citations"]
    assert "".join(p["token"] for name, p in events if name == "token") == "Hello world [1]."
    assert events[-1][1]["message_id"] == "m1"

    with pytest.raises(APIError) as exc_info:
        client.list_kbs()
    assert exc_info.value.status_code == 401
    assert exc_info.value.code == "TOKEN_EXPIRED"


@pytest.mark.asyncio
async def test_truncate_all_tables_refuses_non_test_database() -> None:
    from types import SimpleNamespace

    from tests.unit.conftest import truncate_all_tables

    fake_db = SimpleNamespace(engine=SimpleNamespace(url=SimpleNamespace(database="rag")))
    with pytest.raises(RuntimeError, match=r"\*_test"):
        await truncate_all_tables(fake_db)  # type: ignore[arg-type]
