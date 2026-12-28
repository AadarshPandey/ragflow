"""Liveness and readiness health check endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
async def health_live() -> dict[str, str]:
    """Process liveness probe (no external dependencies)."""
    return {"status": "live"}


@router.get("/ready")
async def health_ready(request: Request) -> JSONResponse:
    """Readiness probe checking PostgreSQL, Qdrant, SQS, and Amazon Bedrock config."""
    checks: dict[str, dict[str, Any]] = {}
    all_required_ok = True

    # 1. PostgreSQL
    db = getattr(request.app.state, "db", None)
    db_ok = await db.check_connection() if db is not None else False
    checks["postgres"] = {"status": "ok" if db_ok else "error"}
    if not db_ok:
        all_required_ok = False

    # 2. Qdrant (if initialized)
    vector_store = getattr(request.app.state, "vector_store", None)
    if vector_store is not None:
        qdrant_ok = await vector_store.check_ready()
        checks["qdrant"] = {"status": "ok" if qdrant_ok else "error"}
        if not qdrant_ok:
            all_required_ok = False
    else:
        checks["qdrant"] = {"status": "skipped"}

    # 3. SQS (if configured & initialized)
    sqs = getattr(request.app.state, "sqs", None)
    settings = request.app.state.settings
    if sqs is not None and settings.sqs_queue_url:
        sqs_ok = await sqs.check_ready()
        checks["sqs"] = {"status": "ok" if sqs_ok else "error"}
        if not sqs_ok:
            all_required_ok = False
    else:
        checks["sqs"] = {"status": "skipped"}

    # 4. Amazon Bedrock model configuration status (serverless; no network ping on readiness)
    bedrock_configured = bool(settings.bedrock_model_id)
    checks["bedrock"] = {
        "status": "configured" if bedrock_configured else "unconfigured",
        "model_id": settings.bedrock_model_id,
        "helper_model_id": settings.bedrock_helper_model_id,
        "reasoning_effort": settings.llm_reasoning_effort,
        "region": settings.effective_bedrock_region,
        "embedding_model_id": settings.embedding_model,
        "embedding_region": settings.effective_bedrock_embedding_region,
        "rerank_model_id": settings.reranker_model,
        "rerank_region": settings.effective_bedrock_rerank_region,
        "required": False,
    }

    http_code = status.HTTP_200_OK if all_required_ok else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(
        status_code=http_code,
        content={
            "status": "ready" if all_required_ok else "degraded",
            "checks": checks,
        },
    )
