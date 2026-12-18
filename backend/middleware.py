"""FastAPI HTTP middleware: AWS ALB trace/request-ID, security headers, and rate limiting."""

from __future__ import annotations

import logging
import time
import uuid
from collections import defaultdict, deque

from fastapi import status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp

from backend.errors import error_envelope
from backend.logging import request_id_ctx

logger = logging.getLogger(__name__)


def _resolve_client_ip(request: Request) -> str:
    """Extract originating client IP from AWS ALB X-Forwarded-For or direct peer."""
    xff = request.headers.get("X-Forwarded-For")
    if xff:
        return xff.split(",")[0].strip()
    if request.client is not None:
        return request.client.host
    return "unknown"


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Propagate X-Request-ID (or AWS ALB X-Amzn-Trace-Id), add security headers, and log."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        req_id = (
            request.headers.get("X-Request-ID")
            or request.headers.get("X-Amzn-Trace-Id")
            or str(uuid.uuid4())
        )
        token = request_id_ctx.set(req_id)
        request.state.request_id = req_id
        start = time.perf_counter()

        try:
            response = await call_next(request)
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            request_id_ctx.reset(token)

        response.headers["X-Request-ID"] = req_id
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")

        logger.info(
            "HTTP request completed",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
                "request_id": req_id,
                "client_ip": _resolve_client_ip(request),
            },
        )
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """In-process sliding-window rate limiter for /auth/* and /chat/* behind AWS ALB ($0 cost)."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        api_prefix: str = "/api/v1",
        auth_rpm: int = 20,
        chat_rpm: int = 60,
        enabled: bool = True,
    ) -> None:
        super().__init__(app)
        self._auth_prefix = f"{api_prefix.rstrip('/')}/auth/"
        self._chat_prefix = f"{api_prefix.rstrip('/')}/chat/"
        self._auth_rpm = auth_rpm
        self._chat_rpm = chat_rpm
        self._enabled = enabled
        self._buckets: dict[tuple[str, str], deque[float]] = defaultdict(deque)

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if not self._enabled:
            return await call_next(request)

        path = request.url.path
        if path.startswith(self._auth_prefix):
            scope, limit = "auth", self._auth_rpm
        elif path.startswith(self._chat_prefix):
            scope, limit = "chat", self._chat_rpm
        else:
            return await call_next(request)

        client_ip = _resolve_client_ip(request)
        now = time.monotonic()
        window_start = now - 60.0
        bucket = self._buckets[(scope, client_ip)]

        while bucket and bucket[0] < window_start:
            bucket.popleft()

        if len(bucket) >= limit:
            retry_after = max(1, int(60 - (now - bucket[0])))
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content=error_envelope(
                    code="RATE_LIMITED",
                    message=f"Rate limit exceeded for {scope} endpoints. Retry in {retry_after}s.",
                    details={"retry_after_s": retry_after},
                ),
                headers={"Retry-After": str(retry_after)},
            )

        bucket.append(now)
        return await call_next(request)
