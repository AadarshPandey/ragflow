"""FastAPI HTTP middleware: AWS ALB trace/request-ID, security headers, and rate limiting."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections import defaultdict, deque

import jwt
from fastapi import status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp

from backend.errors import error_envelope
from backend.logging import request_id_ctx

logger = logging.getLogger(__name__)

_MAX_AUTH_BODY_INSPECT_BYTES = 4096
_MAX_BUCKETS_BEFORE_PRUNE = 1024


def _resolve_client_ip(request: Request) -> str:
    """Extract originating client IP appended by AWS ALB (rightmost X-Forwarded-For entry)."""
    xff = request.headers.get("X-Forwarded-For")
    if xff:
        parts = [part.strip() for part in xff.split(",") if part.strip()]
        if parts:
            return parts[-1]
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
    """In-process sliding-window rate limiter for /auth/* and /chat/* behind AWS ALB ($0 cost).

    Because Streamlit proxies requests server-side via httpx (so all browser users share
    the Streamlit container's IP in X-Forwarded-For), authenticated /chat/* (and /auth/me)
    requests are keyed by verified JWT ``sub`` (user_id), while unauthenticated /auth/*
    POST requests with a JSON ``email`` are keyed per ``(client_ip, email)`` with a
    broader per-IP ceiling to block credential spraying without locking out other users.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        api_prefix: str = "/api/v1",
        auth_rpm: int = 20,
        chat_rpm: int = 60,
        enabled: bool = True,
        jwt_secret: str | None = None,
        jwt_algorithm: str = "HS256",
    ) -> None:
        super().__init__(app)
        self._auth_prefix = f"{api_prefix.rstrip('/')}/auth/"
        self._chat_prefix = f"{api_prefix.rstrip('/')}/chat/"
        self._auth_rpm = auth_rpm
        self._chat_rpm = chat_rpm
        self._enabled = enabled
        self._jwt_secret = jwt_secret
        self._jwt_algorithm = jwt_algorithm
        self._buckets: dict[tuple[str, str], deque[float]] = defaultdict(deque)

    def _extract_jwt_user_id(self, request: Request) -> str | None:
        if not self._jwt_secret:
            return None
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.lower().startswith("bearer "):
            return None
        raw_token = auth_header[7:].strip()
        if not raw_token:
            return None
        try:
            payload = jwt.decode(
                raw_token,
                self._jwt_secret,
                algorithms=[self._jwt_algorithm],
            )
        except jwt.PyJWTError:
            return None
        sub = payload.get("sub")
        if isinstance(sub, str) and sub.strip():
            return sub.strip()
        return None

    async def _extract_auth_email(self, request: Request) -> str | None:
        if request.method != "POST":
            return None
        content_type = request.headers.get("Content-Type", "").lower()
        if "application/json" not in content_type:
            return None
        content_length = request.headers.get("Content-Length")
        if content_length is not None:
            try:
                if int(content_length) > _MAX_AUTH_BODY_INSPECT_BYTES:
                    return None
            except ValueError:
                return None
        try:
            raw = await request.body()
        except Exception:
            return None
        if not raw or len(raw) > _MAX_AUTH_BODY_INSPECT_BYTES:
            return None
        try:
            data = json.loads(raw)
        except (ValueError, TypeError):
            return None
        if not isinstance(data, dict):
            return None
        email = data.get("email")
        if isinstance(email, str) and email.strip():
            return email.strip().lower()
        return None

    def _prune_stale_buckets(self, window_start: float) -> None:
        """Evict empty/expired rate-limit keys to bound in-memory state."""
        stale_keys = [
            key for key, bucket in self._buckets.items() if not bucket or bucket[-1] < window_start
        ]
        for key in stale_keys:
            self._buckets.pop(key, None)

    def _check_buckets(
        self,
        checks: list[tuple[tuple[str, str], int]],
        now: float,
    ) -> int | None:
        """Validate all (bucket_key, limit) pairs; return retry_after_s if any limit is hit."""
        window_start = now - 60.0
        if len(self._buckets) > _MAX_BUCKETS_BEFORE_PRUNE:
            self._prune_stale_buckets(window_start)
        for bucket_key, limit in checks:
            bucket = self._buckets[bucket_key]
            while bucket and bucket[0] < window_start:
                bucket.popleft()
            if len(bucket) >= limit:
                return max(1, int(60 - (now - bucket[0])))
        for bucket_key, _limit in checks:
            self._buckets[bucket_key].append(now)
        return None

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if not self._enabled:
            return await call_next(request)

        path = request.url.path
        if path.startswith(self._auth_prefix):
            scope = "auth"
        elif path.startswith(self._chat_prefix):
            if request.method == "GET":
                return await call_next(request)
            scope = "chat"
        else:
            return await call_next(request)

        client_ip = _resolve_client_ip(request)
        user_id = self._extract_jwt_user_id(request)
        checks: list[tuple[tuple[str, str], int]]

        if scope == "chat":
            key = f"user:{user_id}" if user_id else f"ip:{client_ip}"
            checks = [(("chat", key), self._chat_rpm)]
        elif user_id:
            checks = [(("auth", f"user:{user_id}"), self._auth_rpm)]
        else:
            email = await self._extract_auth_email(request)
            if email:
                checks = [
                    (("auth_email", f"{client_ip}:{email}"), self._auth_rpm),
                    (("auth_ip_ceiling", client_ip), self._auth_rpm * 5),
                ]
            else:
                checks = [(("auth", f"ip:{client_ip}"), self._auth_rpm)]

        retry_after = self._check_buckets(checks, time.monotonic())
        if retry_after is not None:
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content=error_envelope(
                    code="RATE_LIMITED",
                    message=f"Rate limit exceeded for {scope} endpoints. Retry in {retry_after}s.",
                    details={"retry_after_s": retry_after},
                ),
                headers={"Retry-After": str(retry_after)},
            )

        return await call_next(request)
