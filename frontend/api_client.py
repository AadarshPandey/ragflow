"""HTTP client wrapper (httpx) for Streamlit -> FastAPI communication."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import httpx


class APIError(Exception):
    """Raised when the FastAPI backend returns an error envelope."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        details: dict[str, Any],
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details


class APIClient:
    """Typed REST client targeting the FastAPI backend."""

    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = (
            base_url or os.getenv("RAG_API_BASE_URL") or "http://localhost:8000/api/v1"
        ).rstrip("/")
        self.token = token
        self.timeout = timeout
        self._transport = transport

    def _client(self, timeout: float | None = None, **kwargs: Any) -> httpx.Client:
        return httpx.Client(
            timeout=self.timeout if timeout is None else timeout,
            transport=self._transport,
            **kwargs,
        )

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _handle_response(self, response: httpx.Response) -> Any:
        if response.status_code >= 400:
            try:
                body = response.json()
                err = body.get("error", {})
                raise APIError(
                    status_code=response.status_code,
                    code=str(err.get("code", f"HTTP_{response.status_code}")),
                    message=str(err.get("message", response.text)),
                    details=dict(err.get("details", {})),
                )
            except APIError:
                raise
            except Exception as exc:
                raise APIError(
                    status_code=response.status_code,
                    code=f"HTTP_{response.status_code}",
                    message=response.text,
                    details={},
                ) from exc
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        with self._client() as client:
            resp = client.get(f"{self.base_url}{path}", headers=self._headers(), params=params)
        return self._handle_response(resp)

    def post(self, path: str, json_body: dict[str, Any] | None = None) -> Any:
        with self._client() as client:
            resp = client.post(
                f"{self.base_url}{path}",
                headers=self._headers(),
                json=json_body,
            )
        return self._handle_response(resp)

    def patch(self, path: str, json_body: dict[str, Any] | None = None) -> Any:
        with self._client() as client:
            resp = client.patch(
                f"{self.base_url}{path}",
                headers=self._headers(),
                json=json_body,
            )
        return self._handle_response(resp)

    def delete(self, path: str) -> Any:
        with self._client() as client:
            resp = client.delete(f"{self.base_url}{path}", headers=self._headers())
        return self._handle_response(resp)

    def health_ready(self) -> dict[str, Any]:
        with self._client(timeout=5.0) as client:
            resp = client.get(f"{self.base_url}/health/ready")
            try:
                data: dict[str, Any] = resp.json()
                data["http_status"] = resp.status_code
                return data
            except Exception:
                return {"status": "unreachable", "http_status": resp.status_code, "checks": {}}

    # --- Auth ---
    def register(self, email: str, password: str, full_name: str | None = None) -> dict[str, Any]:
        return dict(
            self.post(
                "/auth/register",
                {"email": email, "password": password, "full_name": full_name},
            )
        )

    def login(self, email: str, password: str) -> dict[str, Any]:
        return dict(self.post("/auth/login", {"email": email, "password": password}))

    # --- Knowledge Bases ---
    def list_kbs(self, page: int = 1, page_size: int = 50) -> dict[str, Any]:
        return dict(self.get("/knowledge-bases", {"page": page, "page_size": page_size}))

    def create_kb(self, payload: dict[str, Any]) -> dict[str, Any]:
        return dict(self.post("/knowledge-bases", payload))

    def update_kb(self, kb_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return dict(self.patch(f"/knowledge-bases/{kb_id}", payload))

    def delete_kb(self, kb_id: str) -> None:
        self.delete(f"/knowledge-bases/{kb_id}")

    def retrieval_test(self, kb_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return dict(self.post(f"/knowledge-bases/{kb_id}/retrieval-test", payload))

    # --- Documents ---
    def upload_documents(
        self,
        kb_id: str,
        files: list[tuple[str, bytes, str]],
    ) -> dict[str, Any]:
        multipart = [("files", (name, data, mime)) for name, data, mime in files]
        with self._client(timeout=max(self.timeout, 120.0)) as client:
            resp = client.post(
                f"{self.base_url}/knowledge-bases/{kb_id}/documents",
                headers=self._headers(),
                files=multipart,
            )
        return dict(self._handle_response(resp))

    def list_documents(
        self,
        kb_id: str,
        status: str | None = None,
        q: str | None = None,
        page: int = 1,
        page_size: int = 50,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"page": page, "page_size": page_size}
        if status:
            params["status"] = status
        if q:
            params["q"] = q
        return dict(self.get(f"/knowledge-bases/{kb_id}/documents", params))

    def update_document(self, doc_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return dict(self.patch(f"/documents/{doc_id}", payload))

    def delete_document(self, doc_id: str) -> None:
        self.delete(f"/documents/{doc_id}")

    def reparse_document(self, doc_id: str) -> dict[str, Any]:
        return dict(self.post(f"/documents/{doc_id}/reparse"))

    def cancel_document(self, doc_id: str) -> dict[str, Any]:
        return dict(self.post(f"/documents/{doc_id}/cancel"))

    def list_document_jobs(self, doc_id: str) -> list[dict[str, Any]]:
        return list(self.get(f"/documents/{doc_id}/jobs"))

    def list_document_chunks(
        self,
        doc_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> dict[str, Any]:
        return dict(self.get(f"/documents/{doc_id}/chunks", {"page": page, "page_size": page_size}))

    def get_download_url(self, doc_id: str) -> str:
        with self._client(timeout=15.0, follow_redirects=False) as client:
            resp = client.get(
                f"{self.base_url}/documents/{doc_id}/download",
                headers=self._headers(),
            )
        if resp.status_code == 307 and "location" in resp.headers:
            return resp.headers["location"]
        self._handle_response(resp)
        return ""

    # --- Chat ---
    def create_chat_session(
        self,
        knowledge_base_ids: list[str],
        title: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"knowledge_base_ids": knowledge_base_ids}
        if title:
            body["title"] = title
        return dict(self.post("/chat/sessions", body))

    def list_chat_sessions(self) -> dict[str, Any]:
        return dict(self.get("/chat/sessions"))

    def delete_chat_session(self, session_id: str) -> None:
        self.delete(f"/chat/sessions/{session_id}")

    def list_chat_messages(self, session_id: str) -> list[dict[str, Any]]:
        return list(self.get(f"/chat/sessions/{session_id}/messages"))

    def send_chat_message(self, session_id: str, question: str) -> dict[str, Any]:
        return dict(self.post(f"/chat/sessions/{session_id}/messages", {"question": question}))

    def stream_chat_message(
        self,
        session_id: str,
        question: str,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield (event_name, json_payload) pairs from the SSE chat streaming endpoint."""
        headers = self._headers()
        headers["Accept"] = "text/event-stream"
        with (
            self._client(timeout=120.0) as client,
            client.stream(
                "POST",
                f"{self.base_url}/chat/sessions/{session_id}/messages/stream",
                headers=headers,
                json={"question": question},
            ) as resp,
        ):
            if resp.status_code >= 400:
                resp.read()
                self._handle_response(resp)
            event_name = "message"
            for line in resp.iter_lines():
                if not line:
                    continue
                if line.startswith("event:"):
                    event_name = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    raw_data = line.split(":", 1)[1].strip()
                    yield event_name, json.loads(raw_data)

    def submit_feedback(self, message_id: str, value: int) -> dict[str, Any]:
        return dict(self.post(f"/chat/messages/{message_id}/feedback", {"value": value}))

    # --- Admin ---
    def admin_stats(self) -> dict[str, Any]:
        return dict(self.get("/admin/stats"))

    def admin_users(self) -> dict[str, Any]:
        return dict(self.get("/admin/users"))

    def admin_update_user(self, user_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return dict(self.patch(f"/admin/users/{user_id}", payload))

    def admin_documents(self, status: str | None = None) -> dict[str, Any]:
        params = {"status": status} if status else None
        return dict(self.get("/admin/documents", params))

    def admin_dlq_inspect(self) -> dict[str, Any]:
        return dict(self.get("/admin/dlq"))

    def admin_dlq_redrive(self, max_messages: int = 10) -> dict[str, Any]:
        return dict(self.post("/admin/dlq/redrive", {"max_messages": max_messages}))
