"""Unit & API tests for auth, knowledge bases, S3 storage, SQS FIFO, and document uploads."""

from __future__ import annotations

import io
import uuid
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from qdrant_client import QdrantClient

from backend.config import Settings
from backend.errors import AppError
from backend.main import create_app
from backend.schemas.documents import DocumentUpdateRequest
from backend.schemas.kb import KnowledgeBaseCreate, KnowledgeBaseUpdate
from backend.services.auth_service import (
    AuthService,
    bootstrap_admin_user,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from backend.services.document_service import (
    DocumentService,
    detect_and_validate_mime,
    validate_extension,
)
from backend.services.kb_service import KnowledgeBaseService
from database.connection import DatabaseManager
from database.models import DocumentStatus, JobStatus, JobTrigger, User, UserRole
from database.repositories import DocumentRepository, IngestionJobRepository, UserRepository
from ingestion.chunker import DocumentChunk
from ingestion.indexer import DocumentIndexer
from messaging.messages import IngestionRequested
from messaging.sqs_client import SQSClient
from rag.vector_store import RAGVectorStore
from storage.s3_client import S3BucketNotFoundError, S3StorageClient, sanitize_filename
from tests.unit.conftest import MissingBucketS3Boto, truncate_all_tables
from tests.unit.test_vector_store import build_deterministic_fake_embeddings


class _FakeS3Boto:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def upload_fileobj(
        self,
        fileobj: io.BytesIO,
        bucket: str,
        key: str,
        ExtraArgs: dict[str, str] | None = None,  # noqa: N803
    ) -> None:
        self.objects[f"{bucket}/{key}"] = fileobj.read()

    def put_object(
        self,
        Bucket: str,  # noqa: N803
        Key: str,  # noqa: N803
        Body: bytes,  # noqa: N803
        **_kwargs: Any,
    ) -> None:
        self.objects[f"{Bucket}/{Key}"] = Body

    def generate_presigned_url(
        self,
        ClientMethod: str,  # noqa: N803
        Params: dict[str, Any],  # noqa: N803
        ExpiresIn: int,  # noqa: N803
    ) -> str:
        return f"https://s3.fake.local/{Params['Bucket']}/{Params['Key']}?expires={ExpiresIn}"

    def get_paginator(self, _name: str) -> Any:
        store = self.objects

        class _Paginator:
            def paginate(self, Bucket: str, Prefix: str) -> list[dict[str, Any]]:  # noqa: N803
                prefix_full = f"{Bucket}/{Prefix}"
                matched = [
                    {"Key": k[len(Bucket) + 1 :]}
                    for k in list(store.keys())
                    if k.startswith(prefix_full)
                ]
                return [{"Contents": matched}] if matched else [{}]

        return _Paginator()

    def delete_objects(self, Bucket: str, Delete: dict[str, Any]) -> None:  # noqa: N803
        for item in Delete.get("Objects", []):
            self.objects.pop(f"{Bucket}/{item['Key']}", None)


class _FakeSQSBoto:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    def send_message(self, **kwargs: Any) -> dict[str, Any]:
        self.sent.append(kwargs)
        return {"MessageId": f"msg-{len(self.sent)}"}

    def get_queue_attributes(self, **_kwargs: Any) -> dict[str, Any]:
        return {
            "Attributes": {
                "QueueArn": "arn:aws:sqs:us-west-2:000000000000:rag-ingestion.fifo",
                "ApproximateNumberOfMessages": str(len(self.sent)),
                "ApproximateNumberOfMessagesNotVisible": "0",
                "ApproximateNumberOfMessagesDelayed": "0",
            }
        }


def test_password_hashing_and_jwt_roundtrip() -> None:
    settings = Settings(env="test", jwt_secret="super-secret-key-at-least-32-bytes-long")
    hashed = hash_password("StrongPass123!")
    assert hashed != "StrongPass123!"
    assert verify_password("StrongPass123!", hashed) is True
    assert verify_password("WrongPass", hashed) is False

    user = User(
        id=uuid.uuid4(),
        email="alice@example.com",
        password_hash=hashed,
        role=UserRole.USER,
        is_active=True,
    )
    token, expires = create_access_token(user, settings)
    assert expires == settings.jwt_expire_minutes * 60
    claims = decode_access_token(token, settings)
    assert claims["sub"] == str(user.id)
    assert claims["role"] == "user"


def test_s3_filename_sanitization_and_keys() -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("my report (final)!.pdf") == "my_report_final_.pdf"
    kb_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    key = S3StorageClient.build_original_key(kb_id, doc_id, "../dir/Q1 Plan.pdf")
    assert key == f"kb/{kb_id}/doc/{doc_id}/original/Q1_Plan.pdf"


def test_upload_extension_and_mime_validation() -> None:
    assert validate_extension("guide.PDF") == "pdf"
    assert validate_extension("notes.md") == "md"
    with pytest.raises(AppError) as exc_info:
        validate_extension("malware.exe")
    assert exc_info.value.code == "UNSUPPORTED_FILE_TYPE"

    # Valid PDF magic header
    assert detect_and_validate_mime("pdf", b"%PDF-1.7\n...", "application/pdf") == "application/pdf"
    # Spoofed PDF containing plain text must be rejected
    with pytest.raises(AppError) as mime_exc:
        detect_and_validate_mime("pdf", b"not actually a pdf", "application/pdf")
    assert mime_exc.value.code == "MIME_MISMATCH"
    # Markdown text allowed
    assert detect_and_validate_mime("md", b"# Heading\nSome text", "text/markdown")


@pytest.mark.asyncio
async def test_sqs_client_send_sets_fifo_group_and_dedup_ids() -> None:
    fake_boto = _FakeSQSBoto()
    settings = Settings(
        env="test",
        sqs_queue_url="https://sqs.us-west-2.amazonaws.com/123/rag-ingestion.fifo",
        sqs_dlq_url="https://sqs.us-west-2.amazonaws.com/123/rag-ingestion-dlq.fifo",
    )
    sqs = SQSClient(settings, client=fake_boto)
    msg = IngestionRequested(
        job_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        knowledge_base_id=uuid.uuid4(),
        attempt=1,
        s3_bucket="rag-docs",
        s3_key="kb/1/doc/2/original/test.pdf",
    )
    msg_id = await sqs.send_ingestion_request(msg, request_id="req-xyz")
    assert msg_id == "msg-1"
    sent = fake_boto.sent[0]
    assert sent["MessageGroupId"] == str(msg.document_id)
    assert sent["MessageDeduplicationId"] == str(msg.job_id)
    assert sent["MessageAttributes"]["request_id"]["StringValue"] == "req-xyz"
    assert await sqs.check_ready() is True
    depths = await sqs.get_queue_depths()
    assert depths["visible"] == 1


def test_ingestion_requested_from_models_maps_fields() -> None:
    from database.models import ChunkMethod, Document, IngestionJob, JobTrigger, KnowledgeBase

    kb = KnowledgeBase(
        id=uuid.uuid4(),
        owner_id=uuid.uuid4(),
        name="Spec KB",
        embedding_model="amazon.titan-embed-text-v2:0",
        chunk_method=ChunkMethod.TABLE,
        chunk_max_tokens=384,
    )
    doc = Document(
        id=uuid.uuid4(),
        knowledge_base_id=kb.id,
        filename="pricing.xlsx",
        mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        size_bytes=512,
        sha256="a" * 64,
        s3_original_key="kb/1/doc/2/original/pricing.xlsx",
    )
    job = IngestionJob(
        id=uuid.uuid4(),
        document_id=doc.id,
        attempt=2,
        trigger=JobTrigger.REPARSE,
    )
    contract = IngestionRequested.from_models(job=job, doc=doc, kb=kb, s3_bucket="rag-docs-dev")
    assert contract.job_id == job.id
    assert contract.document_id == doc.id
    assert contract.knowledge_base_id == kb.id
    assert contract.attempt == 2
    assert contract.trigger == "reparse"
    assert contract.s3_bucket == "rag-docs-dev"
    assert contract.chunk_method == "table"
    assert contract.chunk_max_tokens == 384


@pytest.mark.asyncio
async def test_auth_kb_and_document_upload_api_flow() -> None:
    """End-to-end API flow against local Postgres with fake S3 & SQS clients."""
    settings = Settings(
        env="test",
        load_models_on_startup=False,
        sqs_queue_url="https://sqs.us-west-2.amazonaws.com/000/rag-ingestion.fifo",
    )
    app = create_app(settings)
    fake_s3 = _FakeS3Boto()
    fake_sqs = _FakeSQSBoto()

    async with app.router.lifespan_context(app):
        app.state.s3 = S3StorageClient(settings, client=fake_s3)
        app.state.sqs = SQSClient(settings, client=fake_sqs)

        # Skip gracefully if PostgreSQL isn't reachable in isolated environments
        if not await app.state.db.check_connection():
            pytest.skip("PostgreSQL container not running")

        # Clean tables for deterministic test run
        await truncate_all_tables(app.state.db)

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # 1. Register & login user A
            reg = await client.post(
                "/api/v1/auth/register",
                json={"email": "alice@test.io", "password": "Password123!", "full_name": "Alice"},
            )
            assert reg.status_code == 201

            login = await client.post(
                "/api/v1/auth/login",
                json={"email": "alice@test.io", "password": "Password123!"},
            )
            assert login.status_code == 200
            token_a = login.json()["access_token"]
            headers_a = {"Authorization": f"Bearer {token_a}"}

            me = await client.get("/api/v1/auth/me", headers=headers_a)
            assert me.status_code == 200
            assert me.json()["email"] == "alice@test.io"

            # 2. Create KB (and verify Bedrock Rerank 100-candidate cap)
            too_many = await client.post(
                "/api/v1/knowledge-bases",
                headers=headers_a,
                json={"name": "Too Many Candidates", "retrieval_candidates": 101},
            )
            assert too_many.status_code == 422

            kb_resp = await client.post(
                "/api/v1/knowledge-bases",
                headers=headers_a,
                json={"name": "Engineering Docs", "description": "Architecture & specs"},
            )
            assert kb_resp.status_code == 201
            kb_id = kb_resp.json()["id"]

            # Owner can update retrieval settings within bounds (5..100)
            patch_ok = await client.patch(
                f"/api/v1/knowledge-bases/{kb_id}",
                headers=headers_a,
                json={
                    "retrieval_candidates": 80,
                    "retrieval_top_k": 7,
                    "score_threshold": 0.25,
                },
            )
            assert patch_ok.status_code == 200
            assert patch_ok.json()["retrieval_candidates"] == 80
            assert patch_ok.json()["retrieval_top_k"] == 7
            assert patch_ok.json()["score_threshold"] == 0.25

            patch_too_many = await client.patch(
                f"/api/v1/knowledge-bases/{kb_id}",
                headers=headers_a,
                json={"retrieval_candidates": 101},
            )
            assert patch_too_many.status_code == 422

            rt_too_many = await client.post(
                f"/api/v1/knowledge-bases/{kb_id}/retrieval-test",
                headers=headers_a,
                json={"query": "hybrid retrieval", "retrieval_candidates": 101},
            )
            assert rt_too_many.status_code == 422

            # 3. Ownership isolation: User B cannot view User A's KB
            await client.post(
                "/api/v1/auth/register",
                json={"email": "bob@test.io", "password": "Password123!"},
            )
            token_b = (
                await client.post(
                    "/api/v1/auth/login",
                    json={"email": "bob@test.io", "password": "Password123!"},
                )
            ).json()["access_token"]
            idor = await client.get(
                f"/api/v1/knowledge-bases/{kb_id}",
                headers={"Authorization": f"Bearer {token_b}"},
            )
            assert idor.status_code == 404

            # 4. Upload Markdown document -> 202 Accepted + S3 + SQS
            md_bytes = b"# RAG Architecture\n\nHybrid retrieval fuses dense and BM25 vectors.\n"
            up = await client.post(
                f"/api/v1/knowledge-bases/{kb_id}/documents",
                headers=headers_a,
                files=[("files", ("arch.md", md_bytes, "text/markdown"))],
            )
            assert up.status_code == 202
            doc = up.json()["documents"][0]
            doc_id = doc["id"]
            assert doc["status"] == "queued"
            assert len(fake_s3.objects) == 1
            assert len(fake_sqs.sent) == 1

            # 5. Duplicate upload in same KB -> 409 DUPLICATE_DOCUMENT
            dup = await client.post(
                f"/api/v1/knowledge-bases/{kb_id}/documents",
                headers=headers_a,
                files=[("files", ("arch_copy.md", md_bytes, "text/markdown"))],
            )
            assert dup.status_code == 409
            assert dup.json()["error"]["code"] == "DUPLICATE_DOCUMENT"
            assert dup.json()["error"]["details"]["existing_document_id"] == doc_id

            # 6. Presigned download redirect (307)
            dl = await client.get(
                f"/api/v1/documents/{doc_id}/download",
                headers=headers_a,
                follow_redirects=False,
            )
            assert dl.status_code == 307
            assert "https://s3.fake.local/" in dl.headers["location"]

            # 7. Cross-user IDOR isolation on KB & document operations (User B -> 404)
            headers_b = {"Authorization": f"Bearer {token_b}"}
            assert (
                await client.post(
                    f"/api/v1/knowledge-bases/{kb_id}/documents",
                    headers=headers_b,
                    files=[("files", ("sneaky.md", b"intrusion", "text/markdown"))],
                )
            ).status_code == 404
            assert (
                await client.get(f"/api/v1/knowledge-bases/{kb_id}/documents", headers=headers_b)
            ).status_code == 404
            assert (
                await client.get(f"/api/v1/documents/{doc_id}", headers=headers_b)
            ).status_code == 404
            assert (
                await client.get(
                    f"/api/v1/documents/{doc_id}/download",
                    headers=headers_b,
                    follow_redirects=False,
                )
            ).status_code == 404
            assert (
                await client.get(f"/api/v1/documents/{doc_id}/jobs", headers=headers_b)
            ).status_code == 404
            assert (
                await client.patch(
                    f"/api/v1/documents/{doc_id}",
                    headers=headers_b,
                    json={"is_enabled": False},
                )
            ).status_code == 404
            assert (
                await client.post(f"/api/v1/documents/{doc_id}/reparse", headers=headers_b)
            ).status_code == 404
            assert (
                await client.delete(f"/api/v1/documents/{doc_id}", headers=headers_b)
            ).status_code == 404
            assert (
                await client.patch(
                    f"/api/v1/knowledge-bases/{kb_id}",
                    headers=headers_b,
                    json={
                        "retrieval_candidates": 10,
                        "retrieval_top_k": 1,
                        "score_threshold": 0.9,
                    },
                )
            ).status_code == 404
            assert (
                await client.delete(f"/api/v1/knowledge-bases/{kb_id}", headers=headers_b)
            ).status_code == 404

            # Verify User A's KB retrieval settings were untouched by User B's failed PATCH
            kb_check = await client.get(f"/api/v1/knowledge-bases/{kb_id}", headers=headers_a)
            assert kb_check.status_code == 200
            assert kb_check.json()["retrieval_candidates"] == 80
            assert kb_check.json()["retrieval_top_k"] == 7
            assert kb_check.json()["score_threshold"] == 0.25

            # 8. Job history & delete consistency flow (User A)
            jobs = await client.get(f"/api/v1/documents/{doc_id}/jobs", headers=headers_a)
            assert jobs.status_code == 200
            assert len(jobs.json()) == 1
            assert jobs.json()[0]["sqs_message_id"] == "msg-1"

            delete_resp = await client.delete(f"/api/v1/documents/{doc_id}", headers=headers_a)
            assert delete_resp.status_code == 204
            assert len(fake_s3.objects) == 0


@pytest.mark.asyncio
async def test_s3_delete_prefix_treats_missing_bucket_as_empty() -> None:
    s3 = S3StorageClient(
        Settings(env="test", s3_bucket="missing-bucket"), client=MissingBucketS3Boto()
    )
    deleted = await s3.delete_prefix("kb/1/doc/2/")
    assert deleted == 0


@pytest.mark.asyncio
async def test_s3_upload_fileobj_raises_bucket_not_found_error() -> None:
    s3 = S3StorageClient(
        Settings(env="test", s3_bucket="missing-bucket"), client=MissingBucketS3Boto()
    )
    with pytest.raises(S3BucketNotFoundError) as exc_info:
        await s3.upload_fileobj(io.BytesIO(b"hello"), "kb/1/doc/2/original/a.txt")
    assert exc_info.value.bucket == "missing-bucket"


@pytest.mark.asyncio
async def test_reupload_same_file_allowed_while_previous_delete_is_deferred() -> None:
    """Deleting a doc whose S3 cleanup fails transiently must not block re-upload."""
    settings = Settings(
        env="test",
        load_models_on_startup=False,
        sqs_queue_url="https://sqs.us-west-2.amazonaws.com/000/rag-ingestion.fifo",
    )
    app = create_app(settings)
    fake_s3 = _FakeS3Boto()
    fake_sqs = _FakeSQSBoto()

    async with app.router.lifespan_context(app):
        app.state.s3 = S3StorageClient(settings, client=fake_s3)
        app.state.sqs = SQSClient(settings, client=fake_sqs)

        if not await app.state.db.check_connection():
            pytest.skip("PostgreSQL container not running")

        await truncate_all_tables(app.state.db)

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            await client.post(
                "/api/v1/auth/register",
                json={"email": "reup@test.io", "password": "Password123!"},
            )
            token = (
                await client.post(
                    "/api/v1/auth/login",
                    json={"email": "reup@test.io", "password": "Password123!"},
                )
            ).json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}

            kb_id = (
                await client.post(
                    "/api/v1/knowledge-bases",
                    headers=headers,
                    json={"name": "Reupload KB"},
                )
            ).json()["id"]

            readme_bytes = b"# README\n\nRe-upload test content.\n"
            first_up = await client.post(
                f"/api/v1/knowledge-bases/{kb_id}/documents",
                headers=headers,
                files=[("files", ("README.md", readme_bytes, "text/markdown"))],
            )
            assert first_up.status_code == 202
            first_doc_id = first_up.json()["documents"][0]["id"]

            # Simulate transient S3 failure during delete_prefix so row remains in status=deleting
            class _FailingDeleteS3(S3StorageClient):
                async def delete_prefix(self, prefix: str) -> int:
                    raise RuntimeError("Transient S3 outage")

            app.state.s3 = _FailingDeleteS3(settings, client=fake_s3)
            del_resp = await client.delete(f"/api/v1/documents/{first_doc_id}", headers=headers)
            assert del_resp.status_code == 204

            # KB document count drops immediately and listing is empty
            kb_after_del = (
                await client.get(f"/api/v1/knowledge-bases/{kb_id}", headers=headers)
            ).json()
            assert kb_after_del["document_count"] == 0
            listed = (
                await client.get(f"/api/v1/knowledge-bases/{kb_id}/documents", headers=headers)
            ).json()
            assert listed["total"] == 0

            # Restore S3 and re-upload exact same file while old row is still 'deleting'
            app.state.s3 = S3StorageClient(settings, client=fake_s3)
            second_up = await client.post(
                f"/api/v1/knowledge-bases/{kb_id}/documents",
                headers=headers,
                files=[("files", ("README.md", readme_bytes, "text/markdown"))],
            )
            assert second_up.status_code == 202
            second_doc_id = second_up.json()["documents"][0]["id"]
            assert second_doc_id != first_doc_id

            # A third upload while the new active doc exists must still return 409
            third_up = await client.post(
                f"/api/v1/knowledge-bases/{kb_id}/documents",
                headers=headers,
                files=[("files", ("README.md", readme_bytes, "text/markdown"))],
            )
            assert third_up.status_code == 409
            assert third_up.json()["error"]["code"] == "DUPLICATE_DOCUMENT"


@pytest.mark.asyncio
async def test_kb_and_document_service_update_cancel_reparse_and_fail_closed_delete() -> None:
    settings = Settings(
        env="test",
        load_models_on_startup=False,
        sqs_queue_url="https://sqs.us-west-2.amazonaws.com/000/rag-ingestion.fifo",
    )
    db = DatabaseManager(settings)
    if not await db.check_connection():
        await db.dispose()
        pytest.skip("PostgreSQL container not running")

    try:
        await truncate_all_tables(db)
        fake_s3 = _FakeS3Boto()
        fake_sqs = _FakeSQSBoto()
        s3 = S3StorageClient(settings, client=fake_s3)
        sqs = SQSClient(settings, client=fake_sqs)

        async with db.session_factory() as session:
            user = await UserRepository(session).create(
                email="svc@test.io", password_hash="h", role=UserRole.USER
            )
            await session.commit()

            kb_svc = KnowledgeBaseService(session, settings, s3=s3)
            kb = await kb_svc.create(user, KnowledgeBaseCreate(name="Service KB"))
            updated_kb = await kb_svc.update(
                user,
                kb.id,
                KnowledgeBaseUpdate(
                    description="Updated desc", retrieval_top_k=8, score_threshold=0.05
                ),
            )
            assert updated_kb.description == "Updated desc"
            assert updated_kb.retrieval_top_k == 8

            doc = await DocumentRepository(session).create(
                doc_id=uuid.uuid4(),
                knowledge_base_id=kb.id,
                uploaded_by=user.id,
                filename="spec.pdf",
                mime_type="application/pdf",
                size_bytes=120,
                sha256="9" * 64,
                s3_original_key="kb/1/doc/1/original/spec.pdf",
                status=DocumentStatus.INDEXED,
            )
            job1 = await IngestionJobRepository(session).create(
                document_id=doc.id, attempt=1, trigger=JobTrigger.UPLOAD
            )
            job1.status = JobStatus.SUCCEEDED
            await session.commit()

            doc_svc = DocumentService(session, settings, s3=s3, sqs=sqs)
            patched = await doc_svc.update(
                user,
                doc.id,
                DocumentUpdateRequest(is_enabled=False, metadata={"team": "rag"}),
            )
            assert patched.is_enabled is False
            assert patched.doc_metadata == {"team": "rag"}

            # Reparse creates attempt 2 and enqueues to SQS; second reparse while active -> 409
            job2 = await doc_svc.reparse(user, doc.id)
            assert job2.attempt == 2
            assert job2.sqs_message_id == "msg-1"
            with pytest.raises(AppError) as active_exc:
                await doc_svc.reparse(user, doc.id)
            assert active_exc.value.status_code == 409
            assert active_exc.value.code == "JOB_IN_PROGRESS"

            # Cancel while queued
            canceled = await doc_svc.cancel(user, doc.id)
            assert canceled.cancel_requested is True

            # Fail-closed KB delete: Qdrant failure returns 503 and preserves KB in DB
            class _FailingVectorStore:
                async def delete_by_kb(self, _kb_id: uuid.UUID) -> None:
                    raise RuntimeError("Qdrant unavailable")

            kb_svc_fail = KnowledgeBaseService(
                session, settings, s3=s3, vector_store=_FailingVectorStore()
            )
            with pytest.raises(AppError) as del_exc:
                await kb_svc_fail.delete(user, kb.id)
            assert del_exc.value.status_code == 503
            assert del_exc.value.code == "VECTOR_STORE_DELETE_FAILED"
            assert await kb_svc.get_for_user(user, kb.id) is not None

            # Delete succeeds once external cleanup succeeds
            await kb_svc.delete(user, kb.id)
            items, total = await kb_svc.list_for_user(user)
            assert total == 0 and items == []
    finally:
        await db.dispose()


@pytest.mark.asyncio
async def test_auth_service_error_paths_and_admin_bootstrap() -> None:
    """Cover bootstrap_admin_user, registration gates, inactive accounts, and JWT error paths."""
    import jwt as pyjwt

    settings = Settings(
        env="test",
        jwt_secret="auth-error-path-secret-key-32bytes!!",
        admin_email="root@test.io",
        admin_password="BootstrapPassword123!",
        allow_registration=True,
    )
    db = DatabaseManager(settings)
    if not await db.check_connection():
        await db.dispose()
        pytest.skip("PostgreSQL container not running")

    try:
        await truncate_all_tables(db)
        async with db.session_factory() as session:
            # 1. Fresh DB bootstraps admin; re-run is idempotent
            admin = await bootstrap_admin_user(session, settings)
            assert admin is not None
            assert admin.role == UserRole.ADMIN
            same_admin = await bootstrap_admin_user(session, settings)
            assert same_admin is not None and same_admin.id == admin.id

            # Different admin_email skipped when DB already has users
            other_admin = await bootstrap_admin_user(
                session, settings.model_copy(update={"admin_email": "second@test.io"})
            )
            assert other_admin is None

            # 2. Registration disabled -> 403
            closed_auth = AuthService(
                session, settings.model_copy(update={"allow_registration": False})
            )
            with pytest.raises(AppError) as reg_closed:
                await closed_auth.register("new@test.io", "Password123!")
            assert reg_closed.value.status_code == 403
            assert reg_closed.value.code == "REGISTRATION_DISABLED"

            # 3. Duplicate email -> 409
            auth = AuthService(session, settings)
            user = await auth.register("dup@test.io", "Password123!")
            with pytest.raises(AppError) as dup_exc:
                await auth.register("dup@test.io", "Password123!")
            assert dup_exc.value.status_code == 409
            assert dup_exc.value.code == "EMAIL_ALREADY_EXISTS"

            # 4. Deactivated user blocked on both login and token lookup
            token, _, _ = await auth.login("dup@test.io", "Password123!")
            user.is_active = False
            await session.commit()
            with pytest.raises(AppError) as inactive_login:
                await auth.login("dup@test.io", "Password123!")
            assert inactive_login.value.status_code == 403
            assert inactive_login.value.code == "USER_INACTIVE"
            with pytest.raises(AppError) as inactive_tok:
                await auth.get_user_from_token(token)
            assert inactive_tok.value.status_code == 403

            # 5. Expired & invalid JWT errors
            expired_tok = pyjwt.encode(
                {"sub": str(admin.id), "exp": 1},
                settings.jwt_secret,
                algorithm=settings.jwt_algorithm,
            )
            with pytest.raises(AppError) as exp_exc:
                decode_access_token(expired_tok, settings)
            assert exp_exc.value.code == "TOKEN_EXPIRED"

            with pytest.raises(AppError) as inv_exc:
                decode_access_token("not-a-valid-jwt", settings)
            assert inv_exc.value.code == "INVALID_TOKEN"
    finally:
        await db.dispose()


@pytest.mark.asyncio
async def test_upload_guardrails_chunks_endpoint_and_integrity_error_cleanup() -> None:
    """Cover 413 oversized, 400 empty, GET /chunks, and IntegrityError -> 409 + S3 cleanup."""
    from unittest.mock import patch

    from sqlalchemy.exc import IntegrityError

    settings = Settings(
        env="test",
        embedding_dim=8,
        qdrant_collection="test_chunks_api",
        max_upload_mb=1,
        load_models_on_startup=False,
        sqs_queue_url="https://sqs.us-west-2.amazonaws.com/000/rag-ingestion.fifo",
    )
    app = create_app(settings)
    fake_s3 = _FakeS3Boto()
    fake_sqs = _FakeSQSBoto()

    async with app.router.lifespan_context(app):
        if not await app.state.db.check_connection():
            pytest.skip("PostgreSQL container not running")

        await truncate_all_tables(app.state.db)
        app.state.s3 = S3StorageClient(settings, client=fake_s3)
        app.state.sqs = SQSClient(settings, client=fake_sqs)
        emb = build_deterministic_fake_embeddings(dim=8)
        store = RAGVectorStore(settings, embeddings=emb, client=QdrantClient(":memory:"))
        await store.ensure_collection()
        app.state.vector_store = store

        try:
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as client:
                await client.post(
                    "/api/v1/auth/register",
                    json={"email": "guard@test.io", "password": "Password123!"},
                )
                tok = (
                    await client.post(
                        "/api/v1/auth/login",
                        json={"email": "guard@test.io", "password": "Password123!"},
                    )
                ).json()["access_token"]
                headers = {"Authorization": f"Bearer {tok}"}

                kb_id = (
                    await client.post(
                        "/api/v1/knowledge-bases",
                        headers=headers,
                        json={"name": "Guardrails KB"},
                    )
                ).json()["id"]

                # 1. Empty upload -> 400 EMPTY_FILE
                empty_resp = await client.post(
                    f"/api/v1/knowledge-bases/{kb_id}/documents",
                    headers=headers,
                    files=[("files", ("empty.md", b"", "text/markdown"))],
                )
                assert empty_resp.status_code == 400
                assert empty_resp.json()["error"]["code"] == "EMPTY_FILE"

                # 2. Oversized upload (> 1 MB) -> 413 PAYLOAD_TOO_LARGE
                big_resp = await client.post(
                    f"/api/v1/knowledge-bases/{kb_id}/documents",
                    headers=headers,
                    files=[("files", ("huge.md", b"a" * (1024 * 1024 + 10), "text/markdown"))],
                )
                assert big_resp.status_code == 413
                assert big_resp.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"

                # 3. Simulated concurrent IntegrityError on DB insert -> 409 + S3 object cleaned up
                assert len(fake_s3.objects) == 0
                with patch.object(
                    DocumentRepository,
                    "create",
                    side_effect=IntegrityError("INSERT", {}, Exception("uq_doc_kb_sha256_active")),
                ):
                    race_resp = await client.post(
                        f"/api/v1/knowledge-bases/{kb_id}/documents",
                        headers=headers,
                        files=[("files", ("race.md", b"# Race content", "text/markdown"))],
                    )
                assert race_resp.status_code == 409
                assert race_resp.json()["error"]["code"] == "DUPLICATE_DOCUMENT"
                assert len(fake_s3.objects) == 0

                # 4. GET /documents/{doc_id}/chunks returns indexed Qdrant chunks
                up = await client.post(
                    f"/api/v1/knowledge-bases/{kb_id}/documents",
                    headers=headers,
                    files=[("files", ("notes.md", b"# Chunk Preview Test", "text/markdown"))],
                )
                assert up.status_code == 202
                doc_id = uuid.UUID(up.json()["documents"][0]["id"])
                await DocumentIndexer(store).index_document_chunks(
                    document_id=doc_id,
                    knowledge_base_id=uuid.UUID(kb_id),
                    document_name="notes.md",
                    is_enabled=True,
                    doc_metadata={},
                    chunks=[
                        DocumentChunk(
                            chunk_index=0,
                            text="Chunk preview body text.",
                            page_numbers=[1],
                            headings=["Preview"],
                            token_count=4,
                        )
                    ],
                )
                chunks_resp = await client.get(
                    f"/api/v1/documents/{doc_id}/chunks",
                    headers=headers,
                )
                assert chunks_resp.status_code == 200
                body = chunks_resp.json()
                assert body["total"] == 1
                assert body["items"][0]["content"] == "Chunk preview body text."
        finally:
            store.close()
