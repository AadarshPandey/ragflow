"""Unit & API tests for worker retries/backoff/DLQ, cancellation, reaper recovery, and admin API."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from qdrant_client import QdrantClient
from sqlalchemy import text

from backend.config import Settings
from backend.main import create_app
from backend.services.auth_service import hash_password
from database.connection import DatabaseManager
from database.models import (
    ChunkMethod,
    DocumentStatus,
    JobStatus,
    JobTrigger,
    UserRole,
)
from database.repositories import (
    DocumentRepository,
    IngestionJobRepository,
    KnowledgeBaseRepository,
    UserRepository,
)
from ingestion.chunker import DocumentChunker, _FallbackWhitespaceTokenizer
from ingestion.document_parser import DoclingDocumentParser
from ingestion.exceptions import PermanentIngestionError
from ingestion.reaper import REAPER_ADVISORY_LOCK_KEY, IngestionReaper
from ingestion.worker import IngestionWorker, _ensure_qdrant_with_retry
from messaging.messages import IngestionRequested
from messaging.sqs_client import ReceivedSQSMessage, SQSClient
from rag.vector_store import RAGVectorStore
from storage.s3_client import S3StorageClient
from tests.unit.conftest import truncate_all_tables


class _TransientFailingS3:
    bucket = "test-bucket"

    async def download_to_file(self, _key: str, _dest: Path) -> Path:
        raise TimeoutError("S3 socket read timed out")

    async def put_json(self, key: str, _payload: dict[str, Any]) -> str:
        return key

    async def delete_prefix(self, _prefix: str) -> int:
        return 1


class _PermanentFailingParser:
    def parse_file(self, _path: Path) -> Any:
        raise PermanentIngestionError("CORRUPT_PDF", "Corrupt PDF cross-reference table")


class _TrackingSQS:
    def __init__(self) -> None:
        self.queue_url = "https://sqs.us-west-2.amazonaws.com/000/rag-ingestion.fifo"
        self.dlq_url = "https://sqs.us-west-2.amazonaws.com/000/rag-ingestion-dlq.fifo"
        self.sent: list[IngestionRequested] = []
        self.deleted: list[str] = []
        self.visibility_changes: list[tuple[str, int]] = []
        self.dlq_messages: list[dict[str, Any]] = []

    async def send_ingestion_request(
        self, message: IngestionRequested, request_id: str | None = None
    ) -> str:
        self.sent.append(message)
        return f"sqs-msg-{len(self.sent)}"

    async def delete_message(self, rh: str, queue_url: str | None = None) -> None:
        self.deleted.append(rh)

    async def change_message_visibility(
        self, rh: str, vis: int, queue_url: str | None = None
    ) -> None:
        self.visibility_changes.append((rh, vis))

    async def send_to_dlq(self, body: str, gid: str, did: str, reason: str) -> str:
        self.dlq_messages.append({"body": body, "group_id": gid, "reason": reason})
        return "dlq-msg-1"


async def _truncate_all(db: DatabaseManager) -> None:
    await truncate_all_tables(db)


@pytest.mark.asyncio
async def test_worker_transient_backoff_exhaustion_permanent_and_cancel() -> None:
    settings = Settings(env="test", sqs_max_receive_count=3)
    db = DatabaseManager(settings)
    if not await db.check_connection():
        await db.dispose()
        pytest.skip("PostgreSQL container not running")

    try:
        await _truncate_all(db)
        async with db.session_factory() as session:
            user = await UserRepository(session).create(
                email="rel@test.io", password_hash="h", role=UserRole.USER
            )
            kb = await KnowledgeBaseRepository(session).create(
                owner_id=user.id,
                name="Rel KB",
                description=None,
                embedding_model=settings.embedding_model,
                chunk_method=ChunkMethod.GENERAL,
                chunk_max_tokens=448,
                retrieval_candidates=50,
                retrieval_top_k=5,
                score_threshold=0.05,
            )
            # Doc 1: transient S3 failures -> backoff 30s, 120s, then DLQ (vis=0)
            doc1_id = uuid.uuid4()
            doc1 = await DocumentRepository(session).create(
                doc_id=doc1_id,
                knowledge_base_id=kb.id,
                uploaded_by=user.id,
                filename="transient.pdf",
                mime_type="application/pdf",
                size_bytes=100,
                sha256="1" * 64,
                s3_original_key=f"kb/{kb.id}/doc/{doc1_id}/original/transient.pdf",
                status=DocumentStatus.QUEUED,
            )
            job1 = await IngestionJobRepository(session).create(
                document_id=doc1.id, attempt=1, trigger=JobTrigger.UPLOAD
            )

            # Doc 2: permanent corrupt PDF failure -> immediate delete & failed status
            doc2_id = uuid.uuid4()
            doc2 = await DocumentRepository(session).create(
                doc_id=doc2_id,
                knowledge_base_id=kb.id,
                uploaded_by=user.id,
                filename="corrupt.pdf",
                mime_type="application/pdf",
                size_bytes=100,
                sha256="2" * 64,
                s3_original_key=f"kb/{kb.id}/doc/{doc2_id}/original/corrupt.pdf",
                status=DocumentStatus.QUEUED,
            )
            job2 = await IngestionJobRepository(session).create(
                document_id=doc2.id, attempt=1, trigger=JobTrigger.UPLOAD
            )

            # Doc 3: cancel_requested -> canceled & deleted immediately
            doc3_id = uuid.uuid4()
            doc3 = await DocumentRepository(session).create(
                doc_id=doc3_id,
                knowledge_base_id=kb.id,
                uploaded_by=user.id,
                filename="cancel_me.pdf",
                mime_type="application/pdf",
                size_bytes=100,
                sha256="3" * 64,
                s3_original_key=f"kb/{kb.id}/doc/{doc3_id}/original/cancel_me.pdf",
                status=DocumentStatus.QUEUED,
            )
            doc3.cancel_requested = True
            job3 = await IngestionJobRepository(session).create(
                document_id=doc3.id, attempt=1, trigger=JobTrigger.UPLOAD
            )
            await session.commit()

        # 1. Test transient backoff & exhaustion
        sqs1 = _TrackingSQS()
        worker1 = IngestionWorker(
            settings=settings,
            db=db,
            s3=_TransientFailingS3(),  # type: ignore[arg-type]
            sqs=sqs1,  # type: ignore[arg-type]
            indexer=object(),
            parser=DoclingDocumentParser(enable_ocr=False, enable_table_structure=False),
            chunker=DocumentChunker(tokenizer=_FallbackWhitespaceTokenizer()),
        )
        msg1 = IngestionRequested(
            job_id=job1.id,
            document_id=doc1.id,
            knowledge_base_id=kb.id,
            attempt=1,
            s3_bucket="test-bucket",
            s3_key=doc1.s3_original_key,
        )
        for receive_no, expected_vis in [(1, 30), (2, 120), (3, 0)]:
            await worker1.process_sqs_message(
                ReceivedSQSMessage(
                    message_id="m1",
                    receipt_handle=f"rh-{receive_no}",
                    body=msg1.model_dump_json(),
                    receive_count=receive_no,
                )
            )
            assert sqs1.visibility_changes[-1] == (f"rh-{receive_no}", expected_vis)

        assert sqs1.deleted == []  # Never deleted; SQS redrive handles DLQ after vis=0
        async with db.session_factory() as session:
            j1 = await IngestionJobRepository(session).get_by_id(job1.id)
            d1 = await DocumentRepository(session).get_by_id(doc1.id)
            assert j1 is not None and d1 is not None
            assert j1.status == JobStatus.DEAD_LETTERED
            assert d1.status == DocumentStatus.FAILED

        # 2. Test permanent failure (deleted immediately, no retries)
        class _OkS3:
            bucket = "test-bucket"

            async def download_to_file(self, _k: str, dest: Path) -> Path:
                dest.write_bytes(b"%PDF-corrupt")
                return dest

        sqs2 = _TrackingSQS()
        worker2 = IngestionWorker(
            settings=settings,
            db=db,
            s3=_OkS3(),  # type: ignore[arg-type]
            sqs=sqs2,  # type: ignore[arg-type]
            indexer=object(),
            parser=_PermanentFailingParser(),  # type: ignore[arg-type]
            chunker=DocumentChunker(tokenizer=_FallbackWhitespaceTokenizer()),
        )
        msg2 = IngestionRequested(
            job_id=job2.id,
            document_id=doc2.id,
            knowledge_base_id=kb.id,
            attempt=1,
            s3_bucket="test-bucket",
            s3_key=doc2.s3_original_key,
        )
        await worker2.process_sqs_message(
            ReceivedSQSMessage(
                message_id="m2",
                receipt_handle="rh-perm",
                body=msg2.model_dump_json(),
                receive_count=1,
            )
        )
        assert "rh-perm" in sqs2.deleted
        assert sqs2.visibility_changes == []
        async with db.session_factory() as session:
            j2 = await IngestionJobRepository(session).get_by_id(job2.id)
            d2 = await DocumentRepository(session).get_by_id(doc2.id)
            assert j2 is not None and d2 is not None
            assert j2.status == JobStatus.FAILED
            assert j2.error_type == "CORRUPT_PDF"
            assert d2.status == DocumentStatus.FAILED

        # 3. Test cancellation before parsing
        msg3 = IngestionRequested(
            job_id=job3.id,
            document_id=doc3.id,
            knowledge_base_id=kb.id,
            attempt=1,
            s3_bucket="test-bucket",
            s3_key=doc3.s3_original_key,
        )
        await worker2.process_sqs_message(
            ReceivedSQSMessage(
                message_id="m3",
                receipt_handle="rh-cancel",
                body=msg3.model_dump_json(),
                receive_count=1,
            )
        )
        assert "rh-cancel" in sqs2.deleted
        async with db.session_factory() as session:
            j3 = await IngestionJobRepository(session).get_by_id(job3.id)
            d3 = await DocumentRepository(session).get_by_id(doc3.id)
            assert j3 is not None and d3 is not None
            assert j3.status == JobStatus.CANCELED
            assert d3.status == DocumentStatus.CANCELED
    finally:
        await db.dispose()


@pytest.mark.asyncio
async def test_reaper_recovers_stale_running_stuck_queued_and_deleting_docs() -> None:
    settings = Settings(env="test", worker_stale_job_minutes=5, worker_queued_requeue_minutes=10)
    db = DatabaseManager(settings)
    if not await db.check_connection():
        await db.dispose()
        pytest.skip("PostgreSQL container not running")

    store = RAGVectorStore(settings, client=QdrantClient(":memory:"))
    await store.ensure_collection()

    try:
        await _truncate_all(db)
        now = datetime.now(UTC)
        async with db.session_factory() as session:
            user = await UserRepository(session).create(
                email="reaper@test.io", password_hash="h", role=UserRole.USER
            )
            kb = await KnowledgeBaseRepository(session).create(
                owner_id=user.id,
                name="Reaper KB",
                description=None,
                embedding_model=settings.embedding_model,
                chunk_method=ChunkMethod.GENERAL,
                chunk_max_tokens=448,
                retrieval_candidates=50,
                retrieval_top_k=5,
                score_threshold=0.05,
            )
            # 1. Stale running job (heartbeat 10 min ago)
            doc_stale = await DocumentRepository(session).create(
                doc_id=uuid.uuid4(),
                knowledge_base_id=kb.id,
                uploaded_by=user.id,
                filename="stale.pdf",
                mime_type="application/pdf",
                size_bytes=50,
                sha256="a" * 64,
                s3_original_key="kb/1/doc/1/original/stale.pdf",
                status=DocumentStatus.PARSING,
            )
            job_stale = await IngestionJobRepository(session).create(
                document_id=doc_stale.id, attempt=1, trigger=JobTrigger.UPLOAD
            )
            job_stale.status = JobStatus.RUNNING
            job_stale.heartbeat_at = now - timedelta(minutes=10)

            # 2. Stuck queued job (created 15 min ago, sqs_message_id is None)
            doc_stuck = await DocumentRepository(session).create(
                doc_id=uuid.uuid4(),
                knowledge_base_id=kb.id,
                uploaded_by=user.id,
                filename="stuck.pdf",
                mime_type="application/pdf",
                size_bytes=50,
                sha256="b" * 64,
                s3_original_key="kb/1/doc/2/original/stuck.pdf",
                status=DocumentStatus.QUEUED,
            )
            job_stuck = await IngestionJobRepository(session).create(
                document_id=doc_stuck.id, attempt=1, trigger=JobTrigger.UPLOAD
            )
            job_stuck.created_at = now - timedelta(minutes=15)

            # 3. Document stuck in deleting
            doc_del = await DocumentRepository(session).create(
                doc_id=uuid.uuid4(),
                knowledge_base_id=kb.id,
                uploaded_by=user.id,
                filename="deleting.pdf",
                mime_type="application/pdf",
                size_bytes=50,
                sha256="c" * 64,
                s3_original_key="kb/1/doc/3/original/deleting.pdf",
                status=DocumentStatus.DELETING,
            )
            await session.commit()

        sqs = _TrackingSQS()
        reaper = IngestionReaper(
            settings=settings,
            db=db,
            s3=_TransientFailingS3(),  # type: ignore[arg-type]
            sqs=sqs,  # type: ignore[arg-type]
            vector_store=store,
        )

        # Advisory-lock contention: when another connection holds the lock, reaper skips safely
        async with db.engine.connect() as held_conn:
            locked = bool(
                (
                    await held_conn.execute(
                        text("SELECT pg_try_advisory_lock(:key)"),
                        {"key": REAPER_ADVISORY_LOCK_KEY},
                    )
                ).scalar_one()
            )
            assert locked is True
            try:
                skipped = await reaper.run_once()
                assert skipped.lock_acquired is False
                assert skipped.has_actions is False
            finally:
                await held_conn.execute(
                    text("SELECT pg_advisory_unlock(:key)"),
                    {"key": REAPER_ADVISORY_LOCK_KEY},
                )

        report = await reaper.run_once()
        assert report.lock_acquired is True
        assert report.has_actions is True
        assert report.stale_jobs_recovered == 1
        assert report.queued_jobs_requeued == 1
        assert report.deleting_docs_cleaned == 1
        assert len(sqs.sent) == 2

        async with db.session_factory() as session:
            assert await DocumentRepository(session).get_by_id(doc_del.id) is None
            stale_ref = await IngestionJobRepository(session).get_by_id(job_stale.id)
            assert stale_ref is not None and stale_ref.error_type == "WORKER_LOST"
            stuck_ref = await IngestionJobRepository(session).get_by_id(job_stuck.id)
            assert stuck_ref is not None and stuck_ref.sqs_message_id is not None
    finally:
        store.close()
        await db.dispose()


@pytest.mark.asyncio
async def test_reaper_cleanup_deleting_handles_s3_error_without_missing_greenlet() -> None:
    """Reaper rollback after an S3 error must not trigger async MissingGreenlet."""
    settings = Settings(env="test")
    db = DatabaseManager(settings)
    if not await db.check_connection():
        await db.dispose()
        pytest.skip("PostgreSQL container not running")

    class _ErrorDeleteS3:
        bucket = "test-bucket"

        async def delete_prefix(self, _prefix: str) -> int:
            raise RuntimeError("S3 unavailable")

    try:
        await _truncate_all(db)
        async with db.session_factory() as session:
            user = await UserRepository(session).create(
                email="reaper_err@test.io", password_hash="h", role=UserRole.USER
            )
            kb = await KnowledgeBaseRepository(session).create(
                owner_id=user.id,
                name="Reaper Err KB",
                description=None,
                embedding_model=settings.embedding_model,
                chunk_method=ChunkMethod.GENERAL,
                chunk_max_tokens=448,
                retrieval_candidates=50,
                retrieval_top_k=5,
                score_threshold=0.05,
            )
            doc_del = await DocumentRepository(session).create(
                doc_id=uuid.uuid4(),
                knowledge_base_id=kb.id,
                uploaded_by=user.id,
                filename="stuck_deleting.pdf",
                mime_type="application/pdf",
                size_bytes=50,
                sha256="d" * 64,
                s3_original_key="kb/1/doc/4/original/stuck_deleting.pdf",
                status=DocumentStatus.DELETING,
            )
            doc_del_id = doc_del.id
            await session.commit()

        reaper = IngestionReaper(
            settings=settings,
            db=db,
            s3=_ErrorDeleteS3(),  # type: ignore[arg-type]
            sqs=_TrackingSQS(),  # type: ignore[arg-type]
            vector_store=None,
        )
        report = await reaper.run_once()
        assert report.lock_acquired is True
        assert report.deleting_docs_cleaned == 0

        async with db.session_factory() as session:
            still_deleting = await DocumentRepository(session).get_by_id(doc_del_id)
            assert still_deleting is not None
            assert still_deleting.status == DocumentStatus.DELETING
    finally:
        await db.dispose()


@pytest.mark.asyncio
async def test_admin_endpoints_rbac_stats_retry_and_dlq() -> None:
    settings = Settings(
        env="test",
        load_models_on_startup=False,
        sqs_queue_url="https://sqs.us-west-2.amazonaws.com/000/rag-ingestion.fifo",
        sqs_dlq_url="https://sqs.us-west-2.amazonaws.com/000/rag-ingestion-dlq.fifo",
    )
    app = create_app(settings)

    class _FakeAdminSQSBoto:
        def __init__(self) -> None:
            self.sent: list[dict[str, Any]] = []
            self.dlq: list[dict[str, Any]] = [
                {
                    "MessageId": "dlq-1",
                    "ReceiptHandle": "rh-dlq-1",
                    "Body": '{"job_id":"bad"}',
                    "Attributes": {"MessageGroupId": "doc-x"},
                }
            ]

        def send_message(self, **kwargs: Any) -> dict[str, Any]:
            self.sent.append(kwargs)
            return {"MessageId": f"m-{len(self.sent)}"}

        def receive_message(self, **_kwargs: Any) -> dict[str, Any]:
            return {"Messages": list(self.dlq)}

        def delete_message(self, **_kwargs: Any) -> None:
            if self.dlq:
                self.dlq.pop(0)

        def get_queue_attributes(self, QueueUrl: str, **_kwargs: Any) -> dict[str, Any]:  # noqa: N803
            count = len(self.dlq) if "dlq" in QueueUrl else len(self.sent)
            return {
                "Attributes": {
                    "ApproximateNumberOfMessages": str(count),
                    "ApproximateNumberOfMessagesNotVisible": "0",
                    "ApproximateNumberOfMessagesDelayed": "0",
                }
            }

    async with app.router.lifespan_context(app):
        if not await app.state.db.check_connection():
            pytest.skip("PostgreSQL container not running")

        await _truncate_all(app.state.db)
        fake_boto = _FakeAdminSQSBoto()
        app.state.sqs = SQSClient(settings, client=fake_boto)
        app.state.s3 = S3StorageClient(settings, client=object())

        async with app.state.db.session_factory() as session:
            admin = await UserRepository(session).create(
                email="admin@test.io",
                password_hash=hash_password("AdminPass123!"),
                role=UserRole.ADMIN,
            )
            regular = await UserRepository(session).create(
                email="user@test.io",
                password_hash=hash_password("UserPass123!"),
                role=UserRole.USER,
            )
            kb = await KnowledgeBaseRepository(session).create(
                owner_id=regular.id,
                name="User KB",
                description=None,
                embedding_model=settings.embedding_model,
                chunk_method=ChunkMethod.GENERAL,
                chunk_max_tokens=448,
                retrieval_candidates=50,
                retrieval_top_k=5,
                score_threshold=0.05,
            )
            doc = await DocumentRepository(session).create(
                doc_id=uuid.uuid4(),
                knowledge_base_id=kb.id,
                uploaded_by=regular.id,
                filename="failed.pdf",
                mime_type="application/pdf",
                size_bytes=50,
                sha256="f" * 64,
                s3_original_key="kb/1/doc/f/original/failed.pdf",
                status=DocumentStatus.FAILED,
            )
            failed_job = await IngestionJobRepository(session).create(
                document_id=doc.id, attempt=1, trigger=JobTrigger.UPLOAD
            )
            failed_job.status = JobStatus.FAILED
            await session.commit()
            admin_id = admin.id
            regular_id = regular.id
            failed_job_id = failed_job.id

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            user_tok = (
                await client.post(
                    "/api/v1/auth/login",
                    json={"email": "user@test.io", "password": "UserPass123!"},
                )
            ).json()["access_token"]
            admin_tok = (
                await client.post(
                    "/api/v1/auth/login",
                    json={"email": "admin@test.io", "password": "AdminPass123!"},
                )
            ).json()["access_token"]

            # Regular user blocked from admin routes
            forbidden = await client.get(
                "/api/v1/admin/stats",
                headers={"Authorization": f"Bearer {user_tok}"},
            )
            assert forbidden.status_code == 403

            adm_headers = {"Authorization": f"Bearer {admin_tok}"}

            stats = await client.get("/api/v1/admin/stats", headers=adm_headers)
            assert stats.status_code == 200
            assert stats.json()["users_total"] == 2
            assert stats.json()["sqs_depths"]["dlq_visible"] == 1

            # Retry failed job -> creates attempt 2 and sends to SQS
            retry = await client.post(
                f"/api/v1/admin/jobs/{failed_job_id}/retry",
                headers=adm_headers,
            )
            assert retry.status_code == 202
            assert retry.json()["attempt"] == 2
            assert retry.json()["trigger"] == "retry"

            # Admin cannot deactivate self
            self_deact = await client.patch(
                f"/api/v1/admin/users/{admin_id}",
                headers=adm_headers,
                json={"is_active": False},
            )
            assert self_deact.status_code == 400

            # Admin can deactivate regular user
            deact = await client.patch(
                f"/api/v1/admin/users/{regular_id}",
                headers=adm_headers,
                json={"is_active": False},
            )
            assert deact.status_code == 200
            assert deact.json()["is_active"] is False

            # DLQ inspect + redrive
            dlq_peek = await client.get("/api/v1/admin/dlq", headers=adm_headers)
            assert dlq_peek.status_code == 200
            assert dlq_peek.json()["count"] == 1

            redrive = await client.post(
                "/api/v1/admin/dlq/redrive",
                headers=adm_headers,
                json={"max_messages": 5},
            )
            assert redrive.status_code == 200
            assert redrive.json()["redriven_count"] == 1


@pytest.mark.asyncio
async def test_worker_qdrant_startup_retry_succeeds_and_times_out() -> None:
    class _FlakyVectorStore:
        def __init__(self, fail_times: int) -> None:
            self.fail_times = fail_times
            self.calls = 0

        async def ensure_collection(self) -> None:
            self.calls += 1
            if self.calls <= self.fail_times:
                raise OSError("Temporary failure in name resolution")

    flaky = _FlakyVectorStore(fail_times=2)
    await _ensure_qdrant_with_retry(flaky, timeout_s=1.0, retry_interval_s=0.01)
    assert flaky.calls == 3

    always_down = _FlakyVectorStore(fail_times=100)
    with pytest.raises(OSError, match="Temporary failure in name resolution"):
        await _ensure_qdrant_with_retry(always_down, timeout_s=0.05, retry_interval_s=0.01)
    assert always_down.calls >= 2


@pytest.mark.asyncio
async def test_worker_mid_job_cancellation_and_heartbeat_visibility_extender() -> None:
    """Mid-job cancellation halts before indexing, and heartbeat loop extends SQS visibility."""
    import asyncio

    settings = Settings(
        env="test",
        worker_heartbeat_interval_s=0,
        worker_visibility_extend_interval_s=0,
        sqs_visibility_timeout_s=120,
    )
    db = DatabaseManager(settings)
    if not await db.check_connection():
        await db.dispose()
        pytest.skip("PostgreSQL container not running")

    try:
        await _truncate_all(db)
        async with db.session_factory() as session:
            user = await UserRepository(session).create(
                email="midcancel@test.io", password_hash="h", role=UserRole.USER
            )
            kb = await KnowledgeBaseRepository(session).create(
                owner_id=user.id,
                name="Cancel KB",
                description=None,
                embedding_model=settings.embedding_model,
                chunk_method=ChunkMethod.GENERAL,
                chunk_max_tokens=448,
                retrieval_candidates=50,
                retrieval_top_k=5,
                score_threshold=0.05,
            )
            doc_id = uuid.uuid4()
            doc = await DocumentRepository(session).create(
                doc_id=doc_id,
                knowledge_base_id=kb.id,
                uploaded_by=user.id,
                filename="slow.md",
                mime_type="text/markdown",
                size_bytes=40,
                sha256="e" * 64,
                s3_original_key=f"kb/{kb.id}/doc/{doc_id}/original/slow.md",
                status=DocumentStatus.QUEUED,
            )
            job = await IngestionJobRepository(session).create(
                document_id=doc.id, attempt=1, trigger=JobTrigger.UPLOAD
            )
            await session.commit()
            job_id = job.id

        # 1. Heartbeat + visibility extender updates DB heartbeat_at and calls SQS visibility extend
        async with db.session_factory() as session:
            j = await IngestionJobRepository(session).get_by_id(job_id)
            assert j is not None
            j.status = JobStatus.RUNNING
            j.heartbeat_at = None
            await session.commit()

        hb_sqs = _TrackingSQS()
        hb_worker = IngestionWorker(
            settings=settings,
            db=db,
            s3=_TransientFailingS3(),  # type: ignore[arg-type]
            sqs=hb_sqs,  # type: ignore[arg-type]
            indexer=object(),
            parser=DoclingDocumentParser(enable_ocr=False, enable_table_structure=False),
            chunker=DocumentChunker(tokenizer=_FallbackWhitespaceTokenizer()),
        )
        stop_hb = asyncio.Event()
        hb_task = asyncio.create_task(
            hb_worker._heartbeat_and_visibility_loop(job_id, "rh-hb", stop_hb)
        )
        await asyncio.sleep(0.05)
        stop_hb.set()
        await hb_task

        assert ("rh-hb", 120) in hb_sqs.visibility_changes
        async with db.session_factory() as session:
            j_hb = await IngestionJobRepository(session).get_by_id(job_id)
            assert j_hb is not None and j_hb.heartbeat_at is not None
            j_hb.status = JobStatus.QUEUED
            await session.commit()

        # 2. Mid-job cancellation: cancel_requested flips during S3 put_json (after parsing)
        class _CancelDuringProcessedUploadS3:
            bucket = "test-bucket"

            async def download_to_file(self, _k: str, dest: Path) -> Path:
                dest.write_bytes(b"# Title\n\nContent to parse before cancel.\n")
                return dest

            async def put_json(self, key: str, _payload: dict[str, Any]) -> str:
                async with db.session_factory() as s:
                    d = await DocumentRepository(s).get_by_id(doc_id)
                    assert d is not None
                    d.cancel_requested = True
                    await s.commit()
                return key

        class _FailIfIndexed:
            async def index_document_chunks(self, **_kwargs: Any) -> int:
                raise AssertionError("Canceled job must never reach indexing")

        cancel_sqs = _TrackingSQS()
        cancel_worker = IngestionWorker(
            settings=Settings(env="test"),
            db=db,
            s3=_CancelDuringProcessedUploadS3(),  # type: ignore[arg-type]
            sqs=cancel_sqs,  # type: ignore[arg-type]
            indexer=_FailIfIndexed(),
            parser=DoclingDocumentParser(enable_ocr=False, enable_table_structure=False),
            chunker=DocumentChunker(tokenizer=_FallbackWhitespaceTokenizer()),
        )
        msg = IngestionRequested(
            job_id=job_id,
            document_id=doc_id,
            knowledge_base_id=kb.id,
            attempt=1,
            s3_bucket="test-bucket",
            s3_key=doc.s3_original_key,
            mime_type="text/markdown",
        )
        await cancel_worker.process_sqs_message(
            ReceivedSQSMessage(
                message_id="m-midcancel",
                receipt_handle="rh-midcancel",
                body=msg.model_dump_json(),
                receive_count=1,
            )
        )
        assert "rh-midcancel" in cancel_sqs.deleted
        async with db.session_factory() as session:
            d_end = await DocumentRepository(session).get_by_id(doc_id)
            j_end = await IngestionJobRepository(session).get_by_id(job_id)
            assert d_end is not None and d_end.status == DocumentStatus.CANCELED
            assert j_end is not None and j_end.status == JobStatus.CANCELED
    finally:
        await db.dispose()


@pytest.mark.asyncio
async def test_sqs_client_lifecycle_dlq_redrive_and_error_fallbacks() -> None:
    """Cover real SQSClient receive/visibility/DLQ/redrive/readiness paths and fallbacks."""
    from messaging.sqs_client import SQSClient

    class _FakeSQSBoto:
        def __init__(self) -> None:
            self.sent: list[dict[str, Any]] = []
            self.deleted: list[dict[str, Any]] = []
            self.visibility: list[dict[str, Any]] = []
            self.fail_attrs = False
            self.dlq_messages: list[dict[str, Any]] = [
                {
                    "MessageId": "dlq-1",
                    "ReceiptHandle": "rh-dlq-1",
                    "Body": '{"job_id":"j1"}',
                    "Attributes": {"MessageGroupId": "doc-42"},
                }
            ]

        def receive_message(self, **kwargs: Any) -> dict[str, Any]:
            if "dlq" in kwargs["QueueUrl"]:
                return {"Messages": list(self.dlq_messages)}
            return {
                "Messages": [
                    {
                        "MessageId": "m-1",
                        "ReceiptHandle": "rh-1",
                        "Body": '{"job_id":"j0"}',
                        "Attributes": {"ApproximateReceiveCount": "2", "MessageGroupId": "doc-1"},
                        "MessageAttributes": {
                            "request_id": {"DataType": "String", "StringValue": "req-9"}
                        },
                    }
                ]
            }

        def delete_message(self, **kwargs: Any) -> None:
            self.deleted.append(kwargs)

        def change_message_visibility(self, **kwargs: Any) -> None:
            self.visibility.append(kwargs)

        def send_message(self, **kwargs: Any) -> dict[str, str]:
            self.sent.append(kwargs)
            return {"MessageId": f"sent-{len(self.sent)}"}

        def get_queue_attributes(self, **kwargs: Any) -> dict[str, Any]:
            if self.fail_attrs:
                raise RuntimeError("boom")
            if "dlq" in kwargs["QueueUrl"]:
                return {"Attributes": {"ApproximateNumberOfMessages": "3"}}
            return {
                "Attributes": {
                    "ApproximateNumberOfMessages": "2",
                    "ApproximateNumberOfMessagesNotVisible": "1",
                    "ApproximateNumberOfMessagesDelayed": "4",
                }
            }

    fake = _FakeSQSBoto()
    settings = Settings(
        _env_file=None,
        env="test",
        sqs_queue_url="https://sqs.us-west-2.amazonaws.com/123/main.fifo",
        sqs_dlq_url="https://sqs.us-west-2.amazonaws.com/123/dlq.fifo",
    )
    sqs = SQSClient(settings, client=fake)

    msgs = await sqs.receive_messages(max_messages=20)
    assert len(msgs) == 1
    assert msgs[0].receive_count == 2
    assert msgs[0].request_id == "req-9"

    # Clamps visibility timeout to AWS bounds [0, 43200]
    await sqs.change_message_visibility("rh-1", -5)
    await sqs.change_message_visibility("rh-1", 99999)
    assert [v["VisibilityTimeout"] for v in fake.visibility] == [0, 43200]

    await sqs.delete_message("rh-1")
    assert fake.deleted[0]["ReceiptHandle"] == "rh-1"

    # Truncates poison_reason attribute to 256 chars
    dlq_id = await sqs.send_to_dlq("bad", "grp-1", "dedup-1", "x" * 400)
    assert dlq_id == "sent-1"
    assert len(fake.sent[0]["MessageAttributes"]["poison_reason"]["StringValue"]) == 256

    assert await sqs.get_queue_depths() == {
        "visible": 2,
        "in_flight": 1,
        "delayed": 4,
        "dlq_visible": 3,
    }
    assert await sqs.check_ready() is True

    fake.fail_attrs = True
    assert await sqs.get_queue_depths() == {
        "visible": 0,
        "in_flight": 0,
        "delayed": 0,
        "dlq_visible": 0,
    }
    assert await sqs.check_ready() is False

    peeked = await sqs.inspect_dlq(max_messages=5)
    assert len(peeked) == 1 and peeked[0]["message_id"] == "dlq-1"

    moved = await sqs.redrive_dlq(max_messages=5)
    assert moved == 1
    redriven = fake.sent[-1]
    assert redriven["QueueUrl"] == settings.sqs_queue_url
    assert redriven["MessageGroupId"] == "doc-42"
    assert redriven["MessageDeduplicationId"] == "redrive-dlq-1"
    assert fake.deleted[-1]["QueueUrl"] == settings.sqs_dlq_url
    assert fake.deleted[-1]["ReceiptHandle"] == "rh-dlq-1"


@pytest.mark.asyncio
async def test_admin_service_guards_and_error_paths() -> None:
    """Cover AdminService 400/404/409 guards and sqs=None fallbacks."""
    from backend.errors import AppError
    from backend.schemas.admin import AdminUserUpdateRequest
    from backend.services.admin_service import AdminService
    from storage.s3_client import S3StorageClient

    settings = Settings(_env_file=None, env="test")
    db = DatabaseManager(settings)
    if not await db.check_connection():
        await db.dispose()
        pytest.skip("PostgreSQL not reachable on localhost:5432")
    await truncate_all_tables(db)
    try:
        async with db.session_factory() as session:
            admin = await UserRepository(session).create(
                email="guard_admin@test.io",
                password_hash="hash",
                role=UserRole.ADMIN,
            )
            kb = await KnowledgeBaseRepository(session).create(
                owner_id=admin.id,
                name="Guard KB",
                description=None,
                embedding_model=settings.embedding_model,
                chunk_method=ChunkMethod.GENERAL,
                chunk_max_tokens=448,
                retrieval_candidates=30,
                retrieval_top_k=5,
                score_threshold=0.05,
            )
            doc = await DocumentRepository(session).create(
                doc_id=uuid.uuid4(),
                knowledge_base_id=kb.id,
                uploaded_by=admin.id,
                filename="a.txt",
                mime_type="text/plain",
                size_bytes=5,
                sha256="c" * 64,
                s3_original_key="kb/doc/a.txt",
            )
            job = await IngestionJobRepository(session).create(
                document_id=doc.id,
                attempt=1,
                trigger=JobTrigger.UPLOAD,
            )
            job.status = JobStatus.RUNNING
            await session.commit()

            svc = AdminService(
                session=session,
                settings=settings,
                s3=S3StorageClient(settings, client=object()),
                sqs=None,
            )
            assert await svc.inspect_dlq() == []
            assert await svc.redrive_dlq() == 0

            with pytest.raises(AppError) as missing_user:
                await svc.update_user(admin, uuid.uuid4(), AdminUserUpdateRequest(is_active=False))
            assert missing_user.value.status_code == 404
            assert missing_user.value.code == "USER_NOT_FOUND"

            with pytest.raises(AppError) as self_disable:
                await svc.update_user(admin, admin.id, AdminUserUpdateRequest(is_active=False))
            assert self_disable.value.status_code == 400
            assert self_disable.value.code == "CANNOT_DEACTIVATE_SELF"

            with pytest.raises(AppError) as missing_job:
                await svc.retry_job(admin, uuid.uuid4())
            assert missing_job.value.status_code == 404
            assert missing_job.value.code == "JOB_NOT_FOUND"

            with pytest.raises(AppError) as running_job:
                await svc.retry_job(admin, job.id)
            assert running_job.value.status_code == 409
            assert running_job.value.code == "JOB_NOT_RETRYABLE"
    finally:
        await db.dispose()
