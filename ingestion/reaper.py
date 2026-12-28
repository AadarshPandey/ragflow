"""Periodic ingestion reaper guarded by a PostgreSQL advisory lock."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import text

from backend.config import Settings
from database.connection import DatabaseManager
from database.models import DocumentStatus, JobStatus, JobTrigger
from database.repositories import (
    DocumentRepository,
    IngestionJobRepository,
    KnowledgeBaseRepository,
)
from messaging.messages import IngestionRequested
from messaging.sqs_client import SQSClient
from storage.s3_client import S3StorageClient

logger = logging.getLogger(__name__)

# Stable 64-bit advisory lock key unique to the ingestion reaper
REAPER_ADVISORY_LOCK_KEY = 7_421_903_117


@dataclass(slots=True)
class ReaperReport:
    """Summary of recovery actions performed in a single reaper sweep."""

    lock_acquired: bool
    stale_jobs_recovered: int = 0
    queued_jobs_requeued: int = 0
    deleting_docs_cleaned: int = 0

    @property
    def has_actions(self) -> bool:
        return bool(
            self.stale_jobs_recovered or self.queued_jobs_requeued or self.deleting_docs_cleaned
        )


class IngestionReaper:
    """Recovers orphaned running jobs, stuck queued jobs, and incomplete deletions."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        s3: S3StorageClient,
        sqs: SQSClient,
        vector_store: Any | None = None,
    ) -> None:
        self._settings = settings
        self._db = db
        self._s3 = s3
        self._sqs = sqs
        self._vector_store = vector_store

    async def run_once(self) -> ReaperReport:
        """Execute one sweep while holding a session-level PostgreSQL advisory lock."""
        async with self._db.engine.connect() as lock_conn:
            acquired = bool(
                (
                    await lock_conn.execute(
                        text("SELECT pg_try_advisory_lock(:key)"),
                        {"key": REAPER_ADVISORY_LOCK_KEY},
                    )
                ).scalar_one()
            )
            if not acquired:
                logger.debug("Reaper skipped tick; another API instance holds the advisory lock")
                return ReaperReport(lock_acquired=False)

            try:
                report = ReaperReport(lock_acquired=True)
                report.stale_jobs_recovered = await self._recover_stale_running_jobs()
                report.queued_jobs_requeued = await self._requeue_stuck_queued_jobs()
                report.deleting_docs_cleaned = await self._cleanup_deleting_documents()
                return report
            finally:
                await lock_conn.execute(
                    text("SELECT pg_advisory_unlock(:key)"),
                    {"key": REAPER_ADVISORY_LOCK_KEY},
                )

    async def _recover_stale_running_jobs(self) -> int:
        recovered = 0
        async with self._db.session_factory() as session:
            jobs_repo = IngestionJobRepository(session)
            docs_repo = DocumentRepository(session)
            kbs_repo = KnowledgeBaseRepository(session)

            stale_jobs = await jobs_repo.find_stale_running_jobs(
                self._settings.worker_stale_job_minutes
            )
            for stale in stale_jobs:
                doc = await docs_repo.get_by_id(stale.document_id)
                if doc is None or doc.status == DocumentStatus.DELETING:
                    stale.status = JobStatus.CANCELED
                    stale.finished_at = datetime.now(UTC)
                    continue

                stale.status = JobStatus.FAILED
                stale.error_type = "WORKER_LOST"
                stale.error_message = "Worker heartbeat expired; re-queued by reaper."
                stale.finished_at = datetime.now(UTC)
                await jobs_repo.add_event(
                    stale.id,
                    stage="failed",
                    level="WARNING",
                    message="Heartbeat expired (WORKER_LOST); scheduling recovery attempt",
                )

                # Enqueue fresh attempt if no newer active attempt exists
                latest_attempt = await jobs_repo.get_latest_attempt(doc.id)
                if latest_attempt <= stale.attempt:
                    kb = await kbs_repo.get_scoped(
                        doc.knowledge_base_id, doc.uploaded_by or doc.id, is_admin=True
                    )
                    new_job = await jobs_repo.create(
                        document_id=doc.id,
                        attempt=latest_attempt + 1,
                        trigger=JobTrigger.REAPER,
                    )
                    doc.status = DocumentStatus.QUEUED
                    doc.progress = 0.0
                    doc.progress_message = "Re-queued by reaper after worker failure"
                    await jobs_repo.add_event(
                        new_job.id,
                        stage="queued",
                        message=f"Reaper scheduled attempt #{new_job.attempt}",
                    )
                    await session.commit()

                    if kb is not None and self._sqs.queue_url:
                        msg = IngestionRequested.from_models(
                            job=new_job,
                            doc=doc,
                            kb=kb,
                            s3_bucket=self._s3.bucket,
                        )
                        try:
                            new_job.sqs_message_id = await self._sqs.send_ingestion_request(msg)
                            await session.commit()
                        except Exception as exc:
                            logger.error("Reaper failed to send SQS recovery message: %s", exc)
                    recovered += 1
                else:
                    await session.commit()
        return recovered

    async def _requeue_stuck_queued_jobs(self) -> int:
        requeued = 0
        if not self._sqs.queue_url:
            return 0

        async with self._db.session_factory() as session:
            jobs_repo = IngestionJobRepository(session)
            docs_repo = DocumentRepository(session)
            kbs_repo = KnowledgeBaseRepository(session)

            stuck_jobs = await jobs_repo.find_stuck_queued_jobs(
                self._settings.worker_queued_requeue_minutes
            )
            for job in stuck_jobs:
                doc = await docs_repo.get_by_id(job.document_id)
                if doc is None or doc.status == DocumentStatus.DELETING:
                    job.status = JobStatus.CANCELED
                    continue
                kb = await kbs_repo.get_scoped(
                    doc.knowledge_base_id, doc.uploaded_by or doc.id, is_admin=True
                )
                if kb is None:
                    continue

                msg = IngestionRequested.from_models(
                    job=job,
                    doc=doc,
                    kb=kb,
                    s3_bucket=self._s3.bucket,
                )
                try:
                    job.sqs_message_id = await self._sqs.send_ingestion_request(msg)
                    await jobs_repo.add_event(
                        job.id,
                        stage="queued",
                        message="Reaper published unsent queued job to SQS FIFO",
                    )
                    requeued += 1
                except Exception as exc:
                    logger.error("Reaper failed re-sending queued job %s: %s", job.id, exc)
            await session.commit()
        return requeued

    async def _cleanup_deleting_documents(self) -> int:
        cleaned = 0
        async with self._db.session_factory() as session:
            docs_repo = DocumentRepository(session)
            kbs_repo = KnowledgeBaseRepository(session)
            deleting_docs = await docs_repo.list_deleting(limit=50)
            for doc in deleting_docs:
                doc_id = doc.id
                kb_id = doc.knowledge_base_id
                try:
                    if self._vector_store is not None:
                        await self._vector_store.delete_by_document(doc_id)
                    await self._s3.delete_prefix(
                        S3StorageClient.build_document_prefix(kb_id, doc_id)
                    )
                    await docs_repo.delete(doc)
                    await kbs_repo.refresh_counters(kb_id)
                    await session.commit()
                    cleaned += 1
                except Exception as exc:
                    await session.rollback()
                    logger.warning("Reaper deferred cleanup for deleting doc %s: %s", doc_id, exc)
        return cleaned
