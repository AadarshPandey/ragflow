"""Asynchronous SQS FIFO ingestion worker (long-poll, parse, chunk, embed, index)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import socket
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import Settings, get_settings
from backend.logging import configure_logging, document_id_ctx, job_id_ctx, request_id_ctx
from database.connection import DatabaseManager
from database.models import Document, DocumentStatus, IngestionJob, JobStatus
from database.repositories import (
    DocumentRepository,
    IngestionJobRepository,
    KnowledgeBaseRepository,
)
from ingestion.chunker import DocumentChunker
from ingestion.document_parser import DoclingDocumentParser
from ingestion.exceptions import (
    JobCanceledError,
    PermanentIngestionError,
    TransientIngestionError,
)
from messaging.messages import IngestionRequested
from messaging.sqs_client import ReceivedSQSMessage, SQSClient
from rag.embeddings import EmbeddingProviderProtocol
from storage.s3_client import S3StorageClient

logger = logging.getLogger(__name__)

_BACKOFF_SECONDS = {1: 30, 2: 120, 3: 600}
_TERMINAL_JOB_STATUSES = frozenset(
    {JobStatus.SUCCEEDED, JobStatus.CANCELED, JobStatus.DEAD_LETTERED}
)


class IngestionWorker:
    """Long-polling SQS FIFO worker executing document parse -> chunk -> embed -> index."""

    def __init__(
        self,
        settings: Settings,
        db: DatabaseManager,
        s3: S3StorageClient,
        sqs: SQSClient,
        embedder: EmbeddingProviderProtocol,
        indexer: Any,
        parser: DoclingDocumentParser | None = None,
        chunker: DocumentChunker | None = None,
        reaper: Any | None = None,
    ) -> None:
        self._settings = settings
        self._db = db
        self._s3 = s3
        self._sqs = sqs
        self._parser = parser or DoclingDocumentParser(max_pages=settings.max_pages)
        self._chunker = chunker or DocumentChunker(
            embedding_model=settings.embedding_model,
            max_tokens=448,
        )
        self._embedder = embedder
        self._indexer = indexer
        self._reaper = reaper
        self._worker_id = f"{socket.gethostname()}:{os.getpid()}"
        self._stop_event = asyncio.Event()

    def request_shutdown(self) -> None:
        """Signal the worker loop to stop cleanly after the current message."""
        logger.info(
            "Graceful shutdown requested for ingestion worker", extra={"worker": self._worker_id}
        )
        self._stop_event.set()

    def _touch_heartbeat_file(self) -> None:
        try:
            hb_path = Path(self._settings.worker_heartbeat_file)
            hb_path.write_text(datetime.now(UTC).isoformat(), encoding="utf-8")
        except Exception:
            pass

    async def run_forever(self) -> None:
        """Main long-polling loop with optional periodic reaper task."""
        logger.info("Ingestion worker starting", extra={"worker_id": self._worker_id})
        reaper_task: asyncio.Task[None] | None = None
        if self._reaper is not None:
            reaper_task = asyncio.create_task(self._reaper_loop())

        try:
            while not self._stop_event.is_set():
                self._touch_heartbeat_file()
                try:
                    messages = await self._sqs.receive_messages(
                        max_messages=1,
                        wait_time_s=self._settings.sqs_wait_time_s,
                        visibility_timeout_s=self._settings.sqs_visibility_timeout_s,
                    )
                except Exception as exc:
                    logger.error("SQS receive_messages failed: %s", exc)
                    await asyncio.sleep(3.0)
                    continue

                if not messages:
                    continue

                for raw_msg in messages:
                    await self.process_sqs_message(raw_msg)
        finally:
            if reaper_task is not None:
                reaper_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await reaper_task
            logger.info("Ingestion worker stopped cleanly")

    async def _reaper_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.sleep(self._settings.worker_reaper_interval_s)
                if not self._stop_event.is_set() and self._reaper is not None:
                    report = await self._reaper.run_once()
                    if report.lock_acquired and report.has_actions:
                        logger.info(
                            "Reaper sweep completed recovery actions",
                            extra={
                                "stale_jobs_recovered": report.stale_jobs_recovered,
                                "queued_jobs_requeued": report.queued_jobs_requeued,
                                "deleting_docs_cleaned": report.deleting_docs_cleaned,
                            },
                        )
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.error("Reaper tick failed: %s", exc)

    async def process_sqs_message(self, raw_msg: ReceivedSQSMessage) -> None:
        """Validate and process one SQS FIFO message end-to-end."""
        req_token = request_id_ctx.set(raw_msg.request_id)
        try:
            try:
                payload = IngestionRequested.model_validate_json(raw_msg.body)
            except ValidationError as exc:
                logger.error(
                    "Poison SQS message (invalid JSON/schema); moving to DLQ",
                    extra={"message_id": raw_msg.message_id, "error": str(exc)},
                )
                group_id = (raw_msg.attributes or {}).get("MessageGroupId", "poison")
                await self._sqs.send_to_dlq(
                    body=raw_msg.body,
                    group_id=group_id,
                    dedup_id=f"poison-{raw_msg.message_id}",
                    error_reason=f"SchemaValidationError: {exc}",
                )
                await self._sqs.delete_message(raw_msg.receipt_handle)
                return

            job_token = job_id_ctx.set(str(payload.job_id))
            doc_token = document_id_ctx.set(str(payload.document_id))
            try:
                await self._execute_job(raw_msg, payload)
            finally:
                job_id_ctx.reset(job_token)
                document_id_ctx.reset(doc_token)
        finally:
            request_id_ctx.reset(req_token)

    async def _execute_job(
        self,
        raw_msg: ReceivedSQSMessage,
        payload: IngestionRequested,
    ) -> None:
        start_wall = time.perf_counter()
        stage_timings: dict[str, int] = {}

        # Step 1: Load & idempotency guard
        async with self._db.session_factory() as session:
            jobs = IngestionJobRepository(session)
            docs = DocumentRepository(session)
            job = await jobs.get_by_id(payload.job_id)
            doc = await docs.get_by_id(payload.document_id)

            if job is None or doc is None or doc.status == DocumentStatus.DELETING:
                logger.info("Skipping message for missing or deleting document/job")
                await self._sqs.delete_message(raw_msg.receipt_handle)
                return

            latest_attempt = await jobs.get_latest_attempt(doc.id)
            if job.status in _TERMINAL_JOB_STATUSES or payload.attempt < latest_attempt:
                logger.info(
                    "Idempotency guard skipped stale or terminal job",
                    extra={"job_status": job.status.value, "latest_attempt": latest_attempt},
                )
                await self._sqs.delete_message(raw_msg.receipt_handle)
                return

            if doc.cancel_requested:
                await self._mark_canceled(session, doc, job, raw_msg.receipt_handle)
                return

            now = datetime.now(UTC)
            job.status = JobStatus.RUNNING
            job.worker_id = self._worker_id
            job.receive_count = raw_msg.receive_count
            job.started_at = job.started_at or now
            job.heartbeat_at = now
            doc.status = DocumentStatus.PARSING
            doc.progress = 0.1
            doc.progress_message = "Parsing document layout with Docling"
            doc.error_message = None
            await jobs.add_event(
                job.id,
                stage="parsing",
                message=(
                    f"Worker {self._worker_id} picked up attempt {job.attempt} "
                    f"(receive #{raw_msg.receive_count})"
                ),
            )
            await session.commit()

        # Start background heartbeat + SQS visibility-timeout extender
        stop_hb = asyncio.Event()
        hb_task = asyncio.create_task(
            self._heartbeat_and_visibility_loop(payload.job_id, raw_msg.receipt_handle, stop_hb)
        )

        try:
            with tempfile.TemporaryDirectory(prefix="rag_ingest_") as tmp_dir:
                local_file = Path(tmp_dir) / Path(payload.s3_key).name

                # Step 2: Download from S3
                try:
                    await self._s3.download_to_file(payload.s3_key, local_file)
                except Exception as exc:
                    raise TransientIngestionError("S3_DOWNLOAD_ERROR", str(exc)) from exc

                # Step 3: Parse with Docling (off event loop)
                t0 = time.perf_counter()
                parsed = await asyncio.to_thread(self._parser.parse_file, local_file)
                stage_timings["parse_ms"] = int((time.perf_counter() - t0) * 1000)

                processed_key = S3StorageClient.build_processed_key(
                    payload.knowledge_base_id,
                    payload.document_id,
                )
                try:
                    await self._s3.put_json(processed_key, parsed.docling_json)
                except Exception as exc:
                    raise TransientIngestionError("S3_UPLOAD_PROCESSED_ERROR", str(exc)) from exc

                await self._update_progress(
                    doc_id=payload.document_id,
                    job_id=payload.job_id,
                    status=DocumentStatus.CHUNKING,
                    progress=0.5,
                    message="Chunking document structure",
                    page_count=parsed.page_count,
                    s3_processed_key=processed_key,
                )
                await self._check_canceled(payload.document_id)

                # Step 4: Chunk with HybridChunker
                t1 = time.perf_counter()
                chunks = await asyncio.to_thread(
                    self._chunker.chunk_document,
                    parsed.docling_doc,
                    payload.chunk_method,
                    payload.chunk_max_tokens,
                )
                stage_timings["chunk_ms"] = int((time.perf_counter() - t1) * 1000)

                await self._check_canceled(payload.document_id)

                # Step 5: Embed & Index
                await self._update_progress(
                    doc_id=payload.document_id,
                    job_id=payload.job_id,
                    status=DocumentStatus.EMBEDDING,
                    progress=0.6,
                    message=f"Encoding {len(chunks)} chunks (dense + BM25 sparse)",
                )
                t2 = time.perf_counter()
                embedded = await self._embed_in_batches(
                    chunks=chunks,
                    doc_id=payload.document_id,
                    job_id=payload.job_id,
                )
                stage_timings["embed_ms"] = int((time.perf_counter() - t2) * 1000)

                await self._check_canceled(payload.document_id)

                t3 = time.perf_counter()
                async with self._db.session_factory() as session:
                    doc_snapshot = await DocumentRepository(session).get_by_id(payload.document_id)
                    if doc_snapshot is None:
                        raise JobCanceledError("Document deleted during indexing.")
                    doc_name = doc_snapshot.filename
                    is_enabled = doc_snapshot.is_enabled
                    doc_metadata = doc_snapshot.doc_metadata

                try:
                    await self._indexer.index_document_chunks(
                        document_id=payload.document_id,
                        knowledge_base_id=payload.knowledge_base_id,
                        document_name=doc_name,
                        is_enabled=is_enabled,
                        doc_metadata=doc_metadata,
                        chunks=chunks,
                        dense_vectors=embedded["dense"],
                        sparse_vectors=embedded["sparse"],
                    )
                except Exception as exc:
                    raise TransientIngestionError("QDRANT_INDEX_ERROR", str(exc)) from exc
                stage_timings["index_ms"] = int((time.perf_counter() - t3) * 1000)
                final_message = f"Indexed {len(chunks)} chunks"

            # Step 6: Commit terminal success in DB, then delete SQS message
            total_ms = int((time.perf_counter() - start_wall) * 1000)
            async with self._db.session_factory() as session:
                docs = DocumentRepository(session)
                jobs = IngestionJobRepository(session)
                kbs = KnowledgeBaseRepository(session)
                doc = await docs.get_by_id(payload.document_id)
                job = await jobs.get_by_id(payload.job_id)
                if doc is not None and job is not None:
                    now = datetime.now(UTC)
                    doc.status = DocumentStatus.INDEXED
                    doc.progress = 1.0
                    doc.progress_message = final_message
                    doc.chunk_count = len(chunks)
                    doc.indexed_at = now
                    job.status = JobStatus.SUCCEEDED
                    job.finished_at = now
                    job.duration_ms = total_ms
                    job.stage_timings = stage_timings
                    await jobs.add_event(
                        job.id, stage=DocumentStatus.INDEXED.value, message=final_message
                    )
                    await kbs.refresh_counters(doc.knowledge_base_id)
                    await session.commit()

            await self._sqs.delete_message(raw_msg.receipt_handle)
            logger.info(
                "Ingestion job succeeded",
                extra={"chunks": len(chunks), "duration_ms": total_ms, "timings": stage_timings},
            )

        except JobCanceledError as exc:
            async with self._db.session_factory() as session:
                doc = await DocumentRepository(session).get_by_id(payload.document_id)
                job = await IngestionJobRepository(session).get_by_id(payload.job_id)
                if doc is not None and job is not None:
                    await self._mark_canceled(
                        session, doc, job, raw_msg.receipt_handle, exc.message
                    )

        except PermanentIngestionError as exc:
            await self._handle_permanent_failure(
                payload=payload,
                receipt_handle=raw_msg.receipt_handle,
                error_type=exc.error_type,
                error_message=exc.message,
                duration_ms=int((time.perf_counter() - start_wall) * 1000),
                stage_timings=stage_timings,
            )

        except Exception as exc:
            error_type = (
                exc.error_type if isinstance(exc, TransientIngestionError) else type(exc).__name__
            )
            await self._handle_transient_failure(
                raw_msg=raw_msg,
                payload=payload,
                error_type=error_type,
                error_message=str(exc),
                duration_ms=int((time.perf_counter() - start_wall) * 1000),
                stage_timings=stage_timings,
            )

        finally:
            stop_hb.set()
            hb_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await hb_task

    async def _embed_in_batches(
        self,
        chunks: list[Any],
        doc_id: Any,
        job_id: Any,
    ) -> dict[str, list[Any]]:
        batch_size = self._settings.embedding_batch_size
        dense_all: list[list[float]] = []
        sparse_all: list[Any] = []
        total = len(chunks)

        for start in range(0, total, batch_size):
            batch_texts = [c.text for c in chunks[start : start + batch_size]]
            try:
                dense_batch, sparse_batch = await asyncio.to_thread(
                    self._embedder.embed_documents,
                    batch_texts,
                )
            except Exception as exc:
                raise TransientIngestionError("EMBEDDING_ERROR", str(exc)) from exc

            dense_all.extend(dense_batch)
            sparse_all.extend(sparse_batch)
            pct = 0.6 + 0.35 * (min(start + batch_size, total) / max(total, 1))
            await self._update_progress(
                doc_id=doc_id,
                job_id=job_id,
                status=DocumentStatus.EMBEDDING,
                progress=round(pct, 3),
                message=f"Embedded {min(start + batch_size, total)}/{total} chunks",
                record_event=False,
            )
        return {"dense": dense_all, "sparse": sparse_all}

    async def _heartbeat_and_visibility_loop(
        self,
        job_id: Any,
        receipt_handle: str,
        stop_event: asyncio.Event,
    ) -> None:
        """Update DB heartbeat every 15s and extend SQS visibility timeout every 45s."""
        last_vis_extend = time.monotonic()
        hb_interval = self._settings.worker_heartbeat_interval_s
        vis_interval = self._settings.worker_visibility_extend_interval_s
        vis_timeout = self._settings.sqs_visibility_timeout_s

        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=hb_interval)
                break
            except TimeoutError:
                pass

            self._touch_heartbeat_file()
            try:
                async with self._db.session_factory() as session:
                    job = await IngestionJobRepository(session).get_by_id(job_id)
                    if job is not None and job.status == JobStatus.RUNNING:
                        job.heartbeat_at = datetime.now(UTC)
                        await session.commit()
            except Exception as exc:
                logger.warning("Heartbeat DB update failed: %s", exc)

            if time.monotonic() - last_vis_extend >= vis_interval:
                try:
                    await self._sqs.change_message_visibility(receipt_handle, vis_timeout)
                    last_vis_extend = time.monotonic()
                except Exception as exc:
                    logger.warning("SQS visibility extension failed: %s", exc)

    async def _check_canceled(self, doc_id: Any) -> None:
        async with self._db.session_factory() as session:
            doc = await DocumentRepository(session).get_by_id(doc_id)
            if doc is None or doc.status == DocumentStatus.DELETING or doc.cancel_requested:
                raise JobCanceledError()

    async def _update_progress(
        self,
        *,
        doc_id: Any,
        job_id: Any,
        status: DocumentStatus,
        progress: float,
        message: str,
        page_count: int | None = None,
        s3_processed_key: str | None = None,
        record_event: bool = True,
    ) -> None:
        async with self._db.session_factory() as session:
            doc = await DocumentRepository(session).get_by_id(doc_id)
            if doc is not None:
                doc.status = status
                doc.progress = progress
                doc.progress_message = message
                if page_count is not None:
                    doc.page_count = page_count
                if s3_processed_key is not None:
                    doc.s3_processed_key = s3_processed_key
            if record_event:
                await IngestionJobRepository(session).add_event(
                    job_id,
                    stage=status.value,
                    message=message,
                )
            await session.commit()

    async def _mark_canceled(
        self,
        session: AsyncSession,
        doc: Document,
        job: IngestionJob,
        receipt_handle: str,
        reason: str = "Canceled by user request.",
    ) -> None:
        now = datetime.now(UTC)
        doc.status = DocumentStatus.CANCELED
        doc.progress_message = reason
        doc.cancel_requested = False
        job.status = JobStatus.CANCELED
        job.finished_at = now
        await IngestionJobRepository(session).add_event(job.id, stage="canceled", message=reason)
        await session.commit()
        await self._sqs.delete_message(receipt_handle)
        logger.info("Ingestion job canceled cleanly")

    async def _handle_permanent_failure(
        self,
        *,
        payload: IngestionRequested,
        receipt_handle: str,
        error_type: str,
        error_message: str,
        duration_ms: int,
        stage_timings: dict[str, int],
    ) -> None:
        async with self._db.session_factory() as session:
            doc = await DocumentRepository(session).get_by_id(payload.document_id)
            job = await IngestionJobRepository(session).get_by_id(payload.job_id)
            now = datetime.now(UTC)
            if doc is not None:
                doc.status = DocumentStatus.FAILED
                doc.progress_message = f"Failed: {error_type}"
                doc.error_message = error_message
            if job is not None:
                job.status = JobStatus.FAILED
                job.finished_at = now
                job.duration_ms = duration_ms
                job.error_type = error_type
                job.error_message = error_message
                job.stage_timings = stage_timings
                await IngestionJobRepository(session).add_event(
                    job.id,
                    stage="failed",
                    level="ERROR",
                    message=f"{error_type}: {error_message}",
                )
            await session.commit()
        await self._sqs.delete_message(receipt_handle)
        logger.error("Permanent ingestion failure (%s): %s", error_type, error_message)

    async def _handle_transient_failure(
        self,
        *,
        raw_msg: ReceivedSQSMessage,
        payload: IngestionRequested,
        error_type: str,
        error_message: str,
        duration_ms: int,
        stage_timings: dict[str, int],
    ) -> None:
        exhausted = raw_msg.receive_count >= self._settings.sqs_max_receive_count
        async with self._db.session_factory() as session:
            doc = await DocumentRepository(session).get_by_id(payload.document_id)
            job = await IngestionJobRepository(session).get_by_id(payload.job_id)
            now = datetime.now(UTC)
            if job is not None:
                job.error_type = error_type
                job.error_message = error_message
                job.stage_timings = stage_timings
                job.receive_count = raw_msg.receive_count
                if exhausted:
                    job.status = JobStatus.DEAD_LETTERED
                    job.finished_at = now
                    job.duration_ms = duration_ms
                else:
                    job.status = JobStatus.QUEUED
                await IngestionJobRepository(session).add_event(
                    job.id,
                    stage="dead_lettered" if exhausted else "retry_scheduled",
                    level="ERROR" if exhausted else "WARNING",
                    message=f"{error_type}: {error_message}",
                )
            if doc is not None:
                if exhausted:
                    doc.status = DocumentStatus.FAILED
                    doc.error_message = f"Retries exhausted ({error_type}): {error_message}"
                    doc.progress_message = "Moved to DLQ after max retries"
                else:
                    doc.status = DocumentStatus.QUEUED
                    doc.progress_message = (
                        f"Retrying after transient error ({error_type}, attempt "
                        f"{raw_msg.receive_count}/{self._settings.sqs_max_receive_count})"
                    )
            await session.commit()

        if exhausted:
            # VisibilityTimeout=0 releases immediately so SQS RedrivePolicy moves to DLQ
            await self._sqs.change_message_visibility(raw_msg.receipt_handle, 0)
            logger.error("Exhausted retries; releasing message for SQS DLQ redrive")
        else:
            backoff = _BACKOFF_SECONDS.get(raw_msg.receive_count, 120)
            await self._sqs.change_message_visibility(raw_msg.receipt_handle, backoff)
            logger.warning(
                "Transient failure (%s); backoff visibility timeout set to %ds",
                error_type,
                backoff,
            )


async def _ensure_qdrant_with_retry(
    vector_store: Any,
    *,
    timeout_s: float = 60.0,
    retry_interval_s: float = 2.0,
) -> None:
    """Wait for Qdrant to become reachable on startup before ensuring the collection."""
    deadline = time.monotonic() + timeout_s
    attempt = 0
    while True:
        attempt += 1
        try:
            await vector_store.ensure_collection()
            return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.error(
                    "Qdrant unavailable after %.0fs (%d attempts): %s",
                    timeout_s,
                    attempt,
                    exc,
                )
                raise
            sleep_s = min(retry_interval_s, remaining)
            logger.warning(
                "Waiting for Qdrant on startup (attempt %d, retrying in %.1fs): %s",
                attempt,
                sleep_s,
                exc,
            )
            await asyncio.sleep(sleep_s)


async def _run_worker_cli() -> None:
    from ingestion.indexer import DocumentIndexer
    from ingestion.reaper import IngestionReaper
    from rag.embeddings import HybridEmbeddingProvider
    from rag.vector_store import QdrantVectorStore

    settings = get_settings()
    configure_logging(settings.log_level)

    db = DatabaseManager(settings)
    s3 = S3StorageClient(settings)
    sqs = SQSClient(settings)
    vector_store = QdrantVectorStore(settings)
    await _ensure_qdrant_with_retry(vector_store)

    embedder = HybridEmbeddingProvider.from_settings(settings)
    indexer = DocumentIndexer(vector_store)
    reaper = IngestionReaper(
        settings=settings,
        db=db,
        s3=s3,
        sqs=sqs,
        vector_store=vector_store,
    )

    worker = IngestionWorker(
        settings=settings,
        db=db,
        s3=s3,
        sqs=sqs,
        embedder=embedder,
        indexer=indexer,
        reaper=reaper,
    )

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, worker.request_shutdown)

    try:
        await worker.run_forever()
    finally:
        vector_store.close()
        await db.dispose()


if __name__ == "__main__":
    asyncio.run(_run_worker_cli())
