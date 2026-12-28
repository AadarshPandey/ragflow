"""Document upload, lifecycle management, deduplication, and deletion service."""

from __future__ import annotations

import hashlib
import logging
import mimetypes
import tempfile
import uuid
from pathlib import Path
from typing import Any

import filetype
from fastapi import UploadFile, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import Settings
from backend.errors import AppError
from backend.logging import request_id_ctx
from backend.schemas.documents import DocumentUpdateRequest
from database.models import (
    Document,
    DocumentStatus,
    IngestionJob,
    JobTrigger,
    KnowledgeBase,
    User,
    UserRole,
)
from database.repositories import (
    DocumentRepository,
    IngestionJobRepository,
    KnowledgeBaseRepository,
)
from messaging.messages import IngestionRequested
from messaging.sqs_client import SQSClient
from storage.s3_client import S3BucketNotFoundError, S3StorageClient

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = frozenset(
    {"pdf", "docx", "pptx", "xlsx", "html", "md", "txt", "png", "jpg", "jpeg"}
)

_EXT_ALLOWED_SNIFFED_MIMES: dict[str, set[str]] = {
    "pdf": {"application/pdf"},
    "docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/zip",
    },
    "pptx": {
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "application/zip",
    },
    "xlsx": {
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/zip",
    },
    "png": {"image/png"},
    "jpg": {"image/jpeg"},
    "jpeg": {"image/jpeg"},
}

_TEXT_EXTENSIONS = frozenset({"html", "md", "txt"})
_CHUNK_READ_SIZE = 1024 * 1024  # 1 MiB


def validate_extension(filename: str) -> str:
    """Validate and return lowercase extension without leading dot."""
    suffix = Path(filename).suffix.lower().lstrip(".")
    if not suffix or suffix not in ALLOWED_EXTENSIONS:
        raise AppError(
            code="UNSUPPORTED_FILE_TYPE",
            message=f"File extension '.{suffix or 'none'}' is not supported.",
            status_code=status.HTTP_400_BAD_REQUEST,
            details={"allowed_extensions": sorted(ALLOWED_EXTENSIONS)},
        )
    return suffix


def detect_and_validate_mime(ext: str, header_bytes: bytes, declared_mime: str | None) -> str:
    """Sniff file header bytes and verify consistency with allow-listed extension."""
    kind = filetype.guess(header_bytes)
    if ext in _TEXT_EXTENSIONS:
        # Reject binary executables/archives disguised as text/markdown/html
        if kind is not None and not kind.mime.startswith("text/"):
            raise AppError(
                code="MIME_MISMATCH",
                message=f"File content ({kind.mime}) does not match '.{ext}' extension.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )
        guessed, _ = mimetypes.guess_type(f"file.{ext}")
        return guessed or declared_mime or "text/plain"

    allowed_mimes = _EXT_ALLOWED_SNIFFED_MIMES.get(ext, set())
    if kind is None or kind.mime not in allowed_mimes:
        raise AppError(
            code="MIME_MISMATCH",
            message=(
                f"Sniffed MIME type ({kind.mime if kind else 'unknown'}) "
                f"does not match '.{ext}' file format."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    guessed, _ = mimetypes.guess_type(f"file.{ext}")
    return guessed or kind.mime


class DocumentService:
    def __init__(
        self,
        session: AsyncSession,
        settings: Settings,
        s3: S3StorageClient,
        sqs: SQSClient | None = None,
        vector_store: Any | None = None,
    ) -> None:
        self._session = session
        self._settings = settings
        self._s3 = s3
        self._sqs = sqs
        self._vector_store = vector_store
        self._kbs = KnowledgeBaseRepository(session)
        self._docs = DocumentRepository(session)
        self._jobs = IngestionJobRepository(session)

    async def _require_kb(self, user: User, kb_id: uuid.UUID) -> KnowledgeBase:
        kb = await self._kbs.get_scoped(
            kb_id=kb_id,
            owner_id=user.id,
            is_admin=user.role == UserRole.ADMIN,
        )
        if kb is None:
            raise AppError(
                code="KB_NOT_FOUND",
                message="Knowledge base not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        return kb

    async def get_for_user(self, user: User, doc_id: uuid.UUID) -> Document:
        doc = await self._docs.get_scoped(
            doc_id=doc_id,
            owner_id=user.id,
            is_admin=user.role == UserRole.ADMIN,
        )
        if doc is None:
            raise AppError(
                code="DOCUMENT_NOT_FOUND",
                message="Document not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                details={"document_id": str(doc_id)},
            )
        return doc

    async def upload_files(
        self,
        user: User,
        kb_id: uuid.UUID,
        files: list[UploadFile],
    ) -> list[Document]:
        if not files:
            raise AppError(
                code="NO_FILES_PROVIDED",
                message="At least one file is required.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )
        kb = await self._require_kb(user, kb_id)
        created_docs: list[Document] = []
        for upload in files:
            doc = await self._upload_single(user, kb, upload)
            created_docs.append(doc)
        return created_docs

    async def _upload_single(
        self,
        user: User,
        kb: KnowledgeBase,
        upload: UploadFile,
    ) -> Document:
        filename = (upload.filename or "").strip()
        if not filename:
            raise AppError(
                code="INVALID_FILENAME",
                message="Uploaded file must have a filename.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )
        ext = validate_extension(filename)

        hasher = hashlib.sha256()
        total_bytes = 0
        header_buf = bytearray()

        with tempfile.SpooledTemporaryFile(max_size=5 * 1024 * 1024) as spooled:
            while True:
                chunk = await upload.read(_CHUNK_READ_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > self._settings.max_upload_bytes:
                    raise AppError(
                        code="PAYLOAD_TOO_LARGE",
                        message=(
                            f"File '{filename}' exceeds max upload size of "
                            f"{self._settings.max_upload_mb} MB."
                        ),
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    )
                if len(header_buf) < 4096:
                    header_buf.extend(chunk[: 4096 - len(header_buf)])
                hasher.update(chunk)
                spooled.write(chunk)

            if total_bytes == 0:
                raise AppError(
                    code="EMPTY_FILE",
                    message=f"File '{filename}' is empty.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                )

            mime_type = detect_and_validate_mime(ext, bytes(header_buf), upload.content_type)
            sha256_hex = hasher.hexdigest()

            existing = await self._docs.get_by_kb_and_sha256(kb.id, sha256_hex)
            if existing is not None:
                raise AppError(
                    code="DUPLICATE_DOCUMENT",
                    message=(
                        "An identical file already exists in this knowledge base "
                        f"('{existing.filename}')."
                    ),
                    status_code=status.HTTP_409_CONFLICT,
                    details={"existing_document_id": str(existing.id)},
                )

            doc_id = uuid.uuid4()
            s3_key = S3StorageClient.build_original_key(kb.id, doc_id, filename)
            try:
                await self._s3.upload_fileobj(spooled, s3_key, content_type=mime_type)
            except S3BucketNotFoundError as exc:
                raise AppError(
                    code="S3_BUCKET_NOT_FOUND",
                    message=(
                        f"Configured S3 bucket '{exc.bucket}' does not exist in AWS "
                        f"({self._settings.aws_region}). Verify RAG_S3_BUCKET in .env."
                    ),
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    details={"bucket": exc.bucket, "region": self._settings.aws_region},
                ) from exc

        # Capture identifiers before DB commit/rollback (rollback expires ORM attributes)
        kb_id = kb.id
        doc_prefix = S3StorageClient.build_document_prefix(kb_id, doc_id)

        # Transactional outbox-lite: persist document + job in one DB tx, then send to SQS
        try:
            doc = await self._docs.create(
                doc_id=doc_id,
                knowledge_base_id=kb_id,
                uploaded_by=user.id,
                filename=filename,
                mime_type=mime_type,
                size_bytes=total_bytes,
                sha256=sha256_hex,
                s3_original_key=s3_key,
                status=DocumentStatus.QUEUED,
            )
            job = await self._jobs.create(
                document_id=doc.id,
                attempt=1,
                trigger=JobTrigger.UPLOAD,
            )
            await self._jobs.add_event(
                job.id, stage="queued", message="Document uploaded and queued"
            )
            await self._kbs.refresh_counters(kb_id)
            await self._session.commit()
        except IntegrityError as exc:
            await self._session.rollback()
            try:
                await self._s3.delete_prefix(doc_prefix)
            except Exception as cleanup_exc:
                logger.warning(
                    "Failed cleaning up S3 object after duplicate upload race for %s: %s",
                    s3_key,
                    cleanup_exc,
                )
            raise AppError(
                code="DUPLICATE_DOCUMENT",
                message="An identical file already exists in this knowledge base.",
                status_code=status.HTTP_409_CONFLICT,
            ) from exc

        await self._dispatch_ingestion_message(kb=kb, doc=doc, job=job)
        await self._session.refresh(doc)
        return doc

    async def _dispatch_ingestion_message(
        self,
        kb: KnowledgeBase,
        doc: Document,
        job: IngestionJob,
    ) -> None:
        if self._sqs is None or not self._sqs.queue_url:
            logger.warning(
                "SQS queue URL not configured; job left queued for reaper/local processing",
                extra={"job_id": str(job.id), "document_id": str(doc.id)},
            )
            return

        msg = IngestionRequested.from_models(
            job=job,
            doc=doc,
            kb=kb,
            s3_bucket=self._s3.bucket,
        )
        try:
            sqs_msg_id = await self._sqs.send_ingestion_request(
                msg,
                request_id=request_id_ctx.get(),
            )
            job.sqs_message_id = sqs_msg_id
            await self._session.commit()
        except Exception as exc:
            logger.error(
                "Failed to publish IngestionRequested to SQS (reaper will recover): %s",
                exc,
                extra={"job_id": str(job.id), "document_id": str(doc.id)},
            )

    async def list_by_kb(
        self,
        user: User,
        kb_id: uuid.UUID,
        status_filter: DocumentStatus | None = None,
        query_text: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[Document], int]:
        await self._require_kb(user, kb_id)
        return await self._docs.list_by_kb(
            kb_id=kb_id,
            status_filter=status_filter,
            query_text=query_text,
            page=page,
            page_size=page_size,
        )

    async def update(
        self,
        user: User,
        doc_id: uuid.UUID,
        payload: DocumentUpdateRequest,
    ) -> Document:
        doc = await self.get_for_user(user, doc_id)
        payload_updates: dict[str, Any] = {}

        if payload.is_enabled is not None and payload.is_enabled != doc.is_enabled:
            doc.is_enabled = payload.is_enabled
            payload_updates["is_enabled"] = payload.is_enabled
        if payload.metadata is not None:
            doc.doc_metadata = payload.metadata
            payload_updates["metadata"] = payload.metadata
        if payload.filename is not None:
            doc.filename = payload.filename.strip()
            payload_updates["document_name"] = doc.filename

        if payload_updates and self._vector_store is not None:
            await self._vector_store.update_document_payload(doc.id, payload_updates)

        await self._session.commit()
        await self._session.refresh(doc)
        return doc

    async def get_download_url(self, user: User, doc_id: uuid.UUID) -> str:
        doc = await self.get_for_user(user, doc_id)
        return await self._s3.generate_presigned_get_url(
            key=doc.s3_original_key,
            filename=doc.filename,
        )

    async def reparse(
        self,
        user: User,
        doc_id: uuid.UUID,
        trigger: JobTrigger = JobTrigger.REPARSE,
    ) -> IngestionJob:
        doc = await self.get_for_user(user, doc_id)
        if await self._jobs.has_active_job(doc.id):
            raise AppError(
                code="JOB_IN_PROGRESS",
                message="An ingestion job is already queued or running for this document.",
                status_code=status.HTTP_409_CONFLICT,
            )

        kb = await self._kbs.get_scoped(doc.knowledge_base_id, user.id, is_admin=True)
        if kb is None:
            raise AppError(
                code="KB_NOT_FOUND",
                message="Parent knowledge base not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )

        next_attempt = (await self._jobs.get_latest_attempt(doc.id)) + 1
        doc.status = DocumentStatus.QUEUED
        doc.progress = 0.0
        doc.progress_message = "Queued for re-parsing"
        doc.cancel_requested = False
        doc.error_message = None

        job = await self._jobs.create(
            document_id=doc.id,
            attempt=next_attempt,
            trigger=trigger,
        )
        await self._jobs.add_event(
            job.id,
            stage="queued",
            message=f"Queued attempt {next_attempt} ({trigger.value})",
        )
        await self._session.commit()

        await self._dispatch_ingestion_message(kb=kb, doc=doc, job=job)
        await self._session.refresh(job)
        return job

    async def cancel(self, user: User, doc_id: uuid.UUID) -> Document:
        doc = await self.get_for_user(user, doc_id)
        if doc.status not in {
            DocumentStatus.QUEUED,
            DocumentStatus.PARSING,
            DocumentStatus.CHUNKING,
            DocumentStatus.EMBEDDING,
        }:
            raise AppError(
                code="DOCUMENT_NOT_CANCELABLE",
                message=f"Cannot cancel document in status '{doc.status.value}'.",
                status_code=status.HTTP_409_CONFLICT,
            )
        doc.cancel_requested = True
        doc.progress_message = "Cancellation requested"
        await self._session.commit()
        await self._session.refresh(doc)
        return doc

    async def delete(self, user: User, doc_id: uuid.UUID) -> None:
        """Delete consistency flow: deleting -> Qdrant -> S3 -> DB row.

        Marks the row ``deleting`` and refreshes KB counters first so it disappears
        from listings, retrieval, and duplicate checks immediately. If external
        Qdrant/S3 cleanup fails transiently, defers hard removal to the reaper.
        """
        doc = await self.get_for_user(user, doc_id)
        kb_id = doc.knowledge_base_id

        doc.status = DocumentStatus.DELETING
        await self._kbs.refresh_counters(kb_id)
        await self._session.commit()

        try:
            if self._vector_store is not None:
                await self._vector_store.delete_by_document(doc_id)

            await self._s3.delete_prefix(S3StorageClient.build_document_prefix(kb_id, doc_id))
            await self._docs.delete(doc)
            await self._kbs.refresh_counters(kb_id)
            await self._session.commit()
        except Exception as exc:
            await self._session.rollback()
            logger.warning(
                "Deferred cleanup for deleting document %s (reaper will retry): %s",
                doc_id,
                exc,
            )

    async def list_jobs(
        self, user: User, doc_id: uuid.UUID
    ) -> list[tuple[IngestionJob, list[Any]]]:
        await self.get_for_user(user, doc_id)
        jobs = await self._jobs.list_by_document(doc_id)
        results: list[tuple[IngestionJob, list[Any]]] = []
        for job in jobs:
            events = await self._jobs.list_events(job.id)
            results.append((job, events))
        return results

    async def list_chunks(
        self,
        user: User,
        doc_id: uuid.UUID,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[dict[str, Any]], int]:
        await self.get_for_user(user, doc_id)
        if self._vector_store is None:
            return [], 0
        chunks: list[dict[str, Any]]
        total: int
        chunks, total = await self._vector_store.scroll_document_chunks(
            document_id=doc_id,
            page=page,
            page_size=page_size,
        )
        return chunks, total
