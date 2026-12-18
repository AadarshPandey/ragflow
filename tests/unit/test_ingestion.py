"""Unit tests for Docling document parsing, HybridChunker templates, and worker message handling."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pytest
from docling_core.types.doc import DocItemLabel, DoclingDocument, ProvenanceItem
from docling_core.types.doc.base import BoundingBox
from sqlalchemy import text

from backend.config import Settings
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
from ingestion.document_parser import DoclingDocumentParser, strip_page_furniture
from ingestion.exceptions import PermanentIngestionError
from ingestion.worker import IngestionWorker
from messaging.messages import IngestionRequested
from messaging.sqs_client import ReceivedSQSMessage
from rag.embeddings import SparseVectorData


def _build_sample_docling_doc() -> DoclingDocument:
    doc = DoclingDocument(name="sample_policy")
    p1 = ProvenanceItem(
        page_no=1,
        bbox=BoundingBox(l=0, t=0, r=100, b=20),
        charspan=(0, 10),
    )
    p2 = ProvenanceItem(
        page_no=2,
        bbox=BoundingBox(l=0, t=0, r=100, b=20),
        charspan=(0, 10),
    )
    doc.add_text(label=DocItemLabel.PAGE_HEADER, text="CONFIDENTIAL HEADER", prov=p1)
    doc.add_heading(text="Leave Policy", level=1, prov=p1)
    doc.add_text(
        label=DocItemLabel.PARAGRAPH,
        text="Full-time employees accrue 20 days of annual paid leave per calendar year.",
        prov=p1,
    )
    doc.add_text(label=DocItemLabel.PAGE_FOOTER, text="Page 1 of 2", prov=p1)
    doc.add_heading(text="Remote Work Guidelines", level=1, prov=p2)
    doc.add_text(
        label=DocItemLabel.PARAGRAPH,
        text=" ".join(
            ["Remote engineering teams collaborate asynchronously across timezones."] * 35
        ),
        prov=p2,
    )
    return doc


def test_strip_page_furniture_removes_headers_and_footers() -> None:
    doc = _build_sample_docling_doc()
    removed = strip_page_furniture(doc)
    assert removed == 2
    exported = doc.export_to_markdown()
    assert "CONFIDENTIAL HEADER" not in exported
    assert "Page 1 of 2" not in exported
    assert "Leave Policy" in exported


def test_chunker_general_and_templates_respect_max_tokens() -> None:
    doc = _build_sample_docling_doc()
    strip_page_furniture(doc)
    tok = _FallbackWhitespaceTokenizer(max_tokens=120)
    chunker = DocumentChunker(max_tokens=120, tokenizer=tok)

    chunks = chunker.chunk_document(doc, method=ChunkMethod.GENERAL, max_tokens=120)
    assert len(chunks) >= 2
    assert all(c.token_count <= 120 for c in chunks)
    assert all(len(c.page_numbers) >= 1 for c in chunks)
    assert any(1 in c.page_numbers for c in chunks)
    assert any(2 in c.page_numbers for c in chunks)

    pres_chunks = chunker.chunk_document(doc, method=ChunkMethod.PRESENTATION, max_tokens=120)
    assert len(pres_chunks) >= 2
    assert all(c.token_count <= 120 for c in pres_chunks)

    one_chunks = chunker.chunk_document(doc, method=ChunkMethod.ONE, max_tokens=120)
    assert len(one_chunks) >= 1
    assert all(c.token_count <= 120 for c in one_chunks)


def test_docling_parser_converts_markdown_fixture_and_rejects_empty(tmp_path: Path) -> None:
    md_file = tmp_path / "handbook.md"
    md_file.write_text(
        "# Engineering Handbook\n\n## Deployment\n\nAll services deploy to AWS ECS Fargate.\n\n"
        "| Service | Memory |\n|---|---|\n| API | 4 GB |\n| Worker | 8 GB |\n",
        encoding="utf-8",
    )
    parser = DoclingDocumentParser(enable_ocr=False, enable_table_structure=False)
    parsed = parser.parse_file(md_file)
    assert parsed.page_count >= 1
    assert isinstance(parsed.docling_json, dict)

    tok = _FallbackWhitespaceTokenizer(max_tokens=448)
    chunker = DocumentChunker(max_tokens=448, tokenizer=tok)
    chunks = chunker.chunk_document(parsed.docling_doc, method=ChunkMethod.GENERAL, max_tokens=448)
    assert len(chunks) > 0
    assert all(c.token_count <= 448 for c in chunks)

    empty_file = tmp_path / "empty.md"
    empty_file.write_bytes(b"")
    with pytest.raises(PermanentIngestionError) as exc_info:
        parser.parse_file(empty_file)
    assert exc_info.value.error_type == "EMPTY_FILE"


class _InMemoryS3:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.bucket = "test-bucket"
        self.files = dict(files)
        self.json_uploads: dict[str, dict[str, Any]] = {}

    async def download_to_file(self, key: str, destination: Path) -> Path:
        destination.write_bytes(self.files[key])
        return destination

    async def put_json(self, key: str, payload: dict[str, Any]) -> str:
        self.json_uploads[key] = payload
        return key


class _InMemorySQS:
    def __init__(self) -> None:
        self.deleted: list[str] = []
        self.visibility_changes: list[tuple[str, int]] = []
        self.dlq_messages: list[dict[str, Any]] = []

    async def delete_message(self, receipt_handle: str, queue_url: str | None = None) -> None:
        self.deleted.append(receipt_handle)

    async def change_message_visibility(
        self, receipt_handle: str, visibility_timeout_s: int, queue_url: str | None = None
    ) -> None:
        self.visibility_changes.append((receipt_handle, visibility_timeout_s))

    async def send_to_dlq(self, body: str, group_id: str, dedup_id: str, error_reason: str) -> str:
        self.dlq_messages.append({"body": body, "group_id": group_id, "reason": error_reason})
        return "dlq-1"


class _InMemoryEmbedder:
    def embed_documents(self, texts: list[str]) -> tuple[list[list[float]], list[SparseVectorData]]:
        return (
            [[0.1] * 8 for _ in texts],
            [SparseVectorData(indices=[1], values=[1.0]) for _ in texts],
        )

    def embed_query(self, query: str) -> tuple[list[float], SparseVectorData]:
        del query
        return [0.1] * 8, SparseVectorData(indices=[1], values=[1.0])


class _InMemoryIndexer:
    def __init__(self) -> None:
        self.indexed_chunks: int = 0

    async def index_document_chunks(self, **kwargs: Any) -> int:
        count = len(kwargs["chunks"])
        self.indexed_chunks += count
        return count


@pytest.mark.asyncio
async def test_worker_processes_message_and_handles_poison_message() -> None:
    settings = Settings(env="test", load_models_on_startup=False)
    db = DatabaseManager(settings)
    if not await db.check_connection():
        await db.dispose()
        pytest.skip("PostgreSQL container not running")

    try:
        async with db.engine.begin() as conn:
            await conn.execute(
                text(
                    "TRUNCATE chat_messages, chat_sessions, ingestion_job_events, "
                    "ingestion_jobs, documents, knowledge_bases, users CASCADE"
                )
            )

        md_content = b"# Security Policy\n\nAll S3 buckets must enforce AES-256 encryption.\n"
        async with db.session_factory() as session:
            user = await UserRepository(session).create(
                email="worker@test.io", password_hash="hash", role=UserRole.USER
            )
            kb = await KnowledgeBaseRepository(session).create(
                owner_id=user.id,
                name="Policies",
                description=None,
                embedding_model=settings.embedding_model,
                chunk_method=ChunkMethod.GENERAL,
                chunk_max_tokens=448,
                retrieval_candidates=30,
                retrieval_top_k=6,
                score_threshold=0.35,
            )
            doc_id = uuid.uuid4()
            s3_key = f"kb/{kb.id}/doc/{doc_id}/original/policy.md"
            doc = await DocumentRepository(session).create(
                doc_id=doc_id,
                knowledge_base_id=kb.id,
                uploaded_by=user.id,
                filename="policy.md",
                mime_type="text/markdown",
                size_bytes=len(md_content),
                sha256="a" * 64,
                s3_original_key=s3_key,
                status=DocumentStatus.QUEUED,
            )
            job = await IngestionJobRepository(session).create(
                document_id=doc.id, attempt=1, trigger=JobTrigger.UPLOAD
            )
            await session.commit()

        s3 = _InMemoryS3({s3_key: md_content})
        sqs = _InMemorySQS()
        indexer = _InMemoryIndexer()
        worker = IngestionWorker(
            settings=settings,
            db=db,
            s3=s3,  # type: ignore[arg-type]
            sqs=sqs,  # type: ignore[arg-type]
            embedder=_InMemoryEmbedder(),
            indexer=indexer,
            parser=DoclingDocumentParser(enable_ocr=False, enable_table_structure=False),
            chunker=DocumentChunker(
                max_tokens=448,
                tokenizer=_FallbackWhitespaceTokenizer(max_tokens=448),
            ),
        )

        # 1. Poison message routed to DLQ + deleted
        poison = ReceivedSQSMessage(
            message_id="bad-1",
            receipt_handle="rh-bad",
            body="{not valid json",
            receive_count=1,
        )
        await worker.process_sqs_message(poison)
        assert len(sqs.dlq_messages) == 1
        assert "rh-bad" in sqs.deleted

        # 2. Valid message parsed, chunked, Docling JSON saved to S3, deleted from SQS
        msg = IngestionRequested(
            job_id=job.id,
            document_id=doc.id,
            knowledge_base_id=kb.id,
            attempt=1,
            s3_bucket="test-bucket",
            s3_key=s3_key,
            mime_type="text/markdown",
        )
        raw = ReceivedSQSMessage(
            message_id="ok-1",
            receipt_handle="rh-ok",
            body=msg.model_dump_json(),
            receive_count=1,
            request_id="req-999",
        )
        await worker.process_sqs_message(raw)
        assert "rh-ok" in sqs.deleted
        assert len(s3.json_uploads) == 1

        async with db.session_factory() as session:
            refreshed_doc = await DocumentRepository(session).get_by_id(doc.id)
            refreshed_job = await IngestionJobRepository(session).get_by_id(job.id)
            assert refreshed_doc is not None and refreshed_job is not None
            assert refreshed_doc.status == DocumentStatus.INDEXED
            assert refreshed_doc.chunk_count > 0
            assert indexer.indexed_chunks == refreshed_doc.chunk_count
            assert refreshed_doc.s3_processed_key is not None
            assert refreshed_job.status == JobStatus.SUCCEEDED
            assert "parse_ms" in refreshed_job.stage_timings
            assert "chunk_ms" in refreshed_job.stage_timings
            assert "embed_ms" in refreshed_job.stage_timings
            assert "index_ms" in refreshed_job.stage_timings
    finally:
        await db.dispose()
