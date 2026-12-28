"""Unit tests for Docling document parsing, HybridChunker templates, and worker message handling."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pytest
from docling_core.types.doc import DocItemLabel, DoclingDocument, ProvenanceItem
from docling_core.types.doc.base import BoundingBox

from backend.config import Settings
from database.connection import DatabaseManager
from database.models import (
    ChunkMethod,
    DocumentStatus,
    JobTrigger,
    UserRole,
)
from database.repositories import (
    DocumentRepository,
    IngestionJobRepository,
    KnowledgeBaseRepository,
    UserRepository,
)
from ingestion.chunker import DocumentChunker, _FallbackWhitespaceTokenizer, load_chunk_tokenizer
from ingestion.document_parser import DoclingDocumentParser, strip_page_furniture
from ingestion.exceptions import PermanentIngestionError
from ingestion.worker import IngestionWorker
from messaging.messages import IngestionRequested
from messaging.sqs_client import ReceivedSQSMessage
from tests.unit.conftest import truncate_all_tables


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

    # Default chunk tokenizer loads Docling's native OpenAITokenizer (tiktoken cl100k_base)
    tiktoken_tok = load_chunk_tokenizer(max_tokens=1024)
    assert tiktoken_tok.get_max_tokens() == 1024
    assert tiktoken_tok.count_tokens("Amazon Titan Text Embeddings V2") >= 4


def test_chunker_sentence_aware_overlap_abbreviations_and_no_tiny_orphan() -> None:
    """Oversized prose splits on sentence boundaries without breaking names or leaving stubs."""
    prose = (
        "The Samudra Maritime Museum stood at the end of the harbour road in Puthenkara. "
        "Mr. Thomas managed security while Dr. Anirban Sen conserved artefacts in the Map Room. "
        "Mrs. Nair curated the gallery and K. Patel kept the logbook (e.g. accession dates). "
        "1. First, Mr. Balan watched the tide clock behind the door. "
        "2. Next, Dr. Sen checked the bronze star-reckoning disc in the fireproof cabinet. "
        "By Tuesday noon, monsoon rain leaked straight through the ceiling above the cabinet. "
        "At 10:52 the electricity failed across Puthenkara, returning three minutes later. "
        "Dev Rao heard Dr. Sen humming a boat song in the Map Room after the lights returned. "
        "At 11:05 Dr. Sen wrote his departure time in the register before the night train. "
        "On Wednesday morning, Mr. Thomas printed the door log showing an entry at 11:10 PM. "
        "Farida Ali had noted on the maintenance sheet that the door panel ran 12 minutes fast. "
        "On Thursday, Mr. Thomas questioned Dev and then he questioned Mr. Balan carefully. "
        "Mr. Balan mistakenly read the stopped tide clock at twenty to ten instead of 10:52. "
        "On Friday, Meera Nair found the folded Heron note beneath the model dhow stand. "
        "She took key seven from behind the tide clock and opened the chest in the Boat Store. "
        "Inside lay the Varuna Disc wrapped dry in Dr. Sen's muffler among coils of coir rope. "
        "On Saturday morning Dr. Sen returned key four from his coat pocket with apologies. "
        "Farida laid the maintenance sheet before Mr. Thomas who worked out the subtraction. "
        "For a long moment he said nothing. Then he asked whether anyone would like tea."
    )
    doc = DoclingDocument(name="varuna_prose")
    doc.add_heading(text="Museum Records", level=1)
    doc.add_text(label=DocItemLabel.PARAGRAPH, text=prose)

    tok = _FallbackWhitespaceTokenizer(max_tokens=150)
    chunker = DocumentChunker(max_tokens=150, tokenizer=tok)
    chunks = chunker.chunk_document(doc, method=ChunkMethod.GENERAL, max_tokens=150)

    assert len(chunks) >= 3
    for c in chunks:
        assert c.token_count <= 150
        assert c.text.startswith("Museum Records\n")
        assert not c.text.endswith(("Mr.", "Dr.", "Mrs.", "Ms.", "K.", "1.", "2."))

    # Final chunk is rebalanced so no tiny 8-word orphan stub remains
    assert chunks[-1].token_count >= 50
    assert "whether anyone would like tea." in chunks[-1].text

    # Adjacent chunks share complete-sentence overlap across boundaries
    body_0 = chunks[0].text.removeprefix("Museum Records\n")
    body_1 = chunks[1].text.removeprefix("Museum Records\n")
    last_sentence_0 = body_0.rsplit(". ", maxsplit=1)[-1]
    assert last_sentence_0 in body_1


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


def test_multi_format_fixtures_docx_pptx_md_and_negative_cases(tmp_path: Path) -> None:
    fixtures_dir = Path("tests/fixtures")
    parser = DoclingDocumentParser(enable_ocr=False, enable_table_structure=False)
    chunker = DocumentChunker(
        max_tokens=448,
        tokenizer=_FallbackWhitespaceTokenizer(max_tokens=448),
    )

    # DOCX fixture
    docx_parsed = parser.parse_file(fixtures_dir / "architecture.docx")
    docx_chunks = chunker.chunk_document(docx_parsed.docling_doc, method=ChunkMethod.GENERAL)
    assert len(docx_chunks) > 0
    assert any("CloudWatch" in c.text for c in docx_chunks)

    # PPTX fixture with presentation chunking template
    pptx_parsed = parser.parse_file(fixtures_dir / "overview.pptx")
    pptx_chunks = chunker.chunk_document(pptx_parsed.docling_doc, method=ChunkMethod.PRESENTATION)
    assert len(pptx_chunks) >= 2
    assert all(c.token_count <= 448 for c in pptx_chunks)

    # Markdown FAQ with QA chunking template
    faq_md = tmp_path / "faq.md"
    faq_md.write_text(
        "# Platform FAQ\n\n"
        "Q: Which vector database is used?\n"
        "A: Qdrant with named dense (512d cosine) and sparse (Modifier.IDF) vectors.\n\n"
        "Q: How are documents processed asynchronously?\n"
        "A: Via Amazon SQS FIFO and a Docling ingestion worker.\n",
        encoding="utf-8",
    )
    md_parsed = parser.parse_file(faq_md)
    qa_chunks = chunker.chunk_document(md_parsed.docling_doc, method=ChunkMethod.QA)
    assert len(qa_chunks) >= 2

    # Negative case: empty PDF rejected cleanly
    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")
    with pytest.raises(PermanentIngestionError) as empty_exc:
        parser.parse_file(empty_pdf)
    assert empty_exc.value.error_type == "EMPTY_FILE"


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


class _InMemoryIndexer:
    def __init__(self) -> None:
        self.indexed_chunks: int = 0

    async def index_document_chunks(self, **kwargs: Any) -> int:
        count = len(kwargs["chunks"])
        self.indexed_chunks += count
        callback = kwargs.get("on_batch_indexed")
        if callback is not None:
            await callback(count, count)
        return count


@pytest.mark.asyncio
async def test_worker_handles_poison_message_and_skips_stale_attempt() -> None:
    """Poison JSON moves to DLQ, and stale attempts (< latest_attempt) are skipped idempotently."""
    settings = Settings(env="test", load_models_on_startup=False)
    db = DatabaseManager(settings)
    if not await db.check_connection():
        await db.dispose()
        pytest.skip("PostgreSQL container not running")

    try:
        await truncate_all_tables(db)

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
                retrieval_candidates=50,
                retrieval_top_k=5,
                score_threshold=0.05,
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
            job_v1 = await IngestionJobRepository(session).create(
                document_id=doc.id, attempt=1, trigger=JobTrigger.UPLOAD
            )
            # A newer attempt (attempt=2) already supersedes attempt=1
            await IngestionJobRepository(session).create(
                document_id=doc.id, attempt=2, trigger=JobTrigger.REPARSE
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

        # 2. Stale attempt=1 skipped cleanly without touching S3 or indexer
        stale_msg = IngestionRequested(
            job_id=job_v1.id,
            document_id=doc.id,
            knowledge_base_id=kb.id,
            attempt=1,
            s3_bucket="test-bucket",
            s3_key=s3_key,
            mime_type="text/markdown",
        )
        await worker.process_sqs_message(
            ReceivedSQSMessage(
                message_id="stale-1",
                receipt_handle="rh-stale",
                body=stale_msg.model_dump_json(),
                receive_count=1,
            )
        )
        assert "rh-stale" in sqs.deleted
        assert s3.json_uploads == {}
        assert indexer.indexed_chunks == 0
    finally:
        await db.dispose()
