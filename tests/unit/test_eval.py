"""Unit tests for retrieval evaluation metrics and multi-format fixture parsing."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.config import Settings
from database.models import ChunkMethod
from eval.retrieval import (
    GoldenExample,
    compute_retrieval_metrics,
    load_golden_set,
    run_retrieval_benchmark,
)
from ingestion.chunker import DocumentChunker, _FallbackWhitespaceTokenizer
from ingestion.document_parser import DoclingDocumentParser
from ingestion.exceptions import PermanentIngestionError
from rag.vector_store import RetrievedChunk


@pytest.mark.asyncio
async def test_retrieval_benchmark_demonstrates_hybrid_rerank_lift(tmp_path: Path) -> None:
    golden_path = Path("eval/golden.jsonl")
    examples = load_golden_set(golden_path)
    assert len(examples) == 30

    settings = Settings(env="test")
    report = await run_retrieval_benchmark(
        golden_path=golden_path,
        settings=settings,
        mode="offline",
        output_dir=tmp_path,
    )

    dense_hit3 = report["dense_only"]["hit_at_3"]
    hybrid_hit3 = report["hybrid_rrf_rerank"]["hit_at_3"]
    assert report["eval_mode"] == "offline"
    assert report["synthetic_smoke_test"] is True
    assert report["parameters"]["embedding_model"] == "synthetic-offline-hash-32d"
    assert dense_hit3 >= 0.0
    assert hybrid_hit3 > dense_hit3
    assert report["hybrid_rrf_rerank"]["mrr_at_3"] > report["dense_only"]["mrr_at_3"]
    assert report["hybrid_rrf_rerank"]["unanswerable_rejection_rate"] >= 0.75
    assert "report_path" in report
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_compute_retrieval_metrics_exact_calculation() -> None:
    ex1 = GoldenExample("1", "q1", "semantic", "a.pdf", [2], "ans")
    ex2 = GoldenExample("2", "q2", "unanswerable", "", [], "")
    c_miss = RetrievedChunk("1", "d1", "k1", "b.pdf", 0, "miss", [1], [])
    c_hit = RetrievedChunk("2", "d2", "k1", "a.pdf", 0, "hit", [2], [])
    metrics = compute_retrieval_metrics([(ex1, [c_miss, c_hit]), (ex2, [])], ks=(3,))
    assert metrics["hit_at_3"] == 1.0
    assert metrics["recall_at_3"] == 1.0
    assert metrics["mrr_at_3"] == 0.5
    assert metrics["unanswerable_rejection_rate"] == 1.0


def test_multi_format_fixtures_docx_pptx_md_and_negative_cases() -> None:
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

    # Markdown FAQ fixture with QA chunking template
    md_parsed = parser.parse_file(fixtures_dir / "faq.md")
    qa_chunks = chunker.chunk_document(md_parsed.docling_doc, method=ChunkMethod.QA)
    assert len(qa_chunks) >= 2

    # Negative case: empty PDF rejected cleanly
    with pytest.raises(PermanentIngestionError) as empty_exc:
        parser.parse_file(fixtures_dir / "empty.pdf")
    assert empty_exc.value.error_type == "EMPTY_FILE"
