"""Integration tests requiring live Docker services (Postgres + Qdrant) and AWS dev resources."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from backend.config import Settings
from database.connection import DatabaseManager
from ingestion.chunker import DocumentChunker
from ingestion.document_parser import DoclingDocumentParser
from ingestion.indexer import DocumentIndexer
from rag.embeddings import build_embeddings
from rag.reranker import BedrockDocumentReranker
from rag.retriever import HybridRerankRetriever
from rag.vector_store import RAGVectorStore


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_qdrant_and_postgres_hybrid_rerank_pipeline() -> None:
    """Runs real Docling + Titan Embed V2/BM25/Qdrant + BedrockRerank on live Qdrant & Postgres."""
    if not os.getenv("RUN_LIVE_INTEGRATION"):
        pytest.skip("Set RUN_LIVE_INTEGRATION=1 with live Qdrant/Postgres to run.")

    settings = Settings()
    db = DatabaseManager(settings)
    assert await db.check_connection() is True

    embeddings = build_embeddings(settings)
    store = RAGVectorStore(
        settings,
        embeddings=embeddings,
        client=QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            check_compatibility=False,
        ),
    )
    await store.ensure_collection()

    parser = DoclingDocumentParser(enable_ocr=False, enable_table_structure=True)
    parsed = parser.parse_file(Path("tests/fixtures/architecture.docx"))
    chunker = DocumentChunker(embedding_model=settings.embedding_model, max_tokens=448)
    chunks = chunker.chunk_document(parsed.docling_doc)

    kb_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    indexer = DocumentIndexer(store)
    await indexer.index_document_chunks(
        document_id=doc_id,
        knowledge_base_id=kb_id,
        document_name="architecture.docx",
        is_enabled=True,
        doc_metadata={"suite": "integration"},
        chunks=chunks,
    )

    reranker = BedrockDocumentReranker.from_settings(settings)
    retriever = HybridRerankRetriever(vector_store=store, reranker=reranker)
    res = await retriever.retrieve_and_rerank(
        query="How are runtime metrics and retrieval eval reports recorded?",
        kb_ids=[kb_id],
        candidate_k=50,
        top_k=5,
        score_threshold=settings.score_threshold,
    )
    assert len(res.chunks) >= 1
    assert "CloudWatch" in res.chunks[0].content

    await store.delete_by_document(doc_id)
    store.close()
    await db.dispose()
