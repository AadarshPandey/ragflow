"""Unit tests for dense/sparse embeddings, reranker, Qdrant named-vector store, and indexer."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Any

import pytest
from qdrant_client import QdrantClient
from sqlalchemy import text

from backend.config import Settings
from database.connection import DatabaseManager
from database.models import ChunkMethod, DocumentStatus, JobStatus, JobTrigger, UserRole
from database.repositories import (
    DocumentRepository,
    IngestionJobRepository,
    KnowledgeBaseRepository,
    UserRepository,
)
from ingestion.chunker import DocumentChunk, DocumentChunker, _FallbackWhitespaceTokenizer
from ingestion.document_parser import DoclingDocumentParser
from ingestion.indexer import DocumentIndexer
from ingestion.worker import IngestionWorker
from messaging.messages import IngestionRequested
from messaging.sqs_client import ReceivedSQSMessage
from rag.embeddings import HybridEmbeddingProvider, SparseVectorData
from rag.reranker import CrossEncoderReranker
from rag.vector_store import QdrantVectorStore, RetrievedChunk, deterministic_point_id


class DeterministicFakeEmbeddings:
    """Fast, deterministic dense + sparse encoder for unit/service tests."""

    def __init__(self, dim: int = 8) -> None:
        self._dim = dim

    def _dense_for(self, text_value: str) -> list[float]:
        vec = [0.0] * self._dim
        for tok in text_value.lower().split():
            bucket = int(hashlib.md5(tok.encode()).hexdigest(), 16) % self._dim
            vec[bucket] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def _sparse_for(self, text_value: str) -> SparseVectorData:
        counts: dict[int, float] = {}
        for tok in text_value.lower().split():
            cleaned = tok.strip(".,!?;:()")
            if not cleaned:
                continue
            idx = int(hashlib.md5(cleaned.encode()).hexdigest(), 16) % 10000
            counts[idx] = counts.get(idx, 0.0) + 1.0
        indices = sorted(counts.keys())
        return SparseVectorData(indices=indices, values=[counts[i] for i in indices])

    def embed_documents(self, texts: list[str]) -> tuple[list[list[float]], list[SparseVectorData]]:
        return [self._dense_for(t) for t in texts], [self._sparse_for(t) for t in texts]

    def embed_query(self, query: str) -> tuple[list[float], SparseVectorData]:
        return self._dense_for(query), self._sparse_for(query)


def test_deterministic_point_id_is_stable() -> None:
    doc_id = uuid.uuid4()
    id1 = deterministic_point_id(doc_id, 0)
    id2 = deterministic_point_id(doc_id, 0)
    id3 = deterministic_point_id(doc_id, 1)
    assert id1 == id2
    assert id1 != id3


@pytest.mark.asyncio
async def test_qdrant_named_vectors_hybrid_rrf_scroll_and_enable_disable() -> None:
    settings = Settings(env="test", embedding_dim=8, qdrant_collection="test_hybrid_chunks")
    qdrant = QdrantClient(":memory:")
    store = QdrantVectorStore(settings, client=qdrant)
    await store.ensure_collection()
    assert await store.check_ready() is True

    embeddings = DeterministicFakeEmbeddings(dim=8)
    indexer = DocumentIndexer(store)

    kb_id = uuid.uuid4()
    doc_a = uuid.uuid4()
    doc_b = uuid.uuid4()

    chunks_a = [
        DocumentChunk(
            chunk_index=0,
            text="Error code ERR-9042 occurs when SQS visibility timeout expires during parsing.",
            page_numbers=[3],
            headings=["Troubleshooting", "SQS Errors"],
            token_count=12,
        ),
        DocumentChunk(
            chunk_index=1,
            text="Annual paid leave policy grants twenty days per year to full time staff.",
            page_numbers=[5],
            headings=["HR Policy"],
            token_count=13,
        ),
    ]
    dense_a, sparse_a = embeddings.embed_documents([c.text for c in chunks_a])
    count_a = await indexer.index_document_chunks(
        document_id=doc_a,
        knowledge_base_id=kb_id,
        document_name="ops_guide.pdf",
        is_enabled=True,
        doc_metadata={"department": "platform"},
        chunks=chunks_a,
        dense_vectors=dense_a,
        sparse_vectors=sparse_a,
    )
    assert count_a == 2

    # Index a second document that is initially enabled
    chunks_b = [
        DocumentChunk(
            chunk_index=0,
            text="Kubernetes ingress TLS rotation guide for legacy deployments.",
            page_numbers=[1],
            headings=["Infra"],
            token_count=8,
        )
    ]
    dense_b, sparse_b = embeddings.embed_documents([c.text for c in chunks_b])
    await indexer.index_document_chunks(
        document_id=doc_b,
        knowledge_base_id=kb_id,
        document_name="legacy.pdf",
        is_enabled=True,
        doc_metadata={"department": "infra"},
        chunks=chunks_b,
        dense_vectors=dense_b,
        sparse_vectors=sparse_b,
    )

    # Scroll preview ordered by chunk_index
    preview, total = await store.scroll_document_chunks(doc_a, page=1, page_size=10)
    assert total == 2
    assert [c["chunk_index"] for c in preview] == [0, 1]

    # Hybrid RRF query should rank exact error code chunk #1
    q_dense, q_sparse = embeddings.embed_query("ERR-9042 SQS visibility timeout")
    hits = await store.hybrid_search(
        dense_vector=q_dense,
        sparse_vector=q_sparse,
        kb_ids=[kb_id],
        candidate_k=10,
    )
    assert len(hits) >= 1
    assert hits[0].document_id == str(doc_a)
    assert "ERR-9042" in hits[0].content

    # Metadata filter narrows to department="infra"
    infra_hits = await store.hybrid_search(
        dense_vector=q_dense,
        sparse_vector=q_sparse,
        kb_ids=[kb_id],
        candidate_k=10,
        metadata_filter={"department": "infra"},
    )
    assert all(h.document_id == str(doc_b) for h in infra_hits)

    # Disabling doc_a hides it from retrieval without deleting points
    await store.update_document_payload(doc_a, {"is_enabled": False})
    after_disable = await store.hybrid_search(
        dense_vector=q_dense,
        sparse_vector=q_sparse,
        kb_ids=[kb_id],
        candidate_k=10,
    )
    assert all(h.document_id != str(doc_a) for h in after_disable)

    # Deleting doc_a removes its points
    await store.delete_by_document(doc_a)
    preview_after_del, total_after_del = await store.scroll_document_chunks(doc_a)
    assert total_after_del == 0
    assert preview_after_del == []


@pytest.mark.asyncio
async def test_worker_full_parse_chunk_embed_and_index_reaches_indexed() -> None:
    settings = Settings(env="test", embedding_dim=8, qdrant_collection="test_worker_indexed")
    db = DatabaseManager(settings)
    if not await db.check_connection():
        await db.dispose()
        pytest.skip("PostgreSQL container not running")

    store = QdrantVectorStore(settings, client=QdrantClient(":memory:"))
    await store.ensure_collection()

    try:
        async with db.engine.begin() as conn:
            await conn.execute(
                text(
                    "TRUNCATE chat_messages, chat_sessions, ingestion_job_events, "
                    "ingestion_jobs, documents, knowledge_bases, users CASCADE"
                )
            )

        md_bytes = (
            b"# AWS Architecture\n\nAmazon SQS FIFO guarantees single-worker processing "
            b"per document via MessageGroupId.\n"
        )
        async with db.session_factory() as session:
            user = await UserRepository(session).create(
                email="indexer@test.io", password_hash="hash", role=UserRole.USER
            )
            kb = await KnowledgeBaseRepository(session).create(
                owner_id=user.id,
                name="AWS KB",
                description=None,
                embedding_model=settings.embedding_model,
                chunk_method=ChunkMethod.GENERAL,
                chunk_max_tokens=448,
                retrieval_candidates=30,
                retrieval_top_k=6,
                score_threshold=0.35,
            )
            doc_id = uuid.uuid4()
            s3_key = f"kb/{kb.id}/doc/{doc_id}/original/aws.md"
            doc = await DocumentRepository(session).create(
                doc_id=doc_id,
                knowledge_base_id=kb.id,
                uploaded_by=user.id,
                filename="aws.md",
                mime_type="text/markdown",
                size_bytes=len(md_bytes),
                sha256="b" * 64,
                s3_original_key=s3_key,
                status=DocumentStatus.QUEUED,
            )
            job = await IngestionJobRepository(session).create(
                document_id=doc.id, attempt=1, trigger=JobTrigger.UPLOAD
            )
            await session.commit()

        class _MemS3:
            bucket = "test-bucket"

            async def download_to_file(self, _key: str, dest: Path) -> Path:
                dest.write_bytes(md_bytes)
                return dest

            async def put_json(self, key: str, _payload: dict[str, Any]) -> str:
                return key

        class _MemSQS:
            deleted: list[str]

            def __init__(self) -> None:
                self.deleted = []

            async def delete_message(self, rh: str, queue_url: str | None = None) -> None:
                self.deleted.append(rh)

            async def change_message_visibility(
                self, _rh: str, _vis: int, queue_url: str | None = None
            ) -> None:
                return None

            async def send_to_dlq(self, _body: str, _gid: str, _did: str, _reason: str) -> str:
                return "dlq"

        sqs = _MemSQS()
        worker = IngestionWorker(
            settings=settings,
            db=db,
            s3=_MemS3(),  # type: ignore[arg-type]
            sqs=sqs,  # type: ignore[arg-type]
            parser=DoclingDocumentParser(enable_ocr=False, enable_table_structure=False),
            chunker=DocumentChunker(
                max_tokens=448,
                tokenizer=_FallbackWhitespaceTokenizer(max_tokens=448),
            ),
            embedder=DeterministicFakeEmbeddings(dim=8),
            indexer=DocumentIndexer(store),
        )

        msg = IngestionRequested(
            job_id=job.id,
            document_id=doc.id,
            knowledge_base_id=kb.id,
            attempt=1,
            s3_bucket="test-bucket",
            s3_key=s3_key,
        )
        await worker.process_sqs_message(
            ReceivedSQSMessage(
                message_id="m-idx-1",
                receipt_handle="rh-idx-1",
                body=msg.model_dump_json(),
                receive_count=1,
            )
        )

        assert "rh-idx-1" in sqs.deleted
        async with db.session_factory() as session:
            refreshed_doc = await DocumentRepository(session).get_by_id(doc.id)
            refreshed_job = await IngestionJobRepository(session).get_by_id(job.id)
            refreshed_kb = await KnowledgeBaseRepository(session).get_scoped(
                kb.id, user.id, is_admin=True
            )
            assert (
                refreshed_doc is not None and refreshed_job is not None and refreshed_kb is not None
            )
            assert refreshed_doc.status == DocumentStatus.INDEXED
            assert refreshed_doc.indexed_at is not None
            assert refreshed_doc.chunk_count > 0
            assert refreshed_kb.chunk_count == refreshed_doc.chunk_count
            assert refreshed_job.status == JobStatus.SUCCEEDED
            assert "embed_ms" in refreshed_job.stage_timings
            assert "index_ms" in refreshed_job.stage_timings

        chunks, total = await store.scroll_document_chunks(doc.id)
        assert total == refreshed_doc.chunk_count
        assert len(chunks) == total
    finally:
        store.close()
        await db.dispose()


@pytest.mark.asyncio
async def test_reranker_and_embedding_provider_wrapper_units() -> None:
    import numpy as np

    class _FakeCrossModel:
        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            return [0.91 if "target" in doc else 0.12 for _q, doc in pairs]

    reranker = CrossEncoderReranker(model=_FakeCrossModel())
    c1 = RetrievedChunk("1", "d1", "k1", "a.pdf", 0, "irrelevant chunk", [1], [])
    c2 = RetrievedChunk("2", "d2", "k1", "b.pdf", 0, "contains target answer", [2], [])
    ranked = await reranker.rerank("target", [c1, c2], top_k=2, score_threshold=0.35)
    assert len(ranked) == 1
    assert ranked[0].chunk_id == "2"
    assert ranked[0].rerank_score == 0.91

    class _FakeSparseOut:
        def __init__(self) -> None:
            self.indices = np.array([1, 5])
            self.values = np.array([0.8, 0.4])

    class _FakeDense:
        def __init__(self) -> None:
            self.last_prompt: str | None = None

        def encode(
            self,
            inputs: list[str] | str,
            *,
            prompt: str | None = None,
            **_kwargs: object,
        ) -> np.ndarray:
            self.last_prompt = prompt
            if isinstance(inputs, str):
                return np.array([0.5, 0.5], dtype=float)
            return np.array([[0.5, 0.5] for _ in inputs], dtype=float)

    class _FakeSparse:
        def embed(self, texts: list[str]) -> list[_FakeSparseOut]:
            return [_FakeSparseOut() for _ in texts]

        def query_embed(self, _q: str) -> list[_FakeSparseOut]:
            return [_FakeSparseOut()]

    fake_dense = _FakeDense()
    provider = HybridEmbeddingProvider(dense_encoder=fake_dense, sparse_encoder=_FakeSparse())
    d_vecs, s_vecs = provider.embed_documents(["hello"])
    assert d_vecs == [[0.5, 0.5]]
    assert fake_dense.last_prompt is None
    assert s_vecs[0].indices == [1, 5]
    qd, qs = provider.embed_query("hello")
    assert qd == [0.5, 0.5]
    assert fake_dense.last_prompt is not None
    assert "searching relevant passages" in fake_dense.last_prompt
    assert qs.values == [0.8, 0.4]
