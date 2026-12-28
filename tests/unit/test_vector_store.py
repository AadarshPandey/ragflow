"""Unit tests for LangChain embeddings, BaseDocumentCompressor reranker, Qdrant store & indexer."""

from __future__ import annotations

import hashlib
import io
import json
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from botocore.exceptions import ClientError
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import SparseEmbeddings, SparseVector
from qdrant_client import QdrantClient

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
from rag.embeddings import (
    BedrockTitanEmbeddings,
    EmbeddingUnavailableError,
    HybridEmbeddings,
    build_embeddings,
)
from rag.reranker import (
    MAX_BEDROCK_RERANK_DOCS,
    BedrockDocumentReranker,
    RerankerUnavailableError,
    build_bedrock_rerank_arn,
)
from rag.vector_store import RAGVectorStore, deterministic_point_id, document_to_retrieved_chunk
from tests.unit.conftest import truncate_all_tables

pytestmark = pytest.mark.filterwarnings(
    "error::langchain_core._api.deprecation.LangChainDeprecationWarning"
)


class DeterministicDenseEmbeddings(Embeddings):
    """Fast, deterministic LangChain dense Embeddings fake for unit/service tests."""

    def __init__(self, dim: int = 8) -> None:
        self._dim = dim

    def _dense_for(self, text_value: str) -> list[float]:
        vec = [0.0] * self._dim
        for tok in text_value.lower().split():
            bucket = int(hashlib.md5(tok.encode()).hexdigest(), 16) % self._dim
            vec[bucket] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._dense_for(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._dense_for(text)


class DeterministicSparseEmbeddings(SparseEmbeddings):
    """Fast, deterministic LangChain SparseEmbeddings fake for unit/service tests."""

    def _sparse_for(self, text_value: str) -> SparseVector:
        counts: dict[int, float] = {}
        for tok in text_value.lower().split():
            cleaned = tok.strip(".,!?;:()")
            if not cleaned:
                continue
            idx = int(hashlib.md5(cleaned.encode()).hexdigest(), 16) % 10000
            counts[idx] = counts.get(idx, 0.0) + 1.0
        indices = sorted(counts.keys())
        return SparseVector(indices=indices, values=[counts[i] for i in indices])

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [self._sparse_for(t) for t in texts]

    def embed_query(self, text: str) -> SparseVector:
        return self._sparse_for(text)


def build_deterministic_fake_embeddings(dim: int = 8) -> HybridEmbeddings:
    """Create a deterministic HybridEmbeddings bundle for tests."""
    return HybridEmbeddings(
        dense=DeterministicDenseEmbeddings(dim=dim),
        sparse=DeterministicSparseEmbeddings(),
    )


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
    embeddings = build_deterministic_fake_embeddings(dim=8)
    store = RAGVectorStore(settings, embeddings=embeddings, client=qdrant)
    await store.ensure_collection()
    assert await store.check_ready() is True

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
    count_a = await indexer.index_document_chunks(
        document_id=doc_a,
        knowledge_base_id=kb_id,
        document_name="ops_guide.pdf",
        is_enabled=True,
        doc_metadata={"department": "platform"},
        chunks=chunks_a,
    )
    assert count_a == 2

    chunks_b = [
        DocumentChunk(
            chunk_index=0,
            text="Kubernetes ingress TLS rotation guide for legacy deployments.",
            page_numbers=[1],
            headings=["Infra"],
            token_count=8,
        )
    ]
    await indexer.index_document_chunks(
        document_id=doc_b,
        knowledge_base_id=kb_id,
        document_name="legacy.pdf",
        is_enabled=True,
        doc_metadata={"department": "infra"},
        chunks=chunks_b,
    )

    # Scroll preview ordered by chunk_index
    preview, total = await store.scroll_document_chunks(doc_a, page=1, page_size=10)
    assert total == 2
    assert [c["chunk_index"] for c in preview] == [0, 1]
    assert preview[0]["is_enabled"] is True

    # Neighbor expansion fetches chunk_index +/- 1 in same KB/document while respecting boundaries
    neighbors = await store.fetch_neighbor_chunks(
        kb_ids=[kb_id],
        doc_chunk_pairs=[(str(doc_a), 0)],
        window=1,
    )
    assert len(neighbors) == 1
    assert neighbors[0].metadata["chunk_index"] == 1
    assert neighbors[0].metadata["is_neighbor"] is True
    assert "Annual paid leave" in neighbors[0].page_content

    # Hybrid RRF query ranks exact error code chunk #1 and populates Document metadata
    hits = await store.hybrid_search(
        query="ERR-9042 SQS visibility timeout",
        kb_ids=[kb_id],
        candidate_k=10,
    )
    assert len(hits) >= 1
    first_chunk = document_to_retrieved_chunk(hits[0])
    assert first_chunk.document_id == str(doc_a)
    assert "ERR-9042" in first_chunk.content
    assert first_chunk.rrf_rank == 1

    # Dense-only baseline search works for eval comparisons
    dense_hits = await store.dense_search(
        query="Kubernetes ingress TLS",
        kb_ids=[kb_id],
        top_k=5,
    )
    assert len(dense_hits) >= 1

    # Nested metadata filter narrows to department="infra"
    infra_hits = await store.hybrid_search(
        query="ERR-9042 SQS visibility timeout",
        kb_ids=[kb_id],
        candidate_k=10,
        metadata_filter={"department": "infra"},
    )
    assert len(infra_hits) >= 1
    assert all(h.metadata["document_id"] == str(doc_b) for h in infra_hits)

    # Updating user metadata maps into nested doc_metadata without clobbering sibling keys
    await store.update_document_payload(doc_b, {"metadata": {"department": "sre"}})
    sre_hits = await store.hybrid_search(
        query="Kubernetes ingress TLS",
        kb_ids=[kb_id],
        candidate_k=10,
        metadata_filter={"department": "sre"},
    )
    assert len(sre_hits) == 1
    assert sre_hits[0].metadata["document_name"] == "legacy.pdf"

    # Disabling doc_a hides it from retrieval without deleting points or sibling metadata
    await store.update_document_payload(doc_a, {"is_enabled": False})
    after_disable = await store.hybrid_search(
        query="ERR-9042 SQS visibility timeout",
        kb_ids=[kb_id],
        candidate_k=10,
    )
    assert all(h.metadata["document_id"] != str(doc_a) for h in after_disable)

    # Deleting doc_a removes its points
    await store.delete_by_document(doc_a)
    preview_after_del, total_after_del = await store.scroll_document_chunks(doc_a)
    assert total_after_del == 0
    assert preview_after_del == []

    # Deleting KB removes remaining points
    await store.delete_by_kb(kb_id)
    preview_b, total_b = await store.scroll_document_chunks(doc_b)
    assert total_b == 0
    assert preview_b == []
    store.close()


@pytest.mark.asyncio
async def test_worker_full_parse_chunk_embed_and_index_reaches_indexed() -> None:
    settings = Settings(env="test", embedding_dim=8, qdrant_collection="test_worker_indexed")
    db = DatabaseManager(settings)
    if not await db.check_connection():
        await db.dispose()
        pytest.skip("PostgreSQL container not running")

    embeddings = build_deterministic_fake_embeddings(dim=8)
    store = RAGVectorStore(settings, embeddings=embeddings, client=QdrantClient(":memory:"))
    await store.ensure_collection()

    try:
        await truncate_all_tables(db)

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
                retrieval_candidates=50,
                retrieval_top_k=5,
                score_threshold=0.05,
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
            assert "index_ms" in refreshed_job.stage_timings

        chunks, total = await store.scroll_document_chunks(doc.id)
        assert total == refreshed_doc.chunk_count
        assert len(chunks) == total
    finally:
        store.close()
        await db.dispose()


@pytest.mark.asyncio
async def test_reranker_compressor_and_embeddings_factory_units() -> None:
    class _FakeBedrockAgentRuntime:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self.error: Exception | None = None

        def rerank(self, **kwargs: Any) -> dict[str, Any]:
            self.calls.append(kwargs)
            if self.error is not None:
                raise self.error
            sources = kwargs["sources"]
            top_n = kwargs["rerankingConfiguration"]["bedrockRerankingConfiguration"][
                "numberOfResults"
            ]
            scored: list[dict[str, Any]] = []
            for idx, src in enumerate(sources):
                text_val = src["inlineDocumentSource"]["textDocument"]["text"]
                score = 0.91 if "target" in text_val else 0.01
                scored.append({"index": idx, "relevanceScore": score})
            scored.sort(key=lambda item: float(item["relevanceScore"]), reverse=True)
            return {"results": scored[:top_n]}

    assert (
        build_bedrock_rerank_arn("amazon.rerank-v1:0", "us-west-2")
        == "arn:aws:bedrock:us-west-2::foundation-model/amazon.rerank-v1:0"
    )
    assert (
        build_bedrock_rerank_arn(
            "arn:aws:bedrock:us-west-2::foundation-model/amazon.rerank-v1:0", "us-west-2"
        )
        == "arn:aws:bedrock:us-west-2::foundation-model/amazon.rerank-v1:0"
    )

    fake_client = _FakeBedrockAgentRuntime()
    settings = Settings(
        env="test",
        aws_region="us-west-2",
        reranker_model="amazon.rerank-v1:0",
        retrieval_top_k=5,
        score_threshold=0.05,
    )
    reranker = BedrockDocumentReranker.from_settings(settings, client=fake_client).with_overrides(
        top_n=2
    )
    d1 = Document(page_content="irrelevant chunk", metadata={"chunk_id": "1"})
    d2 = Document(page_content="contains target answer", metadata={"chunk_id": "2"})

    # Empty candidate list makes ZERO Bedrock Rerank calls
    assert list(await reranker.acompress_documents([], "target")) == []
    assert len(fake_client.calls) == 0

    ranked = list(await reranker.acompress_documents([d1, d2], "target"))
    assert len(ranked) == 1
    assert ranked[0].metadata["chunk_id"] == "2"
    assert ranked[0].metadata["rerank_score"] == 0.91
    assert ranked[0].metadata["relevance_score"] == 0.91
    # Original input Document metadata is not mutated
    assert "rerank_score" not in d2.metadata

    # Verify Bedrock Rerank request payload & ARN
    req = fake_client.calls[0]
    cfg = req["rerankingConfiguration"]["bedrockRerankingConfiguration"]
    assert (
        cfg["modelConfiguration"]["modelArn"]
        == "arn:aws:bedrock:us-west-2::foundation-model/amazon.rerank-v1:0"
    )
    assert cfg["numberOfResults"] == 2
    assert len(req["sources"]) == 2

    # with_overrides returns shallow copy sharing initialized BedrockRerank client
    strict = reranker.with_overrides(top_n=1, score_threshold=0.95)
    assert strict.reranker is reranker.reranker
    assert list(await strict.acompress_documents([d1, d2], "target")) == []

    # Dominant-signal floor rescues clear sub-threshold top-1 hit (>=0.0004 and >=5x top-2)
    # while flat out-of-domain noise (<=0.00002) still returns empty for no_context.
    class _SignalFloorClient:
        def __init__(self, results: list[dict[str, Any]]) -> None:
            self._results = results

        def rerank(self, **kwargs: Any) -> dict[str, Any]:
            del kwargs
            return {"results": self._results}

    signal_reranker = BedrockDocumentReranker.from_settings(
        settings,
        client=_SignalFloorClient(
            [{"index": 0, "relevanceScore": 0.0018}, {"index": 1, "relevanceScore": 0.00003}]
        ),
    ).with_overrides(top_n=5, score_threshold=0.002)
    rescued = list(await signal_reranker.acompress_documents([d1, d2], "paraphrase"))
    assert len(rescued) == 1
    assert rescued[0].metadata["rerank_score"] == 0.0018

    ood_reranker = BedrockDocumentReranker.from_settings(
        settings,
        client=_SignalFloorClient(
            [{"index": 0, "relevanceScore": 0.000013}, {"index": 1, "relevanceScore": 0.000011}]
        ),
    ).with_overrides(top_n=5, score_threshold=0.002)
    assert list(await ood_reranker.acompress_documents([d1, d2], "chocolate cake")) == []

    # Enforces single-query 100-doc cap for Amazon Bedrock Rerank pricing guard
    many_docs = [
        Document(page_content=f"chunk {i}", metadata={"chunk_id": str(i)})
        for i in range(MAX_BEDROCK_RERANK_DOCS + 5)
    ]
    await reranker.acompress_documents(many_docs, "target")
    assert len(fake_client.calls[-1]["sources"]) == MAX_BEDROCK_RERANK_DOCS

    # AccessDeniedException translates to non-retryable RerankerUnavailableError with IAM hint
    fake_client.error = ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "Not authorized"}},
        "Rerank",
    )
    with pytest.raises(RerankerUnavailableError) as denied_exc:
        await reranker.acompress_documents([d1, d2], "target")
    assert denied_exc.value.retryable is False
    assert "bedrock:Rerank" in str(denied_exc.value)
    assert "bedrock:InvokeModel" in str(denied_exc.value)

    # Verify BedrockTitanEmbeddings payload, bounded concurrency, and IAM error mapping
    class _FakeTitanRuntime:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self.error: Exception | None = None
            self.bad_dim: bool = False

        def invoke_model(self, **kwargs: Any) -> dict[str, Any]:
            self.calls.append(kwargs)
            if self.error is not None:
                raise self.error
            req_body = json.loads(kwargs["body"])
            dim = 4 if self.bad_dim else int(req_body["dimensions"])
            seed = sum(ord(ch) for ch in req_body["inputText"]) % 10
            vec = [0.0] * dim
            vec[seed % dim] = 1.0
            return {"body": io.BytesIO(json.dumps({"embedding": vec}).encode("utf-8"))}

    fake_titan = _FakeTitanRuntime()
    titan_settings = Settings(
        _env_file=None,
        env="test",
        aws_region="us-west-2",
        embedding_model="amazon.titan-embed-text-v2:0",
        embedding_dim=512,
        embedding_max_concurrency=2,
    )
    titan = BedrockTitanEmbeddings.from_settings(titan_settings, client=fake_titan)
    q_vec = titan.embed_query("hello titan")
    assert len(q_vec) == 512
    sent_payload = json.loads(fake_titan.calls[0]["body"])
    assert fake_titan.calls[0]["modelId"] == "amazon.titan-embed-text-v2:0"
    assert sent_payload == {"inputText": "hello titan", "dimensions": 512, "normalize": True}

    # Sync + async multi-document embedding preserve exact order under bounded concurrency
    sync_vecs = titan.embed_documents(["alpha", "beta", "gamma"])
    async_vecs = await titan.aembed_documents(["alpha", "beta", "gamma"])
    assert len(sync_vecs) == 3 and len(async_vecs) == 3
    assert sync_vecs == async_vecs

    # Dimension mismatch raises non-retryable EmbeddingUnavailableError
    fake_titan.bad_dim = True
    with pytest.raises(EmbeddingUnavailableError) as dim_exc:
        titan.embed_query("mismatch")
    assert dim_exc.value.retryable is False
    fake_titan.bad_dim = False

    # AccessDeniedException translates to non-retryable EmbeddingUnavailableError with IAM hint
    fake_titan.error = ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "Not authorized"}},
        "InvokeModel",
    )
    with pytest.raises(EmbeddingUnavailableError) as embed_denied:
        titan.embed_query("blocked")
    assert embed_denied.value.retryable is False
    assert "bedrock:InvokeModel" in str(embed_denied.value)
    assert "amazon.titan-embed-text-v2:0" in str(embed_denied.value)

    # Verify build_embeddings configures BedrockTitanEmbeddings + FastEmbedSparse
    captured: dict[str, Any] = {}

    def _fake_sparse(**kwargs: Any) -> SparseEmbeddings:
        captured["sparse"] = kwargs
        return DeterministicSparseEmbeddings()

    with patch("rag.embeddings.FastEmbedSparse", side_effect=_fake_sparse):
        bundle = build_embeddings(titan_settings, bedrock_client=fake_titan)

    assert isinstance(bundle.dense, BedrockTitanEmbeddings)
    assert bundle.dense.model_id == "amazon.titan-embed-text-v2:0"
    assert bundle.dense.dimensions == 512
    assert isinstance(bundle.sparse, SparseEmbeddings)
    assert captured["sparse"]["model_name"] == titan_settings.sparse_model
