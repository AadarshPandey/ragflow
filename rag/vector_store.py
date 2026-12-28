"""LangChain QdrantVectorStore (dense + BM25 sparse RRF) + Qdrant admin/lifecycle facade."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore as LangChainQdrantVectorStore
from langchain_qdrant import RetrievalMode
from qdrant_client import QdrantClient, models

from backend.config import Settings
from rag.embeddings import HybridEmbeddings

logger = logging.getLogger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
CONTENT_PAYLOAD_KEY = "content"
METADATA_PAYLOAD_KEY = "metadata"


@dataclass(slots=True)
class RetrievedChunk:
    """Typed boundary projection of a retrieved LangChain Document for API schemas."""

    chunk_id: str
    document_id: str
    knowledge_base_id: str
    document_name: str
    chunk_index: int
    content: str
    page_numbers: list[int]
    headings: list[str]
    rrf_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    metadata: dict[str, Any] | None = None


def document_to_retrieved_chunk(doc: Document) -> RetrievedChunk:
    """Convert a LangChain Document returned by RAGVectorStore/reranker to RetrievedChunk."""
    meta = doc.metadata or {}
    raw_pages = meta.get("page_numbers")
    pages = [int(p) for p in raw_pages] if isinstance(raw_pages, list) and raw_pages else [1]
    raw_headings = meta.get("headings")
    headings = [str(h) for h in raw_headings] if isinstance(raw_headings, list) else []
    user_meta = meta.get("doc_metadata")
    return RetrievedChunk(
        chunk_id=str(meta.get("chunk_id") or meta.get("_id") or ""),
        document_id=str(meta.get("document_id", "")),
        knowledge_base_id=str(meta.get("knowledge_base_id", "")),
        document_name=str(meta.get("document_name", "unknown")),
        chunk_index=int(meta.get("chunk_index", 0)),
        content=doc.page_content,
        page_numbers=pages,
        headings=headings,
        rrf_rank=int(meta["rrf_rank"]) if meta.get("rrf_rank") is not None else None,
        rrf_score=float(meta["rrf_score"]) if meta.get("rrf_score") is not None else None,
        rerank_score=(
            float(meta["rerank_score"]) if meta.get("rerank_score") is not None else None
        ),
        metadata=dict(user_meta) if isinstance(user_meta, dict) else {},
    )


def deterministic_point_id(document_id: uuid.UUID, chunk_index: int) -> str:
    """Deterministic UUIDv5 point ID for idempotent Qdrant re-upserts."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"rag-chunk:{document_id}:{chunk_index}"))


def _build_kb_filter(
    kb_ids: list[uuid.UUID],
    metadata_filter: dict[str, Any] | None = None,
) -> models.Filter:
    """Build Qdrant filter targeting LangChain's nested metadata payload layout."""
    must: list[models.Condition] = [
        models.FieldCondition(
            key=f"{METADATA_PAYLOAD_KEY}.knowledge_base_id",
            match=models.MatchAny(any=[str(k) for k in kb_ids]),
        ),
        models.FieldCondition(
            key=f"{METADATA_PAYLOAD_KEY}.is_enabled",
            match=models.MatchValue(value=True),
        ),
    ]
    if metadata_filter:
        for key, value in metadata_filter.items():
            must.append(
                models.FieldCondition(
                    key=f"{METADATA_PAYLOAD_KEY}.doc_metadata.{key}",
                    match=models.MatchValue(value=value),
                )
            )
    return models.Filter(must=must)


def _normalize_search_docs(results: list[tuple[Document, float]]) -> list[Document]:
    """Attach canonical chunk_id, rrf_rank, and rrf_score onto retrieved LangChain Documents."""
    docs: list[Document] = []
    for idx, (doc, score) in enumerate(results, start=1):
        meta = dict(doc.metadata)
        point_id = meta.get("_id") or meta.get("chunk_id") or ""
        meta["chunk_id"] = str(point_id)
        meta["rrf_rank"] = idx
        meta["rrf_score"] = float(score)
        docs.append(Document(page_content=doc.page_content, metadata=meta))
    return docs


class RAGVectorStore:
    """Wraps langchain-qdrant QdrantVectorStore (HYBRID & DENSE) plus Qdrant admin operations."""

    def __init__(
        self,
        settings: Settings,
        *,
        embeddings: HybridEmbeddings | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self._collection = settings.qdrant_collection
        self._embedding_dim = settings.embedding_dim
        self._is_local = client is not None and not hasattr(client._client, "openapi_client")
        self._client = client or QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            timeout=30,
            check_compatibility=False,
        )
        self._embeddings: HybridEmbeddings | None = None
        self._hybrid_store: LangChainQdrantVectorStore | None = None
        self._dense_store: LangChainQdrantVectorStore | None = None
        if embeddings is not None:
            self.bind_embeddings(embeddings)

    def bind_embeddings(self, embeddings: HybridEmbeddings) -> None:
        """Attach dense + sparse LangChain encoders and initialize the hybrid Qdrant store."""
        self._embeddings = embeddings
        self._hybrid_store = LangChainQdrantVectorStore(
            client=self._client,
            collection_name=self._collection,
            embedding=embeddings.dense,
            sparse_embedding=embeddings.sparse,
            retrieval_mode=RetrievalMode.HYBRID,
            vector_name=DENSE_VECTOR_NAME,
            sparse_vector_name=SPARSE_VECTOR_NAME,
            content_payload_key=CONTENT_PAYLOAD_KEY,
            metadata_payload_key=METADATA_PAYLOAD_KEY,
            distance=models.Distance.COSINE,
            validate_embeddings=False,
            validate_collection_config=False,
        )
        # Constructed lazily on demand (only used by dense-only eval baseline)
        self._dense_store = None

    @property
    def client(self) -> QdrantClient:
        return self._client

    @property
    def hybrid_store(self) -> LangChainQdrantVectorStore:
        if self._hybrid_store is None:
            raise RuntimeError(
                "Embeddings are not bound to RAGVectorStore. Call bind_embeddings() first."
            )
        return self._hybrid_store

    @property
    def dense_store(self) -> LangChainQdrantVectorStore:
        if self._embeddings is None:
            raise RuntimeError(
                "Embeddings are not bound to RAGVectorStore. Call bind_embeddings() first."
            )
        if self._dense_store is None:
            self._dense_store = LangChainQdrantVectorStore(
                client=self._client,
                collection_name=self._collection,
                embedding=self._embeddings.dense,
                retrieval_mode=RetrievalMode.DENSE,
                vector_name=DENSE_VECTOR_NAME,
                content_payload_key=CONTENT_PAYLOAD_KEY,
                metadata_payload_key=METADATA_PAYLOAD_KEY,
                distance=models.Distance.COSINE,
                validate_embeddings=False,
                validate_collection_config=False,
            )
        return self._dense_store

    async def ensure_collection(self) -> None:
        """Create named-vector collection (dense + sparse IDF) and payload indexes idempotently."""

        def _ensure() -> None:
            if not self._client.collection_exists(self._collection):
                logger.info(
                    "Creating Qdrant collection '%s' (dense=%d Cosine, sparse=IDF)",
                    self._collection,
                    self._embedding_dim,
                )
                self._client.create_collection(
                    collection_name=self._collection,
                    vectors_config={
                        DENSE_VECTOR_NAME: models.VectorParams(
                            size=self._embedding_dim,
                            distance=models.Distance.COSINE,
                        )
                    },
                    sparse_vectors_config={
                        SPARSE_VECTOR_NAME: models.SparseVectorParams(
                            modifier=models.Modifier.IDF,
                        )
                    },
                )
            else:
                info = self._client.get_collection(self._collection)
                vectors = info.config.params.vectors
                if isinstance(vectors, dict) and DENSE_VECTOR_NAME in vectors:
                    actual_dim = vectors[DENSE_VECTOR_NAME].size
                    if actual_dim != self._embedding_dim:
                        raise RuntimeError(
                            f"Qdrant collection '{self._collection}' dense dim mismatch: "
                            f"expected {self._embedding_dim}, found {actual_dim}"
                        )

            # Create payload indexes on nested LangChain metadata keys for remote Qdrant
            if not self._is_local:
                index_specs = [
                    (f"{METADATA_PAYLOAD_KEY}.knowledge_base_id", models.PayloadSchemaType.KEYWORD),
                    (f"{METADATA_PAYLOAD_KEY}.document_id", models.PayloadSchemaType.KEYWORD),
                    (f"{METADATA_PAYLOAD_KEY}.is_enabled", models.PayloadSchemaType.BOOL),
                    (f"{METADATA_PAYLOAD_KEY}.chunk_index", models.PayloadSchemaType.INTEGER),
                ]
                for field_name, schema_type in index_specs:
                    with contextlib.suppress(Exception):
                        self._client.create_payload_index(
                            collection_name=self._collection,
                            field_name=field_name,
                            field_schema=schema_type,
                        )

        await asyncio.to_thread(_ensure)

    async def aadd_documents(
        self,
        documents: list[Document],
        *,
        ids: list[str] | None = None,
        batch_size: int = 64,
    ) -> int:
        """Embed (dense + BM25 sparse) and upsert LangChain Documents via QdrantVectorStore."""
        if not documents:
            return 0
        if ids is not None and len(ids) != len(documents):
            raise ValueError("Mismatch between documents and ids lengths.")

        added = await self.hybrid_store.aadd_documents(
            documents=documents,
            ids=ids,
            batch_size=batch_size,
            wait=True,
        )
        return len(added)

    async def delete_by_document(self, document_id: uuid.UUID) -> None:
        """Delete all vector points belonging to a single document."""

        def _delete() -> None:
            self._client.delete(
                collection_name=self._collection,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key=f"{METADATA_PAYLOAD_KEY}.document_id",
                                match=models.MatchValue(value=str(document_id)),
                            )
                        ]
                    )
                ),
                wait=True,
            )

        await asyncio.to_thread(_delete)

    async def delete_by_kb(self, kb_id: uuid.UUID) -> None:
        """Delete all vector points belonging to a knowledge base."""

        def _delete() -> None:
            self._client.delete(
                collection_name=self._collection,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key=f"{METADATA_PAYLOAD_KEY}.knowledge_base_id",
                                match=models.MatchValue(value=str(kb_id)),
                            )
                        ]
                    )
                ),
                wait=True,
            )

        await asyncio.to_thread(_delete)

    async def update_document_payload(
        self,
        document_id: uuid.UUID,
        payload_updates: dict[str, Any],
    ) -> None:
        """Update nested metadata fields (e.g. is_enabled, document_name, metadata) for a doc."""
        if not payload_updates:
            return

        # Map caller's "metadata" (user doc_metadata) to nested "doc_metadata" inside metadata
        mapped_updates: dict[str, Any] = {}
        for key, value in payload_updates.items():
            target_key = "doc_metadata" if key == "metadata" else key
            mapped_updates[target_key] = value

        def _update() -> None:
            self._client.set_payload(
                collection_name=self._collection,
                payload=mapped_updates,
                key=METADATA_PAYLOAD_KEY,
                points=models.Filter(
                    must=[
                        models.FieldCondition(
                            key=f"{METADATA_PAYLOAD_KEY}.document_id",
                            match=models.MatchValue(value=str(document_id)),
                        )
                    ]
                ),
                wait=True,
            )

        await asyncio.to_thread(_update)

    async def scroll_document_chunks(
        self,
        document_id: uuid.UUID,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return paginated chunk preview ordered by chunk_index."""

        def _scroll() -> tuple[list[dict[str, Any]], int]:
            doc_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key=f"{METADATA_PAYLOAD_KEY}.document_id",
                        match=models.MatchValue(value=str(document_id)),
                    )
                ]
            )
            all_points: list[Any] = []
            offset: Any = None
            while True:
                records, next_offset = self._client.scroll(
                    collection_name=self._collection,
                    scroll_filter=doc_filter,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                all_points.extend(records)
                if next_offset is None:
                    break
                offset = next_offset

            def _meta_of(pt: Any) -> dict[str, Any]:
                payload = pt.payload or {}
                nested = payload.get(METADATA_PAYLOAD_KEY)
                return nested if isinstance(nested, dict) else {}

            all_points.sort(key=lambda pt: int(_meta_of(pt).get("chunk_index", 0)))
            total = len(all_points)
            start = (page - 1) * page_size
            sliced = all_points[start : start + page_size]
            items = []
            for pt in sliced:
                payload = pt.payload or {}
                meta = _meta_of(pt)
                raw_pages = meta.get("page_numbers", [1])
                raw_headings = meta.get("headings", [])
                items.append(
                    {
                        "chunk_id": str(pt.id),
                        "chunk_index": int(meta.get("chunk_index", 0)),
                        "content": str(payload.get(CONTENT_PAYLOAD_KEY, "")),
                        "page_numbers": [int(p) for p in raw_pages] if raw_pages else [1],
                        "headings": [str(h) for h in raw_headings],
                        "is_enabled": bool(meta.get("is_enabled", True)),
                    }
                )
            return items, total

        return await asyncio.to_thread(_scroll)

    async def dense_search(
        self,
        *,
        query: str,
        kb_ids: list[uuid.UUID],
        top_k: int = 10,
        score_threshold: float | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[Document]:
        """Dense-only baseline retrieval via LangChain QdrantVectorStore (eval comparison)."""
        if not kb_ids:
            return []
        kb_filter = _build_kb_filter(kb_ids, metadata_filter)
        results = await self.dense_store.asimilarity_search_with_score(
            query=query,
            k=top_k,
            filter=kb_filter,
            score_threshold=score_threshold,
        )
        return _normalize_search_docs(results)

    async def hybrid_search(
        self,
        *,
        query: str,
        kb_ids: list[uuid.UUID],
        candidate_k: int = 50,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[Document]:
        """Production hybrid dense + BM25 sparse RRF search via LangChain QdrantVectorStore."""
        if not kb_ids:
            return []
        kb_filter = _build_kb_filter(kb_ids, metadata_filter)
        # Never apply cosine score_threshold to Fusion.RRF; threshold is enforced after reranking.
        results = await self.hybrid_store.asimilarity_search_with_score(
            query=query,
            k=candidate_k,
            filter=kb_filter,
        )
        return _normalize_search_docs(results)

    async def fetch_neighbor_chunks(
        self,
        *,
        kb_ids: list[uuid.UUID],
        doc_chunk_pairs: list[tuple[str, int]],
        window: int = 1,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[Document]:
        """Fetch immediate chunk_index +/- window neighbors for surviving chunks in Qdrant."""
        if not kb_ids or not doc_chunk_pairs or window <= 0:
            return []

        existing: set[tuple[str, int]] = set(doc_chunk_pairs)
        needed_by_doc: dict[str, set[int]] = {}
        for doc_id, chunk_idx in doc_chunk_pairs:
            if not doc_id:
                continue
            for delta in range(-window, window + 1):
                if delta == 0:
                    continue
                target_idx = chunk_idx + delta
                if target_idx < 0 or (doc_id, target_idx) in existing:
                    continue
                needed_by_doc.setdefault(doc_id, set()).add(target_idx)

        if not needed_by_doc:
            return []

        def _fetch() -> list[Document]:
            base_filter = _build_kb_filter(kb_ids, metadata_filter)
            must_conditions: list[models.Condition] = (
                list(base_filter.must) if isinstance(base_filter.must, list) else []
            )
            doc_filters: list[models.Condition] = []
            expected_count = 0
            for doc_id, indices in needed_by_doc.items():
                sorted_indices = sorted(indices)
                expected_count += len(sorted_indices)
                doc_filters.append(
                    models.Filter(
                        must=[
                            models.FieldCondition(
                                key=f"{METADATA_PAYLOAD_KEY}.document_id",
                                match=models.MatchValue(value=doc_id),
                            ),
                            models.FieldCondition(
                                key=f"{METADATA_PAYLOAD_KEY}.chunk_index",
                                match=models.MatchAny(any=sorted_indices),
                            ),
                        ]
                    )
                )

            must_conditions.append(models.Filter(should=doc_filters))
            combined_filter = models.Filter(must=must_conditions)
            records, _ = self._client.scroll(
                collection_name=self._collection,
                scroll_filter=combined_filter,
                limit=max(expected_count + 16, 32),
                with_payload=True,
                with_vectors=False,
            )

            neighbors: list[Document] = []
            for pt in records:
                payload = pt.payload or {}
                nested = payload.get(METADATA_PAYLOAD_KEY)
                meta = dict(nested) if isinstance(nested, dict) else {}
                meta["chunk_id"] = str(pt.id)
                meta["is_neighbor"] = True
                content = str(payload.get(CONTENT_PAYLOAD_KEY, ""))
                if content.strip():
                    neighbors.append(Document(page_content=content, metadata=meta))
            return neighbors

        return await asyncio.to_thread(_fetch)

    async def check_ready(self) -> bool:
        """Verify Qdrant reachability."""

        def _check() -> bool:
            self._client.get_collections()
            return True

        try:
            return await asyncio.to_thread(_check)
        except Exception:
            return False

    def close(self) -> None:
        self._client.close()
