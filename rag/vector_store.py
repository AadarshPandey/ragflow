"""Qdrant vector store with named dense + sparse(IDF) vectors, RRF fusion, and payload indexes."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient, models

from backend.config import Settings
from rag.embeddings import SparseVectorData

logger = logging.getLogger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


@dataclass(slots=True)
class RetrievedChunk:
    """Candidate chunk returned by Qdrant retrieval and enriched by reranking."""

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


def deterministic_point_id(document_id: uuid.UUID, chunk_index: int) -> str:
    """Deterministic UUIDv5 point ID for idempotent Qdrant re-upserts."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"rag-chunk:{document_id}:{chunk_index}"))


def _build_kb_filter(
    kb_ids: list[uuid.UUID],
    metadata_filter: dict[str, Any] | None = None,
) -> models.Filter:
    must: list[models.Condition] = [
        models.FieldCondition(
            key="knowledge_base_id",
            match=models.MatchAny(any=[str(k) for k in kb_ids]),
        ),
        models.FieldCondition(
            key="is_enabled",
            match=models.MatchValue(value=True),
        ),
    ]
    if metadata_filter:
        for key, value in metadata_filter.items():
            must.append(
                models.FieldCondition(
                    key=f"metadata.{key}",
                    match=models.MatchValue(value=value),
                )
            )
    return models.Filter(must=must)


def _point_to_retrieved_chunk(point: Any, rank: int | None = None) -> RetrievedChunk:
    payload = point.payload or {}
    return RetrievedChunk(
        chunk_id=str(point.id),
        document_id=str(payload.get("document_id", "")),
        knowledge_base_id=str(payload.get("knowledge_base_id", "")),
        document_name=str(payload.get("document_name", "unknown")),
        chunk_index=int(payload.get("chunk_index", 0)),
        content=str(payload.get("content", "")),
        page_numbers=[int(p) for p in payload.get("page_numbers", [1])],
        headings=[str(h) for h in payload.get("headings", [])],
        rrf_rank=rank,
        rrf_score=float(point.score) if getattr(point, "score", None) is not None else None,
        metadata=payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {},
    )


class QdrantVectorStore:
    """Async-friendly wrapper over qdrant-client managing named dense+sparse collections."""

    def __init__(
        self,
        settings: Settings,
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

    @property
    def client(self) -> QdrantClient:
        return self._client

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

            # Create payload indexes for filtered search performance on remote Qdrant
            if not self._is_local:
                index_specs = [
                    ("knowledge_base_id", models.PayloadSchemaType.KEYWORD),
                    ("document_id", models.PayloadSchemaType.KEYWORD),
                    ("is_enabled", models.PayloadSchemaType.BOOL),
                ]
                for field_name, schema_type in index_specs:
                    with contextlib.suppress(Exception):
                        self._client.create_payload_index(
                            collection_name=self._collection,
                            field_name=field_name,
                            field_schema=schema_type,
                        )

        await asyncio.to_thread(_ensure)

    async def upsert_points(
        self,
        points: list[models.PointStruct],
        batch_size: int = 100,
    ) -> int:
        """Upsert points in batches with wait=True."""
        if not points:
            return 0

        def _upsert() -> int:
            for i in range(0, len(points), batch_size):
                batch = points[i : i + batch_size]
                self._client.upsert(
                    collection_name=self._collection,
                    points=batch,
                    wait=True,
                )
            return len(points)

        return await asyncio.to_thread(_upsert)

    async def delete_by_document(self, document_id: uuid.UUID) -> None:
        """Delete all vector points belonging to a single document."""

        def _delete() -> None:
            self._client.delete(
                collection_name=self._collection,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="document_id",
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
                                key="knowledge_base_id",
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
        """Update payload fields (e.g. is_enabled, metadata, document_name) for a document."""
        if not payload_updates:
            return

        def _update() -> None:
            self._client.set_payload(
                collection_name=self._collection,
                payload=payload_updates,
                points=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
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
                        key="document_id",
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

            all_points.sort(key=lambda pt: int((pt.payload or {}).get("chunk_index", 0)))
            total = len(all_points)
            start = (page - 1) * page_size
            sliced = all_points[start : start + page_size]
            items = [
                {
                    "chunk_id": str(pt.id),
                    "chunk_index": int((pt.payload or {}).get("chunk_index", 0)),
                    "content": str((pt.payload or {}).get("content", "")),
                    "page_numbers": [int(p) for p in (pt.payload or {}).get("page_numbers", [1])],
                    "headings": [str(h) for h in (pt.payload or {}).get("headings", [])],
                    "is_enabled": bool((pt.payload or {}).get("is_enabled", True)),
                }
                for pt in sliced
            ]
            return items, total

        return await asyncio.to_thread(_scroll)

    async def dense_search(
        self,
        *,
        dense_vector: list[float],
        kb_ids: list[uuid.UUID],
        top_k: int = 6,
        score_threshold: float | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Dense-only baseline retrieval on named vector 'dense' (for eval comparison)."""
        if not kb_ids:
            return []
        kb_filter = _build_kb_filter(kb_ids, metadata_filter)

        def _query() -> list[RetrievedChunk]:
            res = self._client.query_points(
                collection_name=self._collection,
                query=dense_vector,
                using=DENSE_VECTOR_NAME,
                query_filter=kb_filter,
                limit=top_k,
                score_threshold=score_threshold,
                with_payload=True,
            )
            return [
                _point_to_retrieved_chunk(pt, rank=idx + 1) for idx, pt in enumerate(res.points)
            ]

        return await asyncio.to_thread(_query)

    async def hybrid_search(
        self,
        *,
        dense_vector: list[float],
        sparse_vector: SparseVectorData,
        kb_ids: list[uuid.UUID],
        candidate_k: int = 30,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Production hybrid prefetch (dense + BM25 sparse) fused with Fusion.RRF."""
        if not kb_ids:
            return []
        kb_filter = _build_kb_filter(kb_ids, metadata_filter)

        def _query() -> list[RetrievedChunk]:
            prefetches: list[models.Prefetch] = [
                models.Prefetch(
                    query=dense_vector,
                    using=DENSE_VECTOR_NAME,
                    filter=kb_filter,
                    limit=candidate_k,
                )
            ]
            if sparse_vector.indices:
                prefetches.append(
                    models.Prefetch(
                        query=models.SparseVector(
                            indices=sparse_vector.indices,
                            values=sparse_vector.values,
                        ),
                        using=SPARSE_VECTOR_NAME,
                        filter=kb_filter,
                        limit=candidate_k,
                    )
                )

            res = self._client.query_points(
                collection_name=self._collection,
                prefetch=prefetches,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=candidate_k,
                with_payload=True,
            )
            return [
                _point_to_retrieved_chunk(pt, rank=idx + 1) for idx, pt in enumerate(res.points)
            ]

        return await asyncio.to_thread(_query)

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
