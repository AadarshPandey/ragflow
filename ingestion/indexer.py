"""Qdrant chunk indexer: delete-by-document + idempotent UUIDv5 batch upsert."""

from __future__ import annotations

import uuid
from typing import Any

from qdrant_client import models

from ingestion.chunker import DocumentChunk
from rag.embeddings import SparseVectorData
from rag.vector_store import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    QdrantVectorStore,
    deterministic_point_id,
)


class DocumentIndexer:
    """Indexes document chunks into Qdrant with named dense + BM25 sparse vectors."""

    def __init__(self, vector_store: QdrantVectorStore) -> None:
        self._store = vector_store

    async def index_document_chunks(
        self,
        *,
        document_id: uuid.UUID,
        knowledge_base_id: uuid.UUID,
        document_name: str,
        is_enabled: bool,
        doc_metadata: dict[str, Any] | None,
        chunks: list[DocumentChunk],
        dense_vectors: list[list[float]],
        sparse_vectors: list[SparseVectorData],
    ) -> int:
        """Delete previous document points, then upsert fresh dense+sparse points."""
        if not (len(chunks) == len(dense_vectors) == len(sparse_vectors)):
            raise ValueError("Mismatch between chunks, dense vectors, and sparse vectors lengths.")

        await self._store.delete_by_document(document_id)

        points: list[models.PointStruct] = []
        for chunk, dense_vec, sparse_vec in zip(chunks, dense_vectors, sparse_vectors, strict=True):
            point_id = deterministic_point_id(document_id, chunk.chunk_index)
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={
                        DENSE_VECTOR_NAME: dense_vec,
                        SPARSE_VECTOR_NAME: models.SparseVector(
                            indices=sparse_vec.indices,
                            values=sparse_vec.values,
                        ),
                    },
                    payload={
                        "document_id": str(document_id),
                        "knowledge_base_id": str(knowledge_base_id),
                        "chunk_index": chunk.chunk_index,
                        "content": chunk.text,
                        "page_numbers": chunk.page_numbers,
                        "headings": chunk.headings,
                        "document_name": document_name,
                        "is_enabled": is_enabled,
                        "metadata": doc_metadata or {},
                    },
                )
            )

        return await self._store.upsert_points(points)
