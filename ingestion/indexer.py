"""Qdrant chunk indexer: delete-by-document + idempotent UUIDv5 LangChain Document batch upsert."""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.documents import Document

from ingestion.chunker import DocumentChunk
from rag.vector_store import RAGVectorStore, deterministic_point_id

BatchProgressCallback = Callable[[int, int], Awaitable[None]]


def chunks_to_langchain_documents(
    *,
    document_id: uuid.UUID,
    knowledge_base_id: uuid.UUID,
    document_name: str,
    is_enabled: bool,
    doc_metadata: dict[str, Any] | None,
    chunks: list[DocumentChunk],
) -> tuple[list[Document], list[str]]:
    """Convert Docling DocumentChunks into LangChain Documents and deterministic UUIDv5 IDs."""
    docs: list[Document] = []
    ids: list[str] = []
    for chunk in chunks:
        point_id = deterministic_point_id(document_id, chunk.chunk_index)
        docs.append(
            Document(
                page_content=chunk.text,
                metadata={
                    "document_id": str(document_id),
                    "knowledge_base_id": str(knowledge_base_id),
                    "chunk_index": chunk.chunk_index,
                    "page_numbers": chunk.page_numbers,
                    "headings": chunk.headings,
                    "document_name": document_name,
                    "is_enabled": is_enabled,
                    "doc_metadata": doc_metadata or {},
                },
            )
        )
        ids.append(point_id)
    return docs, ids


class DocumentIndexer:
    """Indexes document chunks via LangChain QdrantVectorStore (named dense + BM25 sparse)."""

    def __init__(self, vector_store: RAGVectorStore) -> None:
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
        batch_size: int = 32,
        on_batch_indexed: BatchProgressCallback | None = None,
    ) -> int:
        """Delete previous document points, then batch-embed and upsert LangChain Documents."""
        await self._store.delete_by_document(document_id)
        if not chunks:
            return 0

        docs, ids = chunks_to_langchain_documents(
            document_id=document_id,
            knowledge_base_id=knowledge_base_id,
            document_name=document_name,
            is_enabled=is_enabled,
            doc_metadata=doc_metadata,
            chunks=chunks,
        )

        total = len(docs)
        indexed = 0
        for start in range(0, total, batch_size):
            batch_docs = docs[start : start + batch_size]
            batch_ids = ids[start : start + batch_size]
            indexed += await self._store.aadd_documents(
                batch_docs,
                ids=batch_ids,
                batch_size=batch_size,
            )
            if on_batch_indexed is not None:
                await on_batch_indexed(min(start + batch_size, total), total)
        return indexed
