"""Production hybrid retrieval pipeline: Qdrant dense+sparse RRF + CrossEncoder reranker."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from typing import Any

from rag.embeddings import EmbeddingProviderProtocol, SparseVectorData
from rag.reranker import RerankerProtocol
from rag.vector_store import QdrantVectorStore, RetrievedChunk


@dataclass(slots=True)
class RetrievalResult:
    """Detailed output of hybrid retrieval + reranking for chat and /retrieval-test."""

    query: str
    mode: str
    candidates_considered: int
    chunks: list[RetrievedChunk]
    retrieval_ms: float
    rerank_ms: float


def deduplicate_candidates(candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Deduplicate identical normalized chunk texts, keeping the highest RRF rank."""
    seen: set[str] = set()
    unique: list[RetrievedChunk] = []
    for candidate in candidates:
        norm = " ".join(candidate.content.split()).lower()
        if norm in seen:
            continue
        seen.add(norm)
        unique.append(candidate)
    return unique


class HybridRetriever:
    """Orchestrates query encoding, Qdrant RRF hybrid search, dedup, and cross-encoder rerank."""

    def __init__(
        self,
        vector_store: QdrantVectorStore,
        embeddings: EmbeddingProviderProtocol,
        reranker: RerankerProtocol | None = None,
    ) -> None:
        self._store = vector_store
        self._embeddings = embeddings
        self._reranker = reranker

    async def encode_query(self, query: str) -> tuple[list[float], SparseVectorData]:
        return await asyncio.to_thread(self._embeddings.embed_query, query)

    async def retrieve_candidates(
        self,
        *,
        dense_vector: list[float],
        sparse_vector: SparseVectorData,
        kb_ids: list[uuid.UUID],
        candidate_k: int = 30,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        fused = await self._store.hybrid_search(
            dense_vector=dense_vector,
            sparse_vector=sparse_vector,
            kb_ids=kb_ids,
            candidate_k=candidate_k,
            metadata_filter=metadata_filter,
        )
        return deduplicate_candidates(fused)

    async def retrieve_and_rerank(
        self,
        *,
        query: str,
        kb_ids: list[uuid.UUID],
        candidate_k: int = 30,
        top_k: int = 6,
        score_threshold: float = 0.35,
        metadata_filter: dict[str, Any] | None = None,
    ) -> RetrievalResult:
        """Full production retrieval path: encode -> Qdrant hybrid RRF -> dedup -> rerank."""
        t0 = time.perf_counter()
        dense_vec, sparse_vec = await self.encode_query(query)
        candidates = await self.retrieve_candidates(
            dense_vector=dense_vec,
            sparse_vector=sparse_vec,
            kb_ids=kb_ids,
            candidate_k=candidate_k,
            metadata_filter=metadata_filter,
        )
        retrieval_ms = round((time.perf_counter() - t0) * 1000, 2)

        t1 = time.perf_counter()
        if self._reranker is not None:
            final_chunks = await self._reranker.rerank(
                query,
                candidates,
                top_k=top_k,
                score_threshold=score_threshold,
            )
            mode = "hybrid_rrf_rerank"
        else:
            final_chunks = candidates[:top_k]
            mode = "hybrid_rrf"
        rerank_ms = round((time.perf_counter() - t1) * 1000, 2)

        return RetrievalResult(
            query=query,
            mode=mode,
            candidates_considered=len(candidates),
            chunks=final_chunks,
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
        )
