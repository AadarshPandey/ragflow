"""LangChain BaseRetriever: Qdrant dense+sparse RRF hybrid search + Bedrock Rerank compression."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field

from rag.reranker import BedrockDocumentReranker
from rag.vector_store import RAGVectorStore, RetrievedChunk, document_to_retrieved_chunk


@dataclass(slots=True)
class RetrievalResult:
    """Detailed output of hybrid retrieval + reranking for chat, /retrieval-test, and eval."""

    query: str
    mode: str
    candidates_considered: int
    documents: list[Document]
    retrieval_ms: float
    rerank_ms: float

    @property
    def chunks(self) -> list[RetrievedChunk]:
        """Typed boundary projection of retrieved Documents."""
        return [document_to_retrieved_chunk(doc) for doc in self.documents]


def deduplicate_documents(documents: Sequence[Document]) -> list[Document]:
    """Deduplicate identical normalized document texts, keeping the highest RRF rank."""
    seen: set[str] = set()
    unique: list[Document] = []
    for doc in documents:
        norm = " ".join(doc.page_content.split()).lower()
        if norm in seen:
            continue
        seen.add(norm)
        unique.append(doc)
    return unique


class HybridRerankRetriever(BaseRetriever):
    """LangChain BaseRetriever combining Qdrant hybrid RRF, dedup, and Bedrock Rerank."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vector_store: RAGVectorStore
    reranker: BaseDocumentCompressor | None = None
    default_kb_ids: list[uuid.UUID] = Field(default_factory=list)
    candidate_k: int = 50
    top_k: int = 5
    score_threshold: float = 0.05
    metadata_filter: dict[str, Any] | None = None

    def _resolve_compressor(
        self,
        *,
        top_k: int,
        score_threshold: float,
    ) -> BaseDocumentCompressor | None:
        if self.reranker is None:
            return None
        if isinstance(self.reranker, BedrockDocumentReranker):
            return self.reranker.with_overrides(top_n=top_k, score_threshold=score_threshold)
        # Support any Pydantic BaseDocumentCompressor fake exposing top_n / score_threshold fields
        fields = getattr(type(self.reranker), "model_fields", {})
        updates: dict[str, Any] = {}
        if "top_n" in fields:
            updates["top_n"] = top_k
        if "score_threshold" in fields:
            updates["score_threshold"] = score_threshold
        if updates:
            return self.reranker.model_copy(update=updates)
        return self.reranker

    async def aretrieve_candidates(
        self,
        *,
        query: str,
        kb_ids: list[uuid.UUID] | None = None,
        candidate_k: int | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> tuple[list[Document], float]:
        """Stage 1: Qdrant hybrid dense+BM25 RRF search + normalized text deduplication."""
        eff_kb_ids = self.default_kb_ids if kb_ids is None else kb_ids
        eff_candidate_k = self.candidate_k if candidate_k is None else candidate_k
        eff_filter = self.metadata_filter if metadata_filter is None else metadata_filter

        t0 = time.perf_counter()
        fused = await self.vector_store.hybrid_search(
            query=query,
            kb_ids=eff_kb_ids,
            candidate_k=eff_candidate_k,
            metadata_filter=eff_filter,
        )
        candidates = deduplicate_documents(fused)
        retrieval_ms = round((time.perf_counter() - t0) * 1000, 2)
        return candidates, retrieval_ms

    async def arerank_documents(
        self,
        *,
        query: str,
        candidates: Sequence[Document],
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> tuple[list[Document], str, float]:
        """Stage 2: Compress/rerank candidate Documents via BaseDocumentCompressor."""
        eff_top_k = self.top_k if top_k is None else top_k
        eff_threshold = self.score_threshold if score_threshold is None else score_threshold

        compressor = self._resolve_compressor(top_k=eff_top_k, score_threshold=eff_threshold)
        mode = "hybrid_rrf_rerank" if compressor is not None else "hybrid_rrf"
        if not candidates:
            return [], mode, 0.0

        t1 = time.perf_counter()
        if compressor is not None:
            final_docs = list(await compressor.acompress_documents(candidates, query))
        else:
            final_docs = list(candidates[:eff_top_k])
        rerank_ms = round((time.perf_counter() - t1) * 1000, 2)
        return final_docs, mode, rerank_ms

    async def retrieve_and_rerank(
        self,
        *,
        query: str,
        kb_ids: list[uuid.UUID] | None = None,
        candidate_k: int | None = None,
        top_k: int | None = None,
        score_threshold: float | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> RetrievalResult:
        """Full production retrieval path: Qdrant hybrid RRF -> dedup -> BaseDocumentCompressor."""
        candidates, retrieval_ms = await self.aretrieve_candidates(
            query=query,
            kb_ids=kb_ids,
            candidate_k=candidate_k,
            metadata_filter=metadata_filter,
        )
        final_docs, mode, rerank_ms = await self.arerank_documents(
            query=query,
            candidates=candidates,
            top_k=top_k,
            score_threshold=score_threshold,
        )

        return RetrievalResult(
            query=query,
            mode=mode,
            candidates_considered=len(candidates),
            documents=final_docs,
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
        )

    async def _aget_relevant_documents(
        self,
        query: str,
        *,
        run_manager: AsyncCallbackManagerForRetrieverRun,
        **kwargs: Any,
    ) -> list[Document]:
        del run_manager
        result = await self.retrieve_and_rerank(
            query=query,
            kb_ids=kwargs.get("kb_ids"),
            candidate_k=kwargs.get("candidate_k"),
            top_k=kwargs.get("top_k"),
            score_threshold=kwargs.get("score_threshold"),
            metadata_filter=kwargs.get("metadata_filter"),
        )
        return result.documents

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
        **kwargs: Any,
    ) -> list[Document]:
        del run_manager
        return asyncio.run(
            self.retrieve_and_rerank(
                query=query,
                kb_ids=kwargs.get("kb_ids"),
                candidate_k=kwargs.get("candidate_k"),
                top_k=kwargs.get("top_k"),
                score_threshold=kwargs.get("score_threshold"),
                metadata_filter=kwargs.get("metadata_filter"),
            )
        ).documents
