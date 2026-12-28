"""LangChain BaseRetriever: Qdrant hybrid RRF, multi-query merge, neighbor expand & rerank."""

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
    """Detailed output of hybrid retrieval + reranking for chat and /retrieval-test."""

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


def _document_dedup_key(doc: Document) -> str:
    """Stable key matching deduplicate_documents (chunk_id when present, else normalized text)."""
    chunk_id = str(doc.metadata.get("chunk_id") or doc.metadata.get("_id") or "").strip()
    if chunk_id:
        return f"id:{chunk_id}"
    return f"text:{' '.join(doc.page_content.split()).lower()}"


def deduplicate_documents(documents: Sequence[Document]) -> list[Document]:
    """Deduplicate by chunk_id and normalized document text, keeping the highest rank."""
    seen_ids: set[str] = set()
    seen_text: set[str] = set()
    unique: list[Document] = []
    for doc in documents:
        chunk_id = str(doc.metadata.get("chunk_id") or doc.metadata.get("_id") or "").strip()
        if chunk_id and chunk_id in seen_ids:
            continue
        norm = " ".join(doc.page_content.split()).lower()
        if norm in seen_text:
            continue
        if chunk_id:
            seen_ids.add(chunk_id)
        seen_text.add(norm)
        unique.append(doc)
    return unique


def interleave_document_lists(lists: Sequence[Sequence[Document]]) -> list[Document]:
    """Round-robin interleave multiple ranked candidate lists and deduplicate cleanly.

    Ensures parallel sub-queries and Hop-1/Hop-2 pools receive balanced top representation
    within Bedrock Rerank's 100-document cap.
    """
    if not lists:
        return []
    max_len = max((len(items) for items in lists), default=0)
    merged: list[Document] = []
    for idx in range(max_len):
        for items in lists:
            if idx < len(items):
                merged.append(items[idx])
    return deduplicate_documents(merged)


def _chronological_sort_key(doc: Document) -> tuple[str, int]:
    meta = doc.metadata or {}
    doc_id = str(meta.get("document_id") or meta.get("document_name") or "")
    raw_idx = meta.get("chunk_index", 0)
    try:
        chunk_idx = int(raw_idx)
    except (TypeError, ValueError):
        chunk_idx = 0
    return (doc_id, chunk_idx)


class HybridRerankRetriever(BaseRetriever):
    """LangChain BaseRetriever combining Qdrant hybrid RRF, dedup, neighbors, and Bedrock Rerank."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vector_store: RAGVectorStore
    reranker: BaseDocumentCompressor | None = None
    default_kb_ids: list[uuid.UUID] = Field(default_factory=list)
    candidate_k: int = 50
    top_k: int = 10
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
        """Stage 1: Qdrant hybrid dense+BM25 RRF search + deduplication."""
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

    async def aretrieve_multi_query_candidates(
        self,
        *,
        queries: Sequence[str],
        kb_ids: list[uuid.UUID] | None = None,
        candidate_k: int | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> tuple[list[Document], float]:
        """Run hybrid RRF search in parallel across 1-8 sub-queries and interleave results."""
        unique_queries = [q.strip() for q in dict.fromkeys(queries) if q.strip()]
        if not unique_queries:
            return [], 0.0
        if len(unique_queries) == 1:
            return await self.aretrieve_candidates(
                query=unique_queries[0],
                kb_ids=kb_ids,
                candidate_k=candidate_k,
                metadata_filter=metadata_filter,
            )

        t0 = time.perf_counter()
        branch_results = await asyncio.gather(
            *(
                self.aretrieve_candidates(
                    query=q,
                    kb_ids=kb_ids,
                    candidate_k=candidate_k,
                    metadata_filter=metadata_filter,
                )
                for q in unique_queries
            )
        )
        # Track each sub-query's rank-1 Qdrant hybrid hit so single-rerank bundles can preserve
        # per-question coverage without firing extra Bedrock Rerank calls.
        top1_queries_by_key: dict[str, list[int]] = {}
        branch_doc_lists: list[list[Document]] = []
        for q_idx, (docs, _ms) in enumerate(branch_results):
            branch_doc_lists.append(docs)
            if docs:
                key = _document_dedup_key(docs[0])
                top1_queries_by_key.setdefault(key, []).append(q_idx)

        merged = interleave_document_lists(branch_doc_lists)
        annotated: list[Document] = []
        for doc in merged:
            q_indices = top1_queries_by_key.get(_document_dedup_key(doc))
            if q_indices:
                meta = dict(doc.metadata)
                meta["sub_query_top1_of"] = list(q_indices)
                annotated.append(Document(page_content=doc.page_content, metadata=meta))
            else:
                annotated.append(doc)
        retrieval_ms = round((time.perf_counter() - t0) * 1000, 2)
        return annotated, retrieval_ms

    async def aretrieve_aggregation(
        self,
        *,
        queries: Sequence[str],
        kb_ids: list[uuid.UUID] | None = None,
        limit: int = 25,
        metadata_filter: dict[str, Any] | None = None,
    ) -> tuple[list[Document], float]:
        """Broad hybrid sweep sorted chronologically by (document_id, chunk_index) for T08."""
        eff_k = max(limit, self.candidate_k)
        candidates, retrieval_ms = await self.aretrieve_multi_query_candidates(
            queries=queries,
            kb_ids=kb_ids,
            candidate_k=eff_k,
            metadata_filter=metadata_filter,
        )
        selected = candidates[:limit]
        selected.sort(key=_chronological_sort_key)
        return selected, retrieval_ms

    async def aexpand_neighbors(
        self,
        *,
        documents: Sequence[Document],
        kb_ids: list[uuid.UUID] | None = None,
        window: int = 1,
        max_seed_docs: int = 6,
        metadata_filter: dict[str, Any] | None = None,
    ) -> tuple[list[Document], float]:
        """Attach chunk_index +/- window neighbors from Qdrant without displacing primary hits."""
        if window <= 0 or not documents:
            return list(documents), 0.0

        eff_kb_ids = self.default_kb_ids if kb_ids is None else kb_ids
        eff_filter = self.metadata_filter if metadata_filter is None else metadata_filter
        if not eff_kb_ids:
            return list(documents), 0.0

        t0 = time.perf_counter()
        all_pairs: list[tuple[str, int]] = []
        seed_pairs: list[tuple[str, int]] = []
        parent_scores: dict[tuple[str, int], float] = {}

        for idx, doc in enumerate(documents):
            meta = doc.metadata or {}
            doc_id = str(meta.get("document_id") or "").strip()
            raw_chunk_idx = meta.get("chunk_index")
            if not doc_id or raw_chunk_idx is None:
                continue
            try:
                chunk_idx = int(raw_chunk_idx)
            except (TypeError, ValueError):
                continue
            pair = (doc_id, chunk_idx)
            all_pairs.append(pair)
            if idx < max_seed_docs:
                seed_pairs.append(pair)
                raw_score = meta.get("rerank_score")
                score = float(raw_score) if raw_score is not None else 0.0
                parent_scores[pair] = max(parent_scores.get(pair, 0.0), score)

        if not seed_pairs:
            return list(documents), 0.0

        fetched = await self.vector_store.fetch_neighbor_chunks(
            kb_ids=eff_kb_ids,
            doc_chunk_pairs=seed_pairs,
            window=window,
            metadata_filter=eff_filter,
        )
        if not fetched:
            return list(documents), round((time.perf_counter() - t0) * 1000, 2)

        existing_pairs = set(all_pairs)
        attached: list[Document] = []
        for neighbor in fetched:
            meta = dict(neighbor.metadata or {})
            doc_id = str(meta.get("document_id") or "").strip()
            chunk_idx = int(meta.get("chunk_index", 0))
            if (doc_id, chunk_idx) in existing_pairs:
                continue
            best_parent = 0.0
            best_parent_idx: int | None = None
            for delta in range(-window, window + 1):
                candidate_idx = chunk_idx + delta
                parent_score = parent_scores.get((doc_id, candidate_idx))
                if parent_score is not None and (
                    best_parent_idx is None or parent_score > best_parent
                ):
                    best_parent = parent_score
                    best_parent_idx = candidate_idx
            meta["rerank_score"] = round(max(0.0, best_parent - 0.01), 4)
            meta["is_neighbor"] = True
            if best_parent_idx is not None:
                meta["neighbor_of_chunk_index"] = best_parent_idx
            attached.append(Document(page_content=neighbor.page_content, metadata=meta))

        attached.sort(
            key=lambda d: (
                -float(d.metadata.get("rerank_score", 0.0)),
                _chronological_sort_key(d),
            )
        )
        combined = deduplicate_documents([*documents, *attached])
        expand_ms = round((time.perf_counter() - t0) * 1000, 2)
        return combined, expand_ms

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

    async def arerank_per_query(
        self,
        *,
        queries: Sequence[str],
        candidates: Sequence[Document],
        per_query_k: int = 3,
        top_k: int | None = None,
        score_threshold: float | None = None,
        max_concurrency: int = 2,
    ) -> tuple[list[Document], str, float]:
        """Rerank candidates per sub-query with bounded concurrency and top-1 coverage guarantee."""
        eff_top_k = self.top_k if top_k is None else top_k
        eff_threshold = self.score_threshold if score_threshold is None else score_threshold
        mode = "hybrid_rrf_rerank" if self.reranker is not None else "hybrid_rrf"

        unique_queries: list[str] = []
        seen_q: set[str] = set()
        for raw_q in queries:
            q = raw_q.strip()
            if not q:
                continue
            q_key = q.lower()
            if q_key in seen_q:
                continue
            seen_q.add(q_key)
            unique_queries.append(q)
            if len(unique_queries) == 8:
                break

        if not unique_queries or not candidates:
            return [], mode, 0.0
        if self.reranker is None:
            return list(candidates[:eff_top_k]), mode, 0.0
        if len(unique_queries) == 1:
            return await self.arerank_documents(
                query=unique_queries[0],
                candidates=candidates,
                top_k=eff_top_k,
                score_threshold=eff_threshold,
            )

        semaphore = asyncio.Semaphore(max(1, max_concurrency))

        async def _rerank_one(q: str) -> tuple[list[Document], str, float]:
            async with semaphore:
                return await self.arerank_documents(
                    query=q,
                    candidates=candidates,
                    top_k=per_query_k,
                    score_threshold=eff_threshold,
                )

        t0 = time.perf_counter()
        branch_results = await asyncio.gather(*(_rerank_one(q) for q in unique_queries))
        rerank_ms = round((time.perf_counter() - t0) * 1000, 2)

        best_by_key: dict[str, Document] = {}
        matched_by_key: dict[str, list[int]] = {}
        top1_keys_in_order: list[str] = []

        for q_idx, (docs, branch_mode, _ms) in enumerate(branch_results):
            mode = branch_mode
            if docs:
                top1_key = _document_dedup_key(docs[0])
                if top1_key not in top1_keys_in_order:
                    top1_keys_in_order.append(top1_key)
            for doc in docs:
                key = _document_dedup_key(doc)
                score = float(doc.metadata.get("rerank_score", 0.0))
                matched = matched_by_key.setdefault(key, [])
                if q_idx not in matched:
                    matched.append(q_idx)
                prev = best_by_key.get(key)
                if prev is None or score > float(prev.metadata.get("rerank_score", 0.0)):
                    best_by_key[key] = doc

        merged_by_key: dict[str, Document] = {}
        for key, doc in best_by_key.items():
            meta = dict(doc.metadata)
            meta["matched_queries"] = list(matched_by_key[key])
            merged_by_key[key] = Document(page_content=doc.page_content, metadata=meta)

        # Coverage guarantee: reserve top-1 surviving doc per query first, then fill by max score.
        selected_keys: list[str] = []
        selected_set: set[str] = set()
        for key in top1_keys_in_order:
            if len(selected_keys) >= eff_top_k:
                break
            if key not in selected_set:
                selected_keys.append(key)
                selected_set.add(key)

        remaining_keys = sorted(
            (k for k in merged_by_key if k not in selected_set),
            key=lambda k: float(merged_by_key[k].metadata.get("rerank_score", 0.0)),
            reverse=True,
        )
        for key in remaining_keys:
            if len(selected_keys) >= eff_top_k:
                break
            selected_keys.append(key)
            selected_set.add(key)

        final_docs = [merged_by_key[k] for k in selected_keys]
        final_docs.sort(key=lambda d: float(d.metadata.get("rerank_score", 0.0)), reverse=True)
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
