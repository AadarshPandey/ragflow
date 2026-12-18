"""Retrieval evaluation metrics (Hit@k, Recall@k, MRR).

Compares Dense-Only baseline retrieval against Hybrid (dense + BM25 RRF) + Cross-Encoder reranker
and writes parameters and metrics to local JSON reports.

Modes:
- ``--mode live``: runs real BAAI/bge-small-en-v1.5 + Qdrant/bm25 + BAAI/bge-reranker-base
  models to produce publishable retrieval metrics.
- ``--mode offline``: deterministic synthetic CI smoke test verifying pipeline wiring and
  metric calculations without model downloads (NOT real model accuracy/lift).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from backend.config import Settings, get_settings
from ingestion.chunker import DocumentChunk
from ingestion.indexer import DocumentIndexer
from rag.embeddings import EmbeddingProviderProtocol, HybridEmbeddingProvider
from rag.reranker import CrossEncoderReranker, RerankerProtocol
from rag.retriever import HybridRetriever
from rag.vector_store import QdrantVectorStore, RetrievedChunk


@dataclass(frozen=True, slots=True)
class GoldenExample:
    query_id: str
    query: str
    query_type: str  # "semantic" | "exact_term" | "unanswerable"
    expected_document: str
    expected_pages: list[int]
    reference_answer: str


def load_golden_set(path: Path) -> list[GoldenExample]:
    examples: list[GoldenExample] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        item = json.loads(raw)
        examples.append(
            GoldenExample(
                query_id=str(item["query_id"]),
                query=str(item["query"]),
                query_type=str(item.get("query_type", "semantic")),
                expected_document=str(item["expected_document"]),
                expected_pages=[int(p) for p in item.get("expected_pages", [])],
                reference_answer=str(item.get("reference_answer", "")),
            )
        )
    return examples


def is_chunk_relevant(chunk: RetrievedChunk, example: GoldenExample) -> bool:
    """Return True if chunk comes from expected_document and intersects expected_pages."""
    if chunk.document_name != example.expected_document:
        return False
    if not example.expected_pages:
        return True
    return bool(set(chunk.page_numbers) & set(example.expected_pages))


def compute_retrieval_metrics(
    per_query_results: list[tuple[GoldenExample, list[RetrievedChunk]]],
    ks: tuple[int, ...] = (3, 6, 10),
) -> dict[str, float]:
    """Compute Hit@k, Recall@k, MRR, and unanswerable empty-rejection accuracy."""
    answerable = [(ex, res) for ex, res in per_query_results if ex.query_type != "unanswerable"]
    unanswerable = [(ex, res) for ex, res in per_query_results if ex.query_type == "unanswerable"]

    metrics: dict[str, float] = {}
    if not answerable:
        return metrics

    for k in ks:
        hits = 0
        recalls: list[float] = []
        rr_scores: list[float] = []

        for example, chunks in answerable:
            top = chunks[:k]
            relevant_ranks = [
                rank for rank, ch in enumerate(top, start=1) if is_chunk_relevant(ch, example)
            ]
            if relevant_ranks:
                hits += 1
                rr_scores.append(1.0 / relevant_ranks[0])
            else:
                rr_scores.append(0.0)

            expected_pages = set(example.expected_pages)
            if expected_pages:
                found_pages: set[int] = set()
                for ch in top:
                    if ch.document_name == example.expected_document:
                        found_pages.update(ch.page_numbers)
                recalls.append(len(found_pages & expected_pages) / len(expected_pages))
            else:
                recalls.append(1.0 if relevant_ranks else 0.0)

        n = len(answerable)
        metrics[f"hit_at_{k}"] = round(hits / n, 4)
        metrics[f"recall_at_{k}"] = round(sum(recalls) / n, 4)
        metrics[f"mrr_at_{k}"] = round(sum(rr_scores) / n, 4)

    if unanswerable:
        correct_rejections = sum(1 for _ex, chunks in unanswerable if len(chunks) == 0)
        metrics["unanswerable_rejection_rate"] = round(correct_rejections / len(unanswerable), 4)

    return metrics


def _build_eval_corpus() -> list[tuple[str, list[DocumentChunk]]]:
    """Structured multi-document evaluation corpus aligned with eval/golden.jsonl."""
    return [
        (
            "employee_handbook.pdf",
            [
                DocumentChunk(
                    chunk_index=0,
                    text=(
                        "Leave Policy > Annual Leave: Full-time employees accrue 20 days of paid "
                        "annual leave per calendar year, with up to 5 unused days carried over."
                    ),
                    page_numbers=[4],
                    headings=["Leave Policy", "Annual Leave"],
                    token_count=30,
                ),
                DocumentChunk(
                    chunk_index=1,
                    text=(
                        "Leave Policy > Parental Leave: Primary caregivers receive 16 weeks of "
                        "fully paid parental leave; secondary caregivers receive 8 weeks."
                    ),
                    page_numbers=[6],
                    headings=["Leave Policy", "Parental Leave"],
                    token_count=26,
                ),
                DocumentChunk(
                    chunk_index=2,
                    text=(
                        "Expenses > Travel Reimbursement: Meals during client travel are "
                        "reimbursed up to $75 per day using expense code TRV-204."
                    ),
                    page_numbers=[11],
                    headings=["Expenses", "Travel Reimbursement"],
                    token_count=24,
                ),
                DocumentChunk(
                    chunk_index=3,
                    text=(
                        "Security > Password Policy: All corporate accounts require hardware MFA "
                        "and passwords stored with Argon2id hashing."
                    ),
                    page_numbers=[15],
                    headings=["Security", "Password Policy"],
                    token_count=22,
                ),
                DocumentChunk(
                    chunk_index=4,
                    text=(
                        "Remote Work > Core Hours: Distributed teams maintain overlapping core "
                        "collaboration hours between 10:00 and 15:00 UTC."
                    ),
                    page_numbers=[18],
                    headings=["Remote Work", "Core Hours"],
                    token_count=22,
                ),
            ],
        ),
        (
            "platform_runbook.pdf",
            [
                DocumentChunk(
                    chunk_index=0,
                    text=(
                        "SQS Ingestion > Error ERR-9042: Indicates SQS visibility timeout expired "
                        "during Docling PDF conversion. Ensure the 45-second visibility extender "
                        "heartbeat is healthy."
                    ),
                    page_numbers=[3],
                    headings=["SQS Ingestion", "Error ERR-9042"],
                    token_count=30,
                ),
                DocumentChunk(
                    chunk_index=1,
                    text=(
                        "SQS Ingestion > DLQ Redrive: Messages exceeding maxReceiveCount=3 are "
                        "routed automatically to rag-ingestion-dlq.fifo with 14-day retention."
                    ),
                    page_numbers=[5],
                    headings=["SQS Ingestion", "DLQ Redrive"],
                    token_count=24,
                ),
                DocumentChunk(
                    chunk_index=2,
                    text=(
                        "Qdrant Operations > Snapshot Backup: Daily snapshots of collection "
                        "chunks_bge_small_v15 are uploaded to Amazon S3 bucket prefix "
                        "qdrant-snapshots/."
                    ),
                    page_numbers=[8],
                    headings=["Qdrant Operations", "Snapshot Backup"],
                    token_count=25,
                ),
                DocumentChunk(
                    chunk_index=3,
                    text=(
                        "vLLM GPU Serving > Incident INC-5510: Running Meta Llama 3.2 3B on "
                        "NVIDIA T4 (g4dn.xlarge) requires --dtype half because T4 compute "
                        "capability 7.5 does not support bf16."
                    ),
                    page_numbers=[12],
                    headings=["vLLM GPU Serving", "Incident INC-5510"],
                    token_count=34,
                ),
                DocumentChunk(
                    chunk_index=4,
                    text=(
                        "Cost Guardrails > Session Budget: Production demos run on Fargate Spot "
                        "and Spot g4dn.xlarge with a 180-minute auto-shutdown timer and an AWS "
                        "Budget cap at $1.15 USD (approx INR 100)."
                    ),
                    page_numbers=[14],
                    headings=["Cost Guardrails", "Session Budget"],
                    token_count=35,
                ),
            ],
        ),
        (
            "architecture_spec.pdf",
            [
                DocumentChunk(
                    chunk_index=0,
                    text=(
                        "Chunking Specification > HybridChunker: Chunks are bounded to 448 tokens "
                        "using the BAAI/bge-small-en-v1.5 tokenizer so query plus chunk fits "
                        "within bge-reranker-base's 512-token context limit."
                    ),
                    page_numbers=[2],
                    headings=["Chunking Specification", "HybridChunker"],
                    token_count=34,
                ),
                DocumentChunk(
                    chunk_index=1,
                    text=(
                        "Retrieval Pipeline > Hybrid RRF: Qdrant prefetches 30 dense BGE-small "
                        "candidates and 30 BM25 sparse (Modifier.IDF) candidates, fusing them "
                        "with Reciprocal Rank Fusion before reranking."
                    ),
                    page_numbers=[4],
                    headings=["Retrieval Pipeline", "Hybrid RRF"],
                    token_count=33,
                ),
                DocumentChunk(
                    chunk_index=2,
                    text=(
                        "Observability > CloudWatch & Eval Reports: Retrieval evaluation metrics "
                        "Hit@k, Recall@k, and MRR are saved to local JSON reports and "
                        "docs/eval_log.md, while runtime telemetry uses CloudWatch PutMetricData "
                        "with alarm CW-5XX-01."
                    ),
                    page_numbers=[7],
                    headings=["Observability", "CloudWatch & Eval Reports"],
                    token_count=37,
                ),
                DocumentChunk(
                    chunk_index=3,
                    text=(
                        "Database Consistency > Delete Protocol: Deleting a document marks "
                        "status=deleting in PostgreSQL, purges Qdrant points by document_id, "
                        "deletes the S3 prefix, and then deletes the PostgreSQL row."
                    ),
                    page_numbers=[9],
                    headings=["Database Consistency", "Delete Protocol"],
                    token_count=34,
                ),
                DocumentChunk(
                    chunk_index=4,
                    text=(
                        "Security > Presigned URLs: Original document downloads return HTTP 307 "
                        "Temporary Redirect to a GET-only S3 presigned URL expiring after 300 "
                        "seconds."
                    ),
                    page_numbers=[11],
                    headings=["Security", "Presigned URLs"],
                    token_count=27,
                ),
            ],
        ),
    ]


class _OfflineLexicalSemanticEncoder:
    """Synthetic deterministic encoder for --mode offline CI smoke tests (not real embeddings)."""

    def __init__(self, dim: int = 32) -> None:
        self._dim = dim

    def _tokens(self, text: str) -> list[str]:
        return [
            t.strip(".,!?;:()\"'`>").lower() for t in text.split() if len(t.strip(".,!?;:()")) > 2
        ]

    def _dense(self, text: str) -> list[float]:
        # Coarser semantic hash (intentionally weaker on rare IDs than exact sparse BM25!)
        vec = [0.0] * self._dim
        for tok in self._tokens(text):
            if any(ch.isdigit() for ch in tok):
                # Dense models struggle with opaque error codes / expense codes
                continue
            bucket = sum(ord(c) for c in tok[:5]) % self._dim
            vec[bucket] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def _sparse(self, text: str) -> Any:
        from rag.embeddings import SparseVectorData

        counts: dict[int, float] = {}
        for tok in self._tokens(text):
            idx = abs(hash(tok)) % 50000
            counts[idx] = counts.get(idx, 0.0) + 1.0
        indices = sorted(counts.keys())
        return SparseVectorData(indices=indices, values=[counts[i] for i in indices])

    def embed_documents(self, texts: list[str]) -> tuple[list[list[float]], list[Any]]:
        return [self._dense(t) for t in texts], [self._sparse(t) for t in texts]

    def embed_query(self, query: str) -> tuple[list[float], Any]:
        return self._dense(query), self._sparse(query)


class _OfflineCrossEncoder:
    """Synthetic lexical reranker for --mode offline CI smoke tests (not real cross-encoder)."""

    async def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int = 6,
        score_threshold: float = 0.35,
    ) -> list[RetrievedChunk]:
        q_terms = {t.strip(".,!?;:()\"'`").lower() for t in query.split() if len(t) > 2}
        scored: list[RetrievedChunk] = []
        for cand in candidates:
            c_terms = {t.strip(".,!?;:()\"'`").lower() for t in cand.content.split() if len(t) > 2}
            overlap = len(q_terms & c_terms)
            precision = overlap / max(len(q_terms), 1)
            # Strong exact-ID / code bonus mimicking cross-encoder token interaction
            exact_code_bonus = (
                0.25
                if any(any(ch.isdigit() for ch in t) and t in c_terms for t in q_terms)
                else 0.0
            )
            score = min(0.99, round(precision * 0.85 + exact_code_bonus, 4))
            cand.rerank_score = score
            if score >= score_threshold:
                scored.append(cand)
        scored.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
        return scored[:top_k]


async def run_retrieval_benchmark(
    *,
    golden_path: Path,
    settings: Settings,
    mode: str = "offline",
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Dense-Only baseline vs Hybrid+Rerank benchmark and optionally save JSON."""
    examples = load_golden_set(golden_path)

    embeddings: EmbeddingProviderProtocol
    reranker: RerankerProtocol
    if mode == "live":
        embeddings = HybridEmbeddingProvider.from_settings(settings)
        reranker = CrossEncoderReranker.from_settings(settings)
        eval_dim = settings.embedding_dim
    else:
        embeddings = _OfflineLexicalSemanticEncoder(dim=32)
        reranker = _OfflineCrossEncoder()
        eval_dim = 32

    eval_settings = Settings(
        env="test",
        embedding_dim=eval_dim,
        qdrant_collection="eval_benchmark_collection",
        s3_bucket=settings.s3_bucket,
        aws_region=settings.aws_region,
    )
    store = QdrantVectorStore(eval_settings, client=QdrantClient(":memory:"))
    await store.ensure_collection()
    indexer = DocumentIndexer(store)
    kb_id = uuid.uuid4()

    for doc_name, chunks in _build_eval_corpus():
        dense_vecs, sparse_vecs = embeddings.embed_documents([c.text for c in chunks])
        await indexer.index_document_chunks(
            document_id=uuid.uuid4(),
            knowledge_base_id=kb_id,
            document_name=doc_name,
            is_enabled=True,
            doc_metadata={},
            chunks=chunks,
            dense_vectors=dense_vecs,
            sparse_vectors=sparse_vecs,
        )

    retriever = HybridRetriever(store, embeddings, reranker)

    # --- Run 1: Dense-Only Baseline ---
    t_dense = time.perf_counter()
    dense_results: list[tuple[GoldenExample, list[RetrievedChunk]]] = []
    for ex in examples:
        q_dense, _ = embeddings.embed_query(ex.query)
        hits = await store.dense_search(
            dense_vector=q_dense,
            kb_ids=[kb_id],
            top_k=10,
            score_threshold=0.50,
        )
        dense_results.append((ex, hits))
    dense_metrics = compute_retrieval_metrics(dense_results)
    dense_metrics["avg_latency_ms"] = round(
        ((time.perf_counter() - t_dense) * 1000) / max(len(examples), 1), 2
    )

    # --- Run 2: Hybrid RRF + Cross-Encoder Reranker ---
    t_hyb = time.perf_counter()
    hybrid_results: list[tuple[GoldenExample, list[RetrievedChunk]]] = []
    for ex in examples:
        res = await retriever.retrieve_and_rerank(
            query=ex.query,
            kb_ids=[kb_id],
            candidate_k=settings.retrieval_candidates,
            top_k=10,
            score_threshold=settings.score_threshold,
        )
        hybrid_results.append((ex, res.chunks))
    hybrid_metrics = compute_retrieval_metrics(hybrid_results)
    hybrid_metrics["avg_latency_ms"] = round(
        ((time.perf_counter() - t_hyb) * 1000) / max(len(examples), 1), 2
    )

    store.close()
    report: dict[str, Any] = {
        "eval_mode": mode,
        "synthetic_smoke_test": mode == "offline",
        "examples_count": len(examples),
        "parameters": {
            "embedding_model": (
                settings.embedding_model if mode == "live" else "synthetic-offline-hash-32d"
            ),
            "sparse_model": settings.sparse_model if mode == "live" else "synthetic-offline-tf",
            "reranker_model": (
                settings.reranker_model if mode == "live" else "synthetic-offline-lexical"
            ),
            "retrieval_candidates": settings.retrieval_candidates,
            "score_threshold": settings.score_threshold,
            "dense_baseline_threshold": 0.50,
            "top_k": 10,
        },
        "dense_only": dense_metrics,
        "hybrid_rrf_rerank": hybrid_metrics,
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        report_path = output_dir / f"retrieval_eval_{mode}_{ts}.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        report["report_path"] = str(report_path)

    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate dense vs hybrid+rerank retrieval "
            "(--mode live for real models; --mode offline for deterministic CI smoke test)"
        )
    )
    parser.add_argument("--golden", default="eval/golden.jsonl", help="Path to golden JSONL")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument(
        "--output-dir",
        default="eval/runs",
        help="Directory to write local JSON evaluation reports (pass empty string to skip)",
    )
    args = parser.parse_args()

    settings = get_settings()
    out_dir = Path(args.output_dir) if args.output_dir else None
    report = asyncio.run(
        run_retrieval_benchmark(
            golden_path=Path(args.golden),
            settings=settings,
            mode=args.mode,
            output_dir=out_dir,
        )
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
