"""Retrieval evaluation metrics (Hit@k, Recall@k, MRR).

Compares Dense-Only baseline retrieval against Hybrid (dense + BM25 RRF) + Amazon Rerank 1.0
and writes parameters and metrics to local JSON reports.

Modes:
- ``--mode live``: runs real BAAI/bge-small-en-v1.5 + Qdrant/bm25 + Amazon Bedrock Rerank 1.0
  (``amazon.rerank-v1:0`` in ``us-west-2``) to produce publishable retrieval metrics.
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
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.callbacks import Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import SparseEmbeddings, SparseVector
from qdrant_client import QdrantClient

from backend.config import Settings, get_settings
from ingestion.chunker import DocumentChunk
from ingestion.indexer import DocumentIndexer
from rag.embeddings import HybridEmbeddings, build_embeddings
from rag.reranker import BedrockDocumentReranker
from rag.retriever import HybridRerankRetriever
from rag.vector_store import RAGVectorStore, RetrievedChunk, document_to_retrieved_chunk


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
    ks: tuple[int, ...] = (3, 5),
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


def _eval_tokens(text: str) -> list[str]:
    return [t.strip(".,!?;:()\"'`>").lower() for t in text.split() if len(t.strip(".,!?;:()")) > 2]


class _OfflineDenseEmbeddings(Embeddings):
    """Synthetic deterministic dense encoder for --mode offline CI smoke tests."""

    def __init__(self, dim: int = 32) -> None:
        self._dim = dim

    def _encode(self, text: str) -> list[float]:
        # Coarser semantic hash (intentionally weaker on rare IDs than exact sparse BM25!)
        vec = [0.0] * self._dim
        for tok in _eval_tokens(text):
            if any(ch.isdigit() for ch in tok):
                # Dense models struggle with opaque error codes / expense codes
                continue
            bucket = sum(ord(c) for c in tok[:5]) % self._dim
            vec[bucket] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


class _OfflineSparseEmbeddings(SparseEmbeddings):
    """Synthetic deterministic sparse encoder for --mode offline CI smoke tests."""

    def _encode(self, text: str) -> SparseVector:
        counts: dict[int, float] = {}
        for tok in _eval_tokens(text):
            idx = abs(hash(tok)) % 50000
            counts[idx] = counts.get(idx, 0.0) + 1.0
        indices = sorted(counts.keys())
        return SparseVector(indices=indices, values=[counts[i] for i in indices])

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> SparseVector:
        return self._encode(text)


_OFFLINE_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "are",
        "was",
        "were",
        "with",
        "from",
        "that",
        "this",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "how",
        "does",
        "into",
        "can",
        "not",
        "has",
        "have",
        "had",
        "your",
        "our",
    }
)


class _OfflineLexicalReranker(BaseDocumentCompressor):
    """Synthetic lexical BaseDocumentCompressor for --mode offline CI smoke tests."""

    top_n: int = 5
    score_threshold: float = 0.05

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> Sequence[Document]:
        del callbacks
        q_terms = {
            cleaned
            for t in query.split()
            if len(cleaned := t.strip(".,!?;:()\"'`").lower()) > 2
            and cleaned not in _OFFLINE_STOPWORDS
        }
        scored: list[Document] = []
        for cand in documents:
            c_terms = {
                cleaned
                for t in cand.page_content.split()
                if len(cleaned := t.strip(".,!?;:()\"'`").lower()) > 2
                and cleaned not in _OFFLINE_STOPWORDS
            }
            overlap = len(q_terms & c_terms)
            precision = overlap / max(len(q_terms), 1)
            # Strong exact-ID / code bonus mimicking reranker relevance scoring
            exact_code_bonus = (
                0.25
                if any(any(ch.isdigit() for ch in t) and t in c_terms for t in q_terms)
                else 0.0
            )
            score = min(0.99, round(precision * 0.85 + exact_code_bonus, 4))
            if score >= self.score_threshold:
                meta = dict(cand.metadata)
                meta["rerank_score"] = score
                scored.append(Document(page_content=cand.page_content, metadata=meta))
        scored.sort(key=lambda d: float(d.metadata.get("rerank_score", 0.0)), reverse=True)
        return scored[: self.top_n]


async def run_retrieval_benchmark(
    *,
    golden_path: Path,
    settings: Settings,
    mode: str = "offline",
    output_dir: Path | None = None,
    live_delay_s: float = 0.75,
) -> dict[str, Any]:
    """Run Dense-Only baseline vs Hybrid+Rerank benchmark and optionally save JSON."""
    examples = load_golden_set(golden_path)

    embeddings: HybridEmbeddings
    reranker: BaseDocumentCompressor
    if mode == "live":
        embeddings = build_embeddings(settings)
        reranker = BedrockDocumentReranker.from_settings(settings)
        eval_dim = settings.embedding_dim
    else:
        embeddings = HybridEmbeddings(
            dense=_OfflineDenseEmbeddings(dim=32),
            sparse=_OfflineSparseEmbeddings(),
        )
        reranker = _OfflineLexicalReranker()
        eval_dim = 32

    eval_settings = Settings(
        env="test",
        embedding_dim=eval_dim,
        qdrant_collection="eval_benchmark_collection",
        s3_bucket=settings.s3_bucket,
        aws_region=settings.aws_region,
    )
    store = RAGVectorStore(
        eval_settings,
        embeddings=embeddings,
        client=QdrantClient(":memory:"),
    )
    await store.ensure_collection()
    indexer = DocumentIndexer(store)
    kb_id = uuid.uuid4()

    for doc_name, chunks in _build_eval_corpus():
        await indexer.index_document_chunks(
            document_id=uuid.uuid4(),
            knowledge_base_id=kb_id,
            document_name=doc_name,
            is_enabled=True,
            doc_metadata={},
            chunks=chunks,
        )

    retriever = HybridRerankRetriever(
        vector_store=store,
        reranker=reranker,
        candidate_k=settings.retrieval_candidates,
        top_k=settings.retrieval_top_k,
        score_threshold=settings.score_threshold,
    )
    eval_top_k = settings.retrieval_top_k

    # --- Run 1: Dense-Only Baseline ---
    t_dense = time.perf_counter()
    dense_results: list[tuple[GoldenExample, list[RetrievedChunk]]] = []
    for ex in examples:
        docs = await store.dense_search(
            query=ex.query,
            kb_ids=[kb_id],
            top_k=eval_top_k,
            score_threshold=0.50,
        )
        dense_results.append((ex, [document_to_retrieved_chunk(d) for d in docs]))
    dense_metrics = compute_retrieval_metrics(dense_results)
    dense_metrics["avg_latency_ms"] = round(
        ((time.perf_counter() - t_dense) * 1000) / max(len(examples), 1), 2
    )

    # --- Run 2: Hybrid RRF (top 50) + Amazon Bedrock Rerank 1.0 (best 5) ---
    # Fetch unfiltered top-k rerank scores once, then apply threshold locally so we can
    # evaluate both settings.score_threshold and a calibration sweep (0.05 / 0.20 / 0.35 / 0.50)
    # without multiplying Bedrock API calls.
    t_hyb = time.perf_counter()
    raw_hybrid_results: list[tuple[GoldenExample, list[RetrievedChunk]]] = []
    for idx, ex in enumerate(examples):
        if mode == "live" and idx > 0 and live_delay_s > 0:
            await asyncio.sleep(live_delay_s)
        res = await retriever.retrieve_and_rerank(
            query=ex.query,
            kb_ids=[kb_id],
            candidate_k=settings.retrieval_candidates,
            top_k=eval_top_k,
            score_threshold=0.0,
        )
        raw_hybrid_results.append((ex, res.chunks))
        if mode == "live":
            top_score = res.chunks[0].rerank_score if res.chunks else None
            print(
                f"[{idx + 1}/{len(examples)}] {ex.query_id} ({ex.query_type}): "
                f"top1_rerank={top_score} ({res.rerank_ms} ms)",
                file=sys.stderr,
                flush=True,
            )

    def _filter_by_threshold(
        threshold: float,
    ) -> list[tuple[GoldenExample, list[RetrievedChunk]]]:
        return [
            (ex, [c for c in chunks if (c.rerank_score or 0.0) >= threshold])
            for ex, chunks in raw_hybrid_results
        ]

    hybrid_results = _filter_by_threshold(settings.score_threshold)
    hybrid_metrics = compute_retrieval_metrics(hybrid_results)
    live_sleep_ms = (
        max(len(examples) - 1, 0) * live_delay_s * 1000.0
        if mode == "live" and live_delay_s > 0
        else 0.0
    )
    hybrid_metrics["avg_latency_ms"] = round(
        max(((time.perf_counter() - t_hyb) * 1000) - live_sleep_ms, 0.0) / max(len(examples), 1),
        2,
    )
    sweep_thresholds = sorted({0.05, 0.20, 0.35, 0.50, round(settings.score_threshold, 2)})
    threshold_sweep = {
        f"{th:.2f}": compute_retrieval_metrics(_filter_by_threshold(th)) for th in sweep_thresholds
    }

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
            "top_k": eval_top_k,
        },
        "dense_only": dense_metrics,
        "hybrid_rrf_rerank": hybrid_metrics,
        "threshold_sweep": threshold_sweep,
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
    parser.add_argument(
        "--live-delay-s",
        type=float,
        default=0.75,
        help="Delay in seconds between live Bedrock Rerank queries to respect account TPS limits",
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
            live_delay_s=args.live_delay_s,
        )
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
