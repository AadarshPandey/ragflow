# Retrieval & RAG Evaluation Log

Every change to chunk size, `retrieval_candidates`, `score_threshold`, `top_k`, prompts, or models is benchmarked against `eval/golden.jsonl` (30 curated queries: 12 semantic, 14 exact-term/ID/code, and 4 unanswerable negatives) using `eval/retrieval.py`, which writes timestamped JSON reports to `eval/runs/` (git-ignored).

---

## Run 001 — Live Model Evaluation: Dense-Only Baseline vs Hybrid RRF + Cross-Encoder Reranker

- **Date:** 2026-12-09
- **Command:** `uv run python -m eval.retrieval --mode live`
- **Models:** `BAAI/bge-small-en-v1.5` (384-dim dense) + `Qdrant/bm25` (sparse with `Modifier.IDF`) + `BAAI/bge-reranker-base` (CrossEncoder, sigmoid)
- **Dataset:** `eval/golden.jsonl` over the 15-chunk multi-document fixture corpus (`26` answerable: `12` semantic + `14` exact-term/code; `4` unanswerable)
- **Config:** `chunk_max_tokens=448`, `retrieval_candidates=30`, `top_k=10`, `score_threshold=0.35` (hybrid+rerank sigmoid) vs `0.50` (dense cosine baseline)

| Pipeline | Hit@3 | Recall@3 | MRR@3 | Hit@6 | MRR@6 | Unanswerable Rejection | Avg Latency (CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense-Only Baseline (`BAAI/bge-small-en-v1.5`, cos ≥ 0.50) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.7500 | 13.20 ms |
| **Hybrid RRF + `bge-reranker-base` (sigmoid ≥ 0.35)** | **0.9615** | **0.9615** | **0.9615** | **0.9615** | **0.9615** | **1.0000** | **555.84 ms** |
| **Delta (Hybrid+Rerank − Dense-Only)** | **−0.0385** | **−0.0385** | **−0.0385** | **−0.0385** | **−0.0385** | **+0.2500** | **+542.64 ms** |

### Honest Findings
1. **Unanswerable rejection & score calibration (+25.0 pp):** `BAAI/bge-reranker-base` collapsed all 4 out-of-domain queries (`q27`–`q30`) to sigmoid scores `≤ 0.0001`, cleanly rejecting **100%** of unanswerable queries in the `no_context` branch before invoking Amazon Bedrock (`google.gemma-3-4b-it`). Dense cosine similarity (`≥ 0.50`) let 1 of 4 unanswerable queries pass (`0.7500`).
2. **Threshold sensitivity on the single miss (`q17`):** With no threshold (`score_threshold=0.0`), Hybrid RRF + `bge-reranker-base` ranked the exact right chunk **#1 for all 26/26 answerable queries** (MRR@3 = `1.0000`). The lowest answerable score was `q17` (`0.2623`, still >2,600× above the highest unanswerable score `0.0001`), which was dropped by the `0.35` threshold. Lowering `score_threshold` to `0.20` yields `1.0000` Hit@3/MRR@3 and `1.0000` unanswerable rejection on this corpus.
3. **Corpus size caveat:** Because `_build_eval_corpus()` contains only 15 short, topically distinct chunks, dense-only `BAAI/bge-small-en-v1.5` already saturates at `1.0000` Hit@3/MRR@3. Measuring true dense vs hybrid exact-term recall lift requires expanding the corpus with denser distractor passages sharing similar prose around distinct error/expense codes.
4. **CPU latency budget:** Reranking 15–30 candidates on CPU with `bge-reranker-base` takes ~556 ms/query on this host vs ~13 ms for dense-only search; keeping `retrieval_candidates` bounded (`20–30`) and running `CrossEncoder.predict` via `asyncio.to_thread` keeps FastAPI responsive.

---

## Offline CI Smoke Test (`--mode offline`)

> **Important:** `uv run python -m eval.retrieval --mode offline` (used by `make eval` and GitHub Actions CI) uses a deterministic synthetic encoder (`synthetic-offline-hash-32d`, which strips digit tokens from dense hashes) and a synthetic lexical reranker (`synthetic-offline-lexical`) purely to verify pipeline wiring, metric calculations, and JSON report generation without downloading ML weights. **Never cite `--mode offline` numbers as real `BAAI/bge-small-en-v1.5` / `Qdrant/bm25` / `bge-reranker-base` model accuracy or lift.**

## Running Benchmarks Locally

```bash
# Live real-model benchmark (BAAI/bge-small-en-v1.5 + Qdrant/bm25 + BAAI/bge-reranker-base)
make eval-live
# or: uv run python -m eval.retrieval --mode live

# Fast deterministic offline synthetic CI smoke test (zero model downloads)
make eval
# or: uv run python -m eval.retrieval --mode offline --output-dir ""
```
