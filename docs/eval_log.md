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
1. **Unanswerable rejection & score calibration (+25.0 pp):** `BAAI/bge-reranker-base` collapsed all 4 out-of-domain queries (`q27`–`q30`) to sigmoid scores `≤ 0.0001`, cleanly rejecting **100%** of unanswerable queries in the `no_context` branch before invoking Amazon Bedrock (`us.amazon.nova-micro-v1:0`). Dense cosine similarity (`≥ 0.50`) let 1 of 4 unanswerable queries pass (`0.7500`).
2. **Threshold sensitivity on the single miss (`q17`):** With no threshold (`score_threshold=0.0`), Hybrid RRF + `bge-reranker-base` ranked the exact right chunk **#1 for all 26/26 answerable queries** (MRR@3 = `1.0000`). The lowest answerable score was `q17` (`0.2623`, still >2,600× above the highest unanswerable score `0.0001`), which was dropped by the `0.35` threshold. Lowering `score_threshold` to `0.20` yields `1.0000` Hit@3/MRR@3 and `1.0000` unanswerable rejection on this corpus.
3. **Corpus size caveat:** Because `_build_eval_corpus()` contains only 15 short, topically distinct chunks, dense-only `BAAI/bge-small-en-v1.5` already saturates at `1.0000` Hit@3/MRR@3. Measuring true dense vs hybrid exact-term recall lift requires expanding the corpus with denser distractor passages sharing similar prose around distinct error/expense codes.
4. **CPU latency budget:** Reranking 15–30 candidates on CPU with `bge-reranker-base` takes ~556 ms/query on this host vs ~13 ms for dense-only search; keeping `retrieval_candidates` bounded (`20–30`) and running `CrossEncoder.predict` via `asyncio.to_thread` keeps FastAPI responsive.

---

## Run 002 — Full 30-Query Live Evaluation: Dense-Only Baseline vs Hybrid RRF + Amazon Bedrock Rerank 1.0 (`amazon.rerank-v1:0`, Top 50 → Best 5)

- **Date:** 2026-12-23 (`eval/runs/retrieval_eval_live_20261222-210059.json`)
- **Command:** `uv run python -m eval.retrieval --mode live --live-delay-s 32`
- **Models:** `BAAI/bge-small-en-v1.5` (384-dim dense) + `Qdrant/bm25` (sparse with `Modifier.IDF`, top `50` hybrid RRF candidates) → **Amazon Rerank 1.0 (`amazon.rerank-v1:0` in `us-west-2` via `langchain_aws.BedrockRerank`)** keeping the **best `5`** chunks
- **Dataset:** `eval/golden.jsonl` over the 15-chunk multi-document fixture corpus (`26` answerable: `12` semantic + `14` exact-term/code; `4` unanswerable)
- **Config:** `chunk_max_tokens=448`, `retrieval_candidates=50`, `top_k=5`, `score_threshold=0.35` (hybrid+rerank) vs `0.50` (dense cosine baseline)

| Pipeline | Hit@3 | Recall@3 | MRR@3 | Hit@5 | Recall@5 | MRR@5 | Unanswerable Rejection | Avg Latency (excl. sleep) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense-Only Baseline (`BAAI/bge-small-en-v1.5`, cos ≥ 0.50) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.7500 | 12.50 ms |
| **Hybrid RRF (50) + `amazon.rerank-v1:0` (top 5, ≥ 0.35)** | **0.8846** | **0.8846** | **0.8846** | **0.8846** | **0.8846** | **0.8846** | **1.0000** | **702.23 ms** |
| **Delta (Hybrid+Rerank − Dense-Only)** | **−0.1154** | **−0.1154** | **−0.1154** | **−0.1154** | **−0.1154** | **−0.1154** | **+0.2500** | **+689.73 ms** |

### Threshold Calibration Sweep (`amazon.rerank-v1:0`, Top 50 → Best 5)

| `score_threshold` | Hit@3 | Recall@3 | MRR@3 | Hit@5 | Recall@5 | MRR@5 | Unanswerable Rejection | Answerable Kept |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0.05` (calibrated default, Rev 21)** | **0.9615** | **0.9615** | **0.9615** | **0.9615** | **0.9615** | **0.9615** | **1.0000** | **25 / 26** |
| `0.20` | 0.8846 | 0.8846 | 0.8846 | 0.8846 | 0.8846 | 0.8846 | 1.0000 | 23 / 26 |
| `0.35` (legacy `bge-reranker-base` default) | 0.8846 | 0.8846 | 0.8846 | 0.8846 | 0.8846 | 0.8846 | 1.0000 | 23 / 26 |
| `0.50` | 0.8462 | 0.8462 | 0.8462 | 0.8462 | 0.8462 | 0.8462 | 1.0000 | 22 / 26 |

### Honest Findings
1. **Unanswerable rejection & extreme score separation (+25.0 pp):** `amazon.rerank-v1:0` collapsed all 4 out-of-domain queries (`q27`–`q30`) to `7.5e-7 – 3.3e-6` (`max = 0.0000033`), cleanly rejecting **100%** of unanswerables in LangGraph's `no_context` branch with zero Nova Micro LLM calls (vs `0.7500` for dense cosine ≥ 0.50).
2. **Exact-term precision (14/14 = 100% at `0.05`–`0.35`):** Every exact-term/code/ID query (`ERR-9042`, `TRV-204`, `INC-5510`, `CW-5XX-01`, `rag-ingestion-dlq.fifo`, `chunks_bge_small_v15`, `Modifier.IDF`, `HTTP 307`) ranked **#1** (`0.4080–0.9998`). Raising the threshold to `0.50` drops `q11` (`0.4080`), reducing Hit@3 to `0.8462`.
3. **Why default `score_threshold` was recalibrated from `0.35` → `0.05` (Rev 21):** Amazon Rerank 1.0 produces sharper, more polarized scores than `bge-reranker-base`. While 23/26 answerable queries scored `0.4080–0.9998` (all ranked `#1`), 3 paraphrase-heavy semantic queries scored low (`q04` = `0.0614`, `q23` = `0.0580` ["vacation / roll over" vs "annual leave / carried over"], `q17` = `0.0065`) — still **>1,900×–18,000× above** the highest unanswerable score (`3.3e-6`). Lowering the default from `0.35` to **`0.05`** (with `0.01` UI slider granularity and per-KB **Edit Retrieval Settings**) recovers `q04` + `q23` (`Hit@3 / MRR@3`: **`0.8846` → `0.9615`**, `+7.7 pp`) while keeping **`1.0000` unanswerable rejection** with a >15,000× safety margin above out-of-domain negatives and >125× above irrelevant rank #2 chunks (`~0.0004`).
4. **Latency & quota profile:** Average end-to-end retrieval + remote Bedrock Rerank latency over `us-west-2` was **702 ms/query** (~510–900 ms per Bedrock call + ~12 ms local hybrid RRF) while shrinking the ECS API image by ~1.1 GB and freeing API CPU from local cross-encoder inference. Newly enabled accounts enforce a ~2 RPM Bedrock Rerank default quota, so batch sweeps use `--live-delay-s 32` (`BedrockDocumentReranker` uses botocore `adaptive` retries with `rerank_max_retries=4`).

---

## Offline CI Smoke Test (`--mode offline`)

> **Important:** `uv run python -m eval.retrieval --mode offline` (used by `make eval` and GitHub Actions CI) uses a deterministic synthetic encoder (`synthetic-offline-hash-32d`, which strips digit tokens from dense hashes) and a synthetic lexical reranker (`synthetic-offline-lexical`, `candidate_k=50`, `top_k=5`) purely to verify pipeline wiring, metric calculations, and JSON report generation without downloading ML weights or calling AWS Bedrock. **Never cite `--mode offline` numbers as real `BAAI/bge-small-en-v1.5` / `Qdrant/bm25` / `amazon.rerank-v1:0` model accuracy or lift.**

## Running Benchmarks Locally

```bash
# Live real-model benchmark (BAAI/bge-small-en-v1.5 + Qdrant/bm25 + Amazon Rerank 1.0 in us-west-2)
make eval-live
# or (pace requests if account Bedrock Rerank RPM quota is low):
# uv run python -m eval.retrieval --mode live --live-delay-s 31

# Fast deterministic offline synthetic CI smoke test (zero model downloads, zero AWS calls)
make eval
# or: uv run python -m eval.retrieval --mode offline --output-dir ""
```
