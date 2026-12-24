# RAG Platform — Intelligent Document Q&A on AWS

[![CI & AWS Deploy](https://github.com/AadarshPandey/ragflow/actions/workflows/ci.yaml/badge.svg)](https://github.com/AadarshPandey/ragflow/actions/workflows/ci.yaml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.3+-1C3C3C)
![Amazon Bedrock](https://img.shields.io/badge/Amazon_Bedrock-Nova_Micro_%2B_Rerank_1.0-FF9900?logo=amazonwebservices&logoColor=white)
![Terraform](https://img.shields.io/badge/Terraform-%3E%3D1.11-7B42BC?logo=terraform&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A modular, multi-tenant Retrieval-Augmented Generation (RAG) platform in Python 3.12 engineered on AWS. It combines layout-aware asynchronous document ingestion (Docling + Amazon SQS FIFO), hybrid dense + sparse BM25 vector retrieval (Qdrant), serverless reranking and generation (Amazon Bedrock Rerank 1.0 + Amazon Nova Micro), and grounded Server-Sent Events (SSE) chat orchestrated via LangGraph — fully provisioned with modular Terraform and keyless GitHub Actions OIDC CI/CD.

---

## Key Capabilities

- **Multi-Tenant Auth & RBAC:** Argon2id password hashing (`pwdlib`), HS256 JWT authentication, strict per-user Knowledge Base & chat isolation, and user-scoped rate limiting (`20 rpm` auth, `60 rpm` chat).
- **Reliable Asynchronous Ingestion:** Layout-aware PDF OCR, table extraction, and structure-preserving chunking (`Docling` + `HybridChunker`, ≤ 448 tokens), streaming SHA-256 deduplication (partial unique index allowing re-upload after deletion), per-document SQS FIFO ordering (`MessageGroupId=document_id`), 45s visibility-timeout heartbeats, DLQ redrive, and an advisory-locked `IngestionReaper`.
- **Hybrid Retrieval & Bedrock Reranking:** Fuses `BAAI/bge-small-en-v1.5` (384-dim dense) with `Qdrant/bm25` (IDF sparse) via Reciprocal Rank Fusion (top 50 candidates, capped ≤ 100), then reranks via serverless **Amazon Rerank 1.0 (`amazon.rerank-v1:0`)** to keep the top 5 chunks at a calibrated `0.05` relevance threshold.
- **Grounded LangGraph Orchestration:** Compiled `StateGraph` featuring standalone query-rewrite isolation, chronological per-document context ordering, zero-LLM `no_context` short-circuiting for unanswerable questions, v2 multi-mode SSE token streaming, and strict inline `[n]` citation validation.
- **Production AWS IaC & Ephemeral Cost Control:** Modular Terraform (`>= 1.11`) with native S3 state locking, write-only Secrets Manager injection (`secret_string_wo`), ECS rollback circuit breakers, SQS-driven scale-to-zero Spot workers, and an estimated **~$0.51–$0.67** cost per 3-hour demo session under a `$1.15` AWS Budgets guardrail.

---

## Architecture Overview

![RAG Platform AWS Architecture](rag-platform-aws-architecture.svg)

| Layer | Technologies (Python 3.12) | Infrastructure / AWS Service |
|---|---|---|
| **Frontend** | Streamlit, `httpx` (KBs, live ingestion stepper, SSE Chat, Hybrid Retrieval Test, Admin) | ECS Fargate On-Demand (`0.5 vCPU / 1 GB`) behind ALB |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2, JWT + Argon2id, rate limiter, `IngestionReaper` | ECS Fargate On-Demand (`2 vCPU / 4 GB`, pool `5+5`, rollback circuit breaker) |
| **Async Queue** | `boto3` SQS FIFO (`MessageGroupId=document_id`, `MessageDeduplicationId=job_id`) | Amazon SQS FIFO + Dead-Letter Queue (`maxReceiveCount=3`) |
| **Ingestion Worker** | Docling (`DocumentConverter`, `HybridChunker`), `HuggingFaceEmbeddings`, `FastEmbedSparse` | ECS Fargate Spot (`2 vCPU / 8 GB`, pool `2+2`), auto-scaled `0 → 2` on SQS |
| **Vector Store** | `langchain-qdrant` (`QdrantVectorStore`, `RetrievalMode.HYBRID`, `dense` + `sparse` IDF) | Qdrant Cloud Free Cluster (`us-west-2`, TLS `:6333`) / local Qdrant in Compose |
| **Metadata DB** | PostgreSQL 16, SQLAlchemy 2.x async (`psycopg` v3), Alembic | Amazon RDS for PostgreSQL (`db.t4g.micro`, private subnets) |
| **Object Storage** | Streaming SHA-256 upload, AES-256 SSE, 5-min presigned GET (`HTTP 307`) | Amazon S3 (private, versioned, free Gateway VPC Endpoint) |
| **LLM & Reranking** | `langchain-aws` `ChatBedrockConverse` (`us.amazon.nova-micro-v1:0`) & `BedrockRerank` (`amazon.rerank-v1:0`) | Amazon Bedrock (`us-west-2`, serverless IAM SigV4 HTTPS) |
| **RAG Orchestration** | LangGraph `StateGraph` (`RAGWorkflow`), LangChain Core (`ChatPromptTemplate`, `BaseRetriever`, `BaseDocumentCompressor`) | In-process inside API service with live SSE streaming |
| **Observability & IaC** | Modular Terraform (`infrastructure/terraform/`), GitHub Actions OIDC (`ci.yaml`, `destroy.yaml`), structured JSON logs | CloudWatch Logs/Dashboard/Alarms, Secrets Manager, AWS Budgets (`$1.15` cap) |

---

## Retrieval Evaluation Benchmark

Benchmarked against the 30-query golden dataset in [eval/golden.jsonl](eval/golden.jsonl) (12 semantic, 14 exact-term/code/ID, and 4 out-of-domain unanswerable queries). Full methodology, historical runs, and threshold calibration sweeps are documented in [docs/eval_log.md](docs/eval_log.md).

| Pipeline (`eval/golden.jsonl`, 30 queries) | Hit@3 | Recall@3 | MRR@3 | Hit@5 | Unanswerable Rejection | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|
| Dense-Only Baseline (`BAAI/bge-small-en-v1.5`, cos ≥ `0.50`) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.7500 | 12.50 ms |
| **Hybrid RRF (50) + Amazon Rerank 1.0 (top 5, ≥ `0.05`)** | **0.9615** | **0.9615** | **0.9615** | **0.9615** | **1.0000** | **702.23 ms** |

```bash
# Live BGE-small + BM25 (top 50) + Amazon Rerank 1.0 (best 5, us-west-2; 30 queries ≈ $0.03)
make eval-live
# Newly enabled AWS accounts may enforce a ~2 RPM Bedrock Rerank quota; pace with:
make eval-live LIVE_DELAY_S=32

# Fast deterministic offline synthetic CI smoke test (pipeline wiring check; zero AWS calls)
make eval
```

---

## Repository Structure

```text
.
├── backend/          # FastAPI app, config, middleware, routers, schemas, and domain services
├── database/         # Async SQLAlchemy 2.x engine, ORM models (7 tables), and scoped repositories
├── rag/              # Embeddings, Qdrant hybrid store, Bedrock Rerank/LLM, prompts, and LangGraph workflow
├── ingestion/        # Docling parser, HybridChunker, Qdrant indexer, SQS FIFO worker, and IngestionReaper
├── messaging/        # Amazon SQS FIFO client wrapper and Pydantic job message contracts
├── storage/          # Amazon S3 streaming upload, presigned GET, and idempotent prefix cleanup
├── frontend/         # Multi-page Streamlit UI (Knowledge Bases, Documents, Chat/Retrieval Test, Admin)
├── eval/             # 30-query golden dataset and offline/live retrieval benchmark harness
├── migrations/       # Alembic async database schema migrations
├── infrastructure/   # Split Dockerfiles (api/worker/frontend), Docker Compose, and modular Terraform IaC
├── scripts/          # AWS session lifecycle CLI, remote state bootstrap, dev SQS setup, and reindex CLI
└── tests/            # Unit, API, reliability, IDOR security, and optional live integration tests
```

---

## API Surface & Security Highlights

- **Core Route Groups (`/api/v1`):** `/auth` (register, login, profile), `/knowledge-bases` (CRUD, retrieval-settings `PATCH`, hybrid `/retrieval-test`), `/documents` (multipart upload, status/jobs/chunks inspection, `HTTP 307` presigned download, reparse, cancel, consistent delete), `/chat` (sessions, sync Q&A, SSE streaming Q&A, feedback), `/admin` (stats, users, cross-KB documents, job retry, SQS DLQ inspect & redrive), and `/health` (`/live`, `/ready`).
- **Security Controls:** Keyless GitHub Actions OIDC authentication, write-only Terraform `secret_string_wo` + `ephemeral` variables (Qdrant API key is never written to `terraform.tfstate`), least-privilege per-task ECS IAM roles, strict VPC Security Groups (RDS in isolated private subnets, worker egress-only), S3 SSE-S3 encryption with Public Access Block, and fail-fast startup guards blocking local default auth secrets when `RAG_ENV=aws`.

---

## Cost Architecture (Ephemeral 3-Hour Sessions)

Designed for repeatable ≤ 3-hour demo and evaluation sessions with clean teardown to `$0` idle cost (estimated **~$0.51–$0.67 USD**, ~₹44–₹58, under a **$1.15 USD** monthly AWS Budgets ceiling):

| Resource | Configuration | Est. 3-Hr Cost (USD) |
|---|---|---:|
| **Amazon Bedrock** (`us-west-2`) | Nova Micro (`$0.035`/1M in, `$0.14`/1M out) + Amazon Rerank 1.0 (`$1.00`/1K queries) | < $0.05 |
| **ECS Fargate (API + Frontend)** | On-Demand `FARGATE` (`2 vCPU/4 GB` + `0.5 vCPU/1 GB`) | ~$0.37 |
| **ECS Fargate (Worker)** | `FARGATE_SPOT`, auto-scales `0 → 2` on SQS (`Visible + NotVisible` scale-in guard) | ~$0.04 – $0.11 |
| **RDS PostgreSQL** (`db.t4g.micro`) | Single-AZ, 20 GB gp3 encrypted (Free Tier eligible) | $0.00 – $0.05 |
| **Qdrant Cloud** | Managed Free Cluster in AWS `us-west-2` | $0.00 |
| **Application Load Balancer** | Single ALB routing `/api/*` and `/*` (`300s` SSE idle timeout) | ~$0.07 |
| **Networking** | Free S3 Gateway VPC Endpoint (no NAT Gateway or paid Interface Endpoints) | $0.00 |
| **S3 + SQS FIFO + ECR + Secrets + CloudWatch** | Pay-per-use / Free Tier (`7d` log retention, ECR lifecycle keeps last 3 images) | ~$0.02 |
| **Total (3-Hour Session)** | **Run `destroy.yaml` or `./scripts/aws_session.sh down` after use** | **~$0.51 – $0.67** |

### Built-In Cost & Runtime Guardrails
1. **AWS Budgets Alerts:** `aws_budgets_budget` notifies via email at 50%, 80%, and 100% of `$1.15 USD`.
2. **Managed Free-Tier Vector DB:** Qdrant runs on Qdrant Cloud Free Tier in `us-west-2` (`$0` idle across teardowns). *Operational note: Qdrant Cloud Free Tier suspends clusters after ~7 days of inactivity; verify cluster status before deploying.*
3. **In-Flight-Safe Scale-to-Zero Worker:** The Spot ingestion worker scales down to `0` only when `Visible + NotVisible` SQS messages remain `0` for 10 minutes, while `IngestionReaper` runs inside the always-on FastAPI API.
4. **Offline-Baked ML Assets:** BGE-small, BM25, and Docling models are baked into ECR images at build time (`BAKE_MODELS=true`, `HF_HUB_OFFLINE=true`) for deterministic startup without runtime Hugging Face Hub egress.

---

## Local Development Quick Start

### Prerequisites
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/) (manages Python 3.12 and `uv.lock`)
- `git`, `make`, `jq`, `curl`
- **Docker + Docker Compose** (for the local 5-container stack)
- **AWS CLI v2** (configured for `us-west-2` with S3, SQS, and Amazon Bedrock access)
- **Terraform `>= 1.11.0`** (required for native S3 state locking and write-only `secret_string_wo`)

### 1. Offline Verification (`$0`, No AWS Credentials Required)

```bash
git clone https://github.com/AadarshPandey/ragflow.git
cd ragflow

# Sync Python 3.12 virtualenv across api, worker, frontend, and dev dependency groups
make sync

# Run all offline validation gates (Terraform, Compose, ruff, mypy, 43 tests >=70% cov, offline eval)
make tf-validate
make compose-validate
make lint
make typecheck
make test-cov
make eval
```

### 2. Full Local Stack via Docker Compose

Runs PostgreSQL 16 and local Qdrant (`http://localhost:6333`) inside Docker while mounting `~/.aws` read-only for dev S3, SQS FIFO, and Amazon Bedrock (`us-west-2`).

```bash
# 1. Create local .env (git-ignored)
cp .env.example .env

# 2. Configure AWS CLI targeting us-west-2 with Bedrock access (Nova Micro + Amazon Rerank 1.0)
aws configure

# 3. Provision a dedicated dev S3 bucket & SQS FIFO queue + DLQ in us-west-2
aws s3 mb s3://<your-unique-dev-bucket> --region us-west-2
uv run python scripts/setup_sqs_dev.py --region us-west-2
# Paste RAG_S3_BUCKET, RAG_SQS_QUEUE_URL, and RAG_SQS_DLQ_URL into .env

# 4. Build & start all 5 containers (API :8000, Frontend :8501, Worker, Postgres, Qdrant)
#    Automatically runs Alembic migrations and bootstraps the default admin on a fresh DB
make up
make logs
```

- **Streamlit UI:** `http://localhost:8501` (`admin@ragplatform.local` / `ChangeMeAdmin123!` on a fresh DB, or use **Register**)
- **FastAPI OpenAPI Docs:** `http://localhost:8000/api/v1/docs`
- **Stop local stack:** `make down` *(run `docker compose -f infrastructure/docker-compose.yml down -v` to wipe local Postgres/Qdrant volumes)*

---

## AWS Deployment with Terraform

### Prerequisites
1. Enable model access for **Amazon Nova Micro (`us.amazon.nova-micro-v1:0`)** and **Amazon Rerank 1.0 (`amazon.rerank-v1:0`)** in Amazon Bedrock (`us-west-2`).
2. Create a managed **Qdrant Cloud** cluster in AWS `us-west-2` and note its HTTPS endpoint (`https://<cluster-id>.us-west-2-0.aws.cloud.qdrant.io:6333`) and API key.
3. **Deploying to your own AWS account:** Update the S3 state bucket in `backend "s3"` inside [infrastructure/terraform/providers.tf](infrastructure/terraform/providers.tf) (and pass `TF_STATE_BUCKET=<your-state-bucket>` below). For Option A, set GitHub repository variable `AWS_DEPLOY_ROLE_ARN` to your GitHub OIDC IAM role ARN.
4. Bootstrap the remote Terraform state S3 bucket once (kept outside Terraform state so teardown never deletes its own state):
   ```bash
   ./scripts/bootstrap_state_bucket.sh
   ```

### Option A — Automated CI/CD via GitHub Actions (OIDC)

- **Deploy ([.github/workflows/ci.yaml](.github/workflows/ci.yaml)):** Pull requests run linting, type-checking, migrations, pytest (≥ 70% coverage), offline eval, Terraform validation, and Compose validation without touching AWS. Pushes to `main` deploy to AWS **only when repository variable `ENABLE_AWS_DEPLOY=true` is set** — assuming the AWS OIDC role, building & pushing `linux/amd64` ECR images, and applying Terraform using shared remote S3 state.
  - **Repository Variables** (`Settings → Secrets and variables → Actions → Variables`): `ENABLE_AWS_DEPLOY` (`true` to deploy, `false`/unset to skip), `TF_VAR_QDRANT_URL`, `TF_VAR_ALERT_EMAIL`, `TF_VAR_ADMIN_EMAIL`, `TF_VAR_ENVIRONMENT` (`demo`), and optionally `TF_VAR_QDRANT_API_KEY_VERSION` (`1`, bump to rotate) and `AWS_DEPLOY_ROLE_ARN`.
  - **Repository Secrets** (`Settings → Secrets and variables → Actions → Secrets`): `TF_VAR_QDRANT_API_KEY`.
  - Grab `App URL` and `API Docs` from the GitHub Actions **Job Summary**, confirm the SNS alert email, retrieve the generated admin password (Step 4 below), and verify sidebar System Health (`postgres: ok`, `qdrant: ok`, `sqs: ok`, `bedrock: configured`).
- **Destroy ([.github/workflows/destroy.yaml](.github/workflows/destroy.yaml)):** Manual-only (`workflow_dispatch` on `main`). Type `destroy` to tear down all Terraform-managed AWS resources cleanly, and set `ENABLE_AWS_DEPLOY=false` so future pushes skip deployment. *(The remote state S3 bucket and external Qdrant Cloud cluster persist at `$0` idle.)*

### Option B — Local CLI Session Workflow ([scripts/aws_session.sh](scripts/aws_session.sh))

```bash
# 1. Configure variables
cp infrastructure/terraform/terraform.tfvars.example infrastructure/terraform/terraform.tfvars
# Edit qdrant_url, alert_email, admin_email in git-ignored terraform.tfvars
# and export TF_VAR_qdrant_api_key without saving it to shell history:
read -rsp "Qdrant API Key: " TF_VAR_qdrant_api_key && export TF_VAR_qdrant_api_key && echo

# 2. Provision ECR repos and push linux/amd64 Docker images tagged with the current git SHA
./scripts/aws_session.sh bootstrap-ecr

# 3. Preview plan (optional) and provision the AWS stack
./scripts/aws_session.sh plan
./scripts/aws_session.sh up

# 4. Retrieve auto-generated cloud admin password from AWS Secrets Manager
SECRET_NAME=$(aws secretsmanager list-secrets --region us-west-2 \
  --query "SecretList[?starts_with(Name, 'rag-platform-demo-app-secrets-')].Name" \
  --output text)
aws secretsmanager get-secret-value --region us-west-2 --secret-id "$SECRET_NAME" \
  --query SecretString --output text | jq -r .admin_password

# 5. Tear down all AWS resources immediately after your session ($0 idle cost)
./scripts/aws_session.sh down
```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
