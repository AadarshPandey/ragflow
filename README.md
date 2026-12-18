# RAG Platform — Production-Grade Intelligent Document Q&A on AWS

A greenfield, modular Python 3.12 RAG platform inspired by RAGFlow's deep document understanding, layout-aware structured chunking, hybrid retrieval + cross-encoder reranking, and grounded citations — engineered on the **AWS ecosystem** with **Terraform IaC**, explicitly cost-tuned to run end-to-end for **≤ 3 hours within a ₹100 (~$1.15 USD) total budget** (estimated **~₹25–₹35** with serverless Amazon Bedrock).

See [docs/eval_log.md](docs/eval_log.md) for live retrieval benchmark measurements.

---

## Architecture Overview

![RAG Platform AWS Architecture](rag-platform-aws-architecture.svg)

| Layer | Technologies (Python 3.12) | AWS Service |
|---|---|---|
| **Frontend** | Streamlit, `httpx` | ECS Fargate Spot (0.5 vCPU / 1 GB) behind ALB |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2, JWT + Argon2id (`pwdlib`) | ECS Fargate Spot (2 vCPU / 4 GB) — hosts BGE-small + BM25 + `bge-reranker-base` (baked offline) |
| **Async Queue** | `boto3` SQS FIFO (`MessageGroupId=document_id`, `MessageDeduplicationId=job_id`) | Amazon SQS FIFO (`rag-ingestion.fifo` + `rag-ingestion-dlq.fifo`) |
| **Ingestion Worker** | Docling, `HybridChunker` (448 tok), BGE dense + `fastembed` BM25 sparse | ECS Fargate Spot (2 vCPU / 8 GB), auto-scaled `0 → N` on SQS depth |
| **Vector Store** | Qdrant (`qdrant-client`), named `dense` (384 Cosine) + `sparse` (`Modifier.IDF`) | EC2 Spot `t3.small` + gp3 EBS + daily S3 snapshot cron + 180-min auto-shutdown |
| **Metadata DB** | PostgreSQL 16, SQLAlchemy 2.x async (`psycopg` v3), Alembic | Amazon RDS for PostgreSQL (`db.t4g.micro`, private subnets) |
| **Object Storage** | Streaming SHA-256 upload, AES-256 SSE, 5-min presigned GET | Amazon S3 (private, versioned, free Gateway VPC Endpoint) |
| **LLM Serving** | Google Gemma 3 4B Instruct (`google.gemma-3-4b-it`) via `BedrockClient` (`boto3` `bedrock-runtime` Converse / ConverseStream) | **Amazon Bedrock** (serverless, IAM-authenticated HTTPS 443; zero GPU EC2, zero runtime HF egress) |
| **RAG Orchestration** | Unified plain-async `RAGWorkflow` + `HybridRetriever` (sync + SSE streaming), `SentenceTransformer` BGE-small + `fastembed` BM25 + `BAAI/bge-reranker-base` | In-process inside API service + SSE streaming |
| **Retrieval Evaluation** | `eval/retrieval.py` + `eval/golden.jsonl` (Hit@k, Recall@k, MRR, unanswerable rejection) | Local JSON reports (`eval/runs/`) + checked-in `docs/eval_log.md` (**$0 server overhead**) |
| **Observability & IaC** | Modular Terraform (`infrastructure/terraform/`, S3 remote state + native S3 lockfile), GitHub Actions OIDC CI/CD (`.github/workflows/ci.yaml`, `destroy.yaml`), JSON logs | CloudWatch Logs/Dashboard/Alarms, Secrets Manager, **AWS Budgets ($1.15 / ₹100 cap)** |

---

## Cost Breakdown — Well Under ₹100 (~$1.15 USD) for 3-Hour Runs

Terraform provisions a single budget-controlled AWS architecture designed for ≤ 3-hour demo/eval sessions (no GPU EC2 required):

| AWS Resource | Budget AWS Configuration | Est. 3-Hr Cost (USD) | Est. 3-Hr Cost (INR @ ₹87/$) |
|---|---|---:|---:|
| LLM (`google.gemma-3-4b-it`) | Amazon Bedrock serverless (~$0.04/1M in, ~$0.08/1M out) | < $0.01 | < ₹1 |
| ECS Fargate (API + Frontend) | `FARGATE_SPOT` (2 vCPU/4 GB + 0.5 vCPU/1 GB) | ~$0.12 | ~₹10 |
| ECS Fargate (Worker) | `FARGATE_SPOT`, auto-scales `0 → 1` on SQS depth | ~$0.04 – $0.11 | ~₹4 – ₹10 |
| RDS PostgreSQL (`db.t4g.micro`) | Single-AZ, 20 GB gp3 (Free Tier eligible) | $0.00 – $0.05 | ₹0 – ₹4 |
| Qdrant EC2 (`t3.small`) | Spot + 20 GB gp3 EBS + S3 snapshot cron + `shutdown -h +180` | ~$0.02 | ~₹2 |
| Application Load Balancer | Single ALB routing `/api/*` and `/*` | ~$0.07 | ~₹6 |
| Networking | Free S3 Gateway VPC Endpoint; no NAT GW or paid Interface Endpoints | $0.00 | ₹0 |
| S3 + SQS FIFO + ECR + Secrets + CloudWatch | Pay-per-use / Free tier | ~$0.02 | ~₹2 |
| **Total (3-Hour Session)** | **Run `./scripts/aws_session.sh down` after demo** | **~$0.28 – $0.40** | **~₹25 – ₹35 (well under ₹100)** |

### Built-In Cost & Runtime Guardrails
1. **AWS Budgets Alarm**: `aws_budgets_budget` alerts at 50%, 80%, and 100% of **$1.15 USD (~₹100)**.
2. **180-Minute Hard Auto-Shutdown**: The Qdrant EC2 Spot instance schedules `shutdown -h +180` on boot.
3. **Worker Scale-to-Zero**: Ingestion worker Fargate service automatically scales down to `0` tasks when the SQS queue is empty.
4. **Zero Runtime Hugging Face Hub Egress**: Embeddings, BM25, reranker, and Docling models are baked into ECR images at build time (`BAKE_MODELS=true`, `HF_HUB_OFFLINE=true`), and LLM inference runs over IAM-authenticated Amazon Bedrock (`google.gemma-3-4b-it`).

---

## Local Development Quick Start

```bash
# 1. Configure environment (ensure AWS credentials have S3, SQS, and Bedrock access)
cp .env.example .env

# 2. Install Python 3.12 dependencies with uv
make sync

# 3. Provision dev SQS FIFO queue + DLQ (optional: pass --endpoint-url for LocalStack/ElasticMQ)
uv run python scripts/setup_sqs_dev.py --region us-east-1

# 4. Start full local stack (Postgres, Qdrant, FastAPI :8000, Worker, Streamlit :8501; AWS ALB routes in cloud)
make up

# 5. Run linting, static type-checking, tests (>= 70% coverage), and offline eval smoke test
make lint
make typecheck
make test-cov
make eval
```

---

## Retrieval Evaluation Benchmark

Run the dense-only vs hybrid+rerank benchmark locally and save timestamped JSON reports to `eval/runs/` (see [docs/eval_log.md](docs/eval_log.md) for live measured results):

```bash
# Live BGE-small + BM25 + bge-reranker-base benchmark (real model metrics)
make eval-live

# Offline synthetic CI smoke test (fast deterministic pipeline check; NOT real model accuracy)
make eval
```

---

## AWS Deployment with Terraform (≤ 3-Hour Session Workflow)

> **Prerequisites:**
> 1. Enable model access for **Google Gemma 3 4B Instruct (`google.gemma-3-4b-it`)** in the Amazon Bedrock console for your target region (default `us-east-1`). No Hugging Face token or GPU quota is required.
> 2. Bootstrap the remote Terraform state S3 bucket **once** (kept outside Terraform state so teardown never deletes its own state):
>    ```bash
>    ./scripts/bootstrap_state_bucket.sh
>    ```

### Option A — Automated CI/CD via GitHub Actions (OIDC, Zero Static AWS Keys)
- **Deploy ([.github/workflows/ci.yaml](.github/workflows/ci.yaml)):** Pull requests run linting, type-checking, pytest (≥ 70% coverage), offline eval smoke test, `terraform validate`, and Compose validation without touching AWS. Pushes to `main` deploy to AWS **only when repository variable `ENABLE_AWS_DEPLOY=true` is set** (opt-in cost safety) — authenticating via AWS OIDC (`aws-actions/configure-aws-credentials`), running `terraform init` / `validate`, building & pushing `api`/`worker`/`frontend` images to ECR, and running `terraform plan` + `apply` using shared S3 remote state (`use_lockfile = true`).
  - Configure **GitHub Repository Variables** (`Settings → Secrets and variables → Actions → Variables`): `ENABLE_AWS_DEPLOY` (`true` to deploy on push, `false`/unset to pause), `TF_VAR_ALERT_EMAIL`, `TF_VAR_ADMIN_EMAIL`, `TF_VAR_ENVIRONMENT` (`demo`), and optionally `AWS_DEPLOY_ROLE_ARN`.
- **Destroy ([.github/workflows/destroy.yaml](.github/workflows/destroy.yaml)):** Manual-only (`workflow_dispatch`, never runs on push). Trigger from branch `main` and type the exact word `destroy` to tear down all Terraform-managed AWS resources.

### Option B — Local CLI Session Workflow (`scripts/aws_session.sh`)

```bash
# 1. Configure variables
cp infrastructure/terraform/terraform.tfvars.example infrastructure/terraform/terraform.tfvars
# Edit alert_email, admin_email (and bedrock_region if overriding aws_region) in terraform.tfvars

# 2. Create ECR repos & push Docker images tagged with the current git SHA
chmod +x scripts/aws_session.sh
./scripts/aws_session.sh bootstrap-ecr

# 3. Preview Terraform plan (optional) and provision full AWS stack
./scripts/aws_session.sh plan
./scripts/aws_session.sh up

# 4. Retrieve auto-generated cloud admin password from AWS Secrets Manager
SECRET_NAME=$(aws secretsmanager list-secrets --region us-east-1 \
  --query "SecretList[?starts_with(Name, 'rag-platform-demo-app-secrets-')].Name" \
  --output text)
aws secretsmanager get-secret-value --region us-east-1 --secret-id "$SECRET_NAME" \
  --query SecretString --output text | jq -r .admin_password

# 5. ALWAYS tear down immediately after your <= 3-hour session ($0 idle cost!)
./scripts/aws_session.sh down
```
