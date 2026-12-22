# RAG Platform — Production-Grade Intelligent Document Q&A on AWS

A greenfield, modular Python 3.12 RAG platform inspired by RAGFlow's deep document understanding, layout-aware structured chunking, hybrid retrieval + Amazon Bedrock reranking, and grounded citations — engineered on the **AWS ecosystem** with **Terraform IaC**, explicitly cost-tuned to run end-to-end for **≤ 3 hours within a ₹100 (~$1.15 USD) total budget** (estimated **~₹44–₹58** with on-demand Fargate API/UI, Fargate Spot workers, serverless Amazon Bedrock, and Qdrant Cloud Free Cluster).

See [docs/eval_log.md](docs/eval_log.md) for live retrieval benchmark measurements.

---

## Architecture Overview

![RAG Platform AWS Architecture](rag-platform-aws-architecture.svg)

| Layer | Technologies (Python 3.12) | AWS Service |
|---|---|---|
| **Frontend** | Streamlit, `httpx` (Knowledge Bases + retrieval-only Edit UI, live ingestion stepper, SSE Chat, Hybrid Retrieval Test, Admin) | ECS Fargate On-Demand (0.5 vCPU / 1 GB, rollback circuit breaker) behind ALB |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2, JWT + Argon2id (`pwdlib`), user-scoped rate limiter, always-on `IngestionReaper` | ECS Fargate On-Demand (2 vCPU / 4 GB, pool `5+5`, rollback circuit breaker) — hosts BGE-small + BM25 (baked offline; ~1.1 GB leaner without local reranker weights) |
| **Async Queue** | `boto3` SQS FIFO (`MessageGroupId=document_id`, `MessageDeduplicationId=job_id`) | Amazon SQS FIFO (`rag-ingestion.fifo` + `rag-ingestion-dlq.fifo`) |
| **Ingestion Worker** | Direct Docling (`DocumentConverter`, `HybridChunker` 448 tok) + LangChain indexing (`HuggingFaceEmbeddings` BGE dense + `FastEmbedSparse` BM25) + plain async SQS loop | ECS Fargate Spot (2 vCPU / 8 GB, pool `2+2`, rollback circuit breaker), auto-scaled `0 → 2` on SQS (`Visible + NotVisible` in-flight scale-in guard) |
| **Vector Store** | Qdrant via `langchain-qdrant` (`QdrantVectorStore`, `RetrievalMode.HYBRID`) + named `dense` (384 Cosine) + `sparse` (`Modifier.IDF`) | **Qdrant Cloud Free Cluster** (`rag-platform-demo`, AWS `us-west-2`, `v1.20.4`, 1 node / No HA, 1 GiB RAM, 0.5 vCPU, 4 GiB disk, TLS `:6333`, `$0/mo`) |
| **Metadata DB** | PostgreSQL 16, SQLAlchemy 2.x async (`psycopg` v3), Alembic (`0001`–`0004`) | Amazon RDS for PostgreSQL (`db.t4g.micro`, private subnets) |
| **Object Storage** | Streaming SHA-256 upload, AES-256 SSE, 5-min presigned GET | Amazon S3 (private, versioned, free Gateway VPC Endpoint) |
| **LLM & Reranking** | Amazon Nova Micro (`us.amazon.nova-micro-v1:0`) via `langchain-aws` `ChatBedrockConverse` + **Amazon Rerank 1.0 (`amazon.rerank-v1:0`)** via `langchain-aws` `BedrockRerank` (`50 → 5`, capped `≤ 100`, calibrated `score_threshold = 0.05`) | **Amazon Bedrock (`us-west-2`)** (serverless, IAM-authenticated HTTPS 443; zero GPU EC2, zero runtime HF egress) |
| **RAG Orchestration** | **LangGraph** (`StateGraph` `RAGWorkflow` with standalone query-rewrite isolation, `hybrid_retrieval` → `rerank` nodes, chronological per-document context ordering, unified sync + v2 multi-mode SSE streaming) + **LangChain Core** (`ChatPromptTemplate`, `trim_messages`, `HybridRerankRetriever(BaseRetriever)`, `BedrockDocumentReranker(BaseDocumentCompressor)`) | In-process inside API service + SSE streaming |
| **Retrieval Evaluation** | `eval/retrieval.py` + `eval/golden.jsonl` (30 queries: Hit@k, Recall@k, MRR, threshold sweep, unanswerable rejection — **96.15%** Hit@3/MRR@3 & **100%** unanswerable rejection at `0.05`) | Local JSON reports (`eval/runs/`) + checked-in `docs/eval_log.md` (**$0 server overhead**) |
| **Observability & IaC** | Modular Terraform (`infrastructure/terraform/`, S3 remote state + native S3 lockfile), GitHub Actions OIDC CI/CD (`.github/workflows/ci.yaml`, `destroy.yaml`), JSON logs | CloudWatch Logs/Dashboard/Alarms, Secrets Manager, **AWS Budgets ($1.15 / ₹100 cap)** |

---

## Cost Breakdown — Well Under ₹100 (~$1.15 USD) for 3-Hour Runs

Terraform provisions a single budget-controlled AWS architecture designed for ≤ 3-hour demo/eval sessions (no GPU EC2 required):

| AWS Resource | Budget AWS Configuration | Est. 3-Hr Cost (USD) | Est. 3-Hr Cost (INR @ ₹87/$) |
|---|---|---:|---:|
| LLM & Rerank (`us-west-2`) | Amazon Bedrock serverless: Nova Micro (~$0.035/1M in, ~$0.14/1M out) + Amazon Rerank 1.0 ($1.00/1K queries, 50 chunks = 1 query) | < $0.05 | < ₹5 |
| ECS Fargate (API + Frontend) | **On-Demand `FARGATE`** (2 vCPU/4 GB + 0.5 vCPU/1 GB; zero mid-demo Spot interruption) | ~$0.37 | ~₹32 |
| ECS Fargate (Worker) | `FARGATE_SPOT`, auto-scales `0 → 2` on SQS (`Visible + NotVisible` scale-in) | ~$0.04 – $0.11 | ~₹4 – ₹10 |
| RDS PostgreSQL (`db.t4g.micro`) | Single-AZ, 20 GB gp3 (Free Tier eligible; pools `5+5` API / `2+2` Worker) | $0.00 – $0.05 | ₹0 – ₹4 |
| Vector DB (Qdrant Cloud) | **Free Cluster** (`rag-platform-demo`, AWS `us-west-2`, `v1.20.4`, 1 node, No HA, 1 GiB RAM, 0.5 vCPU, 4 GiB disk) | $0.00 | ₹0 |
| Application Load Balancer | Single ALB routing `/api/*` and `/*` | ~$0.07 | ~₹6 |
| Networking | Free S3 Gateway VPC Endpoint; no NAT GW or paid Interface Endpoints | $0.00 | ₹0 |
| S3 + SQS FIFO + ECR + Secrets + CloudWatch | Pay-per-use / Free tier | ~$0.02 | ~₹2 |
| **Total (3-Hour Session)** | **Run `./scripts/aws_session.sh down` after demo** | **~$0.51 – $0.67** | **~₹44 – ₹58 (well under ₹100)** |

### Built-In Cost & Runtime Guardrails
1. **AWS Budgets Alarm**: `aws_budgets_budget` alerts at 50%, 80%, and 100% of **$1.15 USD (~₹100)**.
2. **Managed Free-Tier Vector DB ($0)**: Qdrant runs on a managed **Qdrant Cloud Free Cluster** in AWS `us-west-2` (no EC2 Spot instance, EBS volume, or snapshot cron to pay for or manage). *(Tip: check the cluster 1 day before an interview—Free Tier suspends after ~7 days idle.)*
3. **Worker Scale-to-Zero (In-Flight Safe)**: Ingestion worker Fargate Spot service scales down to `0` only when both `Visible + NotVisible` SQS messages stay `0` for 10 min, while `IngestionReaper` stays alive inside the always-on FastAPI API.
4. **Zero Runtime Hugging Face Hub Egress**: Embeddings, BM25, and Docling models are baked into ECR images at build time (`BAKE_MODELS=true`, `HF_HUB_OFFLINE=true`), while reranking (`amazon.rerank-v1:0`, top `50 → 5`) and LLM inference (`us.amazon.nova-micro-v1:0`) run over IAM-authenticated Amazon Bedrock in `us-west-2`.

---

## Local Development Quick Start (Step-by-Step)

### Prerequisites
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/) (auto-installs Python 3.12 and locks dependencies via `uv.lock`)
- `git`, `make`, `jq`, `curl`
- **Docker + Docker Compose** (for running the local 5-container stack)
- **AWS CLI v2** (configured for `us-west-2` with S3, SQS, and Amazon Bedrock access for local Docker or cloud runs)
- **Terraform `>= 1.11.0`** (required for native S3 state locking and write-only `secret_string_wo`)

### 1. Clone & Run Offline Verification (`$0`, no AWS credentials required)

```bash
git clone https://github.com/AadarshPandey/ragflow.git
cd ragflow

# Sync Python 3.12 virtualenv (api, worker, frontend, dev dependency groups)
make sync

# Run all offline validation gates (Terraform, Compose, ruff, mypy, 43 tests >=70% cov, offline eval)
make tf-validate
docker compose -f infrastructure/docker-compose.yml config -q
make lint
make typecheck
make test-cov
make eval
```

### 2. Run the Full Local Stack with Docker Compose (`< ₹1`)

Local `make up` runs PostgreSQL 16 + local Qdrant (`http://localhost:6333`) inside Docker while mounting `~/.aws` (read-only) for dev S3, SQS FIFO, and Amazon Bedrock (`us-west-2`).

```bash
# 1. Create local .env (git-ignored)
cp .env.example .env

# 2. Configure AWS CLI targeting us-west-2 and verify Bedrock access (Nova Micro + Amazon Rerank 1.0)
aws configure  # Default region: us-west-2

# 3. Create a dedicated dev S3 bucket & dev SQS FIFO queue + DLQ in us-west-2
aws s3 mb s3://<your-unique-dev-bucket> --region us-west-2
uv run python scripts/setup_sqs_dev.py --region us-west-2
# Paste RAG_S3_BUCKET, RAG_SQS_QUEUE_URL, and RAG_SQS_DLQ_URL into .env

# 4. Build & start all 5 containers (API :8000, Frontend :8501, Worker, Postgres, Qdrant)
#    Automatically runs Alembic migrations (0001..0004) and bootstraps the default admin on a fresh DB
make up
make logs
```

- **Streamlit UI:** `http://localhost:8501` (`admin@ragplatform.local` / `ChangeMeAdmin123!` on a fresh DB, or use the **Register** tab)
- **FastAPI Docs:** `http://localhost:8000/api/v1/docs`
- **Stop local stack:** `make down` *(use `docker compose -f infrastructure/docker-compose.yml down -v` to wipe local Postgres/Qdrant volumes cleanly)*

---

## Retrieval Evaluation Benchmark

Run the 30-query dense-only vs. hybrid+rerank benchmark locally and save timestamped JSON reports to `eval/runs/` (see [docs/eval_log.md](docs/eval_log.md) for live measured results and threshold calibration sweep):

```bash
# Live BGE-small + BM25 (top 50) + Amazon Rerank 1.0 (best 5, us-west-2; 30 queries ≈ $0.03)
make eval-live
# Note: newly enabled AWS accounts may enforce a ~2 RPM Bedrock Rerank quota; pace with:
# uv run python -m eval.retrieval --mode live --live-delay-s 32

# Offline synthetic CI smoke test (fast deterministic pipeline check; NOT real model accuracy)
make eval
```

---

## AWS Deployment with Terraform (≤ 3-Hour Session Workflow)

> **Prerequisites:**
> 1. Enable model access for **Amazon Nova Micro (`us.amazon.nova-micro-v1:0`)** and **Amazon Rerank 1.0 (`amazon.rerank-v1:0`)** in the Amazon Bedrock console for your target region (default `us-west-2`). No Hugging Face token or GPU quota is required.
> 2. Create a managed **Qdrant Cloud** cluster (e.g. Free Cluster `rag-platform-demo` on **AWS `us-west-2`**) and note its HTTPS Cluster Endpoint (`https://<id>.us-west-2-0.aws.cloud.qdrant.io:6333`) and API key.
> 3. **Deploying to your own AWS account:** Update the S3 bucket name in `backend "s3"` inside [infrastructure/terraform/providers.tf](infrastructure/terraform/providers.tf) (and pass `TF_STATE_BUCKET=<your-state-bucket>` below) — and for Option A, set GitHub variable `AWS_DEPLOY_ROLE_ARN` to your own GitHub OIDC IAM role ARN.
> 4. Bootstrap the remote Terraform state S3 bucket **once** (creates only the state bucket outside Terraform state so teardown never deletes its own state; Terraform creates and destroys the cloud docs S3 bucket and SQS FIFO queues automatically):
>    ```bash
>    chmod +x scripts/bootstrap_state_bucket.sh scripts/aws_session.sh
>    ./scripts/bootstrap_state_bucket.sh
>    ```

### Option A — Automated CI/CD via GitHub Actions (OIDC, Zero Static AWS Keys)
- **Deploy ([.github/workflows/ci.yaml](.github/workflows/ci.yaml)):** Pull requests run linting, type-checking, pytest (≥ 70% coverage), offline eval smoke test, `terraform validate`, and Compose validation without touching AWS. Pushes to `main` deploy to AWS **only when repository variable `ENABLE_AWS_DEPLOY=true` is set** (opt-in cost safety) — authenticating via AWS OIDC (`aws-actions/configure-aws-credentials`), running `terraform init` / `validate`, building & pushing `api`/`worker`/`frontend` images to ECR, and running `terraform plan` + `apply` using shared S3 remote state (`use_lockfile = true`). The Qdrant Cloud API key is injected via Terraform write-only `secret_string_wo` + `ephemeral` variable into AWS Secrets Manager (never stored in `terraform.tfstate`).
  - Configure **GitHub Repository Variables** (`Settings → Secrets and variables → Actions → Variables`): `ENABLE_AWS_DEPLOY` (`true` to deploy on push, `false`/unset to pause), `TF_VAR_QDRANT_URL` (`https://<cluster-id>.us-west-2-0.aws.cloud.qdrant.io:6333`), `TF_VAR_ALERT_EMAIL`, `TF_VAR_ADMIN_EMAIL`, `TF_VAR_ENVIRONMENT` (`demo`), and optionally `TF_VAR_QDRANT_API_KEY_VERSION` (`1`, bump to rotate) and `AWS_DEPLOY_ROLE_ARN`.
  - Configure **GitHub Repository Secrets** (`Settings → Secrets and variables → Actions → Secrets`): `TF_VAR_QDRANT_API_KEY` (your Qdrant Cloud API key).
  - Push to `main` and grab `App URL` and `API Docs` from the GitHub Actions **Job Summary**.
- **Verify Live Deployment:**
  - Confirm the SNS alert email sent to `TF_VAR_ALERT_EMAIL` so AWS Budgets (`$1.15` / `₹100` cap) and CloudWatch alarms are active.
  - Retrieve the auto-generated cloud admin password from AWS Secrets Manager (same command as Step 4 of Option B below), log in at `App URL`, verify sidebar System Health (`postgres: ok`, `qdrant: ok`, `sqs: ok`, `bedrock: configured`), upload a document (Spot worker auto-scales `0 → 1` in ~1–2 min), and test **Chat** & **Hybrid Retrieval Test**.
- **Destroy ([.github/workflows/destroy.yaml](.github/workflows/destroy.yaml)):** Manual-only (`workflow_dispatch`, never runs on push). Trigger from branch `main`, type the exact word `destroy` to tear down all Terraform-managed AWS resources, and flip `ENABLE_AWS_DEPLOY=false` so future pushes don't auto-redeploy. *(Your remote state S3 bucket and external Qdrant Cloud cluster are preserved at `$0` idle.)*

### Option B — Local CLI Session Workflow (`scripts/aws_session.sh`)

```bash
# 1. Configure variables
cp infrastructure/terraform/terraform.tfvars.example infrastructure/terraform/terraform.tfvars
# Edit qdrant_url, alert_email, admin_email in git-ignored terraform.tfvars
# and export TF_VAR_qdrant_api_key without saving it to shell history:
read -rsp "Qdrant API Key: " TF_VAR_qdrant_api_key && export TF_VAR_qdrant_api_key && echo

# 2. Create ECR repos & push Docker images tagged with the current git SHA
./scripts/aws_session.sh bootstrap-ecr

# 3. Preview Terraform plan (optional) and provision full AWS stack
./scripts/aws_session.sh plan
./scripts/aws_session.sh up

# 4. Retrieve auto-generated cloud admin password from AWS Secrets Manager
SECRET_NAME=$(aws secretsmanager list-secrets --region us-west-2 \
  --query "SecretList[?starts_with(Name, 'rag-platform-demo-app-secrets-')].Name" \
  --output text)
aws secretsmanager get-secret-value --region us-west-2 --secret-id "$SECRET_NAME" \
  --query SecretString --output text | jq -r .admin_password

# 5. ALWAYS tear down immediately after your <= 3-hour session ($0 idle cost!)
./scripts/aws_session.sh down
```
