# RAG Platform: Document Q&A on AWS

[![CI/CD](https://img.shields.io/badge/CI%2FCD-GitHub_Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yaml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Amazon Bedrock](https://img.shields.io/badge/Amazon_Bedrock-Nova_%2B_Titan_%2B_Rerank-FF9900?logo=amazonwebservices&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A multi-tenant Retrieval-Augmented Generation platform with asynchronous document ingestion, hybrid retrieval, reranking and streamed, cited answers. It is provisioned with Terraform on AWS (`us-west-2`).

## Features

- **Auth and isolation:** Argon2id, JWT, per-user knowledge bases and chats, rate limiting.
- **Ingestion:** Docling parsing with OCR and table extraction, token-aware chunking, SHA-256 deduplication, SQS FIFO with dead-letter queue.
- **Retrieval:** Titan Embed V2 (dense) and BM25 (sparse) fused with RRF, Amazon Rerank 1.0, neighbor-chunk expansion.
- **Answering:** LangGraph workflow with query planning, multi-hop and aggregation paths, a deterministic clock-arithmetic tool, inline citations and SSE streaming.
- **Operations:** Terraform, GitHub Actions with OIDC, scale-to-zero Spot workers, AWS Budgets alerts.

## Architecture

![RAG Platform AWS Architecture](rag-platform-aws-architecture.svg)

| Layer | Stack |
|---|---|
| Frontend | Streamlit on ECS Fargate behind an ALB |
| API | FastAPI, Pydantic v2 on ECS Fargate |
| Ingestion | SQS FIFO, Docling worker on Fargate Spot |
| Storage | S3, RDS PostgreSQL 16, Qdrant Cloud |
| Models | Nova 2 Lite (answers), Nova Micro (planning), Titan Embed V2, Rerank 1.0 |

## Evaluation

**Retrieval** (historical 30-query golden-set run; the benchmark scripts are no longer in the repo): 96.15% Recall@3 and 100% rejection of unanswerable queries at a rerank threshold of `0.05`.

**Reasoning** (one short multi-part story, 3 runs):

| Capability | Result |
|---|---|
| Direct retrieval and paraphrase | Pass |
| Conflicting evidence and comparison | Pass |
| Unanswerable and partially answerable | Pass |
| Aggregation | Pass |
| Multi-hop and ambiguous questions | Partial |
| Temporal reasoning | Fail |
| False premise and follow-up | Fail |
| Prompt injection | **Fail** |

## Known Limitations

- **Prompt injection:** instructions hidden in an uploaded document can change the answer. Per-user isolation limits this to the uploader's own knowledge base, but do not rely on answers from untrusted documents. Amazon Bedrock Guardrails (prompt-attack filter, Standard tier, High strength) blocked 0/20 prose-embedded injections, so it was removed.
- **Reasoning:** clock drift over time, false premises and riddles can produce confident wrong answers.
- **Test scope:** the reasoning document is small, so those results do not measure retrieval at scale.

## Quick Start

Requires `uv`, `make`, Docker with Compose, Terraform 1.11 or later, and AWS CLI v2 with Bedrock access in `us-west-2`.

**Offline checks (no AWS credentials):**

```bash
git clone https://github.com/AadarshPandey/ragflow.git
cd ragflow
make sync
make lint typecheck test-cov tf-validate compose-validate
```

Database tests use a separate `rag_test` PostgreSQL database. Create and migrate it once before running them:

```bash
docker exec rag-postgres psql -U rag -d postgres -c "CREATE DATABASE rag_test;"
RAG_DATABASE_URL=postgresql+psycopg://rag:rag@localhost:5432/rag_test uv run alembic upgrade head
```

**Local stack:**

```bash
cp .env.example .env
aws configure
aws s3 mb s3://<your-dev-bucket> --region us-west-2
uv run python scripts/setup_sqs_dev.py --region us-west-2
# Add RAG_S3_BUCKET, RAG_SQS_QUEUE_URL and RAG_SQS_DLQ_URL to .env
make up
```

- UI: `http://localhost:8501`
- API docs: `http://localhost:8000/api/v1/docs`
- Default local login: `admin@ragplatform.local` / `ChangeMeAdmin123!`
- Stop: `make down`

## Deploy to AWS

1. Enable Bedrock access for Nova 2 Lite, Nova Micro, Titan Embed V2 and Rerank 1.0.
2. Create a Qdrant Cloud cluster in `us-west-2`. Free-tier clusters are suspended after about 7 days of inactivity.
3. Set your state bucket in [`providers.tf`](infrastructure/terraform/providers.tf), then run `./scripts/bootstrap_state_bucket.sh`.

**CLI:**

```bash
cp infrastructure/terraform/terraform.tfvars.example infrastructure/terraform/terraform.tfvars
# Edit terraform.tfvars
read -rsp "Qdrant API Key: " TF_VAR_qdrant_api_key && export TF_VAR_qdrant_api_key && echo
./scripts/aws_session.sh bootstrap-ecr
./scripts/aws_session.sh up
./scripts/aws_session.sh down   # tear down after use
```

The cloud admin password is stored in AWS Secrets Manager.

**GitHub Actions:** pushes to `main` deploy when `ENABLE_AWS_DEPLOY=true`. **Set it back to `false` after teardown**, or the next push redeploys and incurs cost. Set the variables `TF_VAR_QDRANT_URL`, `TF_VAR_ALERT_EMAIL` and `TF_VAR_ADMIN_EMAIL`, and the secret `TF_VAR_QDRANT_API_KEY`. See [`ci.yaml`](.github/workflows/ci.yaml) for the workflow and [`destroy.yaml`](.github/workflows/destroy.yaml) for teardown.

**Cost:** about $0.47–$0.68 for a 3-hour session.

## Project Layout

```text
backend/         FastAPI app and services
rag/             Retrieval, models and LangGraph workflow
ingestion/       Parsing, chunking and queue worker
database/        Models and Alembic migrations
messaging/       SQS client
storage/         S3 operations
frontend/        Streamlit UI
infrastructure/  Docker and Terraform
scripts/         Setup and lifecycle tools
tests/           Unit, API and security tests
```

## License

MIT. See [LICENSE](LICENSE).
