.PHONY: help sync lint typecheck test test-cov migrate up down logs compose-validate tf-fmt tf-validate

COMPOSE := docker compose -f infrastructure/docker-compose.yml
TF_DIR  := infrastructure/terraform

help:
	@echo "RAG Platform Makefile Targets:"
	@echo "  make sync             - Sync Python 3.12 virtualenv via uv"
	@echo "  make lint             - Run ruff linter & format check"
	@echo "  make typecheck        - Run mypy static type checker"
	@echo "  make test             - Run unit & API test suite"
	@echo "  make test-cov         - Run test suite with >= 70% coverage enforcement"
	@echo "  make migrate          - Run Alembic migrations to head"
	@echo "  make up               - Build and start full local Docker Compose stack"
	@echo "  make down             - Stop local Docker Compose stack"
	@echo "  make logs             - Tail Docker Compose logs"
	@echo "  make compose-validate - Validate Docker Compose configuration syntax"
	@echo "  make tf-fmt           - Format Terraform files recursively"
	@echo "  make tf-validate      - Validate Terraform modules (use ./scripts/aws_session.sh for plan/up/down)"

sync:
	uv sync --python 3.12 --group api --group worker --group frontend --group dev

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy backend database ingestion messaging rag storage scripts

test:
	RAG_ENV=test RAG_LOAD_MODELS_ON_STARTUP=false uv run pytest -v

test-cov:
	RAG_ENV=test RAG_LOAD_MODELS_ON_STARTUP=false uv run pytest \
		--cov=backend/services --cov=rag --cov=messaging --cov=storage --cov=ingestion \
		--cov-report=term-missing --cov-fail-under=70

migrate:
	uv run alembic upgrade head

up:
	$(COMPOSE) up -d --build

down:
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f

compose-validate:
	$(COMPOSE) config -q

tf-fmt:
	terraform -chdir=$(TF_DIR) fmt -recursive

tf-validate:
	terraform -chdir=$(TF_DIR) fmt -check -recursive
	terraform -chdir=$(TF_DIR) init -backend=false
	terraform -chdir=$(TF_DIR) validate
