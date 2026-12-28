"""Application configuration via pydantic-settings (single Settings source)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_INSECURE_DEFAULT_JWT_SECRET = "local-dev-insecure-secret-key-change-me-32bytes!"
_INSECURE_JWT_SECRETS = frozenset(
    {
        _INSECURE_DEFAULT_JWT_SECRET,
        "change-me-in-production-use-at-least-32-random-bytes",
    }
)
_INSECURE_DEFAULT_ADMIN_PASSWORD = "ChangeMeAdmin123!"


class Settings(BaseSettings):
    """Centralized application settings loaded from environment with RAG_ prefix."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- App ---
    env: Literal["local", "aws", "test"] = "local"
    app_name: str = "RAG Platform API"
    app_version: str = "0.1.0"
    api_prefix: str = "/api/v1"
    log_level: str = "INFO"
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost",
            "http://localhost:8501",
            "http://127.0.0.1:8501",
        ]
    )
    allow_registration: bool = True
    max_upload_mb: int = Field(default=50, ge=1, le=500)
    max_pages: int = Field(default=500, ge=1, le=5000)
    load_models_on_startup: bool = True
    rate_limit_enabled: bool = True
    auth_rate_limit_rpm: int = Field(default=20, ge=1, le=600)
    chat_rate_limit_rpm: int = Field(default=60, ge=1, le=600)

    # --- Auth ---
    jwt_secret: str = Field(
        default=_INSECURE_DEFAULT_JWT_SECRET,
        min_length=16,
    )
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = Field(default=60, ge=5, le=1440)
    admin_email: str = "admin@ragplatform.local"
    admin_password: str = _INSECURE_DEFAULT_ADMIN_PASSWORD

    # --- PostgreSQL ---
    database_url: str = "postgresql+psycopg://rag:rag@localhost:5432/rag"
    db_pool_size: int = 5
    db_max_overflow: int = 5
    db_echo: bool = False

    # --- AWS & S3 ---
    aws_region: str = "us-west-2"
    s3_bucket: str = "rag-platform-docs-dev"
    s3_endpoint_url: str | None = None
    s3_presigned_expire_s: int = 300

    # --- Amazon SQS FIFO ---
    sqs_queue_url: str = ""
    sqs_dlq_url: str = ""
    sqs_visibility_timeout_s: int = Field(default=120, ge=30, le=43200)
    sqs_wait_time_s: int = Field(default=20, ge=0, le=20)
    sqs_max_receive_count: int = Field(default=3, ge=1, le=10)
    sqs_endpoint_url: str | None = None

    # --- Qdrant ---
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "chunks_titan_v2_512"

    # --- Embeddings & Reranker (Serverless Amazon Bedrock in us-west-2 + local BM25) ---
    embedding_model: str = "amazon.titan-embed-text-v2:0"
    embedding_dim: int = 512
    bedrock_embedding_region: str | None = None
    embedding_timeout_s: int = Field(default=15, ge=3, le=120)
    embedding_max_concurrency: int = Field(default=6, ge=1, le=32)
    embedding_max_retries: int = Field(default=4, ge=0, le=10)
    sparse_model: str = "Qdrant/bm25"
    reranker_model: str = "amazon.rerank-v1:0"
    bedrock_rerank_region: str | None = None
    rerank_timeout_s: int = Field(default=15, ge=3, le=120)
    rerank_max_retries: int = Field(default=4, ge=0, le=10)
    embedding_batch_size: int = Field(default=32, ge=1, le=256)

    # --- Two-Tier LLM (Amazon Bedrock Converse API in us-west-2) ---
    # Answer tier: Amazon Nova 2 Lite (1M context, extended reasoning at 'low' effort)
    # Helper tier: Amazon Nova Micro (fast deterministic Query Planner & Hop-2 Evidence Check)
    bedrock_model_id: str = "global.amazon.nova-2-lite-v1:0"
    bedrock_helper_model_id: str = "us.amazon.nova-micro-v1:0"
    bedrock_region: str | None = None
    llm_reasoning_effort: Literal["off", "low", "medium", "high"] = "low"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    llm_max_tokens: int = Field(default=4096, ge=64, le=8192)
    helper_llm_max_tokens: int = Field(default=512, ge=64, le=2048)
    llm_timeout_s: int = Field(default=60, ge=5, le=300)
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    # --- RAG ---
    retrieval_candidates: int = Field(default=50, ge=5, le=100)
    retrieval_top_k: int = Field(default=10, ge=1, le=30)
    score_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
    history_turns: int = Field(default=4, ge=0, le=20)
    context_token_budget: int = Field(default=6000, ge=500, le=32000)
    history_token_budget: int = Field(default=1000, ge=200, le=3000)
    max_retrieval_hops: int = Field(default=2, ge=1, le=3)
    neighbor_window: int = Field(default=1, ge=0, le=3)
    aggregation_top_k: int = Field(default=25, ge=5, le=50)
    # Keep False on standard AWS Bedrock Rerank 1.0 quotas (~2-3 RPM) to guarantee 1 Rerank call
    # per turn (using enriched multi-query rerank + Qdrant top-1 coverage rescue). Enable True
    # only on accounts with elevated Bedrock Rerank TPS quotas.
    rerank_per_sub_query: bool = False
    not_found_message: str = "I could not find the answer in the provided knowledge base documents."

    # --- Worker & Reliability ---
    worker_heartbeat_interval_s: int = 15
    worker_visibility_extend_interval_s: int = 45
    worker_reaper_interval_s: int = 60
    worker_stale_job_minutes: int = 5
    worker_queued_requeue_minutes: int = 10
    worker_heartbeat_file: str = "/tmp/worker_heartbeat"

    @field_validator(
        "qdrant_api_key",
        "s3_endpoint_url",
        "sqs_endpoint_url",
        "bedrock_region",
        "bedrock_embedding_region",
        "bedrock_rerank_region",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def validate_api_security(self) -> None:
        """Ensure the API never starts in AWS mode with local-dev auth defaults.

        Called by ``backend.main.create_app`` rather than ``Settings.__init__`` so
        least-privilege processes (such as the ingestion worker and reindex CLI) can
        load settings under ``RAG_ENV=aws`` without receiving ``RAG_JWT_SECRET`` or
        ``RAG_ADMIN_PASSWORD``.
        """
        if self.env == "aws":
            if self.jwt_secret in _INSECURE_JWT_SECRETS:
                raise ValueError("RAG_JWT_SECRET must be set to a unique secret when RAG_ENV=aws")
            if self.admin_password == _INSECURE_DEFAULT_ADMIN_PASSWORD:
                raise ValueError(
                    "RAG_ADMIN_PASSWORD must not use the local dev default when RAG_ENV=aws"
                )

    @property
    def effective_bedrock_region(self) -> str:
        return self.bedrock_region or self.aws_region

    @property
    def effective_bedrock_embedding_region(self) -> str:
        return self.bedrock_embedding_region or self.effective_bedrock_region

    @property
    def effective_bedrock_rerank_region(self) -> str:
        return self.bedrock_rerank_region or self.effective_bedrock_region

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
