"""Shared LangChain embedding factory: Bedrock Titan Embed V2 (512d) + FastEmbedSparse (BM25).

Both FastAPI (query encoding) and the ingestion worker (chunk encoding) MUST use this
module so dense Titan V2 dimensions/normalization and sparse BM25 encoding stay identical.
"""

from __future__ import annotations

import asyncio
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import BotoCoreError, ClientError
from langchain_core.embeddings import Embeddings
from langchain_qdrant import FastEmbedSparse, SparseEmbeddings

from backend.config import Settings

logger = logging.getLogger(__name__)

_NON_RETRYABLE_EMBED_CODES = frozenset(
    {
        "AccessDeniedException",
        "ValidationException",
        "ResourceNotFoundException",
        "UnrecognizedClientException",
    }
)


class EmbeddingUnavailableError(RuntimeError):
    """Raised when Amazon Bedrock embeddings fail, throttle, or are misconfigured."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


def _bedrock_embed_error(
    exc: Exception, model_id: str, region_name: str
) -> EmbeddingUnavailableError:
    if isinstance(exc, EmbeddingUnavailableError):
        return exc

    if isinstance(exc, ClientError):
        err = exc.response.get("Error", {})
        code = str(err.get("Code", "ClientError"))
        detail = str(err.get("Message", exc))
        retryable = code not in _NON_RETRYABLE_EMBED_CODES
        hint = ""
        if code == "AccessDeniedException":
            arn = f"arn:aws:bedrock:{region_name}::foundation-model/{model_id}"
            hint = f" (Ensure IAM grants bedrock:InvokeModel on {arn}.)"
        return EmbeddingUnavailableError(
            f"Amazon Bedrock Embeddings ({model_id}) failed ({code}): {detail}{hint}",
            retryable=retryable,
        )

    return EmbeddingUnavailableError(
        f"Amazon Bedrock Embeddings ({model_id}) is currently unavailable: {exc}",
        retryable=True,
    )


class BedrockTitanEmbeddings(Embeddings):
    """Thread-safe LangChain Embeddings adapter for Amazon Titan Text Embeddings V2.

    Uses a single reusable boto3 ``bedrock-runtime`` client with botocore adaptive retries
    and bounded concurrency for multi-chunk document embedding (avoiding unbounded
    fan-out throttling during large PDF ingestion).
    """

    def __init__(
        self,
        *,
        model_id: str = "amazon.titan-embed-text-v2:0",
        region_name: str = "us-west-2",
        dimensions: int = 512,
        normalize: bool = True,
        max_concurrency: int = 6,
        timeout_s: float = 15.0,
        max_retries: int = 4,
        client: Any | None = None,
    ) -> None:
        self._model_id = model_id
        self._region_name = region_name
        self._dimensions = dimensions
        self._normalize = normalize
        self._max_concurrency = max(1, max_concurrency)
        self._client = client or boto3.client(
            "bedrock-runtime",
            region_name=region_name,
            config=BotoConfig(
                connect_timeout=min(timeout_s, 10.0),
                read_timeout=timeout_s,
                retries={"max_attempts": max_retries + 1, "mode": "adaptive"},
                max_pool_connections=max(16, self._max_concurrency * 2),
            ),
        )

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        client: Any | None = None,
    ) -> BedrockTitanEmbeddings:
        return cls(
            model_id=settings.embedding_model,
            region_name=settings.effective_bedrock_embedding_region,
            dimensions=settings.embedding_dim,
            normalize=True,
            max_concurrency=settings.embedding_max_concurrency,
            timeout_s=float(settings.embedding_timeout_s),
            max_retries=settings.embedding_max_retries,
            client=client,
        )

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def region_name(self) -> str:
        return self._region_name

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _embed_single(self, text: str) -> list[float]:
        # Titan V2 rejects empty inputText; sanitize NUL bytes and preserve non-empty fallback.
        cleaned = text.replace("\x00", "").strip() or " "
        payload = json.dumps(
            {
                "inputText": cleaned,
                "dimensions": self._dimensions,
                "normalize": self._normalize,
            }
        )
        try:
            response = self._client.invoke_model(
                modelId=self._model_id,
                body=payload,
                contentType="application/json",
                accept="application/json",
            )
            raw_body = response["body"].read()
            parsed = json.loads(raw_body)
        except (ClientError, BotoCoreError) as exc:
            raise _bedrock_embed_error(exc, self._model_id, self._region_name) from exc

        embedding = parsed.get("embedding")
        if not isinstance(embedding, list) or len(embedding) != self._dimensions:
            raise EmbeddingUnavailableError(
                f"Amazon Bedrock Embeddings ({self._model_id}) returned invalid vector "
                f"(expected {self._dimensions} dimensions).",
                retryable=False,
            )
        return [float(v) for v in embedding]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_single(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if len(texts) == 1 or self._max_concurrency == 1:
            return [self._embed_single(text) for text in texts]
        workers = min(self._max_concurrency, len(texts))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(self._embed_single, texts))

    async def aembed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self._embed_single, text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if len(texts) == 1 or self._max_concurrency == 1:
            return [await self.aembed_query(text) for text in texts]
        semaphore = asyncio.Semaphore(self._max_concurrency)

        async def _bounded(text: str) -> list[float]:
            async with semaphore:
                return await asyncio.to_thread(self._embed_single, text)

        return list(await asyncio.gather(*(_bounded(t) for t in texts)))


@dataclass(frozen=True, slots=True)
class HybridEmbeddings:
    """Bundle holding LangChain dense Embeddings and Qdrant SparseEmbeddings."""

    dense: Embeddings
    sparse: SparseEmbeddings


def build_embeddings(
    settings: Settings,
    *,
    dense: Embeddings | None = None,
    sparse: SparseEmbeddings | None = None,
    bedrock_client: Any | None = None,
) -> HybridEmbeddings:
    """Initialize serverless Bedrock Titan V2 dense and local FastEmbedSparse BM25 encoders."""
    if dense is None:
        logger.info(
            "Initializing BedrockTitanEmbeddings: %s (%dd) in %s",
            settings.embedding_model,
            settings.embedding_dim,
            settings.effective_bedrock_embedding_region,
        )
        dense = BedrockTitanEmbeddings.from_settings(settings, client=bedrock_client)

    if sparse is None:
        logger.info("Loading LangChain FastEmbedSparse: %s", settings.sparse_model)
        sparse = FastEmbedSparse(model_name=settings.sparse_model)

    return HybridEmbeddings(dense=dense, sparse=sparse)
