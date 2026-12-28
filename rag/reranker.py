"""LangChain AWS BedrockRerank BaseDocumentCompressor (Amazon Rerank 1.0 in us-west-2)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from botocore.config import Config as BotoConfig
from botocore.exceptions import BotoCoreError, ClientError
from langchain_aws import BedrockRerank
from langchain_core.callbacks import Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document
from pydantic import ConfigDict, Field

from backend.config import Settings

logger = logging.getLogger(__name__)

# One billable Amazon Bedrock Rerank query covers up to 100 document chunks.
MAX_BEDROCK_RERANK_DOCS = 100

# Amazon Rerank 1.0 outputs calibrated probabilities that can dip to ~0.0005-0.002 on short or
# paraphrased queries targeting a small passage inside a long multi-topic chunk, while true
# out-of-domain negatives stay flat around <= 0.00002. Rescue a lone dominant top-1 hit when
# threshold filtering returns nothing, top1 >= 0.0004, and top1 beats rank-2 by >= 5x.
_DOMINANT_SIGNAL_MAX_THRESHOLD = 0.1
_DOMINANT_SIGNAL_MIN_SCORE = 0.0004
_DOMINANT_SIGNAL_MIN_RATIO = 5.0

_NON_RETRYABLE_RERANK_CODES = frozenset(
    {
        "AccessDeniedException",
        "ValidationException",
        "ResourceNotFoundException",
        "UnrecognizedClientException",
    }
)


class RerankerUnavailableError(RuntimeError):
    """Raised when Amazon Bedrock Rerank is throttled, unreachable, or misconfigured."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


def build_bedrock_rerank_arn(model_id: str, region_name: str) -> str:
    """Resolve a Bedrock rerank model ID or ARN to a full regional foundation-model ARN."""
    cleaned = model_id.strip()
    if cleaned.startswith("arn:"):
        return cleaned
    return f"arn:aws:bedrock:{region_name}::foundation-model/{cleaned}"


def bedrock_rerank_error_to_unavailable(
    exc: Exception,
    model_arn: str,
) -> RerankerUnavailableError:
    """Translate botocore Bedrock Rerank failures into actionable RerankerUnavailableError."""
    if isinstance(exc, RerankerUnavailableError):
        return exc

    if isinstance(exc, ClientError):
        err = exc.response.get("Error", {})
        code = str(err.get("Code", "ClientError"))
        detail = str(err.get("Message", exc))
        retryable = code not in _NON_RETRYABLE_RERANK_CODES
        hint = ""
        if code == "AccessDeniedException":
            hint = (
                " (Ensure IAM grants bedrock:Rerank on '*' and bedrock:InvokeModel on "
                f"{model_arn}.)"
            )
        return RerankerUnavailableError(
            f"Amazon Bedrock Rerank ({model_arn}) failed ({code}): {detail}{hint}",
            retryable=retryable,
        )

    return RerankerUnavailableError(
        f"Amazon Bedrock Rerank ({model_arn}) is currently unavailable: {exc}",
        retryable=True,
    )


class BedrockDocumentReranker(BaseDocumentCompressor):
    """LangChain BaseDocumentCompressor backed by langchain-aws BedrockRerank.

    Wraps Amazon Rerank 1.0 (``amazon.rerank-v1:0`` in ``us-west-2``), maps ``relevance_score``
    to ``rerank_score`` on non-mutating Document copies, and applies ``score_threshold`` gating
    so zero surviving chunks cleanly trigger LangGraph's ``no_context`` short-circuit.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model_id: str = "amazon.rerank-v1:0"
    region_name: str = "us-west-2"
    top_n: int = 5
    score_threshold: float = 0.05
    timeout_s: float = 15.0
    max_retries: int = 4
    client: Any | None = Field(default=None, exclude=True)
    reranker: BedrockRerank | None = Field(default=None, exclude=True)

    @property
    def model_arn(self) -> str:
        return build_bedrock_rerank_arn(self.model_id, self.region_name)

    def model_post_init(self, __context: Any) -> None:
        if self.reranker is None:
            logger.info(
                "Initializing LangChain BedrockRerank: %s in %s",
                self.model_id,
                self.region_name,
            )
            kwargs: dict[str, Any] = {
                "model_arn": self.model_arn,
                "region_name": self.region_name,
                "top_n": self.top_n,
                "config": BotoConfig(
                    connect_timeout=min(self.timeout_s, 10.0),
                    read_timeout=self.timeout_s,
                    retries={"max_attempts": self.max_retries + 1, "mode": "adaptive"},
                ),
            }
            if self.client is not None:
                kwargs["client"] = self.client
            self.reranker = BedrockRerank(**kwargs)

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        client: Any | None = None,
    ) -> BedrockDocumentReranker:
        return cls(
            model_id=settings.reranker_model,
            region_name=settings.effective_bedrock_rerank_region,
            top_n=settings.retrieval_top_k,
            score_threshold=settings.score_threshold,
            timeout_s=float(settings.rerank_timeout_s),
            max_retries=settings.rerank_max_retries,
            client=client,
        )

    def with_overrides(
        self,
        *,
        top_n: int | None = None,
        score_threshold: float | None = None,
    ) -> BedrockDocumentReranker:
        """Return a lightweight shallow copy sharing the initialized BedrockRerank client."""
        updates: dict[str, Any] = {}
        if top_n is not None:
            updates["top_n"] = top_n
        if score_threshold is not None:
            updates["score_threshold"] = score_threshold
        if not updates:
            return self
        return self.model_copy(update=updates)

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> Sequence[Document]:
        """Rerank candidate Documents via Amazon Bedrock Rerank 1.0 and filter by threshold."""
        del callbacks
        if not documents:
            return []

        assert self.reranker is not None
        capped = list(documents[:MAX_BEDROCK_RERANK_DOCS])
        try:
            ranked = self.reranker.rerank(
                documents=capped,
                query=query,
                top_n=self.top_n,
            )
        except (ClientError, BotoCoreError) as exc:
            raise bedrock_rerank_error_to_unavailable(exc, self.model_arn) from exc

        scored: list[Document] = []
        all_ranked: list[tuple[float, int]] = []
        for item in ranked:
            idx = int(item["index"])
            score = float(item["relevance_score"])
            all_ranked.append((score, idx))
            if score >= self.score_threshold:
                orig = capped[idx]
                meta = dict(orig.metadata)
                meta["rerank_score"] = score
                meta["relevance_score"] = score
                scored.append(Document(page_content=orig.page_content, metadata=meta))

        if not scored and all_ranked and self.score_threshold <= _DOMINANT_SIGNAL_MAX_THRESHOLD:
            all_ranked.sort(key=lambda pair: pair[0], reverse=True)
            top1_score, top1_idx = all_ranked[0]
            second_score = all_ranked[1][0] if len(all_ranked) >= 2 else 0.0
            if top1_score >= _DOMINANT_SIGNAL_MIN_SCORE and (
                len(all_ranked) == 1
                or top1_score >= max(second_score, 1e-6) * _DOMINANT_SIGNAL_MIN_RATIO
            ):
                orig = capped[top1_idx]
                meta = dict(orig.metadata)
                meta["rerank_score"] = top1_score
                meta["relevance_score"] = top1_score
                scored.append(Document(page_content=orig.page_content, metadata=meta))

        scored.sort(key=lambda d: float(d.metadata.get("rerank_score", 0.0)), reverse=True)
        return scored[: self.top_n]
