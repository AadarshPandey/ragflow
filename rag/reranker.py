"""Cross-encoder reranker (BAAI/bge-reranker-base) with sigmoid normalization."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Protocol

import torch
from sentence_transformers import CrossEncoder

from backend.config import Settings
from rag.vector_store import RetrievedChunk

logger = logging.getLogger(__name__)


class RerankerProtocol(Protocol):
    """Interface implemented by CrossEncoderReranker and deterministic test fakes."""

    async def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int = 6,
        score_threshold: float = 0.35,
    ) -> list[RetrievedChunk]: ...


class CrossEncoderReranker:
    """Loads BAAI/bge-reranker-base once per process and scores candidates off the event loop."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        device: str = "cpu",
        max_length: int = 512,
        model: Any | None = None,
    ) -> None:
        if model is not None:
            self._model = model
        else:
            logger.info("Loading CrossEncoder reranker: %s on %s", model_name, device)
            self._model = CrossEncoder(
                model_name,
                device=device,
                max_length=max_length,
                activation_fn=torch.nn.Sigmoid(),
            )

    @classmethod
    def from_settings(cls, settings: Settings) -> CrossEncoderReranker:
        return cls(
            model_name=settings.reranker_model,
            device=settings.embedding_device,
            max_length=512,
        )

    def _predict_sync(self, pairs: list[tuple[str, str]]) -> list[float]:
        scores = self._model.predict(pairs)
        return [float(s) for s in scores]

    async def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int = 6,
        score_threshold: float = 0.35,
    ) -> list[RetrievedChunk]:
        """Score (query, candidate) pairs in a worker thread, filter by threshold, return top_k."""
        if not candidates:
            return []

        pairs = [(query, c.content) for c in candidates]
        scores = await asyncio.to_thread(self._predict_sync, pairs)

        scored: list[RetrievedChunk] = []
        for candidate, score in zip(candidates, scores, strict=True):
            candidate.rerank_score = score
            if score >= score_threshold:
                scored.append(candidate)

        scored.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
        return scored[:top_k]
