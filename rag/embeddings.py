"""Single shared factory for BGE-small dense + Qdrant/bm25 sparse encoders.

Both FastAPI (query encoding) and the ingestion worker (chunk encoding) MUST use this
module so dense normalization, query prompt prefix, and sparse BM25 encoding stay identical.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Protocol

from fastembed import SparseTextEmbedding
from sentence_transformers import SentenceTransformer

from backend.config import Settings

logger = logging.getLogger(__name__)

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@dataclass(frozen=True, slots=True)
class SparseVectorData:
    """Portable sparse vector representation convertible to Qdrant SparseVector."""

    indices: list[int]
    values: list[float]


class EmbeddingProviderProtocol(Protocol):
    """Interface implemented by HybridEmbeddingProvider and deterministic test fakes."""

    def embed_documents(
        self, texts: list[str]
    ) -> tuple[list[list[float]], list[SparseVectorData]]: ...

    def embed_query(self, query: str) -> tuple[list[float], SparseVectorData]: ...


class HybridEmbeddingProvider:
    """Loads BGE-small dense and fastembed BM25 sparse models once per process."""

    def __init__(
        self,
        *,
        dense_model_name: str = "BAAI/bge-small-en-v1.5",
        sparse_model_name: str = "Qdrant/bm25",
        device: str = "cpu",
        batch_size: int = 32,
        dense_encoder: Any | None = None,
        sparse_encoder: Any | None = None,
    ) -> None:
        self._batch_size = batch_size

        if dense_encoder is not None:
            self._dense = dense_encoder
        else:
            logger.info("Loading dense embedding model: %s on %s", dense_model_name, device)
            self._dense = SentenceTransformer(dense_model_name, device=device)

        if sparse_encoder is not None:
            self._sparse = sparse_encoder
        else:
            logger.info("Loading sparse BM25 model: %s", sparse_model_name)
            self._sparse = SparseTextEmbedding(model_name=sparse_model_name)

    @classmethod
    def from_settings(cls, settings: Settings) -> HybridEmbeddingProvider:
        return cls(
            dense_model_name=settings.embedding_model,
            sparse_model_name=settings.sparse_model,
            device=settings.embedding_device,
            batch_size=settings.embedding_batch_size,
        )

    def embed_documents(self, texts: list[str]) -> tuple[list[list[float]], list[SparseVectorData]]:
        """Encode document chunks with normalized BGE dense + BM25 sparse vectors."""
        if not texts:
            return [], []
        dense_raw = self._dense.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        dense_vecs: list[list[float]] = [[float(v) for v in row] for row in dense_raw.tolist()]
        sparse_vecs = [
            SparseVectorData(
                indices=[int(i) for i in sp.indices.tolist()],
                values=[float(v) for v in sp.values.tolist()],
            )
            for sp in self._sparse.embed(texts)
        ]
        return dense_vecs, sparse_vecs

    def embed_query(self, query: str) -> tuple[list[float], SparseVectorData]:
        """Encode a search query using BGE query instruction prefix + BM25 query_embed."""
        dense_raw = self._dense.encode(
            query,
            prompt=BGE_QUERY_INSTRUCTION,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        dense_vec: list[float] = [float(v) for v in dense_raw.tolist()]
        sparse_raw = next(iter(self._sparse.query_embed(query)))
        sparse_vec = SparseVectorData(
            indices=[int(i) for i in sparse_raw.indices.tolist()],
            values=[float(v) for v in sparse_raw.values.tolist()],
        )
        return dense_vec, sparse_vec
