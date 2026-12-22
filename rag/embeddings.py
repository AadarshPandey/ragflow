"""Shared LangChain embedding factory: HuggingFaceEmbeddings (BGE) + FastEmbedSparse (BM25).

Both FastAPI (query encoding) and the ingestion worker (chunk encoding) MUST use this
module so dense normalization, BGE query prompt prefix, and sparse BM25 encoding stay identical.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse, SparseEmbeddings

from backend.config import Settings

logger = logging.getLogger(__name__)

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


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
) -> HybridEmbeddings:
    """Load BGE-small dense and fastembed BM25 sparse LangChain encoders once per process."""
    if dense is None:
        logger.info(
            "Loading LangChain HuggingFaceEmbeddings: %s on %s",
            settings.embedding_model,
            settings.embedding_device,
        )
        dense = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": settings.embedding_device},
            encode_kwargs={
                "batch_size": settings.embedding_batch_size,
                "normalize_embeddings": True,
            },
            query_encode_kwargs={
                "prompt": BGE_QUERY_INSTRUCTION,
                "normalize_embeddings": True,
            },
        )

    if sparse is None:
        logger.info("Loading LangChain FastEmbedSparse: %s", settings.sparse_model)
        sparse = FastEmbedSparse(model_name=settings.sparse_model)

    return HybridEmbeddings(dense=dense, sparse=sparse)
