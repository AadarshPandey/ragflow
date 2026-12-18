"""Typed error hierarchy for ingestion failure classification."""

from __future__ import annotations


class IngestionError(Exception):
    """Base error raised during document ingestion."""

    def __init__(self, error_type: str, message: str) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.message = message


class PermanentIngestionError(IngestionError):
    """Non-retryable failure (corrupt/encrypted file, empty doc, unsupported format)."""


class TransientIngestionError(IngestionError):
    """Retryable infrastructure failure (S3 timeout, Qdrant 5xx, DB reset)."""


class JobCanceledError(IngestionError):
    """Raised when cancel_requested is observed between ingestion stages."""

    def __init__(self, message: str = "Document ingestion was canceled by user.") -> None:
        super().__init__("CANCELED", message)
