"""Shared Pydantic request/response schemas."""

from __future__ import annotations

from pydantic import BaseModel


class PaginatedResponse[T](BaseModel):
    """Standard paginated response envelope."""

    items: list[T]
    total: int
    page: int = 1
    page_size: int = 20


__all__ = ["PaginatedResponse"]
