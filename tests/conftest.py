"""Root pytest configuration isolating DB-backed tests onto a dedicated *_test database."""

from __future__ import annotations

import os
from urllib.parse import urlparse

DEFAULT_TEST_DATABASE_URL = "postgresql+psycopg://rag:rag@localhost:5432/rag_test"


def _db_name_from_url(url: str) -> str:
    return urlparse(url).path.lstrip("/")


def _is_test_db_url(url: str) -> bool:
    name = _db_name_from_url(url)
    return name == "test" or name.endswith("_test")


def _configure_test_database_url() -> None:
    override = os.getenv("TEST_DATABASE_URL", "").strip()
    if override:
        if not _is_test_db_url(override):
            bad_name = _db_name_from_url(override)
            raise RuntimeError(
                f"TEST_DATABASE_URL must target a *_test database, got {bad_name!r}."
            )
        os.environ["RAG_DATABASE_URL"] = override
        return

    current = os.getenv("RAG_DATABASE_URL", "").strip()
    if current and _is_test_db_url(current):
        return

    os.environ["RAG_DATABASE_URL"] = DEFAULT_TEST_DATABASE_URL


_configure_test_database_url()
