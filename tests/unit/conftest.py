"""Shared explicit test helpers for unit and API tests (no hidden autouse magic)."""

from __future__ import annotations

from typing import Any

from sqlalchemy import text

from database.connection import DatabaseManager


async def truncate_all_tables(db: DatabaseManager) -> None:
    """Reset all application tables cleanly between PostgreSQL-backed tests."""
    db_name = db.engine.url.database or ""
    if not (db_name == "test" or db_name.endswith("_test")):
        raise RuntimeError(
            f"Refusing to truncate non-test database {db_name!r}; expected 'test' or '*_test'."
        )
    async with db.engine.begin() as conn:
        await conn.execute(
            text(
                "TRUNCATE chat_messages, chat_sessions, ingestion_job_events, "
                "ingestion_jobs, documents, knowledge_bases, users CASCADE"
            )
        )


class MissingBucketError(Exception):
    """Fake boto3 S3 NoSuchBucket exception for unit tests."""


class _MissingBucketExceptions:
    NoSuchBucket = MissingBucketError


class MissingBucketS3Boto:
    """Fake boto3 S3 client whose paginate() and upload_fileobj() raise NoSuchBucket."""

    exceptions = _MissingBucketExceptions()

    def get_paginator(self, _name: str) -> Any:
        class _Paginator:
            def paginate(self, **_kwargs: Any) -> list[dict[str, Any]]:
                raise MissingBucketError("The specified bucket does not exist")

        return _Paginator()

    def upload_fileobj(self, *_args: Any, **_kwargs: Any) -> None:
        raise MissingBucketError("The specified bucket does not exist")
