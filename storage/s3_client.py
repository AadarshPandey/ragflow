"""AWS S3 storage client with streaming uploads, presigned GET, and prefix deletion."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from pathlib import Path
from typing import Any, Protocol

import boto3
from botocore.config import Config as BotoConfig

from backend.config import Settings

logger = logging.getLogger(__name__)


class S3BucketNotFoundError(RuntimeError):
    """Raised when the configured S3 bucket does not exist in AWS."""

    def __init__(self, bucket: str) -> None:
        self.bucket = bucket
        super().__init__(f"S3 bucket '{bucket}' does not exist.")


class _ReadableSeekable(Protocol):
    def read(self, size: int = -1, /) -> bytes: ...
    def seek(self, offset: int, whence: int = 0, /) -> int: ...


_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(filename: str) -> str:
    """Strip path traversal components and non-safe characters from client filenames."""
    base = Path(filename).name.strip()
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    return cleaned[:180] or "unnamed_file"


class S3StorageClient:
    """Async-friendly wrapper over boto3 S3 client using asyncio.to_thread."""

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self._bucket = settings.s3_bucket
        self._presigned_expire_s = settings.s3_presigned_expire_s
        if client is not None:
            self._client = client
        else:
            self._client = boto3.client(
                "s3",
                region_name=settings.aws_region,
                endpoint_url=settings.s3_endpoint_url,
                config=BotoConfig(
                    retries={"max_attempts": 3, "mode": "standard"},
                    signature_version="s3v4",
                ),
            )

    @property
    def bucket(self) -> str:
        return self._bucket

    @staticmethod
    def build_original_key(kb_id: uuid.UUID, doc_id: uuid.UUID, filename: str) -> str:
        safe = sanitize_filename(filename)
        return f"kb/{kb_id}/doc/{doc_id}/original/{safe}"

    @staticmethod
    def build_processed_key(kb_id: uuid.UUID, doc_id: uuid.UUID) -> str:
        return f"kb/{kb_id}/doc/{doc_id}/processed/docling.json"

    @staticmethod
    def build_document_prefix(kb_id: uuid.UUID, doc_id: uuid.UUID) -> str:
        return f"kb/{kb_id}/doc/{doc_id}/"

    @staticmethod
    def build_kb_prefix(kb_id: uuid.UUID) -> str:
        return f"kb/{kb_id}/"

    def _missing_bucket_errors(self) -> tuple[type[BaseException], ...]:
        no_such_bucket = getattr(getattr(self._client, "exceptions", None), "NoSuchBucket", None)
        if isinstance(no_such_bucket, type) and issubclass(no_such_bucket, BaseException):
            return (no_such_bucket,)
        return ()

    async def upload_fileobj(
        self,
        fileobj: _ReadableSeekable,
        key: str,
        content_type: str | None = None,
    ) -> str:
        """Stream a file-like object to S3 with server-side AES256 encryption."""
        extra_args: dict[str, str] = {"ServerSideEncryption": "AES256"}
        if content_type:
            extra_args["ContentType"] = content_type
        missing_bucket_errors = self._missing_bucket_errors()

        def _upload() -> None:
            fileobj.seek(0)
            try:
                self._client.upload_fileobj(
                    fileobj,
                    self._bucket,
                    key,
                    ExtraArgs=extra_args,
                )
            except missing_bucket_errors as exc:
                raise S3BucketNotFoundError(self._bucket) from exc

        await asyncio.to_thread(_upload)
        return key

    async def put_json(self, key: str, payload: dict[str, Any]) -> str:
        """Upload a JSON object (e.g., DoclingDocument JSON or eval report) to S3."""
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        def _put() -> None:
            self._client.put_object(
                Bucket=self._bucket,
                Key=key,
                Body=body,
                ContentType="application/json",
                ServerSideEncryption="AES256",
            )

        await asyncio.to_thread(_put)
        return key

    async def download_to_file(self, key: str, destination: Path) -> Path:
        """Download an S3 object to a local path."""

        def _download() -> None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            self._client.download_file(self._bucket, key, str(destination))

        await asyncio.to_thread(_download)
        return destination

    async def generate_presigned_get_url(
        self,
        key: str,
        filename: str | None = None,
        expires_in: int | None = None,
    ) -> str:
        """Generate a short-lived GET-only presigned URL (default 5 min)."""
        params: dict[str, Any] = {"Bucket": self._bucket, "Key": key}
        if filename:
            safe = sanitize_filename(filename)
            params["ResponseContentDisposition"] = f'attachment; filename="{safe}"'
        ttl = expires_in or self._presigned_expire_s

        def _sign() -> str:
            url: str = self._client.generate_presigned_url(
                ClientMethod="get_object",
                Params=params,
                ExpiresIn=ttl,
            )
            return url

        return await asyncio.to_thread(_sign)

    async def delete_prefix(self, prefix: str) -> int:
        """Delete all objects under a given S3 prefix in batches of 1000.

        Returns 0 if the target bucket no longer exists (idempotent cleanup).
        """
        missing_bucket_errors = self._missing_bucket_errors()

        def _delete() -> int:
            deleted = 0
            paginator = self._client.get_paginator("list_objects_v2")
            try:
                for page in paginator.paginate(Bucket=self._bucket, Prefix=prefix):
                    contents = page.get("Contents", [])
                    if not contents:
                        continue
                    objects = [{"Key": obj["Key"]} for obj in contents]
                    self._client.delete_objects(
                        Bucket=self._bucket,
                        Delete={"Objects": objects, "Quiet": True},
                    )
                    deleted += len(objects)
            except missing_bucket_errors:
                logger.warning(
                    "S3 bucket '%s' does not exist while deleting prefix '%s'; treating as empty",
                    self._bucket,
                    prefix,
                )
                return 0
            return deleted

        return await asyncio.to_thread(_delete)
