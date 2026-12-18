"""Async-friendly Amazon SQS FIFO client wrapper (boto3 via asyncio.to_thread)."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

import boto3
from botocore.config import Config as BotoConfig

from backend.config import Settings
from messaging.messages import IngestionRequested

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ReceivedSQSMessage:
    """Normalized SQS message returned by receive_messages."""

    message_id: str
    receipt_handle: str
    body: str
    receive_count: int
    request_id: str | None = None
    attributes: dict[str, str] | None = None


class SQSClient:
    """Amazon SQS FIFO producer/consumer wrapper for ingestion jobs and DLQ ops."""

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self._queue_url = settings.sqs_queue_url
        self._dlq_url = settings.sqs_dlq_url
        self._visibility_timeout_s = settings.sqs_visibility_timeout_s
        self._wait_time_s = settings.sqs_wait_time_s

        if client is not None:
            self._client = client
        else:
            self._client = boto3.client(
                "sqs",
                region_name=settings.aws_region,
                endpoint_url=settings.sqs_endpoint_url,
                config=BotoConfig(retries={"max_attempts": 3, "mode": "standard"}),
            )

    @property
    def queue_url(self) -> str:
        return self._queue_url

    async def send_ingestion_request(
        self,
        message: IngestionRequested,
        request_id: str | None = None,
    ) -> str:
        """Enqueue an IngestionRequested message into the FIFO queue."""
        if not self._queue_url:
            raise RuntimeError("RAG_SQS_QUEUE_URL is not configured.")

        attrs: dict[str, dict[str, str]] = {}
        if request_id:
            attrs["request_id"] = {"DataType": "String", "StringValue": request_id}

        payload = message.model_dump_json()

        def _send() -> str:
            kwargs: dict[str, Any] = {
                "QueueUrl": self._queue_url,
                "MessageBody": payload,
                "MessageGroupId": str(message.document_id),
                "MessageDeduplicationId": str(message.job_id),
            }
            if attrs:
                kwargs["MessageAttributes"] = attrs
            resp = self._client.send_message(**kwargs)
            return str(resp["MessageId"])

        return await asyncio.to_thread(_send)

    async def receive_messages(
        self,
        max_messages: int = 1,
        wait_time_s: int | None = None,
        visibility_timeout_s: int | None = None,
    ) -> list[ReceivedSQSMessage]:
        """Long-poll the FIFO queue for ingestion jobs."""
        if not self._queue_url:
            return []

        wait = self._wait_time_s if wait_time_s is None else wait_time_s
        vis = self._visibility_timeout_s if visibility_timeout_s is None else visibility_timeout_s

        def _receive() -> list[ReceivedSQSMessage]:
            resp = self._client.receive_message(
                QueueUrl=self._queue_url,
                MaxNumberOfMessages=max_messages,
                WaitTimeSeconds=wait,
                VisibilityTimeout=vis,
                AttributeNames=["ApproximateReceiveCount", "MessageGroupId"],
                MessageAttributeNames=["All"],
            )
            results: list[ReceivedSQSMessage] = []
            for raw in resp.get("Messages", []):
                attrs = raw.get("Attributes", {})
                msg_attrs = raw.get("MessageAttributes", {})
                req_id = msg_attrs.get("request_id", {}).get("StringValue")
                results.append(
                    ReceivedSQSMessage(
                        message_id=str(raw["MessageId"]),
                        receipt_handle=str(raw["ReceiptHandle"]),
                        body=str(raw["Body"]),
                        receive_count=int(attrs.get("ApproximateReceiveCount", 1)),
                        request_id=req_id,
                        attributes=dict(attrs),
                    )
                )
            return results

        return await asyncio.to_thread(_receive)

    async def delete_message(self, receipt_handle: str, queue_url: str | None = None) -> None:
        """Delete a processed or terminal message from SQS."""
        target = queue_url or self._queue_url
        if not target:
            return

        def _delete() -> None:
            self._client.delete_message(QueueUrl=target, ReceiptHandle=receipt_handle)

        await asyncio.to_thread(_delete)

    async def change_message_visibility(
        self,
        receipt_handle: str,
        visibility_timeout_s: int,
        queue_url: str | None = None,
    ) -> None:
        """Extend visibility timeout (heartbeat) or apply retry backoff."""
        target = queue_url or self._queue_url
        if not target:
            return
        bounded = max(0, min(43200, visibility_timeout_s))

        def _change() -> None:
            self._client.change_message_visibility(
                QueueUrl=target,
                ReceiptHandle=receipt_handle,
                VisibilityTimeout=bounded,
            )

        await asyncio.to_thread(_change)

    async def send_to_dlq(
        self,
        body: str,
        group_id: str,
        dedup_id: str,
        error_reason: str,
    ) -> str | None:
        """Explicitly route poison messages (invalid JSON/schema) to the FIFO DLQ."""
        if not self._dlq_url:
            logger.warning("DLQ URL not configured; poison message dropped: %s", error_reason)
            return None

        def _send_dlq() -> str:
            resp = self._client.send_message(
                QueueUrl=self._dlq_url,
                MessageBody=body,
                MessageGroupId=group_id,
                MessageDeduplicationId=dedup_id,
                MessageAttributes={
                    "poison_reason": {
                        "DataType": "String",
                        "StringValue": error_reason[:256],
                    }
                },
            )
            return str(resp["MessageId"])

        return await asyncio.to_thread(_send_dlq)

    async def get_queue_depths(self) -> dict[str, int]:
        """Fetch approximate visible, in-flight, and DLQ counts for admin stats."""

        def _attrs(url: str) -> dict[str, str]:
            if not url:
                return {}
            resp = self._client.get_queue_attributes(
                QueueUrl=url,
                AttributeNames=[
                    "ApproximateNumberOfMessages",
                    "ApproximateNumberOfMessagesNotVisible",
                    "ApproximateNumberOfMessagesDelayed",
                ],
            )
            return dict(resp.get("Attributes", {}))

        def _fetch() -> dict[str, int]:
            main = _attrs(self._queue_url)
            dlq = _attrs(self._dlq_url)
            return {
                "visible": int(main.get("ApproximateNumberOfMessages", 0)),
                "in_flight": int(main.get("ApproximateNumberOfMessagesNotVisible", 0)),
                "delayed": int(main.get("ApproximateNumberOfMessagesDelayed", 0)),
                "dlq_visible": int(dlq.get("ApproximateNumberOfMessages", 0)),
            }

        try:
            return await asyncio.to_thread(_fetch)
        except Exception as exc:
            logger.warning("Failed to fetch SQS queue depths: %s", exc)
            return {"visible": 0, "in_flight": 0, "delayed": 0, "dlq_visible": 0}

    async def inspect_dlq(self, max_messages: int = 10) -> list[dict[str, Any]]:
        """Peek at messages sitting in the DLQ without permanently deleting them."""
        if not self._dlq_url:
            return []

        def _peek() -> list[dict[str, Any]]:
            resp = self._client.receive_message(
                QueueUrl=self._dlq_url,
                MaxNumberOfMessages=min(max_messages, 10),
                WaitTimeSeconds=0,
                VisibilityTimeout=5,
                AttributeNames=["All"],
                MessageAttributeNames=["All"],
            )
            return [
                {
                    "message_id": str(m["MessageId"]),
                    "receipt_handle": str(m["ReceiptHandle"]),
                    "body": str(m["Body"]),
                    "attributes": m.get("Attributes", {}),
                }
                for m in resp.get("Messages", [])
            ]

        return await asyncio.to_thread(_peek)

    async def redrive_dlq(self, max_messages: int = 10) -> int:
        """Move up to max_messages from the FIFO DLQ back to the main ingestion FIFO queue."""
        if not self._dlq_url or not self._queue_url:
            return 0

        def _redrive() -> int:
            moved = 0
            resp = self._client.receive_message(
                QueueUrl=self._dlq_url,
                MaxNumberOfMessages=min(max_messages, 10),
                WaitTimeSeconds=0,
                VisibilityTimeout=30,
                AttributeNames=["MessageGroupId"],
                MessageAttributeNames=["All"],
            )
            for msg in resp.get("Messages", []):
                group_id = msg.get("Attributes", {}).get("MessageGroupId", "redrive")
                self._client.send_message(
                    QueueUrl=self._queue_url,
                    MessageBody=msg["Body"],
                    MessageGroupId=group_id,
                    MessageDeduplicationId=f"redrive-{msg['MessageId']}",
                )
                self._client.delete_message(
                    QueueUrl=self._dlq_url,
                    ReceiptHandle=msg["ReceiptHandle"],
                )
                moved += 1
            return moved

        return await asyncio.to_thread(_redrive)

    async def check_ready(self) -> bool:
        """Verify SQS connectivity via GetQueueAttributes."""
        if not self._queue_url:
            return True

        def _check() -> bool:
            self._client.get_queue_attributes(
                QueueUrl=self._queue_url,
                AttributeNames=["QueueArn"],
            )
            return True

        try:
            return await asyncio.to_thread(_check)
        except Exception:
            return False
