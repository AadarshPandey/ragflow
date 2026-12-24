"""Provision local-development Amazon SQS FIFO queue + DLQ idempotently."""

from __future__ import annotations

import argparse
import json
import sys

import boto3


def provision_sqs_dev(
    region: str,
    prefix: str = "rag-ingestion-dev",
    endpoint_url: str | None = None,
) -> tuple[str, str]:
    """Create FIFO DLQ and primary FIFO queue with maxReceiveCount=3 and SSE-SQS."""
    client = boto3.client("sqs", region_name=region, endpoint_url=endpoint_url)

    dlq_name = f"{prefix}-dlq.fifo"
    main_name = f"{prefix}.fifo"

    dlq_resp = client.create_queue(
        QueueName=dlq_name,
        Attributes={
            "FifoQueue": "true",
            "ContentBasedDeduplication": "false",
            "MessageRetentionPeriod": "1209600",  # 14 days
            "SqsManagedSseEnabled": "true",
        },
    )
    dlq_url: str = dlq_resp["QueueUrl"]
    dlq_arn: str = client.get_queue_attributes(
        QueueUrl=dlq_url,
        AttributeNames=["QueueArn"],
    )["Attributes"]["QueueArn"]

    redrive_policy = json.dumps({"deadLetterTargetArn": dlq_arn, "maxReceiveCount": "3"})

    main_resp = client.create_queue(
        QueueName=main_name,
        Attributes={
            "FifoQueue": "true",
            "ContentBasedDeduplication": "false",
            "VisibilityTimeout": "120",
            "ReceiveMessageWaitTimeSeconds": "20",
            "SqsManagedSseEnabled": "true",
            "RedrivePolicy": redrive_policy,
        },
    )
    main_url: str = main_resp["QueueUrl"]
    return main_url, dlq_url


def main() -> int:
    parser = argparse.ArgumentParser(description="Provision dev SQS FIFO queue + DLQ")
    parser.add_argument("--region", default="us-west-2", help="AWS region")
    parser.add_argument("--prefix", default="rag-ingestion-dev", help="Queue name prefix")
    parser.add_argument(
        "--endpoint-url", default=None, help="Optional custom SQS-compatible endpoint URL override"
    )
    args = parser.parse_args()

    main_url, dlq_url = provision_sqs_dev(
        region=args.region,
        prefix=args.prefix,
        endpoint_url=args.endpoint_url,
    )
    print(f"RAG_SQS_QUEUE_URL={main_url}")
    print(f"RAG_SQS_DLQ_URL={dlq_url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
