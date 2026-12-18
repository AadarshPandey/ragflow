"""Admin recovery CLI to re-enqueue all documents from S3 into SQS FIFO (Qdrant rebuild)."""

from __future__ import annotations

import asyncio
import logging
import sys

from sqlalchemy import select

from backend.config import get_settings
from backend.logging import configure_logging
from database.connection import DatabaseManager
from database.models import Document, DocumentStatus, JobTrigger, KnowledgeBase
from database.repositories import IngestionJobRepository
from messaging.messages import IngestionRequested
from messaging.sqs_client import SQSClient

logger = logging.getLogger(__name__)


async def reindex_all_documents() -> int:
    settings = get_settings()
    configure_logging(settings.log_level)

    db = DatabaseManager(settings)
    sqs = SQSClient(settings)
    enqueued = 0

    try:
        async with db.session_factory() as session:
            jobs_repo = IngestionJobRepository(session)
            rows = (
                await session.execute(
                    select(Document, KnowledgeBase)
                    .join(KnowledgeBase, Document.knowledge_base_id == KnowledgeBase.id)
                    .where(Document.status != DocumentStatus.DELETING)
                )
            ).all()

            for doc, kb in rows:
                if await jobs_repo.has_active_job(doc.id):
                    continue
                next_attempt = (await jobs_repo.get_latest_attempt(doc.id)) + 1
                doc.status = DocumentStatus.QUEUED
                doc.progress = 0.0
                doc.progress_message = "Queued by reindex_all"
                job = await jobs_repo.create(
                    document_id=doc.id,
                    attempt=next_attempt,
                    trigger=JobTrigger.REPARSE,
                )
                await session.commit()

                if sqs.queue_url:
                    msg = IngestionRequested.from_models(
                        job=job,
                        doc=doc,
                        kb=kb,
                        s3_bucket=settings.s3_bucket,
                    )
                    job.sqs_message_id = await sqs.send_ingestion_request(msg)
                    await session.commit()
                enqueued += 1
        logger.info("Re-enqueued %d documents for full Qdrant rebuild", enqueued)
        return enqueued
    finally:
        await db.dispose()


if __name__ == "__main__":
    count = asyncio.run(reindex_all_documents())
    print(f"Enqueued {count} documents for reindexing.")
    sys.exit(0)
