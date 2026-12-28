"""Update knowledge_bases defaults for Amazon Titan Embed V2 and top_k=10.

Revision ID: 0005_update_rag_v26_defaults
Revises: 0004_kb_score_threshold_005
Create Date: 2026-12-25
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005_update_rag_v26_defaults"
down_revision: str | Sequence[str] | None = "0004_kb_score_threshold_005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.alter_column(
        "knowledge_bases",
        "embedding_model",
        existing_type=sa.String(length=200),
        server_default="amazon.titan-embed-text-v2:0",
    )
    op.alter_column(
        "knowledge_bases",
        "retrieval_top_k",
        existing_type=sa.Integer(),
        server_default="10",
    )
    op.execute("UPDATE knowledge_bases SET retrieval_top_k = 10 WHERE retrieval_top_k = 5")


def downgrade() -> None:
    op.alter_column(
        "knowledge_bases",
        "embedding_model",
        existing_type=sa.String(length=200),
        server_default="BAAI/bge-small-en-v1.5",
    )
    op.alter_column(
        "knowledge_bases",
        "retrieval_top_k",
        existing_type=sa.Integer(),
        server_default="5",
    )
    op.execute("UPDATE knowledge_bases SET retrieval_top_k = 5 WHERE retrieval_top_k = 10")
