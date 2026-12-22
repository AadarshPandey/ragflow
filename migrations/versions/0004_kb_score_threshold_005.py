"""Recalibrate knowledge_bases default score_threshold from 0.35 to 0.05 for Amazon Rerank 1.0.

Revision ID: 0004_kb_score_threshold_005
Revises: 0003_kb_retrieval_defaults_50_5
Create Date: 2026-12-23
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004_kb_score_threshold_005"
down_revision: str | Sequence[str] | None = "0003_kb_retrieval_defaults_50_5"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.alter_column(
        "knowledge_bases",
        "score_threshold",
        existing_type=sa.Float(),
        server_default="0.05",
    )
    op.execute("UPDATE knowledge_bases SET score_threshold = 0.05 WHERE score_threshold = 0.35")


def downgrade() -> None:
    op.alter_column(
        "knowledge_bases",
        "score_threshold",
        existing_type=sa.Float(),
        server_default="0.35",
    )
    op.execute("UPDATE knowledge_bases SET score_threshold = 0.35 WHERE score_threshold = 0.05")
