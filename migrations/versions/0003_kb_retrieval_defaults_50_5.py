"""Update knowledge_bases retrieval defaults to top 50 candidates -> best 5 reranked.

Revision ID: 0003_kb_retrieval_defaults_50_5
Revises: 0002_partial_doc_sha256_unique
Create Date: 2026-12-19
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_kb_retrieval_defaults_50_5"
down_revision: str | Sequence[str] | None = "0002_partial_doc_sha256_unique"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.alter_column(
        "knowledge_bases",
        "retrieval_candidates",
        existing_type=sa.Integer(),
        server_default="50",
    )
    op.alter_column(
        "knowledge_bases",
        "retrieval_top_k",
        existing_type=sa.Integer(),
        server_default="5",
    )
    op.execute(
        "UPDATE knowledge_bases SET retrieval_candidates = 50 WHERE retrieval_candidates = 30"
    )
    op.execute(
        "UPDATE knowledge_bases SET retrieval_candidates = 100 WHERE retrieval_candidates > 100"
    )
    op.execute("UPDATE knowledge_bases SET retrieval_top_k = 5 WHERE retrieval_top_k = 6")


def downgrade() -> None:
    op.alter_column(
        "knowledge_bases",
        "retrieval_candidates",
        existing_type=sa.Integer(),
        server_default="30",
    )
    op.alter_column(
        "knowledge_bases",
        "retrieval_top_k",
        existing_type=sa.Integer(),
        server_default="6",
    )
    op.execute(
        "UPDATE knowledge_bases SET retrieval_candidates = 30 WHERE retrieval_candidates = 50"
    )
    op.execute("UPDATE knowledge_bases SET retrieval_top_k = 6 WHERE retrieval_top_k = 5")
