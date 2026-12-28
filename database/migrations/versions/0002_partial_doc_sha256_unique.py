"""Replace unconditional document SHA-256 unique constraint with partial active index.

Revision ID: 0002_partial_doc_sha256_unique
Revises: 0001_initial_schema
Create Date: 2026-12-16
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002_partial_doc_sha256_unique"
down_revision: str | Sequence[str] | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_constraint("uq_doc_kb_sha256", "documents", type_="unique")
    op.create_index(
        "uq_doc_kb_sha256_active",
        "documents",
        ["knowledge_base_id", "sha256"],
        unique=True,
        postgresql_where=sa.text("status != 'deleting'"),
    )


def downgrade() -> None:
    op.drop_index("uq_doc_kb_sha256_active", table_name="documents")
    op.create_unique_constraint(
        "uq_doc_kb_sha256",
        "documents",
        ["knowledge_base_id", "sha256"],
    )
