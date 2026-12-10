"""Add the scenario type to RAG case results.

Revision ID: 20261209_0003
Revises: 20261110_0002

The column is nullable: rows from unlabelled suites, and rows created before
this revision, have no scenario type and are reported as "untyped". No
backfill is attempted. Downgrading drops the column and its values.
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "20261209_0003"
down_revision: str | None = "20261110_0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("rag_case_results") as batch:
        batch.add_column(
            sa.Column("scenario_type", sa.String(length=64), nullable=True)
        )


def downgrade() -> None:
    with op.batch_alter_table("rag_case_results") as batch:
        batch.drop_column("scenario_type")
