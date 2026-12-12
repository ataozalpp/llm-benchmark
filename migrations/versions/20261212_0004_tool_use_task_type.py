"""Add the tool_use run task type and tool case results.

Revision ID: 20261212_0004
Revises: 20261209_0003

``benchmark_runs.task_type`` is a VARCHAR with a CHECK constraint, not a
native PostgreSQL enum (``portable_enum`` uses ``native_enum=False``), so no
``ALTER TYPE ... ADD VALUE`` is involved on any backend: the CHECK constraint
is dropped and recreated with the new value. Existing rows are not touched.

Downgrading drops ``tool_case_results`` and DELETES every ``tool_use`` run
before restoring the two-value constraint; tool runs cannot be represented
in the earlier schema.
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "20261212_0004"
down_revision: str | None = "20261209_0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TASK_TYPE_CHECK = "ck_benchmark_runs_task_type"
PREVIOUS_VALUES = "task_type IN ('multiple_choice', 'rag')"
CURRENT_VALUES = "task_type IN ('multiple_choice', 'rag', 'tool_use')"


def _replace_task_type_check(values: str) -> None:
    # On SQLite the batch recreates the table; the other reflected CHECK
    # constraints (run_status) are carried over.
    with op.batch_alter_table("benchmark_runs") as batch:
        batch.drop_constraint(op.f(TASK_TYPE_CHECK), type_="check")
        batch.create_check_constraint(op.f(TASK_TYPE_CHECK), sa.text(values))


def upgrade() -> None:
    _replace_task_type_check(CURRENT_VALUES)

    op.create_table(
        "tool_case_results",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("run_id", sa.Integer(), nullable=False),
        sa.Column("case_id", sa.String(length=512), nullable=False),
        sa.Column("tool_necessity", sa.String(length=32), nullable=False),
        sa.Column("stop_reason", sa.String(length=64), nullable=False),
        sa.Column("completed", sa.Boolean(), nullable=False),
        sa.Column("tool_sequence_match", sa.Boolean(), nullable=False),
        sa.Column("arguments_match", sa.Boolean(), nullable=True),
        sa.Column("final_answer_match", sa.Boolean(), nullable=True),
        sa.Column("matched_trajectory_index", sa.Integer(), nullable=True),
        sa.Column("accepted_trajectory_count", sa.Integer(), nullable=False),
        sa.Column("trajectory_error", sa.String(length=64), nullable=True),
        sa.Column("requested_tool_call_count", sa.Integer(), nullable=False),
        sa.Column("executed_tool_call_count", sa.Integer(), nullable=False),
        sa.Column("successful_tool_call_count", sa.Integer(), nullable=False),
        sa.Column("provider_turn_count", sa.Integer(), nullable=False),
        sa.Column("provider_outcomes", sa.JSON(), nullable=False),
        sa.Column("tool_outcomes", sa.JSON(), nullable=False),
        sa.Column("provider_telemetry", sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["benchmark_runs.id"],
            name=op.f("fk_tool_case_results_run_id_benchmark_runs"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_tool_case_results")),
        sa.UniqueConstraint("run_id", "case_id", name="uq_tool_case_results_run_case"),
    )
    op.create_index(
        "ix_tool_case_results_run_stop_reason",
        "tool_case_results",
        ["run_id", "stop_reason"],
    )


def downgrade() -> None:
    op.drop_index("ix_tool_case_results_run_stop_reason", table_name="tool_case_results")
    op.drop_table("tool_case_results")
    op.execute("DELETE FROM benchmark_runs WHERE task_type = 'tool_use'")
    _replace_task_type_check(PREVIOUS_VALUES)
