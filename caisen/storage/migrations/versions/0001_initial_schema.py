"""Initial PostgreSQL state storage schema.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-15 00:00:00
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_schema"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "patterns",
        sa.Column("pattern_id", sa.Text(), nullable=False),
        sa.Column("payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("pattern_id"),
    )
    op.create_table(
        "pattern_snapshots",
        sa.Column("pattern_id", sa.Text(), nullable=False),
        sa.Column("data_version", sa.Text(), nullable=False),
        sa.Column("payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "observed_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("pattern_id", "data_version"),
    )
    op.create_table(
        "pattern_lifecycle_events",
        sa.Column("analysis_batch_id", sa.Text(), nullable=False),
        sa.Column("instance_id", sa.Text(), nullable=False),
        sa.Column("event_sequence", sa.Integer(), nullable=False),
        sa.Column("data_version", sa.Text(), nullable=False),
        sa.Column("pattern_id", sa.Text(), nullable=False),
        sa.Column("boundary_version_id", sa.Text(), nullable=False),
        sa.Column("event_date", sa.Text(), nullable=True),
        sa.Column("event_kind", sa.Text(), nullable=False),
        sa.Column("lifecycle_schema_version", sa.Text(), nullable=False),
        sa.Column(
            "recognition_context_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "payload_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "recorded_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("event_sequence > 0", name="ck_lifecycle_event_sequence_positive"),
        sa.PrimaryKeyConstraint("analysis_batch_id", "instance_id", "event_sequence"),
    )
    op.create_index(
        "ix_lifecycle_events_instance_version",
        "pattern_lifecycle_events",
        ["instance_id", "data_version", "event_sequence"],
        unique=False,
    )
    op.create_table(
        "pattern_lifecycle_event_aliases",
        sa.Column("analysis_batch_id", sa.Text(), nullable=False),
        sa.Column("instance_id", sa.Text(), nullable=False),
        sa.Column("event_sequence", sa.Integer(), nullable=False),
        sa.Column("pattern_id", sa.Text(), nullable=False),
        sa.Column(
            "recorded_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("event_sequence > 0", name="ck_lifecycle_alias_sequence_positive"),
        sa.ForeignKeyConstraint(
            ["analysis_batch_id", "instance_id", "event_sequence"],
            [
                "pattern_lifecycle_events.analysis_batch_id",
                "pattern_lifecycle_events.instance_id",
                "pattern_lifecycle_events.event_sequence",
            ],
            name="fk_lifecycle_alias_event",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "analysis_batch_id",
            "instance_id",
            "event_sequence",
            "pattern_id",
        ),
    )
    op.create_table(
        "jobs",
        sa.Column("job_id", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("job_id"),
    )
    op.create_index("ix_jobs_status", "jobs", ["status"], unique=False)
    op.create_index(
        "ix_jobs_payload_gin",
        "jobs",
        ["payload"],
        unique=False,
        postgresql_using="gin",
    )
    op.create_table(
        "backtests",
        sa.Column("backtest_id", sa.Text(), nullable=False),
        sa.Column("payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("backtest_id"),
    )
    op.create_table(
        "scan_runs",
        sa.Column("run_id", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("params_json", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("progress", sa.Float(), server_default="0", nullable=False),
        sa.Column("scanned", sa.Integer(), server_default="0", nullable=False),
        sa.Column("total", sa.Integer(), server_default="0", nullable=False),
        sa.Column(
            "inventory_json",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("rule_version", sa.Text(), nullable=True),
        sa.Column("app_version", sa.Text(), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("run_id"),
    )
    op.create_index(
        "ix_scan_runs_created_run",
        "scan_runs",
        ["created_at", "run_id"],
        unique=False,
    )
    op.create_index("ix_scan_runs_status", "scan_runs", ["status"], unique=False)
    op.create_table(
        "scan_results",
        sa.Column("run_id", sa.Text(), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("code", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), server_default="", nullable=False),
        sa.Column("category", sa.Text(), server_default="unclassified", nullable=False),
        sa.Column("action", sa.Text(), server_default="INSUFFICIENT_DATA", nullable=False),
        sa.Column(
            "patterns_json",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column("payload_json", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.ForeignKeyConstraint(["run_id"], ["scan_runs.run_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("run_id", "ordinal"),
    )
    op.create_index("ix_scan_results_run_code", "scan_results", ["run_id", "code"], unique=False)
    op.create_index(
        "ix_scan_results_run_action",
        "scan_results",
        ["run_id", "action"],
        unique=False,
    )
    op.create_index(
        "ix_scan_results_run_category",
        "scan_results",
        ["run_id", "category"],
        unique=False,
    )
    op.create_index(
        "ix_scan_results_patterns_gin",
        "scan_results",
        ["patterns_json"],
        unique=False,
        postgresql_using="gin",
    )
    op.create_table(
        "migration_runs",
        sa.Column("migration_id", sa.Text(), nullable=False),
        sa.Column(
            "completed_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("migration_id"),
    )


def downgrade() -> None:
    op.drop_table("migration_runs")
    op.drop_index("ix_scan_results_patterns_gin", table_name="scan_results")
    op.drop_index("ix_scan_results_run_category", table_name="scan_results")
    op.drop_index("ix_scan_results_run_action", table_name="scan_results")
    op.drop_index("ix_scan_results_run_code", table_name="scan_results")
    op.drop_table("scan_results")
    op.drop_index("ix_scan_runs_status", table_name="scan_runs")
    op.drop_index("ix_scan_runs_created_run", table_name="scan_runs")
    op.drop_table("scan_runs")
    op.drop_table("backtests")
    op.drop_index("ix_jobs_payload_gin", table_name="jobs")
    op.drop_index("ix_jobs_status", table_name="jobs")
    op.drop_table("jobs")
    op.drop_table("pattern_lifecycle_event_aliases")
    op.drop_index("ix_lifecycle_events_instance_version", table_name="pattern_lifecycle_events")
    op.drop_table("pattern_lifecycle_events")
    op.drop_table("pattern_snapshots")
    op.drop_table("patterns")
