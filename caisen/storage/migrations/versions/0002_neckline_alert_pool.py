"""Add neckline snapshots, alert pool, config, and Feishu delivery ledger tables.

Revision ID: 0002_neckline_alert_pool
Revises: 0001_initial_schema
Create Date: 2026-12-28 21:30:00
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002_neckline_alert_pool"
down_revision: Union[str, Sequence[str], None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "neckline_snapshots",
        sa.Column("run_id", sa.Text(), nullable=False),
        sa.Column("code", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), server_default="", nullable=False),
        sa.Column("action", sa.Text(), nullable=False),
        sa.Column("mode", sa.Text(), nullable=False),
        sa.Column("pattern_id", sa.Text(), nullable=True),
        sa.Column("latest_date", sa.Text(), nullable=True),
        sa.Column("data_lag_days", sa.Integer(), nullable=True),
        sa.Column("quality_status", sa.Text(), nullable=True),
        sa.Column(
            "data_warnings_json",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column("entry_price", sa.Float(), nullable=True),
        sa.Column("stop_price", sa.Float(), nullable=True),
        sa.Column("structure_exit_price", sa.Float(), nullable=True),
        sa.Column("measured_target_price", sa.Float(), nullable=True),
        sa.Column("reward_risk", sa.Float(), nullable=True),
        sa.Column("frozen_neckline_price", sa.Float(), nullable=True),
        sa.Column("required_close", sa.Float(), nullable=True),
        sa.Column("pullback_upper_edge", sa.Float(), nullable=True),
        sa.Column("distance_atr", sa.Float(), nullable=True),
        sa.Column(
            "watch_labels_json",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "quality_json",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "geometry_json",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["run_id"], ["scan_runs.run_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("run_id", "code"),
    )
    op.create_index("ix_neckline_snapshots_run_mode", "neckline_snapshots", ["run_id", "mode"])

    op.create_table(
        "alert_pool_entries",
        sa.Column("code", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), server_default="", nullable=False),
        sa.Column("mode", sa.Text(), nullable=False),
        sa.Column("source_run_id", sa.Text(), nullable=True),
        sa.Column("pattern_id", sa.Text(), nullable=True),
        sa.Column(
            "enrolled_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("enrolled_trading_date", sa.Text(), nullable=True),
        sa.Column("enrolled_via", sa.Text(), server_default="web", nullable=False),
        sa.Column("upper_price", sa.Float(), nullable=True),
        sa.Column("lower_price", sa.Float(), nullable=True),
        sa.Column("note", sa.Text(), server_default="", nullable=False),
        sa.Column("sync_status", sa.Text(), server_default="pending", nullable=False),
        sa.Column("status", sa.Text(), server_default="active", nullable=False),
        sa.Column("removal_reason", sa.Text(), nullable=True),
        sa.Column("conflict_detail", sa.Text(), nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("code"),
    )
    op.create_index("ix_alert_pool_entries_status", "alert_pool_entries", ["status"])

    op.create_table(
        "alert_pool_config",
        sa.Column("config_key", sa.Text(), nullable=False),
        sa.Column(
            "config_json",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("config_key"),
    )

    op.create_table(
        "feishu_delivery_state",
        sa.Column("state_key", sa.Text(), nullable=False),
        sa.Column("main_message_id", sa.Text(), nullable=True),
        sa.Column("last_run_id", sa.Text(), nullable=True),
        sa.Column(
            "last_updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "meta_json",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("state_key"),
    )

    op.create_table(
        "alert_dedup_ledger",
        sa.Column("signal_key", sa.Text(), nullable=False),
        sa.Column("trading_date", sa.Text(), nullable=False),
        sa.Column("alert_kind", sa.Text(), nullable=False),
        sa.Column("message_id", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("signal_key", "trading_date", "alert_kind"),
    )

    op.create_table(
        "feishu_callback_events",
        sa.Column("event_id", sa.Text(), nullable=False),
        sa.Column("action_kind", sa.Text(), nullable=False),
        sa.Column("operator_id", sa.Text(), nullable=True),
        sa.Column(
            "processed_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "result_json",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("event_id"),
    )


def downgrade() -> None:
    op.drop_table("feishu_callback_events")
    op.drop_table("alert_dedup_ledger")
    op.drop_table("feishu_delivery_state")
    op.drop_table("alert_pool_config")
    op.drop_index("ix_alert_pool_entries_status", table_name="alert_pool_entries")
    op.drop_table("alert_pool_entries")
    op.drop_index("ix_neckline_snapshots_run_mode", table_name="neckline_snapshots")
    op.drop_table("neckline_snapshots")
