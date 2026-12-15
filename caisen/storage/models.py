"""SQLAlchemy 2.0 schema definitions for Caisen PostgreSQL state storage."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    MetaData,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base for all Caisen relational state tables."""

    metadata = MetaData()


class PatternRow(Base):
    __tablename__ = "patterns"

    pattern_id: Mapped[str] = mapped_column(Text, primary_key=True)
    payload: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )


class PatternSnapshotRow(Base):
    __tablename__ = "pattern_snapshots"

    pattern_id: Mapped[str] = mapped_column(Text, primary_key=True)
    data_version: Mapped[str] = mapped_column(Text, primary_key=True)
    payload: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False)
    observed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )


class PatternLifecycleEventRow(Base):
    __tablename__ = "pattern_lifecycle_events"
    __table_args__ = (
        CheckConstraint("event_sequence > 0", name="ck_lifecycle_event_sequence_positive"),
        Index(
            "ix_lifecycle_events_instance_version",
            "instance_id",
            "data_version",
            "event_sequence",
        ),
    )

    analysis_batch_id: Mapped[str] = mapped_column(Text, primary_key=True)
    instance_id: Mapped[str] = mapped_column(Text, primary_key=True)
    event_sequence: Mapped[int] = mapped_column(Integer, primary_key=True)
    data_version: Mapped[str] = mapped_column(Text, nullable=False)
    pattern_id: Mapped[str] = mapped_column(Text, nullable=False)
    boundary_version_id: Mapped[str] = mapped_column(Text, nullable=False)
    event_date: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    event_kind: Mapped[str] = mapped_column(Text, nullable=False)
    lifecycle_schema_version: Mapped[str] = mapped_column(Text, nullable=False)
    recognition_context_json: Mapped[object] = mapped_column(JSONB, nullable=False)
    payload_json: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False)
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )


class PatternLifecycleEventAliasRow(Base):
    __tablename__ = "pattern_lifecycle_event_aliases"
    __table_args__ = (
        CheckConstraint("event_sequence > 0", name="ck_lifecycle_alias_sequence_positive"),
        ForeignKeyConstraint(
            ["analysis_batch_id", "instance_id", "event_sequence"],
            [
                "pattern_lifecycle_events.analysis_batch_id",
                "pattern_lifecycle_events.instance_id",
                "pattern_lifecycle_events.event_sequence",
            ],
            ondelete="CASCADE",
            name="fk_lifecycle_alias_event",
        ),
    )

    analysis_batch_id: Mapped[str] = mapped_column(Text, primary_key=True)
    instance_id: Mapped[str] = mapped_column(Text, primary_key=True)
    event_sequence: Mapped[int] = mapped_column(Integer, primary_key=True)
    pattern_id: Mapped[str] = mapped_column(Text, primary_key=True)
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )


class JobRow(Base):
    __tablename__ = "jobs"
    __table_args__ = (
        Index("ix_jobs_status", "status"),
        Index("ix_jobs_payload_gin", "payload", postgresql_using="gin"),
    )

    job_id: Mapped[str] = mapped_column(Text, primary_key=True)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    payload: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )


class BacktestRow(Base):
    __tablename__ = "backtests"

    backtest_id: Mapped[str] = mapped_column(Text, primary_key=True)
    payload: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )


class ScanRunRow(Base):
    __tablename__ = "scan_runs"
    __table_args__ = (
        Index("ix_scan_runs_created_run", "created_at", "run_id"),
        Index("ix_scan_runs_status", "status"),
    )

    run_id: Mapped[str] = mapped_column(Text, primary_key=True)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    params_json: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False)
    progress: Mapped[float] = mapped_column(Float, nullable=False, server_default="0")
    scanned: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    total: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    inventory_json: Mapped[dict[str, object]] = mapped_column(
        JSONB,
        nullable=False,
        server_default=text("'{}'::jsonb"),
    )
    rule_version: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    app_version: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )


class ScanResultRow(Base):
    __tablename__ = "scan_results"
    __table_args__ = (
        Index("ix_scan_results_run_code", "run_id", "code"),
        Index("ix_scan_results_run_action", "run_id", "action"),
        Index("ix_scan_results_run_category", "run_id", "category"),
        Index("ix_scan_results_patterns_gin", "patterns_json", postgresql_using="gin"),
    )

    run_id: Mapped[str] = mapped_column(
        Text,
        ForeignKey("scan_runs.run_id", ondelete="CASCADE"),
        primary_key=True,
    )
    ordinal: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(Text, nullable=False)
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    name: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    category: Mapped[str] = mapped_column(Text, nullable=False, server_default="unclassified")
    action: Mapped[str] = mapped_column(Text, nullable=False, server_default="INSUFFICIENT_DATA")
    patterns_json: Mapped[list[dict[str, object]]] = mapped_column(
        JSONB,
        nullable=False,
        server_default=text("'[]'::jsonb"),
    )
    payload_json: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False)


class MigrationRunRow(Base):
    __tablename__ = "migration_runs"

    migration_id: Mapped[str] = mapped_column(Text, primary_key=True)
    completed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
