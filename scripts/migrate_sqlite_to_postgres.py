"""One-time idempotent CLI to migrate state from SQLite to PostgreSQL."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, func, literal, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from caisen.storage.models import (  # noqa: E402
    BacktestRow,
    JobRow,
    MigrationRunRow,
    PatternLifecycleEventAliasRow,
    PatternLifecycleEventRow,
    PatternRow,
    PatternSnapshotRow,
    ScanResultRow,
    ScanRunRow,
)
from caisen.storage.postgres import normalize_postgres_url  # noqa: E402
from caisen.storage.repository import (  # noqa: E402
    BEIJING_TZ,
    DEFAULT_DATABASE_URL,
    beijing_now,
    canonical_json,
)

ALL_TABLES: tuple[str, ...] = (
    "patterns",
    "pattern_snapshots",
    "pattern_lifecycle_events",
    "pattern_lifecycle_event_aliases",
    "jobs",
    "backtests",
    "scan_runs",
    "scan_results",
    "migration_runs",
)


def _parse_beijing_dt(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=BEIJING_TZ)
    if isinstance(value, str) and value.strip():
        raw = value.strip()
        try:
            dt = datetime.fromisoformat(raw[:-1] + "+00:00" if raw.endswith("Z") else raw)
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=BEIJING_TZ)
        except ValueError:
            pass
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
            try:
                return datetime.strptime(raw, fmt).replace(tzinfo=BEIJING_TZ)
            except ValueError:
                continue
    return beijing_now()


def _parse_json(raw: Any, default: Any) -> Any:
    if raw is None:
        return default
    if isinstance(raw, (dict, list)):
        return raw
    return json.loads(str(raw))


def _scan_result_digest(rows: list[tuple[int, str, str, str, str, str, Any, Any]]) -> str:
    digest = hashlib.sha256()
    for ordinal, code, kind, name, category, action, patterns, payload in rows:
        merged = dict(payload)
        merged.update(
            {
                "code": code,
                "kind": kind,
                "name": name,
                "category": category,
                "action": action,
                "patterns": patterns,
            }
        )
        digest.update(
            json.dumps(
                [ordinal, merged],
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )
    return digest.hexdigest()


def _run_alembic_upgrade(target_url: str) -> None:
    alembic_cfg = Config(str(REPO_ROOT / "alembic.ini"))
    alembic_cfg.set_main_option("sqlalchemy.url", target_url)
    alembic_cfg.attributes["skip_logging_config"] = True
    command.upgrade(alembic_cfg, "head")


def migrate_sqlite_to_postgres(
    source_sqlite: str | Path,
    target_url: str | None = None,
    *,
    engine: Engine | None = None,
    run_migrations: bool = True,
) -> dict[str, Any]:
    """Idempotently copy all state tables from SQLite to PostgreSQL and verify parity."""
    source_path = Path(source_sqlite).resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"SQLite source database not found: {source_path}")

    resolved_url = normalize_postgres_url(
        target_url or os.environ.get("CAISEN_DATABASE_URL") or DEFAULT_DATABASE_URL
    )
    if run_migrations:
        _run_alembic_upgrade(resolved_url)

    owns_engine = engine is None
    pg_engine = engine if engine is not None else create_engine(resolved_url, future=True)

    src = sqlite3.connect(source_path.as_uri() + "?mode=ro", uri=True)
    src.row_factory = sqlite3.Row
    try:
        src.execute("BEGIN")
        for table in ("jobs", "scan_runs"):
            if _sqlite_table_exists(src, table):
                active = src.execute(
                    f"SELECT 1 FROM {table} WHERE status IN ('running', 'queued') LIMIT 1"
                ).fetchone()
                if active is not None:
                    raise RuntimeError(f"An active task in SQLite {table} prevents migration")

        source_counts: dict[str, int] = {}
        inserted_counts: dict[str, int] = {}
        with pg_engine.begin() as conn:
            inserted_counts["patterns"] = _copy_patterns(src, conn, source_counts)
            inserted_counts["pattern_snapshots"] = _copy_pattern_snapshots(src, conn, source_counts)
            inserted_counts["pattern_lifecycle_events"] = _copy_lifecycle_events(
                src, conn, source_counts
            )
            inserted_counts["pattern_lifecycle_event_aliases"] = _copy_lifecycle_aliases(
                src, conn, source_counts
            )
            inserted_counts["jobs"] = _copy_jobs(src, conn, source_counts)
            inserted_counts["backtests"] = _copy_backtests(src, conn, source_counts)
            inserted_counts["scan_runs"] = _copy_scan_runs(src, conn, source_counts)
            inserted_counts["scan_results"] = _copy_scan_results(src, conn, source_counts)
            inserted_counts["migration_runs"] = _copy_migration_runs(src, conn, source_counts)

            target_counts = _verify_counts(conn, source_counts)
            lifecycle_verified = _verify_lifecycle_sequences(src, conn)
            scan_digests = _verify_scan_results(src, conn)

        return {
            "source": str(source_path),
            "target_url": resolved_url.split("@")[-1],
            "source_counts": source_counts,
            "inserted_counts": inserted_counts,
            "target_counts": target_counts,
            "lifecycle_events_verified": lifecycle_verified,
            "scan_run_digests": scan_digests,
        }
    finally:
        src.close()
        if owns_engine:
            pg_engine.dispose()


def _sqlite_table_exists(src: sqlite3.Connection, table: str) -> bool:
    row = src.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table,),
    ).fetchone()
    return row is not None


def _copy_patterns(src: sqlite3.Connection, conn: Any, source_counts: dict[str, int]) -> int:
    if not _sqlite_table_exists(src, "patterns"):
        source_counts["patterns"] = 0
        return 0
    rows = src.execute("SELECT pattern_id, payload, updated_at FROM patterns").fetchall()
    source_counts["patterns"] = len(rows)
    inserted = 0
    for row in rows:
        stmt = (
            pg_insert(PatternRow)
            .values(
                pattern_id=row["pattern_id"],
                payload=_parse_json(row["payload"], {}),
                updated_at=_parse_beijing_dt(row["updated_at"]),
            )
            .on_conflict_do_nothing(index_elements=["pattern_id"])
        )
        if conn.execute(stmt.returning(literal(1))).first() is not None:
            inserted += 1
    return inserted


def _copy_pattern_snapshots(
    src: sqlite3.Connection, conn: Any, source_counts: dict[str, int]
) -> int:
    if not _sqlite_table_exists(src, "pattern_snapshots"):
        source_counts["pattern_snapshots"] = 0
        return 0
    rows = src.execute(
        "SELECT pattern_id, data_version, payload, observed_at FROM pattern_snapshots"
    ).fetchall()
    source_counts["pattern_snapshots"] = len(rows)
    inserted = 0
    for row in rows:
        stmt = (
            pg_insert(PatternSnapshotRow)
            .values(
                pattern_id=row["pattern_id"],
                data_version=row["data_version"],
                payload=_parse_json(row["payload"], {}),
                observed_at=_parse_beijing_dt(row["observed_at"]),
            )
            .on_conflict_do_nothing(index_elements=["pattern_id", "data_version"])
        )
        if conn.execute(stmt.returning(literal(1))).first() is not None:
            inserted += 1
    return inserted


def _copy_lifecycle_events(
    src: sqlite3.Connection, conn: Any, source_counts: dict[str, int]
) -> int:
    if not _sqlite_table_exists(src, "pattern_lifecycle_events"):
        source_counts["pattern_lifecycle_events"] = 0
        return 0
    rows = src.execute(
        "SELECT analysis_batch_id, instance_id, event_sequence, data_version, "
        "pattern_id, boundary_version_id, event_date, event_kind, "
        "lifecycle_schema_version, recognition_context_json, payload_json, recorded_at "
        "FROM pattern_lifecycle_events ORDER BY analysis_batch_id, instance_id, event_sequence"
    ).fetchall()
    source_counts["pattern_lifecycle_events"] = len(rows)
    inserted = 0
    for row in rows:
        stmt = (
            pg_insert(PatternLifecycleEventRow)
            .values(
                analysis_batch_id=row["analysis_batch_id"],
                instance_id=row["instance_id"],
                event_sequence=int(row["event_sequence"]),
                data_version=row["data_version"],
                pattern_id=row["pattern_id"],
                boundary_version_id=row["boundary_version_id"],
                event_date=row["event_date"],
                event_kind=row["event_kind"],
                lifecycle_schema_version=row["lifecycle_schema_version"],
                recognition_context_json=_parse_json(row["recognition_context_json"], None),
                payload_json=_parse_json(row["payload_json"], {}),
                recorded_at=_parse_beijing_dt(row["recorded_at"]),
            )
            .on_conflict_do_nothing(
                index_elements=["analysis_batch_id", "instance_id", "event_sequence"]
            )
        )
        if conn.execute(stmt.returning(literal(1))).first() is not None:
            inserted += 1
    return inserted


def _copy_lifecycle_aliases(
    src: sqlite3.Connection, conn: Any, source_counts: dict[str, int]
) -> int:
    if not _sqlite_table_exists(src, "pattern_lifecycle_event_aliases"):
        source_counts["pattern_lifecycle_event_aliases"] = 0
        return 0
    rows = src.execute(
        "SELECT analysis_batch_id, instance_id, event_sequence, pattern_id, recorded_at "
        "FROM pattern_lifecycle_event_aliases"
    ).fetchall()
    source_counts["pattern_lifecycle_event_aliases"] = len(rows)
    inserted = 0
    for row in rows:
        stmt = (
            pg_insert(PatternLifecycleEventAliasRow)
            .values(
                analysis_batch_id=row["analysis_batch_id"],
                instance_id=row["instance_id"],
                event_sequence=int(row["event_sequence"]),
                pattern_id=row["pattern_id"],
                recorded_at=_parse_beijing_dt(row["recorded_at"]),
            )
            .on_conflict_do_nothing(
                index_elements=["analysis_batch_id", "instance_id", "event_sequence", "pattern_id"]
            )
        )
        if conn.execute(stmt.returning(literal(1))).first() is not None:
            inserted += 1
    return inserted


def _copy_jobs(src: sqlite3.Connection, conn: Any, source_counts: dict[str, int]) -> int:
    if not _sqlite_table_exists(src, "jobs"):
        source_counts["jobs"] = 0
        return 0
    rows = src.execute("SELECT job_id, status, payload, created_at FROM jobs").fetchall()
    source_counts["jobs"] = len(rows)
    inserted = 0
    for row in rows:
        stmt = (
            pg_insert(JobRow)
            .values(
                job_id=row["job_id"],
                status=row["status"],
                payload=_parse_json(row["payload"], {}),
                created_at=_parse_beijing_dt(row["created_at"]),
            )
            .on_conflict_do_nothing(index_elements=["job_id"])
        )
        if conn.execute(stmt.returning(literal(1))).first() is not None:
            inserted += 1
    return inserted


def _copy_backtests(src: sqlite3.Connection, conn: Any, source_counts: dict[str, int]) -> int:
    if not _sqlite_table_exists(src, "backtests"):
        source_counts["backtests"] = 0
        return 0
    rows = src.execute("SELECT backtest_id, payload, created_at FROM backtests").fetchall()
    source_counts["backtests"] = len(rows)
    inserted = 0
    for row in rows:
        stmt = (
            pg_insert(BacktestRow)
            .values(
                backtest_id=row["backtest_id"],
                payload=_parse_json(row["payload"], {}),
                created_at=_parse_beijing_dt(row["created_at"]),
            )
            .on_conflict_do_nothing(index_elements=["backtest_id"])
        )
        if conn.execute(stmt.returning(literal(1))).first() is not None:
            inserted += 1
    return inserted


def _copy_scan_runs(src: sqlite3.Connection, conn: Any, source_counts: dict[str, int]) -> int:
    if not _sqlite_table_exists(src, "scan_runs"):
        source_counts["scan_runs"] = 0
        return 0
    rows = src.execute("SELECT * FROM scan_runs ORDER BY created_at, run_id").fetchall()
    source_counts["scan_runs"] = len(rows)
    inserted = 0
    for row in rows:
        stmt = (
            pg_insert(ScanRunRow)
            .values(
                run_id=row["run_id"],
                status=row["status"],
                params_json=_parse_json(row["params_json"], {}),
                progress=float(row["progress"] or 0.0),
                scanned=int(row["scanned"] or 0),
                total=int(row["total"] or 0),
                inventory_json=_parse_json(row["inventory_json"], {}),
                rule_version=row["rule_version"],
                app_version=row["app_version"],
                error=row["error"],
                created_at=_parse_beijing_dt(row["created_at"]),
                updated_at=_parse_beijing_dt(row["updated_at"]),
            )
            .on_conflict_do_nothing(index_elements=["run_id"])
        )
        if conn.execute(stmt.returning(literal(1))).first() is not None:
            inserted += 1
    return inserted


def _copy_scan_results(src: sqlite3.Connection, conn: Any, source_counts: dict[str, int]) -> int:
    if not _sqlite_table_exists(src, "scan_results"):
        source_counts["scan_results"] = 0
        return 0
    rows = src.execute("SELECT * FROM scan_results ORDER BY run_id, ordinal").fetchall()
    source_counts["scan_results"] = len(rows)
    inserted = 0
    for row in rows:
        stmt = (
            pg_insert(ScanResultRow)
            .values(
                run_id=row["run_id"],
                ordinal=int(row["ordinal"]),
                code=row["code"],
                kind=row["kind"],
                name=row["name"],
                category=row["category"],
                action=row["action"],
                patterns_json=_parse_json(row["patterns_json"], []),
                payload_json=_parse_json(row["payload_json"], {}),
            )
            .on_conflict_do_nothing(index_elements=["run_id", "ordinal"])
        )
        if conn.execute(stmt.returning(literal(1))).first() is not None:
            inserted += 1
    return inserted


def _copy_migration_runs(
    src: sqlite3.Connection, conn: Any, source_counts: dict[str, int]
) -> int:
    if not _sqlite_table_exists(src, "migration_runs"):
        source_counts["migration_runs"] = 0
        return 0
    rows = src.execute("SELECT migration_id, completed_at FROM migration_runs").fetchall()
    source_counts["migration_runs"] = len(rows)
    inserted = 0
    for row in rows:
        stmt = (
            pg_insert(MigrationRunRow)
            .values(
                migration_id=row["migration_id"],
                completed_at=_parse_beijing_dt(row["completed_at"]),
            )
            .on_conflict_do_nothing(index_elements=["migration_id"])
        )
        if conn.execute(stmt.returning(literal(1))).first() is not None:
            inserted += 1
    return inserted


def _verify_counts(conn: Any, source_counts: dict[str, int]) -> dict[str, int]:
    model_map = {
        "patterns": PatternRow,
        "pattern_snapshots": PatternSnapshotRow,
        "pattern_lifecycle_events": PatternLifecycleEventRow,
        "pattern_lifecycle_event_aliases": PatternLifecycleEventAliasRow,
        "jobs": JobRow,
        "backtests": BacktestRow,
        "scan_runs": ScanRunRow,
        "scan_results": ScanResultRow,
        "migration_runs": MigrationRunRow,
    }
    target_counts: dict[str, int] = {}
    for name, model in model_map.items():
        count = int(conn.execute(select(func.count()).select_from(model)).scalar_one())
        target_counts[name] = count
        if count < source_counts[name]:
            raise RuntimeError(
                f"Row count mismatch for {name}: target {count} < source {source_counts[name]}"
            )
    return target_counts


def _verify_lifecycle_sequences(src: sqlite3.Connection, conn: Any) -> int:
    if not _sqlite_table_exists(src, "pattern_lifecycle_events"):
        return 0
    src_rows = src.execute(
        "SELECT analysis_batch_id, instance_id, event_sequence, boundary_version_id, "
        "event_kind, payload_json FROM pattern_lifecycle_events "
        "ORDER BY analysis_batch_id, instance_id, event_sequence"
    ).fetchall()
    for row in src_rows:
        pg_row = conn.execute(
            select(
                PatternLifecycleEventRow.boundary_version_id,
                PatternLifecycleEventRow.event_kind,
                PatternLifecycleEventRow.payload_json,
            ).where(
                PatternLifecycleEventRow.analysis_batch_id == row["analysis_batch_id"],
                PatternLifecycleEventRow.instance_id == row["instance_id"],
                PatternLifecycleEventRow.event_sequence == int(row["event_sequence"]),
            )
        ).first()
        if pg_row is None:
            raise RuntimeError(
                "Missing lifecycle event in PostgreSQL: "
                f"{(row['analysis_batch_id'], row['instance_id'], row['event_sequence'])!r}"
            )
        if (
            pg_row.boundary_version_id != row["boundary_version_id"]
            or pg_row.event_kind != row["event_kind"]
            or canonical_json(pg_row.payload_json)
            != canonical_json(_parse_json(row["payload_json"], {}))
        ):
            raise RuntimeError(
                "Lifecycle event payload mismatch for "
                f"{(row['analysis_batch_id'], row['instance_id'], row['event_sequence'])!r}"
            )
    return len(src_rows)


def _verify_scan_results(src: sqlite3.Connection, conn: Any) -> dict[str, str]:
    if not _sqlite_table_exists(src, "scan_runs"):
        return {}
    digests: dict[str, str] = {}
    run_ids = [
        row["run_id"]
        for row in src.execute("SELECT run_id FROM scan_runs ORDER BY created_at, run_id").fetchall()
    ]
    for run_id in run_ids:
        src_rows = src.execute(
            "SELECT ordinal, code, kind, name, category, action, patterns_json, payload_json "
            "FROM scan_results WHERE run_id=? ORDER BY ordinal",
            (run_id,),
        ).fetchall()
        src_tuple = [
            (
                int(r["ordinal"]),
                str(r["code"]),
                str(r["kind"]),
                str(r["name"]),
                str(r["category"]),
                str(r["action"]),
                _parse_json(r["patterns_json"], []),
                _parse_json(r["payload_json"], {}),
            )
            for r in src_rows
        ]
        pg_rows = conn.execute(
            select(
                ScanResultRow.ordinal,
                ScanResultRow.code,
                ScanResultRow.kind,
                ScanResultRow.name,
                ScanResultRow.category,
                ScanResultRow.action,
                ScanResultRow.patterns_json,
                ScanResultRow.payload_json,
            )
            .where(ScanResultRow.run_id == run_id)
            .order_by(ScanResultRow.ordinal)
        ).all()
        pg_tuple = [
            (
                int(r.ordinal),
                str(r.code),
                str(r.kind),
                str(r.name),
                str(r.category),
                str(r.action),
                list(r.patterns_json),
                dict(r.payload_json),
            )
            for r in pg_rows
        ]
        src_digest = _scan_result_digest(src_tuple)
        pg_digest = _scan_result_digest(pg_tuple)
        if src_digest != pg_digest:
            raise RuntimeError(f"Scan result digest mismatch for run_id={run_id}")
        digests[run_id] = pg_digest
    return digests


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        default=os.environ.get("CAISEN_DB", str(REPO_ROOT / "state" / "caisen.sqlite3")),
        help="Path to the source SQLite database",
    )
    parser.add_argument(
        "--target",
        default=os.environ.get("CAISEN_DATABASE_URL", DEFAULT_DATABASE_URL),
        help="Target PostgreSQL connection URL (defaults to CAISEN_DATABASE_URL)",
    )
    args = parser.parse_args()
    report = migrate_sqlite_to_postgres(args.source, args.target)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
