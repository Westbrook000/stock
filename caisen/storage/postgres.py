"""PostgreSQL StorageRepository implementation using SQLAlchemy 2.0 and psycopg v3."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any, cast

from sqlalchemy import (
    Engine,
    and_,
    create_engine,
    delete,
    func,
    literal,
    or_,
    select,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB, insert as pg_insert
from sqlalchemy.engine import Connection
from sqlalchemy.orm import Session

from .models import (
    AlertDedupRow,
    AlertPoolConfigRow,
    AlertPoolEntryRow,
    BacktestRow,
    CallbackEventRow,
    FeishuDeliveryStateRow,
    JobRow,
    MigrationRunRow,
    NecklineSnapshotRow,
    PatternLifecycleEventAliasRow,
    PatternLifecycleEventRow,
    PatternRow,
    PatternSnapshotRow,
    ScanResultRow,
    ScanRunRow,
)
from .repository import (
    DEFAULT_DATABASE_URL,
    LINKED_ACTION_TYPES,
    QUALITY_SORT_KEYS,
    SMALL_SAMPLE_TOTAL_THRESHOLD,
    UNSET,
    LifecycleEventConflict,
    as_any_list,
    as_str_dict,
    beijing_now,
    filter_matching_patterns,
    has_active_quality_filters,
    is_small_sample_scan_run,
    quality_sort_key,
    canonical_json,
    extract_lifecycle_event_rows,
    format_beijing_timestamp,
    is_legacy_scan_job,
    is_scan_failure,
    normalize_scan_result_row,
    payload_to_dict,
    validate_lifecycle_event_batch,
)


def normalize_postgres_url(url: str | None) -> str:
    """Normalize a PostgreSQL URL to use the psycopg v3 SQLAlchemy dialect."""
    raw = (url or "").strip()
    if not raw:
        return DEFAULT_DATABASE_URL
    if raw.startswith("postgres://"):
        return "postgresql+psycopg://" + raw[len("postgres://") :]
    if raw.startswith("postgresql://"):
        return "postgresql+psycopg://" + raw[len("postgresql://") :]
    return raw


class PostgresStorageRepository:
    """SQLAlchemy 2.0 + psycopg v3 implementation of StorageRepository."""

    def __init__(
        self,
        database_url: str | None = None,
        *,
        engine: Engine | None = None,
    ) -> None:
        self.database_url = normalize_postgres_url(database_url)
        self._owns_engine = engine is None
        self._engine: Engine = (
            engine
            if engine is not None
            else create_engine(
                self.database_url,
                pool_pre_ping=True,
                future=True,
            )
        )

    @property
    def engine(self) -> Engine:
        return self._engine

    def dispose(self) -> None:
        """Dispose the underlying SQLAlchemy engine if owned by this repository."""
        if self._owns_engine:
            self._engine.dispose()

    def save_pattern(
        self,
        pattern: Any,
        *,
        analysis_batch_id: str | None = None,
        recognition_context: Any = UNSET,
    ) -> None:
        self.save_patterns(
            [pattern],
            analysis_batch_id=analysis_batch_id,
            recognition_context=recognition_context,
        )

    def save_patterns(
        self,
        patterns: Sequence[Any],
        *,
        analysis_batch_id: str | None = None,
        recognition_context: Any = UNSET,
    ) -> None:
        payloads = [payload_to_dict(pattern) for pattern in patterns]
        if not payloads:
            return
        lifecycle_rows: list[dict[str, Any]] = []
        for payload in payloads:
            lifecycle_rows.extend(
                extract_lifecycle_event_rows(
                    payload,
                    analysis_batch_id=analysis_batch_id,
                    recognition_context=recognition_context,
                )
            )
        validate_lifecycle_event_batch(lifecycle_rows)

        now_dt = beijing_now()
        with self._engine.begin() as conn:
            self._assert_existing_events_compatible(conn, lifecycle_rows)
            for payload in payloads:
                pid = str(payload["pattern_id"])
                data_version = str(payload.get("data_version", "unknown"))
                snap_stmt = (
                    pg_insert(PatternSnapshotRow)
                    .values(
                        pattern_id=pid,
                        data_version=data_version,
                        payload=payload,
                        observed_at=now_dt,
                    )
                    .on_conflict_do_nothing(index_elements=["pattern_id", "data_version"])
                )
                conn.execute(snap_stmt)

                pat_stmt = pg_insert(PatternRow).values(
                    pattern_id=pid,
                    payload=payload,
                    updated_at=now_dt,
                )
                pat_stmt = pat_stmt.on_conflict_do_update(
                    index_elements=["pattern_id"],
                    set_={
                        "payload": pat_stmt.excluded.payload,
                        "updated_at": pat_stmt.excluded.updated_at,
                    },
                )
                conn.execute(pat_stmt)

            self._append_lifecycle_events(conn, lifecycle_rows, now_dt)

    def _lifecycle_row_matches(
        self,
        existing: Any,
        incoming: dict[str, Any],
    ) -> bool:
        return (
            existing.data_version == incoming["data_version"]
            and existing.boundary_version_id == incoming["boundary_version_id"]
            and existing.event_date == incoming["event_date"]
            and existing.event_kind == incoming["event_kind"]
            and existing.lifecycle_schema_version == incoming["lifecycle_schema_version"]
            and canonical_json(existing.recognition_context_json)
            == incoming["recognition_context_json"]
            and canonical_json(existing.payload_json) == incoming["payload_json"]
        )

    def _assert_existing_events_compatible(
        self,
        conn: Connection,
        rows: Sequence[dict[str, Any]],
    ) -> None:
        seen_keys: set[tuple[str, str, int]] = set()
        for row in rows:
            key = (
                str(row["analysis_batch_id"]),
                str(row["instance_id"]),
                int(row["event_sequence"]),
            )
            if key in seen_keys:
                continue
            seen_keys.add(key)
            existing = conn.execute(
                select(
                    PatternLifecycleEventRow.data_version,
                    PatternLifecycleEventRow.boundary_version_id,
                    PatternLifecycleEventRow.event_date,
                    PatternLifecycleEventRow.event_kind,
                    PatternLifecycleEventRow.lifecycle_schema_version,
                    PatternLifecycleEventRow.recognition_context_json,
                    PatternLifecycleEventRow.payload_json,
                ).where(
                    PatternLifecycleEventRow.analysis_batch_id == key[0],
                    PatternLifecycleEventRow.instance_id == key[1],
                    PatternLifecycleEventRow.event_sequence == key[2],
                )
            ).first()
            if existing is not None and not self._lifecycle_row_matches(existing, row):
                raise LifecycleEventConflict(
                    f"lifecycle event key already has a different immutable payload: {key!r}"
                )

    def _append_lifecycle_events(
        self,
        conn: Connection,
        rows: Sequence[dict[str, Any]],
        now_dt: datetime,
    ) -> None:
        if not rows:
            return
        for row in rows:
            stmt = (
                pg_insert(PatternLifecycleEventRow)
                .values(
                    analysis_batch_id=row["analysis_batch_id"],
                    instance_id=row["instance_id"],
                    event_sequence=row["event_sequence"],
                    data_version=row["data_version"],
                    pattern_id=row["pattern_id"],
                    boundary_version_id=row["boundary_version_id"],
                    event_date=row["event_date"],
                    event_kind=row["event_kind"],
                    lifecycle_schema_version=row["lifecycle_schema_version"],
                    recognition_context_json=row["recognition_context"],
                    payload_json=row["payload"],
                    recorded_at=now_dt,
                )
                .on_conflict_do_nothing(
                    index_elements=["analysis_batch_id", "instance_id", "event_sequence"]
                )
            )
            conn.execute(stmt)

            existing = conn.execute(
                select(
                    PatternLifecycleEventRow.data_version,
                    PatternLifecycleEventRow.boundary_version_id,
                    PatternLifecycleEventRow.event_date,
                    PatternLifecycleEventRow.event_kind,
                    PatternLifecycleEventRow.lifecycle_schema_version,
                    PatternLifecycleEventRow.recognition_context_json,
                    PatternLifecycleEventRow.payload_json,
                ).where(
                    PatternLifecycleEventRow.analysis_batch_id == row["analysis_batch_id"],
                    PatternLifecycleEventRow.instance_id == row["instance_id"],
                    PatternLifecycleEventRow.event_sequence == row["event_sequence"],
                )
            ).first()
            if existing is None or not self._lifecycle_row_matches(existing, row):
                raise LifecycleEventConflict("lifecycle event changed while being appended")

            alias_stmt = (
                pg_insert(PatternLifecycleEventAliasRow)
                .values(
                    analysis_batch_id=row["analysis_batch_id"],
                    instance_id=row["instance_id"],
                    event_sequence=row["event_sequence"],
                    pattern_id=row["pattern_id"],
                    recorded_at=now_dt,
                )
                .on_conflict_do_nothing(
                    index_elements=[
                        "analysis_batch_id",
                        "instance_id",
                        "event_sequence",
                        "pattern_id",
                    ]
                )
            )
            conn.execute(alias_stmt)

    def get_pattern(self, pattern_id: str) -> dict[str, Any] | None:
        with self._engine.connect() as conn:
            row = conn.execute(
                select(PatternRow.payload).where(PatternRow.pattern_id == pattern_id)
            ).first()
            return dict(row[0]) if row is not None else None

    def get_lifecycle_events(
        self,
        *,
        analysis_batch_id: str | None = None,
        instance_id: str | None = None,
        data_version: str | None = None,
    ) -> list[dict[str, Any]]:
        stmt = select(PatternLifecycleEventRow)
        if analysis_batch_id is not None:
            stmt = stmt.where(PatternLifecycleEventRow.analysis_batch_id == analysis_batch_id)
        if instance_id is not None:
            stmt = stmt.where(PatternLifecycleEventRow.instance_id == instance_id)
        if data_version is not None:
            stmt = stmt.where(PatternLifecycleEventRow.data_version == data_version)
        stmt = stmt.order_by(
            PatternLifecycleEventRow.analysis_batch_id,
            PatternLifecycleEventRow.instance_id,
            PatternLifecycleEventRow.event_sequence,
        )
        with Session(self._engine) as session:
            rows = session.scalars(stmt).all()
        result: list[dict[str, Any]] = []
        for row in rows:
            result.append(
                {
                    "analysis_batch_id": row.analysis_batch_id,
                    "instance_id": row.instance_id,
                    "event_sequence": row.event_sequence,
                    "data_version": row.data_version,
                    "pattern_id": row.pattern_id,
                    "boundary_version_id": row.boundary_version_id,
                    "event_date": row.event_date,
                    "event_kind": row.event_kind,
                    "lifecycle_schema_version": row.lifecycle_schema_version,
                    "recorded_at": format_beijing_timestamp(row.recorded_at),
                    "payload": dict(row.payload_json),
                    "recognition_context": row.recognition_context_json,
                    "sequence": row.event_sequence,
                    "date": row.event_date,
                    "kind": row.event_kind,
                }
            )
        return result

    def get_lifecycle_event_aliases(
        self,
        *,
        analysis_batch_id: str | None = None,
        instance_id: str | None = None,
        event_sequence: int | None = None,
    ) -> list[dict[str, Any]]:
        stmt = select(PatternLifecycleEventAliasRow)
        if analysis_batch_id is not None:
            stmt = stmt.where(
                PatternLifecycleEventAliasRow.analysis_batch_id == analysis_batch_id
            )
        if instance_id is not None:
            stmt = stmt.where(PatternLifecycleEventAliasRow.instance_id == instance_id)
        if event_sequence is not None:
            stmt = stmt.where(PatternLifecycleEventAliasRow.event_sequence == event_sequence)
        stmt = stmt.order_by(
            PatternLifecycleEventAliasRow.analysis_batch_id,
            PatternLifecycleEventAliasRow.instance_id,
            PatternLifecycleEventAliasRow.event_sequence,
            PatternLifecycleEventAliasRow.pattern_id,
        )
        with Session(self._engine) as session:
            rows = session.scalars(stmt).all()
        return [
            {
                "analysis_batch_id": row.analysis_batch_id,
                "instance_id": row.instance_id,
                "event_sequence": row.event_sequence,
                "pattern_id": row.pattern_id,
                "recorded_at": format_beijing_timestamp(row.recorded_at),
            }
            for row in rows
        ]

    def create_scan_run(
        self,
        run_id: str,
        params: dict[str, Any],
        *,
        total: int = 0,
        rule_version: str | None = None,
        app_version: str | None = None,
    ) -> None:
        now_dt = beijing_now()
        with self._engine.begin() as conn:
            conn.execute(
                pg_insert(ScanRunRow).values(
                    run_id=run_id,
                    status="queued",
                    params_json=params,
                    progress=0.0,
                    scanned=0,
                    total=int(total),
                    inventory_json={},
                    rule_version=rule_version,
                    app_version=app_version,
                    created_at=now_dt,
                    updated_at=now_dt,
                )
            )

    def update_scan_run(self, run_id: str, **fields: Any) -> None:
        allowed = {"status", "progress", "scanned", "total", "inventory", "error"}
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError("unsupported scan run field: " + ", ".join(sorted(unknown)))
        if not fields:
            return
        values: dict[str, Any] = {}
        for key, value in fields.items():
            values["inventory_json" if key == "inventory" else key] = value
        values["updated_at"] = beijing_now()
        with self._engine.begin() as conn:
            conn.execute(
                update(ScanRunRow).where(ScanRunRow.run_id == run_id).values(**values)
            )

    def _scan_run_to_dict(self, row: ScanRunRow, *, include_versions: bool = False) -> dict[str, Any]:
        params = dict(row.params_json)
        data: dict[str, Any] = {
            "run_id": row.run_id,
            "status": row.status,
            "params": params,
            "progress": row.progress,
            "scanned": row.scanned,
            "total": row.total,
            "inventory": dict(row.inventory_json),
            "rule_version": row.rule_version,
            "app_version": row.app_version,
            "error": row.error,
            "created_at": format_beijing_timestamp(row.created_at),
            "updated_at": format_beijing_timestamp(row.updated_at),
        }
        if include_versions:
            data["versions"] = params.get("versions")
        return data

    def get_scan_run(self, run_id: str) -> dict[str, Any] | None:
        with Session(self._engine) as session:
            row = session.scalars(
                select(ScanRunRow).where(ScanRunRow.run_id == run_id)
            ).one_or_none()
        if row is None:
            return None
        return self._scan_run_to_dict(row, include_versions=True)

    def list_scan_runs(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        include_small: bool = False,
    ) -> tuple[list[dict[str, Any]], int]:
        with Session(self._engine) as session:
            stmt = select(ScanRunRow).order_by(ScanRunRow.created_at.desc(), ScanRunRow.run_id.desc())
            if include_small:
                total = int(
                    session.scalar(select(func.count()).select_from(ScanRunRow)) or 0
                )
                rows = session.scalars(stmt.limit(int(limit)).offset(int(offset))).all()
            else:
                all_rows = session.scalars(
                    stmt.where(ScanRunRow.total > SMALL_SAMPLE_TOTAL_THRESHOLD)
                ).all()
                filtered_rows = [
                    row
                    for row in all_rows
                    if not is_small_sample_scan_run(row.params_json, int(row.total or 0))
                ]
                total = len(filtered_rows)
                rows = filtered_rows[int(offset) : int(offset) + int(limit)]
        return [self._scan_run_to_dict(row) for row in rows], total

    def delete_scan_run(self, run_id: str) -> bool:
        with self._engine.begin() as conn:
            result = conn.execute(delete(ScanRunRow).where(ScanRunRow.run_id == run_id))
            return bool((result.rowcount or 0) > 0)

    def save_scan_result(
        self,
        run_id: str,
        ordinal: int,
        result: dict[str, Any],
    ) -> None:
        summarized, patterns, payload = normalize_scan_result_row(result)
        with self._engine.begin() as conn:
            stmt = pg_insert(ScanResultRow).values(
                run_id=run_id,
                ordinal=int(ordinal),
                code=str(summarized.get("code", "")),
                kind=str(summarized.get("kind", "")),
                name=str(summarized.get("name") or summarized.get("code") or ""),
                category=str(summarized.get("category", "unclassified")),
                action=str(summarized.get("action", "INSUFFICIENT_DATA")),
                patterns_json=patterns,
                payload_json=payload,
            )
            stmt = stmt.on_conflict_do_update(
                index_elements=["run_id", "ordinal"],
                set_={
                    "code": stmt.excluded.code,
                    "kind": stmt.excluded.kind,
                    "name": stmt.excluded.name,
                    "category": stmt.excluded.category,
                    "action": stmt.excluded.action,
                    "patterns_json": stmt.excluded.patterns_json,
                    "payload_json": stmt.excluded.payload_json,
                },
            )
            conn.execute(stmt)

    def rank_saved_scan_results(
        self,
        run_id: str,
        ordinals: Sequence[int],
    ) -> None:
        with self._engine.begin() as conn:
            conn.execute(
                update(ScanResultRow)
                .where(ScanResultRow.run_id == run_id)
                .values(ordinal=-ScanResultRow.ordinal - 1)
            )
            for rank, original in enumerate(ordinals):
                conn.execute(
                    update(ScanResultRow)
                    .where(
                        ScanResultRow.run_id == run_id,
                        ScanResultRow.ordinal == -int(original) - 1,
                    )
                    .values(ordinal=rank)
                )

    def scan_result_count(self, run_id: str) -> int:
        with self._engine.connect() as conn:
            return int(
                conn.execute(
                    select(func.count())
                    .select_from(ScanResultRow)
                    .where(ScanResultRow.run_id == run_id)
                ).scalar_one()
            )

    def update_scan_result_names(
        self,
        names: Mapping[str, Mapping[str, str]],
    ) -> int:
        rows = [
            {"name": mapped, "code": str(code), "kind": str(kind)}
            for kind in ("stock", "etf")
            for code, mapped in names.get(kind, {}).items()
            if mapped
        ]
        if not rows:
            return 0
        with self._engine.begin() as conn:
            result = conn.execute(
                text(
                    "UPDATE scan_results SET name=:name "
                    "WHERE code=:code AND kind=:kind AND name IS DISTINCT FROM :name"
                ),
                rows,
            )
            return int(result.rowcount or 0)

    def query_scan_results(
        self,
        run_id: str,
        *,
        search: str | None = None,
        category: str | None = None,
        action: str | None = None,
        kind: str | None = None,
        pattern_types: Sequence[str] | None = None,
        timeframes: Sequence[str] | None = None,
        watch_label_kinds: Sequence[str] | None = None,
        quality_filters: Mapping[str, Any] | None = None,
        sort_by: str = "rank",
        sort_order: str = "asc",
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        order_columns = {
            "rank": ScanResultRow.ordinal,
            "code": ScanResultRow.code,
            "name": ScanResultRow.name,
            "category": ScanResultRow.category,
            "action": ScanResultRow.action,
        }
        if (
            (sort_by not in order_columns and sort_by not in QUALITY_SORT_KEYS)
            or sort_order not in ("asc", "desc")
        ):
            raise ValueError("invalid scan result sort")

        conditions: list[Any] = [ScanResultRow.run_id == run_id]
        if search:
            pattern_like = f"%{search}%"
            conditions.append(
                or_(
                    ScanResultRow.code.ilike(pattern_like),
                    ScanResultRow.name.ilike(pattern_like),
                )
            )
        if category:
            conditions.append(ScanResultRow.category == category)
        if action:
            conditions.append(ScanResultRow.action == action)
        if kind:
            conditions.append(ScanResultRow.kind == kind)

        patterns = list(dict.fromkeys(pattern_types or []))
        periods = list(dict.fromkeys(timeframes or []))
        quality_active = has_active_quality_filters(quality_filters)
        require_decision = bool(action in LINKED_ACTION_TYPES) and bool(
            patterns or periods or quality_active
        )
        if patterns or periods or require_decision:
            elem = (
                func.jsonb_array_elements(ScanResultRow.patterns_json)
                .table_valued("value")
                .alias("p")
            )
            sub_clauses: list[Any] = []
            if patterns:
                sub_clauses.append(elem.c.value.op("->>")("pattern_type").in_(patterns))
            if periods:
                sub_clauses.append(elem.c.value.op("->>")("timeframe").in_(periods))
            if require_decision:
                sub_clauses.append(elem.c.value.op("->>")("decision_pattern") == "true")
            conditions.append(select(text("1")).select_from(elem).where(and_(*sub_clauses)).exists())

        labels = list(dict.fromkeys(watch_label_kinds or []))
        if labels:
            watch_elem = func.jsonb_array_elements(
                func.coalesce(
                    ScanResultRow.payload_json.op("->")("watch"),
                    literal([], type_=JSONB),
                )
            ).table_valued("value").alias("w")
            labels_expr = func.coalesce(
                watch_elem.c.value.op("->")("labels"),
                literal([], type_=JSONB),
            )
            label_elem = func.jsonb_array_elements(labels_expr).table_valued("value").alias("l")
            has_valid_label_kind = (
                select(text("1"))
                .select_from(label_elem)
                .where(
                    and_(
                        func.jsonb_typeof(
                            label_elem.c.value.op("->")("label_kind")
                        ) == "string",
                        label_elem.c.value.op("->>")("label_kind") != "",
                    )
                )
                .exists()
            )
            no_labels = ~has_valid_label_kind
            pattern_type = func.coalesce(
                watch_elem.c.value.op("->>")("pattern_type"),
                "",
            )
            label_clauses: list[Any] = []
            for kind in labels:
                explicit = labels_expr.op("@>")(literal([{"label_kind": kind}], type_=JSONB))
                fallback: Any = None
                if kind == "pending_breakout_confirmation":
                    fallback = and_(no_labels, pattern_type == "support_spring")
                elif kind == "below_boundary_proximity":
                    fallback = and_(no_labels, pattern_type != "support_spring")
                label_clauses.append(
                    or_(explicit, fallback) if fallback is not None else explicit
                )
            scope_clauses: list[Any] = []
            if patterns:
                scope_clauses.append(
                    func.coalesce(
                        watch_elem.c.value.op("->>")("pattern_type"),
                        "",
                    ).in_(patterns)
                )
            if periods:
                scope_clauses.append(
                    func.coalesce(
                        watch_elem.c.value.op("->>")("timeframe"),
                        "",
                    ).in_(periods)
                )
            conditions.append(
                and_(
                    ScanResultRow.action == "WATCH",
                    select(text("1"))
                    .select_from(watch_elem)
                    .where(and_(*(scope_clauses + [or_(*label_clauses)])))
                    .exists(),
                )
            )

        where_expr = and_(*conditions)
        if quality_active or sort_by in QUALITY_SORT_KEYS:
            patterns_set = set(patterns)
            periods_set = set(periods)
            with self._engine.connect() as conn:
                rows = conn.execute(
                    select(
                        ScanResultRow.ordinal,
                        ScanResultRow.payload_json,
                        ScanResultRow.patterns_json,
                        ScanResultRow.code,
                        ScanResultRow.kind,
                        ScanResultRow.name,
                        ScanResultRow.category,
                        ScanResultRow.action,
                    )
                    .where(where_expr)
                    .order_by(ScanResultRow.ordinal.asc())
                ).all()
            matched_rows: list[tuple[Any, list[dict[str, Any]]]] = []
            for row in rows:
                matched_patterns = filter_matching_patterns(
                    row.patterns_json,
                    patterns_filter=patterns_set,
                    periods_filter=periods_set,
                    require_decision=require_decision,
                    quality_active=quality_active,
                    quality_filters=quality_filters,
                )
                if (patterns_set or periods_set or quality_active) and not matched_patterns:
                    continue
                matched_rows.append((row, matched_patterns))
            if sort_by in QUALITY_SORT_KEYS:
                matched_rows.sort(
                    key=lambda item: quality_sort_key(
                        item[1] or cast(list[dict[str, Any]], list(item[0].patterns_json)),
                        sort_by,
                        sort_order,
                        int(item[0].ordinal),
                    )
                )
            else:
                attr = sort_by if sort_by != "rank" else "ordinal"
                reverse = sort_order == "desc"
                matched_rows.sort(key=lambda item: getattr(item[0], attr), reverse=reverse)
            total = len(matched_rows)
            selected_rows = [item[0] for item in matched_rows[int(offset) : int(offset) + int(limit)]]
        else:
            order_col = order_columns[sort_by]
            ordered_col = order_col.asc() if sort_order == "asc" else order_col.desc()
            with self._engine.connect() as conn:
                total = int(
                    conn.execute(
                        select(func.count()).select_from(ScanResultRow).where(where_expr)
                    ).scalar_one()
                )
                selected_rows = conn.execute(
                    select(
                        ScanResultRow.payload_json,
                        ScanResultRow.patterns_json,
                        ScanResultRow.code,
                        ScanResultRow.kind,
                        ScanResultRow.name,
                        ScanResultRow.category,
                        ScanResultRow.action,
                    )
                    .where(where_expr)
                    .order_by(ordered_col, ScanResultRow.ordinal.asc())
                    .limit(int(limit))
                    .offset(int(offset))
                ).all()

        results: list[dict[str, Any]] = []
        for row in selected_rows:
            payload = dict(row.payload_json)
            payload.update(
                {
                    "code": row.code,
                    "kind": row.kind,
                    "name": row.name,
                    "category": row.category,
                    "action": row.action,
                    "patterns": list(row.patterns_json),
                }
            )
            results.append(payload)
        return results, total

    def interrupt_active_scan_runs(self) -> int:
        now_dt = beijing_now()
        msg = "服务重启时任务仍在运行，未自动续跑"
        with self._engine.begin() as conn:
            run_ids = list(
                conn.execute(
                    select(ScanRunRow.run_id).where(ScanRunRow.status.in_(["queued", "running"]))
                )
                .scalars()
                .all()
            )
            if not run_ids:
                return 0
            result = conn.execute(
                update(ScanRunRow)
                .where(ScanRunRow.status.in_(["queued", "running"]))
                .values(status="interrupted", error=msg, updated_at=now_dt)
            )
            for run_id in run_ids:
                job_row = conn.execute(
                    select(JobRow.payload).where(JobRow.job_id == run_id)
                ).first()
                if job_row is not None:
                    payload = dict(job_row[0])
                    payload.update(status="interrupted", error=msg)
                    conn.execute(
                        update(JobRow)
                        .where(JobRow.job_id == run_id)
                        .values(status="interrupted", payload=payload)
                    )
            return int(result.rowcount or 0)

    def compact_completed_scan_job(self, run_id: str) -> bool:
        with self._engine.begin() as conn:
            session = Session(bind=conn)
            run = session.scalars(
                select(ScanRunRow).where(ScanRunRow.run_id == run_id)
            ).one_or_none()
            job = session.scalars(
                select(JobRow).where(JobRow.job_id == run_id)
            ).one_or_none()
            if run is None or job is None or run.status not in ("completed", "partial_failed"):
                return False
            result_count = int(
                conn.execute(
                    select(func.count())
                    .select_from(ScanResultRow)
                    .where(ScanResultRow.run_id == run_id)
                ).scalar_one()
            )
            if result_count != int(run.scanned):
                return False
            results = as_any_list(job.payload.get("results"))
            if results is None or len(results) != result_count:
                return False
            compact = {
                "job_type": "scan",
                "status": run.status,
                "progress": run.progress,
                "scanned": run.scanned,
                "total": run.total,
                "result_count": result_count,
                "rule_version": run.rule_version,
                "versions": dict(run.params_json).get("versions"),
                "inventory": dict(run.inventory_json),
                "error": run.error,
            }
            conn.execute(
                update(JobRow)
                .where(JobRow.job_id == run_id)
                .values(status=run.status, payload=compact)
            )
            return True

    def import_legacy_scan_jobs(self) -> int:
        migration_id = "legacy_scan_jobs_v1"
        imported = 0
        with self._engine.begin() as conn:
            already = conn.execute(
                select(MigrationRunRow.migration_id).where(
                    MigrationRunRow.migration_id == migration_id
                )
            ).first()
            if already is not None:
                return 0
            rows = Session(bind=conn).scalars(
                select(JobRow)
                .outerjoin(ScanRunRow, ScanRunRow.run_id == JobRow.job_id)
                .where(ScanRunRow.run_id.is_(None))
                .order_by(JobRow.created_at, JobRow.job_id)
            ).all()
            for job in rows:
                payload = dict(job.payload)
                if not is_legacy_scan_job(payload):
                    continue
                raw_results = as_any_list(payload.get("results") or []) or []
                results: list[tuple[int, dict[str, Any]]] = []
                for ordinal, raw_item in enumerate(raw_results):
                    item_dict = as_str_dict(raw_item)
                    if item_dict is not None:
                        results.append((ordinal, item_dict))
                inventory = dict(as_str_dict(payload.get("inventory")) or {})
                explicit_failures = inventory.get("failed_count")
                if isinstance(explicit_failures, bool) or not isinstance(explicit_failures, int):
                    explicit_failures = None
                inferred_failures = sum(1 for _, item in results if is_scan_failure(item))
                raw_scanned = payload.get("scanned")
                raw_total = payload.get("total")
                scanned = max(0, int(raw_scanned) if isinstance(raw_scanned, (int, float, str)) else 0)
                total = max(0, int(raw_total) if isinstance(raw_total, (int, float, str)) else 0)
                result_snapshot_complete = len(results) == scanned == total and total > 0
                failure_count_known = explicit_failures is not None or result_snapshot_complete
                if failure_count_known:
                    inventory["failed_count"] = max(explicit_failures or 0, inferred_failures)
                else:
                    inventory.pop("failed_count", None)
                inventory["failure_count_known"] = failure_count_known
                inventory["legacy_import"] = True
                inventory["unavailable_metadata"] = [
                    "scan parameters",
                    "rule version",
                    "application version",
                ]
                params = as_str_dict(payload.get("params"))
                if params is None:
                    recognized = ("timeframes", "kinds", "limit", "date_from", "date_to")
                    params = {key: payload[key] for key in recognized if key in payload}
                    missing = [key for key in recognized if key not in params]
                    params["_legacy_import"] = True
                    params["_not_recorded"] = ["scan parameters"] if missing else []
                else:
                    params = dict(params)

                status = str(payload.get("status", job.status))
                error_count = inventory.get("failed_count")
                if status == "completed" and failure_count_known and isinstance(error_count, int) and error_count:
                    status = "failed" if total and error_count >= total else "partial_failed"
                progress = payload.get("progress")
                if not isinstance(progress, (int, float)):
                    progress = 1.0 if status in ("completed", "failed", "partial_failed") else 0.0

                stmt = (
                    pg_insert(ScanRunRow)
                    .values(
                        run_id=job.job_id,
                        status=status,
                        params_json=params,
                        progress=float(progress),
                        scanned=scanned,
                        total=total,
                        inventory_json=inventory,
                        rule_version=payload.get("rule_version"),
                        app_version=payload.get("app_version"),
                        error=payload.get("error"),
                        created_at=job.created_at,
                        updated_at=job.created_at,
                    )
                    .on_conflict_do_nothing(index_elements=["run_id"])
                )
                res = conn.execute(stmt)
                if res.rowcount == 0:
                    continue
                for ordinal, result in results:
                    summarized, patterns, rem_payload = normalize_scan_result_row(result)
                    r_stmt = (
                        pg_insert(ScanResultRow)
                        .values(
                            run_id=job.job_id,
                            ordinal=ordinal,
                            code=str(summarized.get("code", "")),
                            kind=str(summarized.get("kind", "")),
                            name=str(summarized.get("name") or summarized.get("code") or ""),
                            category=str(summarized.get("category", "unclassified")),
                            action=str(summarized.get("action", "INSUFFICIENT_DATA")),
                            patterns_json=patterns,
                            payload_json=rem_payload,
                        )
                        .on_conflict_do_nothing(index_elements=["run_id", "ordinal"])
                    )
                    conn.execute(r_stmt)
                imported += 1

            conn.execute(
                pg_insert(MigrationRunRow)
                .values(migration_id=migration_id, completed_at=beijing_now())
                .on_conflict_do_nothing(index_elements=["migration_id"])
            )
        return imported

    def save_job(
        self,
        job_id: str,
        payload: dict[str, Any],
        *,
        status: str | None = None,
    ) -> None:
        resolved_status = status if status is not None else str(payload.get("status", "unknown"))
        with self._engine.begin() as conn:
            stmt = pg_insert(JobRow).values(
                job_id=job_id,
                status=resolved_status,
                payload=payload,
                created_at=beijing_now(),
            )
            stmt = stmt.on_conflict_do_update(
                index_elements=["job_id"],
                set_={
                    "status": stmt.excluded.status,
                    "payload": stmt.excluded.payload,
                },
            )
            conn.execute(stmt)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._engine.connect() as conn:
            row = conn.execute(
                select(JobRow.payload).where(JobRow.job_id == job_id)
            ).first()
            return dict(row[0]) if row is not None else None

    def list_jobs(
        self,
        *,
        job_type: str | None = None,
        statuses: Sequence[str] | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        conditions: list[Any] = []
        if job_type is not None:
            conditions.append(JobRow.payload.op("->>")("job_type") == job_type)
        if statuses is not None:
            conditions.append(JobRow.status.in_(list(statuses)))

        where_expr = and_(*conditions) if conditions else text("TRUE")
        with Session(self._engine) as session:
            total = int(
                session.scalar(
                    select(func.count()).select_from(JobRow).where(where_expr)
                )
                or 0
            )
            rows = session.scalars(
                select(JobRow)
                .where(where_expr)
                .order_by(JobRow.created_at.desc(), JobRow.job_id.desc())
                .limit(int(limit))
                .offset(int(offset))
            ).all()
        items = [
            {
                "job_id": row.job_id,
                "status": row.status,
                "payload": dict(row.payload),
                "created_at": format_beijing_timestamp(row.created_at),
            }
            for row in rows
        ]
        return items, total

    def save_backtest(
        self,
        backtest_id: str,
        payload: dict[str, Any],
    ) -> None:
        with self._engine.begin() as conn:
            stmt = pg_insert(BacktestRow).values(
                backtest_id=backtest_id,
                payload=payload,
                created_at=beijing_now(),
            )
            stmt = stmt.on_conflict_do_update(
                index_elements=["backtest_id"],
                set_={"payload": stmt.excluded.payload},
            )
            conn.execute(stmt)

    def get_backtest(self, backtest_id: str) -> dict[str, Any] | None:
        with self._engine.connect() as conn:
            row = conn.execute(
                select(BacktestRow.payload).where(BacktestRow.backtest_id == backtest_id)
            ).first()
            return dict(row[0]) if row is not None else None

    def query_neckline_1d_candidates(self, run_id: str) -> list[dict[str, Any]]:
        query = text(
            """
            SELECT r.ordinal, r.code, r.kind, r.name, r.category, r.action,
                   r.patterns_json, r.payload_json
            FROM scan_results r
            WHERE r.run_id = :run_id
              AND (
                (
                    r.action = 'CONSIDER_BUY'
                    AND r.payload_json -> 'selected_plan' ->> 'timeframe' = '1d'
                    AND EXISTS (
                        SELECT 1
                        FROM jsonb_array_elements(r.patterns_json) AS p
                        WHERE p ->> 'pattern_type' = 'pure_neckline_bottom'
                          AND p ->> 'timeframe' = '1d'
                          AND p ->> 'decision_pattern' = 'true'
                    )
                )
                OR (
                    r.action = 'WATCH'
                    AND EXISTS (
                        SELECT 1
                        FROM jsonb_array_elements(
                            COALESCE(r.payload_json -> 'watch', '[]'::jsonb)
                        ) AS w
                        WHERE w ->> 'pattern_type' = 'pure_neckline_bottom'
                          AND w ->> 'timeframe' = '1d'
                    )
                )
              )
            ORDER BY r.ordinal ASC
            """
        )
        items: list[dict[str, Any]] = []
        with self._engine.connect() as conn:
            rows = conn.execute(query, {"run_id": run_id}).mappings().all()
        for row in rows:
            item = dict(row["payload_json"] or {})
            item.setdefault("code", str(row["code"]))
            item.setdefault("kind", str(row["kind"]))
            item.setdefault("name", str(row["name"]))
            item.setdefault("category", str(row["category"]))
            item.setdefault("action", str(row["action"]))
            item["patterns"] = list(row["patterns_json"] or [])
            item["rank"] = int(row["ordinal"]) + 1
            items.append(item)
        return items

    @staticmethod
    def _decode_snapshot(row: NecklineSnapshotRow) -> dict[str, Any]:
        return {
            "run_id": row.run_id,
            "code": row.code,
            "kind": row.kind,
            "name": row.name,
            "action": row.action,
            "mode": row.mode,
            "pattern_id": row.pattern_id,
            "latest_date": row.latest_date,
            "data_lag_days": row.data_lag_days,
            "quality_status": row.quality_status,
            "data_warnings": list(row.data_warnings_json or []),
            "entry_price": row.entry_price,
            "stop_price": row.stop_price,
            "structure_exit_price": row.structure_exit_price,
            "measured_target_price": row.measured_target_price,
            "reward_risk": row.reward_risk,
            "frozen_neckline_price": row.frozen_neckline_price,
            "required_close": row.required_close,
            "pullback_upper_edge": row.pullback_upper_edge,
            "distance_atr": row.distance_atr,
            "watch_labels": list(row.watch_labels_json or []),
            "quality": dict(row.quality_json or {}),
            "geometry": dict(row.geometry_json or {}),
            "created_at": format_beijing_timestamp(row.created_at),
        }

    def save_neckline_snapshots(
        self,
        run_id: str,
        snapshots: Sequence[Mapping[str, Any]],
    ) -> None:
        if not snapshots:
            return
        now = beijing_now()
        with self._engine.begin() as conn:
            for snap in snapshots:
                stmt = pg_insert(NecklineSnapshotRow).values(
                    run_id=run_id,
                    code=str(snap["code"]),
                    kind=str(snap.get("kind") or "stock"),
                    name=str(snap.get("name") or ""),
                    action=str(snap.get("action") or ""),
                    mode=str(snap.get("mode") or ""),
                    pattern_id=snap.get("pattern_id"),
                    latest_date=snap.get("latest_date"),
                    data_lag_days=snap.get("data_lag_days"),
                    quality_status=snap.get("quality_status"),
                    data_warnings_json=list(snap.get("data_warnings") or []),
                    entry_price=snap.get("entry_price"),
                    stop_price=snap.get("stop_price"),
                    structure_exit_price=snap.get("structure_exit_price"),
                    measured_target_price=snap.get("measured_target_price"),
                    reward_risk=snap.get("reward_risk"),
                    frozen_neckline_price=snap.get("frozen_neckline_price"),
                    required_close=snap.get("required_close"),
                    pullback_upper_edge=snap.get("pullback_upper_edge"),
                    distance_atr=snap.get("distance_atr"),
                    watch_labels_json=list(snap.get("watch_labels") or []),
                    quality_json=dict(snap.get("quality") or {}),
                    geometry_json=dict(snap.get("geometry") or {}),
                    created_at=now,
                )
                # Immutable: do not overwrite an existing snapshot for (run_id, code).
                stmt = stmt.on_conflict_do_nothing(index_elements=["run_id", "code"])
                conn.execute(stmt)

    def list_neckline_snapshots(
        self,
        run_id: str,
        *,
        mode: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses = [NecklineSnapshotRow.run_id == run_id]
        if mode is not None:
            clauses.append(NecklineSnapshotRow.mode == mode)
        with Session(self._engine) as session:
            rows = session.scalars(
                select(NecklineSnapshotRow)
                .where(and_(*clauses))
                .order_by(NecklineSnapshotRow.code.asc())
            ).all()
            return [self._decode_snapshot(r) for r in rows]

    def get_neckline_snapshot(self, run_id: str, code: str) -> dict[str, Any] | None:
        with Session(self._engine) as session:
            row = session.get(NecklineSnapshotRow, (run_id, str(code)))
            return self._decode_snapshot(row) if row is not None else None

    @staticmethod
    def _decode_pool_entry(row: AlertPoolEntryRow) -> dict[str, Any]:
        return {
            "code": row.code,
            "kind": row.kind,
            "name": row.name,
            "mode": row.mode,
            "source_run_id": row.source_run_id,
            "pattern_id": row.pattern_id,
            "enrolled_at": format_beijing_timestamp(row.enrolled_at),
            "enrolled_trading_date": row.enrolled_trading_date,
            "enrolled_via": row.enrolled_via,
            "upper_price": row.upper_price,
            "lower_price": row.lower_price,
            "note": row.note,
            "sync_status": row.sync_status,
            "status": row.status,
            "removal_reason": row.removal_reason,
            "conflict_detail": row.conflict_detail,
            "updated_at": format_beijing_timestamp(row.updated_at),
        }

    def list_alert_pool_entries(
        self,
        *,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        stmt = select(AlertPoolEntryRow).order_by(AlertPoolEntryRow.code.asc())
        if status is not None:
            stmt = stmt.where(AlertPoolEntryRow.status == status)
        with Session(self._engine) as session:
            rows = session.scalars(stmt).all()
            return [self._decode_pool_entry(r) for r in rows]

    def get_alert_pool_entry(self, code: str) -> dict[str, Any] | None:
        with Session(self._engine) as session:
            row = session.get(AlertPoolEntryRow, str(code))
            return self._decode_pool_entry(row) if row is not None else None

    def upsert_alert_pool_entry(self, entry: Mapping[str, Any]) -> dict[str, Any]:
        code = str(entry["code"])
        now = beijing_now()
        values: dict[str, Any] = {
            "code": code,
            "kind": str(entry.get("kind") or "stock"),
            "name": str(entry.get("name") or ""),
            "mode": str(entry.get("mode") or ""),
            "source_run_id": entry.get("source_run_id"),
            "pattern_id": entry.get("pattern_id"),
            "enrolled_at": now,
            "enrolled_trading_date": entry.get("enrolled_trading_date"),
            "enrolled_via": str(entry.get("enrolled_via") or "web"),
            "upper_price": entry.get("upper_price"),
            "lower_price": entry.get("lower_price"),
            "note": str(entry.get("note") or ""),
            "sync_status": str(entry.get("sync_status") or "pending"),
            "status": str(entry.get("status") or "active"),
            "removal_reason": entry.get("removal_reason"),
            "conflict_detail": entry.get("conflict_detail"),
            "updated_at": now,
        }
        with self._engine.begin() as conn:
            stmt = pg_insert(AlertPoolEntryRow).values(**values)
            stmt = stmt.on_conflict_do_update(
                index_elements=["code"],
                set_={
                    k: stmt.excluded[k]
                    for k in values
                    if k not in ("code", "enrolled_at")
                },
            )
            conn.execute(stmt)
        loaded = self.get_alert_pool_entry(code)
        assert loaded is not None
        return loaded

    def mark_alert_pool_removed(self, code: str, *, reason: str) -> bool:
        with self._engine.begin() as conn:
            res = conn.execute(
                update(AlertPoolEntryRow)
                .where(AlertPoolEntryRow.code == str(code))
                .values(
                    status="removed",
                    sync_status="removed",
                    removal_reason=reason,
                    updated_at=beijing_now(),
                )
            )
            return int(res.rowcount or 0) > 0

    def get_alert_pool_config(self, config_key: str) -> dict[str, Any] | None:
        with self._engine.connect() as conn:
            row = conn.execute(
                select(AlertPoolConfigRow.config_json).where(
                    AlertPoolConfigRow.config_key == config_key
                )
            ).first()
            return dict(row[0]) if row is not None else None

    def save_alert_pool_config(
        self,
        config_key: str,
        config: Mapping[str, Any],
    ) -> None:
        with self._engine.begin() as conn:
            stmt = pg_insert(AlertPoolConfigRow).values(
                config_key=config_key,
                config_json=dict(config),
                updated_at=beijing_now(),
            )
            stmt = stmt.on_conflict_do_update(
                index_elements=["config_key"],
                set_={
                    "config_json": stmt.excluded.config_json,
                    "updated_at": stmt.excluded.updated_at,
                },
            )
            conn.execute(stmt)

    def get_feishu_delivery_state(self, state_key: str) -> dict[str, Any] | None:
        with Session(self._engine) as session:
            row = session.get(FeishuDeliveryStateRow, state_key)
            if row is None:
                return None
            return {
                "state_key": row.state_key,
                "main_message_id": row.main_message_id,
                "last_run_id": row.last_run_id,
                "last_updated_at": format_beijing_timestamp(row.last_updated_at),
                "meta": dict(row.meta_json or {}),
            }

    def save_feishu_delivery_state(
        self,
        state_key: str,
        *,
        main_message_id: str | None = None,
        last_run_id: str | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> None:
        now = beijing_now()
        with self._engine.begin() as conn:
            stmt = pg_insert(FeishuDeliveryStateRow).values(
                state_key=state_key,
                main_message_id=main_message_id,
                last_run_id=last_run_id,
                last_updated_at=now,
                meta_json=dict(meta or {}),
            )
            stmt = stmt.on_conflict_do_update(
                index_elements=["state_key"],
                set_={
                    "main_message_id": stmt.excluded.main_message_id,
                    "last_run_id": stmt.excluded.last_run_id,
                    "last_updated_at": stmt.excluded.last_updated_at,
                    "meta_json": stmt.excluded.meta_json,
                },
            )
            conn.execute(stmt)

    def has_alert_dedup(
        self,
        signal_key: str,
        trading_date: str,
        alert_kind: str,
    ) -> bool:
        with self._engine.connect() as conn:
            row = conn.execute(
                select(literal(1))
                .select_from(AlertDedupRow)
                .where(
                    and_(
                        AlertDedupRow.signal_key == str(signal_key),
                        AlertDedupRow.trading_date == str(trading_date),
                        AlertDedupRow.alert_kind == str(alert_kind),
                    )
                )
            ).first()
            return row is not None

    def record_alert_dedup(
        self,
        signal_key: str,
        trading_date: str,
        alert_kind: str,
        *,
        message_id: str | None = None,
    ) -> bool:
        with self._engine.begin() as conn:
            stmt = (
                pg_insert(AlertDedupRow)
                .values(
                    signal_key=str(signal_key),
                    trading_date=str(trading_date),
                    alert_kind=str(alert_kind),
                    message_id=message_id,
                    created_at=beijing_now(),
                )
                .on_conflict_do_nothing(
                    index_elements=["signal_key", "trading_date", "alert_kind"]
                )
                .returning(AlertDedupRow.signal_key)
            )
            return conn.execute(stmt).first() is not None

    def record_callback_event_if_new(
        self,
        event_id: str,
        action_kind: str,
        operator_id: str | None,
        result: Mapping[str, Any],
    ) -> bool:
        with self._engine.begin() as conn:
            stmt = (
                pg_insert(CallbackEventRow)
                .values(
                    event_id=str(event_id),
                    action_kind=str(action_kind),
                    operator_id=operator_id,
                    processed_at=beijing_now(),
                    result_json=dict(result),
                )
                .on_conflict_do_nothing(index_elements=["event_id"])
                .returning(CallbackEventRow.event_id)
            )
            return conn.execute(stmt).first() is not None
