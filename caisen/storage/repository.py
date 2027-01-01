"""Domain-oriented StorageRepository protocol and shared lifecycle/scan helpers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional, Protocol, cast, runtime_checkable

from caisen.scan_summary import (
    finite_float as _raw_finite_float,
    scan_summary as _raw_scan_summary,  # pyright: ignore[reportUnknownVariableType]
)

_scan_summary: Callable[[dict[str, Any]], dict[str, Any]] = cast(
    Callable[[dict[str, Any]], dict[str, Any]],
    _raw_scan_summary,
)
_finite_number: Callable[[Any], Optional[float]] = cast(
    Callable[[Any], Optional[float]],
    _raw_finite_float,
)

BEIJING_TZ = timezone(timedelta(hours=8))
DEFAULT_DATABASE_URL = "postgresql+psycopg://localhost:5432/caisen"
UNSET: object = object()

IMMUTABLE_LIFECYCLE_FIELDS: tuple[str, ...] = (
    "data_version",
    "boundary_version_id",
    "event_date",
    "event_kind",
    "lifecycle_schema_version",
    "recognition_context_json",
    "payload_json",
)


class LifecycleEventConflict(ValueError):
    """An append-only lifecycle event key already has a different payload."""


def beijing_now() -> datetime:
    """Return the current timezone-aware Beijing datetime."""
    return datetime.now(BEIJING_TZ)


def beijing_now_str() -> str:
    """Return the current Beijing timestamp formatted as YYYY-MM-DD HH:MM:SS."""
    return beijing_now().strftime("%Y-%m-%d %H:%M:%S")


def beijing_now_iso() -> str:
    """Return the current Beijing timestamp in ISO-8601 format."""
    return beijing_now().isoformat()


def format_beijing_timestamp(value: datetime | str | None) -> str | None:
    """Format a datetime or timestamp string into Beijing YYYY-MM-DD HH:MM:SS."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if value.tzinfo is None:
        return value.replace(tzinfo=BEIJING_TZ).strftime("%Y-%m-%d %H:%M:%S")
    return value.astimezone(BEIJING_TZ).strftime("%Y-%m-%d %H:%M:%S")


def canonical_json(value: Any) -> str:
    """Serialize a JSON value deterministically for equality checks and hashing."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def payload_to_dict(pattern: Any) -> dict[str, Any]:
    """Normalize a Pattern object or mapping into a plain dict."""
    if hasattr(pattern, "to_dict"):
        return cast(dict[str, Any], dict(pattern.to_dict()))
    return dict(cast(dict[str, Any], pattern))


def as_str_dict(value: Any) -> dict[str, Any] | None:
    """Narrow an arbitrary object to dict[str, Any] when it is a dict."""
    if isinstance(value, dict):
        return cast(dict[str, Any], value)
    return None


def as_any_list(value: Any) -> list[Any] | None:
    """Narrow an arbitrary object to list[Any] when it is a list."""
    if isinstance(value, list):
        return cast(list[Any], value)
    return None


def is_real_data_version(value: Any) -> bool:
    """Return True if data_version represents a concrete dataset snapshot."""
    if not isinstance(value, str) or not value.strip():
        return False
    return value.strip().lower() not in {"unknown", "none", "null", "unavailable"}


def _joint_lifecycle(payload: dict[str, Any]) -> dict[str, Any] | None:
    evidence = as_any_list(payload.get("evidence") or [])
    if evidence is None:
        return None
    for raw_item in evidence:
        item = as_str_dict(raw_item)
        if item is not None and item.get("code") == "joint_lifecycle":
            return as_str_dict(item.get("value"))
    return None


def _recognition_context(
    payload: dict[str, Any],
    lifecycle: dict[str, Any],
    explicit_context: Any,
) -> Any:
    if explicit_context is not UNSET:
        return explicit_context
    if "recognition_context" in lifecycle:
        return lifecycle["recognition_context"]
    if "recognition_context" in payload:
        return payload["recognition_context"]
    if "recognition_experiment" in payload:
        return payload["recognition_experiment"]
    return None


def _analysis_batch_id(
    payload: dict[str, Any],
    data_version: str,
    lifecycle_schema_version: str,
    recognition_context: Any,
    explicit_batch_id: str | None,
) -> str:
    selected = explicit_batch_id if explicit_batch_id is not None else payload.get("analysis_batch_id")
    if selected is not None:
        if not isinstance(selected, str) or not selected.strip():
            raise ValueError("analysis_batch_id must be a non-empty string")
        return selected.strip()
    identity = {
        "code": payload.get("code"),
        "kind": payload.get("kind"),
        "timeframe": payload.get("timeframe"),
        "data_version": data_version,
        "rule_version": payload.get("rule_version"),
        "source_rule_version": payload.get("source_rule_version"),
        "lifecycle_schema_version": lifecycle_schema_version,
        "recognition_context": recognition_context,
    }
    return hashlib.sha256(canonical_json(identity).encode("utf-8")).hexdigest()


def extract_lifecycle_event_rows(
    payload: dict[str, Any],
    *,
    analysis_batch_id: str | None = None,
    recognition_context: Any = UNSET,
) -> list[dict[str, Any]]:
    """Extract normalized append-only lifecycle event rows from a pattern payload."""
    data_version = payload.get("data_version")
    if not isinstance(data_version, str) or not is_real_data_version(data_version):
        return []
    lifecycle = _joint_lifecycle(payload)
    if lifecycle is None:
        return []
    schema_version = lifecycle.get("schema_version")
    instance_id = lifecycle.get("instance_id")
    boundary_version_id = lifecycle.get("boundary_version_id")
    pattern_id = payload.get("pattern_id")
    events = as_any_list(lifecycle.get("events"))
    if (
        not isinstance(schema_version, str)
        or not schema_version.strip()
        or not isinstance(instance_id, str)
        or not instance_id.strip()
        or not isinstance(boundary_version_id, str)
        or not boundary_version_id.strip()
        or not isinstance(pattern_id, str)
        or not pattern_id.strip()
        or events is None
    ):
        return []
    context = _recognition_context(payload, lifecycle, recognition_context)
    context_json = canonical_json(context)
    batch_id = _analysis_batch_id(
        payload,
        data_version,
        schema_version,
        context,
        analysis_batch_id,
    )
    rows: list[dict[str, Any]] = []
    previous_sequence = 0
    for raw_event in events:
        event = as_str_dict(raw_event)
        if event is None:
            raise ValueError("joint_lifecycle.events entries must be objects")
        sequence = event.get("sequence")
        if (
            not isinstance(sequence, int)
            or isinstance(sequence, bool)
            or sequence < 1
            or sequence <= previous_sequence
        ):
            raise ValueError("joint_lifecycle.events must be in strictly increasing sequence order")
        if event.get("instance_id") != instance_id:
            raise ValueError("lifecycle event instance_id does not match its lifecycle")
        if event.get("boundary_version_id") != boundary_version_id:
            raise ValueError("lifecycle event boundary_version_id does not match its lifecycle")
        event_kind = event.get("kind")
        if not isinstance(event_kind, str) or not event_kind.strip():
            raise ValueError("lifecycle event kind must be a non-empty string")
        rows.append(
            {
                "analysis_batch_id": batch_id,
                "instance_id": instance_id,
                "event_sequence": sequence,
                "data_version": data_version,
                "pattern_id": pattern_id,
                "boundary_version_id": boundary_version_id,
                "event_date": event.get("date"),
                "event_kind": event_kind,
                "lifecycle_schema_version": schema_version,
                "recognition_context": context,
                "recognition_context_json": context_json,
                "payload": event,
                "payload_json": canonical_json(event),
            }
        )
        previous_sequence = sequence
    return rows


def validate_lifecycle_event_batch(rows: Sequence[dict[str, Any]]) -> None:
    """Ensure no two rows in a single batch disagree on immutable event fields."""
    seen: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in rows:
        key = (
            str(row["analysis_batch_id"]),
            str(row["instance_id"]),
            int(row["event_sequence"]),
        )
        previous = seen.get(key)
        if previous is not None and any(
            previous[field] != row[field] for field in IMMUTABLE_LIFECYCLE_FIELDS
        ):
            raise LifecycleEventConflict(
                f"conflicting lifecycle event payload in one save batch for {key!r}"
            )
        seen[key] = row


def normalize_scan_result_row(row: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Summarize a scan result and split out top-level columns, patterns, and remainder payload."""
    summarized: dict[str, Any] = dict(_scan_summary(row))
    patterns = list(cast(list[dict[str, Any]], summarized.get("patterns") or []))
    payload = {
        k: v
        for k, v in summarized.items()
        if k not in {"patterns", "code", "kind", "name", "category", "action"}
    }
    return summarized, patterns, payload


def watch_item_label_kinds(raw_item: Any) -> set[str]:
    """Return effective label kinds displayed for one saved watch entry."""
    item = as_str_dict(raw_item)
    if item is None:
        return set()
    labels = as_any_list(item.get("labels"))
    explicit: set[str] = set()
    for raw_label in labels or []:
        label = as_str_dict(raw_label)
        kind = label.get("label_kind") if label is not None else None
        if isinstance(kind, str) and kind:
            explicit.add(kind)
    if explicit:
        return explicit
    if item.get("pattern_type") == "support_spring":
        return {"pending_breakout_confirmation"}
    return {"below_boundary_proximity"}


def scan_result_watch_label_kinds(action: str, watch: Any) -> set[str]:
    """Return effective watch label kinds displayed for a saved scan row."""
    if action != "WATCH":
        return set()
    watch_items = as_any_list(watch)
    if watch_items is None:
        return set()
    kinds: set[str] = set()
    for raw_item in watch_items:
        kinds.update(watch_item_label_kinds(raw_item))
    return kinds


def is_legacy_scan_job(payload: Any) -> bool:
    """Return True if a job payload is an unnormalized legacy scan job snapshot."""
    doc = as_str_dict(payload)
    if doc is None or doc.get("job_type") in (
        "fixed_backtest",
        "daily_backtest",
        "data_refresh",
    ):
        return False
    return (
        isinstance(doc.get("inventory"), dict)
        and isinstance(doc.get("results"), list)
        and "scanned" in doc
        and "total" in doc
    )


def is_scan_failure(result: Any) -> bool:
    """Return True if a scan result represents a data/analysis failure."""
    row = as_str_dict(result)
    if row is None:
        return False
    reason_codes = as_any_list(row.get("reason_codes") or [])
    return (
        row.get("state") == "data_error"
        or bool(row.get("error"))
        or (reason_codes is not None and "file_analysis_failed" in reason_codes)
    )


SMALL_SAMPLE_TOTAL_THRESHOLD = 10
MAIN_BOTTOM_PATTERN_TYPES = frozenset({"pure_neckline_bottom", "triangle_bottom"})
ACTIVE_QUALITY_PATTERN_TYPES = frozenset(
    {"pure_neckline_bottom", "triangle_bottom", "support_spring", "bull_flag"}
)
LINKED_ACTION_TYPES = frozenset({"CONSIDER_BUY", "WATCH"})
QUALITY_SORT_KEYS = frozenset(
    {
        "formation_days",
        "annualized_slope",
        "max_touch_gap_ratio",
        "position_ratio",
        "touch_count",
        "volume_ratio",
        "correction_ratio",
        "channel_width_ratio",
    }
)


def is_small_sample_scan_run(params: Mapping[str, Any] | None, total: int) -> bool:
    """Return True when a scan run is a debug/test run (total <= 10 or explicit limit)."""
    if int(total) <= SMALL_SAMPLE_TOTAL_THRESHOLD:
        return True
    if not isinstance(params, Mapping):
        return False
    limit_val = params.get("limit")
    if limit_val is None:
        return False
    if isinstance(limit_val, str) and not limit_val.strip():
        return False
    return True


def has_active_quality_filters(quality_filters: Mapping[str, Any] | None) -> bool:
    if not quality_filters:
        return False
    return any(
        value is not None
        for key, value in quality_filters.items()
        if key != "max_correction_ratio_exclusive"
    )


def pattern_matches_quality(
    pattern: Mapping[str, Any],
    quality_filters: Mapping[str, Any] | None,
) -> bool:
    """Check whether a single pattern satisfies every applicable quality filter."""
    if not has_active_quality_filters(quality_filters):
        return True
    assert quality_filters is not None
    ptype = str(pattern.get("pattern_type") or "")
    quality = pattern.get("quality")
    q: Mapping[str, Any] = cast(Mapping[str, Any], quality) if isinstance(quality, Mapping) else {}

    def _gte(field: str, threshold: Any) -> bool:
        val = _finite_number(q.get(field))
        return val is not None and val >= float(threshold) - 1e-12

    def _lte(field: str, threshold: Any, exclusive: bool = False) -> bool:
        val = _finite_number(q.get(field))
        if val is None:
            return False
        if exclusive:
            return val < float(threshold)
        return val <= float(threshold) + 1e-12

    min_vol = quality_filters.get("min_volume_ratio")
    if min_vol is not None and ptype in ACTIVE_QUALITY_PATTERN_TYPES:
        if not _gte("volume_ratio", min_vol):
            return False

    min_days = quality_filters.get("min_formation_days")
    if min_days is not None and ptype in ACTIVE_QUALITY_PATTERN_TYPES:
        if not _gte("formation_days", min_days):
            return False

    if ptype in MAIN_BOTTOM_PATTERN_TYPES:
        if quality_filters.get("min_bottom_formation_days") is not None:
            if not _gte("formation_days", quality_filters["min_bottom_formation_days"]):
                return False
        if quality_filters.get("min_annualized_slope") is not None:
            if not _gte("annualized_slope", quality_filters["min_annualized_slope"]):
                return False
        if quality_filters.get("max_bottom_position_ratio") is not None:
            if not _lte("position_ratio", quality_filters["max_bottom_position_ratio"]):
                return False
        if quality_filters.get("min_prepattern_drawdown") is not None:
            if not _gte("prepattern_drawdown", quality_filters["min_prepattern_drawdown"]):
                return False
        if quality_filters.get("min_bottom_touch_count") is not None:
            if not _gte("touch_count", quality_filters["min_bottom_touch_count"]):
                return False
        if ptype == "pure_neckline_bottom" and quality_filters.get("max_touch_gap_ratio") is not None:
            if not _lte("max_touch_gap_ratio", quality_filters["max_touch_gap_ratio"]):
                return False

    elif ptype == "support_spring":
        if quality_filters.get("max_spring_position_ratio") is not None:
            if not _lte("position_ratio", quality_filters["max_spring_position_ratio"]):
                return False
        if quality_filters.get("min_spring_touch_count") is not None:
            if not _gte("touch_count", quality_filters["min_spring_touch_count"]):
                return False
        if quality_filters.get("min_spring_formation_days") is not None:
            if not _gte("formation_days", quality_filters["min_spring_formation_days"]):
                return False

    elif ptype == "bull_flag":
        if quality_filters.get("max_correction_ratio") is not None:
            exclusive = bool(quality_filters.get("max_correction_ratio_exclusive", False))
            if not _lte("correction_ratio", quality_filters["max_correction_ratio"], exclusive=exclusive):
                return False
        if quality_filters.get("max_channel_width_ratio") is not None:
            if not _lte("channel_width_ratio", quality_filters["max_channel_width_ratio"]):
                return False
        if quality_filters.get("min_pole_gain_pct") is not None:
            if not _gte("pole_gain_pct", quality_filters["min_pole_gain_pct"]):
                return False
        if quality_filters.get("min_pole_er") is not None:
            if not _gte("pole_er", quality_filters["min_pole_er"]):
                return False
        if quality_filters.get("prior_high_cleared") is not None:
            val = q.get("prior_high_cleared")
            if not isinstance(val, bool) or val is not bool(quality_filters["prior_high_cleared"]):
                return False

    return True


def row_quality_sort_value(
    patterns: Sequence[Mapping[str, Any]],
    sort_by: str,
    sort_order: str,
) -> float | None:
    """Pick the best numeric quality metric from matching patterns (preferring decision_pattern)."""
    decision_vals: list[float] = []
    other_vals: list[float] = []
    for p in patterns:
        raw_q = p.get("quality")
        if not isinstance(raw_q, Mapping):
            continue
        q = cast(Mapping[str, Any], raw_q)
        val = _finite_number(q.get(sort_by))
        if val is None:
            continue
        if p.get("decision_pattern") is True:
            decision_vals.append(val)
        else:
            other_vals.append(val)
    pool = decision_vals or other_vals
    if not pool:
        return None
    return max(pool) if sort_order == "desc" else min(pool)


def filter_matching_patterns(
    patterns: Sequence[Any],
    *,
    patterns_filter: set[str],
    periods_filter: set[str],
    require_decision: bool,
    quality_active: bool,
    quality_filters: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Return patterns on one row that atomically satisfy all active filters."""
    matched: list[dict[str, Any]] = []
    for raw_p in patterns:
        if not isinstance(raw_p, dict):
            continue
        p = cast(dict[str, Any], raw_p)
        if patterns_filter and p.get("pattern_type") not in patterns_filter:
            continue
        if periods_filter and p.get("timeframe") not in periods_filter:
            continue
        if require_decision and p.get("decision_pattern") is not True:
            continue
        if quality_active and not pattern_matches_quality(p, quality_filters):
            continue
        matched.append(p)
    return matched


def quality_sort_key(
    patterns: Sequence[Mapping[str, Any]],
    sort_by: str,
    sort_order: str,
    ordinal: int,
) -> tuple[int, float, int]:
    """Build a sort tuple that always places rows missing the metric last."""
    val = row_quality_sort_value(patterns, sort_by, sort_order)
    if val is None:
        return (1, 0.0, int(ordinal))
    return (0, -val if sort_order == "desc" else val, int(ordinal))


@runtime_checkable
class StorageRepository(Protocol):
    """Domain-oriented persistence seam for patterns, lifecycle events, scans, jobs, and backtests."""

    def save_pattern(
        self,
        pattern: Any,
        *,
        analysis_batch_id: str | None = None,
        recognition_context: Any = UNSET,
    ) -> None: ...

    def save_patterns(
        self,
        patterns: Sequence[Any],
        *,
        analysis_batch_id: str | None = None,
        recognition_context: Any = UNSET,
    ) -> None: ...

    def get_pattern(self, pattern_id: str) -> dict[str, Any] | None: ...

    def get_lifecycle_events(
        self,
        *,
        analysis_batch_id: str | None = None,
        instance_id: str | None = None,
        data_version: str | None = None,
    ) -> list[dict[str, Any]]: ...

    def get_lifecycle_event_aliases(
        self,
        *,
        analysis_batch_id: str | None = None,
        instance_id: str | None = None,
        event_sequence: int | None = None,
    ) -> list[dict[str, Any]]: ...

    def create_scan_run(
        self,
        run_id: str,
        params: dict[str, Any],
        *,
        total: int = 0,
        rule_version: str | None = None,
        app_version: str | None = None,
    ) -> None: ...

    def update_scan_run(self, run_id: str, **fields: Any) -> None: ...

    def get_scan_run(self, run_id: str) -> dict[str, Any] | None: ...

    def list_scan_runs(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        include_small: bool = False,
    ) -> tuple[list[dict[str, Any]], int]: ...

    def delete_scan_run(self, run_id: str) -> bool: ...

    def save_scan_result(
        self,
        run_id: str,
        ordinal: int,
        result: dict[str, Any],
    ) -> None: ...

    def rank_saved_scan_results(
        self,
        run_id: str,
        ordinals: Sequence[int],
    ) -> None: ...

    def scan_result_count(self, run_id: str) -> int: ...

    def update_scan_result_names(
        self,
        names: Mapping[str, Mapping[str, str]],
    ) -> int: ...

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
    ) -> tuple[list[dict[str, Any]], int]: ...

    def interrupt_active_scan_runs(self) -> int: ...

    def compact_completed_scan_job(self, run_id: str) -> bool: ...

    def import_legacy_scan_jobs(self) -> int: ...

    def save_job(
        self,
        job_id: str,
        payload: dict[str, Any],
        *,
        status: str | None = None,
    ) -> None: ...

    def get_job(self, job_id: str) -> dict[str, Any] | None: ...

    def list_jobs(
        self,
        *,
        job_type: str | None = None,
        statuses: Sequence[str] | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]: ...

    def save_backtest(
        self,
        backtest_id: str,
        payload: dict[str, Any],
    ) -> None: ...

    def get_backtest(self, backtest_id: str) -> dict[str, Any] | None: ...

    def query_neckline_1d_candidates(self, run_id: str) -> list[dict[str, Any]]: ...

    def save_neckline_snapshots(
        self,
        run_id: str,
        snapshots: Sequence[Mapping[str, Any]],
    ) -> None: ...

    def list_neckline_snapshots(
        self,
        run_id: str,
        *,
        mode: str | None = None,
    ) -> list[dict[str, Any]]: ...

    def get_neckline_snapshot(self, run_id: str, code: str) -> dict[str, Any] | None: ...

    def list_alert_pool_entries(
        self,
        *,
        status: str | None = None,
    ) -> list[dict[str, Any]]: ...

    def get_alert_pool_entry(self, code: str) -> dict[str, Any] | None: ...

    def upsert_alert_pool_entry(self, entry: Mapping[str, Any]) -> dict[str, Any]: ...

    def mark_alert_pool_removed(self, code: str, *, reason: str) -> bool: ...

    def get_alert_pool_config(self, config_key: str) -> dict[str, Any] | None: ...

    def save_alert_pool_config(
        self,
        config_key: str,
        config: Mapping[str, Any],
    ) -> None: ...

    def get_feishu_delivery_state(self, state_key: str) -> dict[str, Any] | None: ...

    def save_feishu_delivery_state(
        self,
        state_key: str,
        *,
        main_message_id: str | None = None,
        last_run_id: str | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> None: ...

    def has_alert_dedup(
        self,
        signal_key: str,
        trading_date: str,
        alert_kind: str,
    ) -> bool: ...

    def record_alert_dedup(
        self,
        signal_key: str,
        trading_date: str,
        alert_kind: str,
        *,
        message_id: str | None = None,
    ) -> bool: ...

    def record_callback_event_if_new(
        self,
        event_id: str,
        action_kind: str,
        operator_id: str | None,
        result: Mapping[str, Any],
    ) -> bool: ...
