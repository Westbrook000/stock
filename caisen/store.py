"""Thin typed facade delegating all persistence operations to the active StorageRepository."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .storage import (
    BEIJING_TZ as BEIJING_TZ,
    UNSET as _UNSET,
    LifecycleEventConflict as LifecycleEventConflict,
    beijing_now_iso as beijing_now_iso,
    beijing_now_str as beijing_now_str,
    resolve_repository,
)


def save_pattern(
    pattern: Any,
    analysis_batch_id: str | None = None,
    recognition_context: Any = _UNSET,
) -> None:
    """Persist a single pattern and its append-only lifecycle events."""
    resolve_repository().save_pattern(
        pattern,
        analysis_batch_id=analysis_batch_id,
        recognition_context=recognition_context,
    )


def save_patterns(
    patterns: Sequence[Any],
    analysis_batch_id: str | None = None,
    recognition_context: Any = _UNSET,
) -> None:
    """Persist a batch of patterns atomically with lifecycle conflict validation."""
    resolve_repository().save_patterns(
        patterns,
        analysis_batch_id=analysis_batch_id,
        recognition_context=recognition_context,
    )


def get_lifecycle_events(
    analysis_batch_id: str | None = None,
    instance_id: str | None = None,
    data_version: str | None = None,
) -> list[dict[str, Any]]:
    """Query append-only pattern lifecycle events."""
    return resolve_repository().get_lifecycle_events(
        analysis_batch_id=analysis_batch_id,
        instance_id=instance_id,
        data_version=data_version,
    )


def get_lifecycle_event_aliases(
    analysis_batch_id: str | None = None,
    instance_id: str | None = None,
    event_sequence: int | None = None,
) -> list[dict[str, Any]]:
    """Query source pattern_id aliases linked to lifecycle events."""
    return resolve_repository().get_lifecycle_event_aliases(
        analysis_batch_id=analysis_batch_id,
        instance_id=instance_id,
        event_sequence=event_sequence,
    )


def get_pattern(pattern_id: str) -> dict[str, Any] | None:
    """Fetch the latest stored payload for a pattern_id."""
    return resolve_repository().get_pattern(pattern_id)


def create_scan_run(
    run_id: str,
    params: dict[str, Any],
    total: int = 0,
    rule_version: str | None = None,
    app_version: str | None = None,
) -> None:
    """Create a queued scan run record."""
    resolve_repository().create_scan_run(
        run_id,
        params,
        total=total,
        rule_version=rule_version,
        app_version=app_version,
    )


def update_scan_run(run_id: str, **fields: Any) -> None:
    """Update mutable scan run progress/status fields."""
    resolve_repository().update_scan_run(run_id, **fields)


def save_scan_result(run_id: str, ordinal: int, result: dict[str, Any]) -> None:
    """Persist a normalized scan result summary row."""
    resolve_repository().save_scan_result(run_id, ordinal, result)


def rank_saved_scan_results(run_id: str, ordinals: Sequence[int]) -> None:
    """Permute persisted scan result ordinals without rewriting payloads."""
    resolve_repository().rank_saved_scan_results(run_id, ordinals)


def update_scan_result_names(names: Mapping[str, Mapping[str, str]]) -> int:
    """Propagate a code-to-name map into persisted scan result rows."""
    return resolve_repository().update_scan_result_names(names)


def import_legacy_scan_jobs() -> int:
    """Idempotently copy legacy scan job snapshots into normalized scan history."""
    return resolve_repository().import_legacy_scan_jobs()


def interrupt_active_scan_runs() -> int:
    """Mark queued or running scan runs as interrupted."""
    return resolve_repository().interrupt_active_scan_runs()


def list_scan_runs(
    limit: int = 50,
    offset: int = 0,
    include_small: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """List scan runs ordered newest-first."""
    return resolve_repository().list_scan_runs(
        limit=limit,
        offset=offset,
        include_small=include_small,
    )


def delete_scan_run(run_id: str) -> bool:
    """Delete a scan run and its persisted result rows."""
    return resolve_repository().delete_scan_run(run_id)


def get_scan_run(run_id: str) -> dict[str, Any] | None:
    """Fetch a single scan run record by run_id."""
    return resolve_repository().get_scan_run(run_id)


def scan_result_count(run_id: str) -> int:
    """Count persisted scan result rows for a run_id."""
    return resolve_repository().scan_result_count(run_id)


def compact_completed_scan_job(run_id: str) -> bool:
    """Drop duplicated job.results blob when the paged snapshot is complete."""
    return resolve_repository().compact_completed_scan_job(run_id)


def query_scan_results(
    run_id: str,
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
    """Filter, sort, and paginate persisted scan results."""
    return resolve_repository().query_scan_results(
        run_id,
        search=search,
        category=category,
        action=action,
        kind=kind,
        pattern_types=pattern_types,
        timeframes=timeframes,
        watch_label_kinds=watch_label_kinds,
        quality_filters=quality_filters,
        sort_by=sort_by,
        sort_order=sort_order,
        limit=limit,
        offset=offset,
    )


def save_job(job_id: str, payload: dict[str, Any], status: str | None = None) -> None:
    """Upsert a background job payload."""
    resolve_repository().save_job(job_id, payload, status=status)


def get_job(job_id: str) -> dict[str, Any] | None:
    """Fetch a background job payload by job_id."""
    return resolve_repository().get_job(job_id)


def list_jobs(
    job_type: str | None = None,
    statuses: Sequence[str] | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """List background jobs filtered by type and status."""
    return resolve_repository().list_jobs(
        job_type=job_type,
        statuses=statuses,
        limit=limit,
        offset=offset,
    )


def save_backtest(backtest_id: str, payload: dict[str, Any]) -> None:
    """Upsert a backtest payload."""
    resolve_repository().save_backtest(backtest_id, payload)


def get_backtest(backtest_id: str) -> dict[str, Any] | None:
    """Fetch a backtest payload by backtest_id."""
    return resolve_repository().get_backtest(backtest_id)
