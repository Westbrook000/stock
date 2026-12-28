"""In-memory StorageRepository implementation for fast DB-free unit tests."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

from .repository import (
    IMMUTABLE_LIFECYCLE_FIELDS,
    LINKED_ACTION_TYPES,
    QUALITY_SORT_KEYS,
    UNSET,
    LifecycleEventConflict,
    as_any_list,
    as_str_dict,
    beijing_now_str,
    extract_lifecycle_event_rows,
    filter_matching_patterns,
    has_active_quality_filters,
    is_legacy_scan_job,
    is_scan_failure,
    is_small_sample_scan_run,
    normalize_scan_result_row,
    payload_to_dict,
    quality_sort_key,
    watch_item_label_kinds,
    validate_lifecycle_event_batch,
)


class InMemoryStorageRepository:
    """Thread-unsafe, deterministic in-memory StorageRepository for domain unit tests."""

    def __init__(self) -> None:
        self.patterns: dict[str, dict[str, Any]] = {}
        self.pattern_snapshots: dict[tuple[str, str], dict[str, Any]] = {}
        self.lifecycle_events: dict[tuple[str, str, int], dict[str, Any]] = {}
        self.lifecycle_event_aliases: dict[tuple[str, str, int, str], dict[str, Any]] = {}
        self.jobs: dict[str, dict[str, Any]] = {}
        self.backtests: dict[str, dict[str, Any]] = {}
        self.scan_runs: dict[str, dict[str, Any]] = {}
        self.scan_results: dict[tuple[str, int], dict[str, Any]] = {}
        self.migration_runs: dict[str, str] = {}
        self.neckline_snapshots: dict[tuple[str, str], dict[str, Any]] = {}
        self.alert_pool_entries: dict[str, dict[str, Any]] = {}
        self.alert_pool_configs: dict[str, dict[str, Any]] = {}
        self.feishu_delivery_states: dict[str, dict[str, Any]] = {}
        self.alert_dedup_ledger: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.feishu_callback_events: dict[str, dict[str, Any]] = {}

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

        for row in lifecycle_rows:
            key = (
                str(row["analysis_batch_id"]),
                str(row["instance_id"]),
                int(row["event_sequence"]),
            )
            existing = self.lifecycle_events.get(key)
            if existing is not None and any(
                existing[field] != row[field] for field in IMMUTABLE_LIFECYCLE_FIELDS
            ):
                raise LifecycleEventConflict(
                    f"lifecycle event key already has a different immutable payload: {key!r}"
                )

        now_bj = beijing_now_str()
        for payload in payloads:
            pid = str(payload["pattern_id"])
            data_version = str(payload.get("data_version", "unknown"))
            self.patterns[pid] = {
                "pattern_id": pid,
                "payload": copy.deepcopy(payload),
                "updated_at": now_bj,
            }
            snap_key = (pid, data_version)
            if snap_key not in self.pattern_snapshots:
                self.pattern_snapshots[snap_key] = {
                    "pattern_id": pid,
                    "data_version": data_version,
                    "payload": copy.deepcopy(payload),
                    "observed_at": now_bj,
                }

        for row in lifecycle_rows:
            key = (
                str(row["analysis_batch_id"]),
                str(row["instance_id"]),
                int(row["event_sequence"]),
            )
            if key not in self.lifecycle_events:
                stored = copy.deepcopy(row)
                stored["recorded_at"] = now_bj
                self.lifecycle_events[key] = stored
            alias_key = (
                str(row["analysis_batch_id"]),
                str(row["instance_id"]),
                int(row["event_sequence"]),
                str(row["pattern_id"]),
            )
            if alias_key not in self.lifecycle_event_aliases:
                self.lifecycle_event_aliases[alias_key] = {
                    "analysis_batch_id": row["analysis_batch_id"],
                    "instance_id": row["instance_id"],
                    "event_sequence": row["event_sequence"],
                    "pattern_id": row["pattern_id"],
                    "recorded_at": now_bj,
                }

    def get_pattern(self, pattern_id: str) -> dict[str, Any] | None:
        row = self.patterns.get(pattern_id)
        if row is None:
            return None
        return copy.deepcopy(row["payload"])

    def get_lifecycle_events(
        self,
        *,
        analysis_batch_id: str | None = None,
        instance_id: str | None = None,
        data_version: str | None = None,
    ) -> list[dict[str, Any]]:
        matched: list[dict[str, Any]] = []
        for key in sorted(self.lifecycle_events):
            row = self.lifecycle_events[key]
            if analysis_batch_id is not None and row["analysis_batch_id"] != analysis_batch_id:
                continue
            if instance_id is not None and row["instance_id"] != instance_id:
                continue
            if data_version is not None and row["data_version"] != data_version:
                continue
            item = {
                "analysis_batch_id": row["analysis_batch_id"],
                "instance_id": row["instance_id"],
                "event_sequence": row["event_sequence"],
                "data_version": row["data_version"],
                "pattern_id": row["pattern_id"],
                "boundary_version_id": row["boundary_version_id"],
                "event_date": row["event_date"],
                "event_kind": row["event_kind"],
                "lifecycle_schema_version": row["lifecycle_schema_version"],
                "recorded_at": row["recorded_at"],
                "payload": copy.deepcopy(row["payload"]),
                "recognition_context": copy.deepcopy(row["recognition_context"]),
                "sequence": row["event_sequence"],
                "date": row["event_date"],
                "kind": row["event_kind"],
            }
            matched.append(item)
        return matched

    def get_lifecycle_event_aliases(
        self,
        *,
        analysis_batch_id: str | None = None,
        instance_id: str | None = None,
        event_sequence: int | None = None,
    ) -> list[dict[str, Any]]:
        matched: list[dict[str, Any]] = []
        for key in sorted(self.lifecycle_event_aliases):
            row = self.lifecycle_event_aliases[key]
            if analysis_batch_id is not None and row["analysis_batch_id"] != analysis_batch_id:
                continue
            if instance_id is not None and row["instance_id"] != instance_id:
                continue
            if event_sequence is not None and row["event_sequence"] != event_sequence:
                continue
            matched.append(copy.deepcopy(row))
        return matched

    def create_scan_run(
        self,
        run_id: str,
        params: dict[str, Any],
        *,
        total: int = 0,
        rule_version: str | None = None,
        app_version: str | None = None,
    ) -> None:
        now_bj = beijing_now_str()
        self.scan_runs[run_id] = {
            "run_id": run_id,
            "status": "queued",
            "params": copy.deepcopy(params),
            "progress": 0.0,
            "scanned": 0,
            "total": int(total),
            "inventory": {},
            "rule_version": rule_version,
            "app_version": app_version,
            "error": None,
            "created_at": now_bj,
            "updated_at": now_bj,
        }

    def update_scan_run(self, run_id: str, **fields: Any) -> None:
        allowed = {"status", "progress", "scanned", "total", "inventory", "error"}
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError("unsupported scan run field: " + ", ".join(sorted(unknown)))
        if not fields or run_id not in self.scan_runs:
            return
        run = self.scan_runs[run_id]
        for key, value in fields.items():
            run[key] = copy.deepcopy(value)
        run["updated_at"] = beijing_now_str()

    def get_scan_run(self, run_id: str) -> dict[str, Any] | None:
        run = self.scan_runs.get(run_id)
        if run is None:
            return None
        params = copy.deepcopy(run["params"])
        return {
            "run_id": run["run_id"],
            "status": run["status"],
            "params": params,
            "versions": params.get("versions"),
            "progress": run["progress"],
            "scanned": run["scanned"],
            "total": run["total"],
            "inventory": copy.deepcopy(run["inventory"]),
            "rule_version": run["rule_version"],
            "app_version": run["app_version"],
            "error": run["error"],
            "created_at": run["created_at"],
            "updated_at": run["updated_at"],
        }

    def list_scan_runs(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        include_small: bool = False,
    ) -> tuple[list[dict[str, Any]], int]:
        ordered = sorted(
            self.scan_runs.values(),
            key=lambda r: (r["created_at"], r["run_id"]),
            reverse=True,
        )
        if not include_small:
            ordered = [
                r
                for r in ordered
                if not is_small_sample_scan_run(r.get("params"), int(r.get("total") or 0))
            ]
        total = len(ordered)
        sliced = ordered[int(offset) : int(offset) + int(limit)]
        return [
            {
                "run_id": r["run_id"],
                "status": r["status"],
                "params": copy.deepcopy(r["params"]),
                "progress": r["progress"],
                "scanned": r["scanned"],
                "total": r["total"],
                "inventory": copy.deepcopy(r["inventory"]),
                "rule_version": r["rule_version"],
                "app_version": r["app_version"],
                "error": r["error"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in sliced
        ], total

    def delete_scan_run(self, run_id: str) -> bool:
        if run_id not in self.scan_runs:
            return False
        del self.scan_runs[run_id]
        stale_keys = [key for key in self.scan_results if key[0] == run_id]
        for key in stale_keys:
            del self.scan_results[key]
        return True

    def save_scan_result(
        self,
        run_id: str,
        ordinal: int,
        result: dict[str, Any],
    ) -> None:
        summarized, patterns, payload = normalize_scan_result_row(result)
        self.scan_results[(run_id, int(ordinal))] = {
            "run_id": run_id,
            "ordinal": int(ordinal),
            "code": str(summarized.get("code", "")),
            "kind": str(summarized.get("kind", "")),
            "name": str(summarized.get("name") or summarized.get("code") or ""),
            "category": str(summarized.get("category", "unclassified")),
            "action": str(summarized.get("action", "INSUFFICIENT_DATA")),
            "patterns": copy.deepcopy(patterns),
            "payload": copy.deepcopy(payload),
        }

    def rank_saved_scan_results(
        self,
        run_id: str,
        ordinals: Sequence[int],
    ) -> None:
        old_rows = {
            ordinal: self.scan_results.pop((run_id, ordinal))
            for (_, ordinal) in list(self.scan_results.keys())
            if _ == run_id
        }
        for rank, original in enumerate(ordinals):
            if original in old_rows:
                row = old_rows.pop(original)
                row["ordinal"] = rank
                self.scan_results[(run_id, rank)] = row
        for remaining_ordinal, row in old_rows.items():
            self.scan_results[(run_id, remaining_ordinal)] = row

    def scan_result_count(self, run_id: str) -> int:
        return sum(1 for (rid, _) in self.scan_results if rid == run_id)

    def update_scan_result_names(
        self,
        names: Mapping[str, Mapping[str, str]],
    ) -> int:
        changed = 0
        for row in self.scan_results.values():
            mapped = names.get(str(row["kind"]), {}).get(str(row["code"]))
            if mapped and row["name"] != mapped:
                row["name"] = mapped
                changed += 1
        return changed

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
            "rank": "ordinal",
            "code": "code",
            "name": "name",
            "category": "category",
            "action": "action",
        }
        if (
            (sort_by not in order_columns and sort_by not in QUALITY_SORT_KEYS)
            or sort_order not in ("asc", "desc")
        ):
            raise ValueError("invalid scan result sort")
        patterns_filter = set(dict.fromkeys(pattern_types or []))
        periods_filter = set(dict.fromkeys(timeframes or []))
        labels_filter = set(dict.fromkeys(watch_label_kinds or []))
        quality_active = has_active_quality_filters(quality_filters)
        require_decision = bool(action in LINKED_ACTION_TYPES) and bool(
            patterns_filter or periods_filter or quality_active
        )
        search_lower = search.lower() if search else None

        filtered: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
        for (rid, _), row in self.scan_results.items():
            if rid != run_id:
                continue
            if search_lower and (
                search_lower not in row["code"].lower()
                and search_lower not in row["name"].lower()
            ):
                continue
            if category and row["category"] != category:
                continue
            if action and row["action"] != action:
                continue
            if kind and row["kind"] != kind:
                continue
            matched_patterns = filter_matching_patterns(
                row["patterns"],
                patterns_filter=patterns_filter,
                periods_filter=periods_filter,
                require_decision=require_decision,
                quality_active=quality_active,
                quality_filters=quality_filters,
            )
            if (patterns_filter or periods_filter or quality_active) and not matched_patterns:
                continue
            if labels_filter:
                if row["action"] != "WATCH":
                    continue
                matched_watch = False
                for raw_watch in as_any_list(row["payload"].get("watch")) or []:
                    watch_item = as_str_dict(raw_watch)
                    if watch_item is None:
                        continue
                    if (
                        patterns_filter
                        and watch_item.get("pattern_type") not in patterns_filter
                    ):
                        continue
                    if periods_filter and watch_item.get("timeframe") not in periods_filter:
                        continue
                    if watch_item_label_kinds(watch_item) & labels_filter:
                        matched_watch = True
                        break
                if not matched_watch:
                    continue
            filtered.append((row, matched_patterns))

        if sort_by in QUALITY_SORT_KEYS:
            filtered.sort(
                key=lambda item: quality_sort_key(
                    item[1] or item[0]["patterns"],
                    sort_by,
                    sort_order,
                    int(item[0]["ordinal"]),
                )
            )
        else:
            sort_col = order_columns[sort_by]
            reverse = sort_order == "desc"
            filtered.sort(key=lambda item: item[0]["ordinal"])
            filtered.sort(key=lambda item: item[0][sort_col], reverse=reverse)

        total = len(filtered)
        sliced = filtered[int(offset) : int(offset) + int(limit)]
        results: list[dict[str, Any]] = []
        for row, _ in sliced:
            payload = copy.deepcopy(row["payload"])
            payload.update(
                {
                    "code": row["code"],
                    "kind": row["kind"],
                    "name": row["name"],
                    "category": row["category"],
                    "action": row["action"],
                    "patterns": copy.deepcopy(row["patterns"]),
                }
            )
            results.append(payload)
        return results, total

    def interrupt_active_scan_runs(self) -> int:
        count = 0
        now_bj = beijing_now_str()
        msg = "服务重启时任务仍在运行，未自动续跑"
        for run_id, run in self.scan_runs.items():
            if run["status"] in ("queued", "running"):
                run["status"] = "interrupted"
                run["error"] = msg
                run["updated_at"] = now_bj
                count += 1
                job = self.jobs.get(run_id)
                if job is not None:
                    job["status"] = "interrupted"
                    job["payload"]["status"] = "interrupted"
                    job["payload"]["error"] = msg
        return count

    def compact_completed_scan_job(self, run_id: str) -> bool:
        run = self.scan_runs.get(run_id)
        job = self.jobs.get(run_id)
        if run is None or job is None or run["status"] not in ("completed", "partial_failed"):
            return False
        result_count = self.scan_result_count(run_id)
        if result_count != int(run["scanned"]):
            return False
        results = as_any_list(job["payload"].get("results"))
        if results is None or len(results) != result_count:
            return False
        compact = {
            "job_type": "scan",
            "status": run["status"],
            "progress": run["progress"],
            "scanned": run["scanned"],
            "total": run["total"],
            "result_count": result_count,
            "rule_version": run["rule_version"],
            "versions": run["params"].get("versions"),
            "inventory": copy.deepcopy(run["inventory"]),
            "error": run["error"],
        }
        job["status"] = run["status"]
        job["payload"] = compact
        return True

    def import_legacy_scan_jobs(self) -> int:
        migration_id = "legacy_scan_jobs_v1"
        if migration_id in self.migration_runs:
            return 0
        imported = 0
        ordered_jobs = sorted(
            self.jobs.values(),
            key=lambda j: (j["created_at"], j["job_id"]),
        )
        for job in ordered_jobs:
            job_id = job["job_id"]
            if job_id in self.scan_runs:
                continue
            payload = job["payload"]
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
            scanned = max(0, int(payload.get("scanned") or 0))
            total = max(0, int(payload.get("total") or 0))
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

            status = str(payload.get("status", job["status"]))
            error_count = inventory.get("failed_count")
            if status == "completed" and failure_count_known and error_count:
                status = "failed" if total and error_count >= total else "partial_failed"
            progress = payload.get("progress")
            if not isinstance(progress, (int, float)):
                progress = 1.0 if status in ("completed", "failed", "partial_failed") else 0.0

            self.scan_runs[job_id] = {
                "run_id": job_id,
                "status": status,
                "params": copy.deepcopy(params),
                "progress": float(progress),
                "scanned": scanned,
                "total": total,
                "inventory": inventory,
                "rule_version": payload.get("rule_version"),
                "app_version": payload.get("app_version"),
                "error": payload.get("error"),
                "created_at": job["created_at"],
                "updated_at": job["created_at"],
            }
            for ordinal, result in results:
                self.save_scan_result(job_id, ordinal, result)
            imported += 1

        self.migration_runs[migration_id] = beijing_now_str()
        return imported

    def save_job(
        self,
        job_id: str,
        payload: dict[str, Any],
        *,
        status: str | None = None,
    ) -> None:
        resolved_status = status if status is not None else str(payload.get("status", "unknown"))
        existing = self.jobs.get(job_id)
        created_at = existing["created_at"] if existing is not None else beijing_now_str()
        self.jobs[job_id] = {
            "job_id": job_id,
            "status": resolved_status,
            "payload": copy.deepcopy(payload),
            "created_at": created_at,
        }

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        job = self.jobs.get(job_id)
        if job is None:
            return None
        return copy.deepcopy(job["payload"])

    def list_jobs(
        self,
        *,
        job_type: str | None = None,
        statuses: Sequence[str] | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        status_filter = set(statuses) if statuses is not None else None
        matched: list[dict[str, Any]] = []
        for job in self.jobs.values():
            if status_filter is not None and job["status"] not in status_filter:
                continue
            if job_type is not None and job["payload"].get("job_type") != job_type:
                continue
            matched.append(copy.deepcopy(job))
        matched.sort(key=lambda j: (j["created_at"], j["job_id"]), reverse=True)
        total = len(matched)
        return matched[int(offset) : int(offset) + int(limit)], total

    def save_backtest(
        self,
        backtest_id: str,
        payload: dict[str, Any],
    ) -> None:
        existing = self.backtests.get(backtest_id)
        created_at = existing["created_at"] if existing is not None else beijing_now_str()
        self.backtests[backtest_id] = {
            "backtest_id": backtest_id,
            "payload": copy.deepcopy(payload),
            "created_at": created_at,
        }

    def get_backtest(self, backtest_id: str) -> dict[str, Any] | None:
        row = self.backtests.get(backtest_id)
        if row is None:
            return None
        return copy.deepcopy(row["payload"])

    def query_neckline_1d_candidates(self, run_id: str) -> list[dict[str, Any]]:
        matched: list[tuple[int, dict[str, Any]]] = []
        for (rid, ordinal), row in self.scan_results.items():
            if rid != run_id:
                continue
            action = str(row.get("action") or "")
            raw_patterns = as_any_list(row.get("patterns")) or []
            patterns: list[dict[str, Any]] = [
                p for item in raw_patterns if (p := as_str_dict(item)) is not None
            ]
            payload: dict[str, Any] = as_str_dict(row.get("payload")) or {}
            is_match = False
            if action == "CONSIDER_BUY":
                plan: dict[str, Any] = as_str_dict(payload.get("selected_plan")) or {}
                if plan.get("timeframe") == "1d":
                    is_match = any(
                        p.get("pattern_type") == "pure_neckline_bottom"
                        and p.get("timeframe") == "1d"
                        and p.get("decision_pattern") is True
                        for p in patterns
                    )
            elif action == "WATCH":
                raw_watch = as_any_list(payload.get("watch")) or []
                watch_items: list[dict[str, Any]] = [
                    w for item in raw_watch if (w := as_str_dict(item)) is not None
                ]
                is_match = any(
                    w.get("pattern_type") == "pure_neckline_bottom"
                    and w.get("timeframe") == "1d"
                    for w in watch_items
                )
            if is_match:
                item: dict[str, Any] = copy.deepcopy(payload)
                item.setdefault("code", row.get("code"))
                item.setdefault("kind", row.get("kind"))
                item.setdefault("name", row.get("name"))
                item.setdefault("category", row.get("category"))
                item.setdefault("action", action)
                item["patterns"] = copy.deepcopy(patterns)
                item["rank"] = ordinal + 1
                matched.append((ordinal, item))
        matched.sort(key=lambda pair: pair[0])
        return [item for _, item in matched]

    def save_neckline_snapshots(
        self,
        run_id: str,
        snapshots: Sequence[Mapping[str, Any]],
    ) -> None:
        now_bj = beijing_now_str()
        for snap in snapshots:
            code = str(snap["code"])
            key = (run_id, code)
            if key in self.neckline_snapshots:
                continue
            stored = copy.deepcopy(dict(snap))
            stored["run_id"] = run_id
            stored["code"] = code
            stored.setdefault("created_at", now_bj)
            self.neckline_snapshots[key] = stored

    def list_neckline_snapshots(
        self,
        run_id: str,
        *,
        mode: str | None = None,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for (rid, _), snap in self.neckline_snapshots.items():
            if rid != run_id:
                continue
            if mode is not None and snap.get("mode") != mode:
                continue
            rows.append(copy.deepcopy(snap))
        rows.sort(key=lambda s: str(s.get("code", "")))
        return rows

    def get_neckline_snapshot(self, run_id: str, code: str) -> dict[str, Any] | None:
        snap = self.neckline_snapshots.get((run_id, str(code)))
        return copy.deepcopy(snap) if snap is not None else None

    def list_alert_pool_entries(
        self,
        *,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for entry in self.alert_pool_entries.values():
            if status is not None and entry.get("status") != status:
                continue
            rows.append(copy.deepcopy(entry))
        rows.sort(key=lambda e: str(e.get("code", "")))
        return rows

    def get_alert_pool_entry(self, code: str) -> dict[str, Any] | None:
        entry = self.alert_pool_entries.get(str(code))
        return copy.deepcopy(entry) if entry is not None else None

    def upsert_alert_pool_entry(self, entry: Mapping[str, Any]) -> dict[str, Any]:
        code = str(entry["code"])
        now_bj = beijing_now_str()
        existing = self.alert_pool_entries.get(code)
        stored = copy.deepcopy(dict(entry))
        stored["code"] = code
        stored.setdefault("enrolled_at", existing["enrolled_at"] if existing else now_bj)
        stored["updated_at"] = now_bj
        self.alert_pool_entries[code] = stored
        return copy.deepcopy(stored)

    def mark_alert_pool_removed(self, code: str, *, reason: str) -> bool:
        entry = self.alert_pool_entries.get(str(code))
        if entry is None:
            return False
        entry["status"] = "removed"
        entry["sync_status"] = "removed"
        entry["removal_reason"] = reason
        entry["updated_at"] = beijing_now_str()
        return True

    def get_alert_pool_config(self, config_key: str) -> dict[str, Any] | None:
        cfg = self.alert_pool_configs.get(config_key)
        return copy.deepcopy(cfg) if cfg is not None else None

    def save_alert_pool_config(
        self,
        config_key: str,
        config: Mapping[str, Any],
    ) -> None:
        self.alert_pool_configs[config_key] = copy.deepcopy(dict(config))

    def get_feishu_delivery_state(self, state_key: str) -> dict[str, Any] | None:
        st = self.feishu_delivery_states.get(state_key)
        return copy.deepcopy(st) if st is not None else None

    def save_feishu_delivery_state(
        self,
        state_key: str,
        *,
        main_message_id: str | None = None,
        last_run_id: str | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> None:
        self.feishu_delivery_states[state_key] = {
            "state_key": state_key,
            "main_message_id": main_message_id,
            "last_run_id": last_run_id,
            "last_updated_at": beijing_now_str(),
            "meta": copy.deepcopy(dict(meta or {})),
        }

    def has_alert_dedup(
        self,
        signal_key: str,
        trading_date: str,
        alert_kind: str,
    ) -> bool:
        return (str(signal_key), str(trading_date), str(alert_kind)) in self.alert_dedup_ledger

    def record_alert_dedup(
        self,
        signal_key: str,
        trading_date: str,
        alert_kind: str,
        *,
        message_id: str | None = None,
    ) -> bool:
        key = (str(signal_key), str(trading_date), str(alert_kind))
        if key in self.alert_dedup_ledger:
            return False
        self.alert_dedup_ledger[key] = {
            "signal_key": key[0],
            "trading_date": key[1],
            "alert_kind": key[2],
            "message_id": message_id,
            "created_at": beijing_now_str(),
        }
        return True

    def record_callback_event_if_new(
        self,
        event_id: str,
        action_kind: str,
        operator_id: str | None,
        result: Mapping[str, Any],
    ) -> bool:
        eid = str(event_id)
        if eid in self.feishu_callback_events:
            return False
        self.feishu_callback_events[eid] = {
            "event_id": eid,
            "action_kind": str(action_kind),
            "operator_id": operator_id,
            "processed_at": beijing_now_str(),
            "result": copy.deepcopy(dict(result)),
        }
        return True
