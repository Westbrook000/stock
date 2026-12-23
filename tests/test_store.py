"""Contract tests for caisen.store routing through StorageRepository."""

from __future__ import annotations

from typing import Any

import pytest

from caisen import store
from caisen.pattern_engine.session import DailyRecognitionSession
from caisen.pattern_engine.structure_boundary import attach_joint_lifecycle
from caisen.schemas import Pattern, Pivot
from caisen.storage import InMemoryStorageRepository, use_repository
from caisen.store import get_pattern, save_pattern, save_patterns


def _lifecycle_pattern(data_version: str = "bars-v1", event_kind: str = "paired") -> dict[str, Any]:
    return {
        "pattern_id": "stock:W:one",
        "code": "000008",
        "kind": "stock",
        "timeframe": "1d",
        "pattern_type": "w_bottom",
        "data_version": data_version,
        "rule_version": "pattern-v1",
        "source_rule_version": "source-v1",
        "state": "forming",
        "evidence": [
            {
                "code": "joint_lifecycle",
                "value": {
                    "schema_version": "joint-pattern-instance-v2",
                    "instance_id": "instance-1",
                    "boundary_version_id": "boundary-1",
                    "recognition_context": {"experiment_id": "g1-v1"},
                    "events": [
                        {
                            "instance_id": "instance-1",
                            "boundary_version_id": "boundary-1",
                            "sequence": 1,
                            "date": "2024-01-10",
                            "kind": event_kind,
                            "reason": "fixture",
                        },
                        {
                            "instance_id": "instance-1",
                            "boundary_version_id": "boundary-1",
                            "sequence": 2,
                            "date": "2024-05-10",
                            "kind": "invalidated",
                            "reason": "close_below_instance_boundary",
                        },
                    ],
                },
            }
        ],
    }


def test_lifecycle_events_are_idempotent_and_isolated_by_data_version() -> None:
    assert callable(getattr(store, "get_lifecycle_events", None))
    repo = InMemoryStorageRepository()
    with use_repository(repo):
        first = _lifecycle_pattern("bars-v1")
        second = _lifecycle_pattern("bars-v2")
        save_pattern(first)
        save_pattern(first)
        save_pattern(second)
        s1 = _lifecycle_pattern("bars-v1")
        s1["evidence"][0]["value"]["recognition_context"] = {"experiment_id": "s1-v1"}
        save_pattern(s1)

        v1 = store.get_lifecycle_events(instance_id="instance-1", data_version="bars-v1")
        v2 = store.get_lifecycle_events(instance_id="instance-1", data_version="bars-v2")

        g1_batch = next(
            item["analysis_batch_id"]
            for item in v1
            if item["recognition_context"] == {"experiment_id": "g1-v1"}
        )
        s1_batch = next(
            item["analysis_batch_id"]
            for item in v1
            if item["recognition_context"] == {"experiment_id": "s1-v1"}
        )
        g1_v1 = store.get_lifecycle_events(analysis_batch_id=g1_batch)
        assert [item["sequence"] for item in g1_v1] == [1, 2]
        assert [item["kind"] for item in g1_v1] == ["paired", "invalidated"]
        assert g1_batch != s1_batch
        assert g1_v1[0]["instance_id"] == v1[0]["instance_id"]
        assert len(v2) == 2
        assert g1_batch != v2[0]["analysis_batch_id"]
        assert g1_v1[1]["payload"]["reason"] == "close_below_instance_boundary"

        assert len(repo.pattern_snapshots) == 2
        assert len(repo.lifecycle_events) == 6
        saved_snapshot = repo.pattern_snapshots[("stock:W:one", "bars-v1")]["payload"]
        saved_context = next(
            item["value"]
            for item in saved_snapshot["evidence"]
            if item["code"] == "joint_lifecycle"
        )["recognition_context"]
        assert saved_context == {"experiment_id": "g1-v1"}


def test_lifecycle_event_conflict_rejects_rewrite_atomically() -> None:
    assert hasattr(store, "LifecycleEventConflict")
    repo = InMemoryStorageRepository()
    with use_repository(repo):
        original = _lifecycle_pattern()
        save_pattern(original, recognition_context={"experiment_id": "g1-v1"})
        changed = _lifecycle_pattern(event_kind="weak_crossing")
        changed["state"] = "confirmed"

        with pytest.raises(store.LifecycleEventConflict):
            save_pattern(changed, recognition_context={"experiment_id": "g1-v1"})

        loaded = get_pattern("stock:W:one")
        assert loaded is not None and loaded.get("state") == "forming"
        saved = store.get_lifecycle_events(instance_id="instance-1", data_version="bars-v1")
        assert [item["kind"] for item in saved] == ["paired", "invalidated"]
        assert len(repo.pattern_snapshots) == 1


def test_legacy_or_unknown_patterns_do_not_create_invented_lifecycle_events() -> None:
    assert callable(getattr(store, "get_lifecycle_events", None))
    repo = InMemoryStorageRepository()
    with use_repository(repo):
        save_pattern(
            {
                "pattern_id": "legacy",
                "data_version": "unknown",
                "evidence": [
                    {
                        "code": "joint_lifecycle",
                        "value": {
                            "schema_version": "joint-pattern-instance-v2",
                            "instance_id": "missing-schema",
                            "boundary_version_id": "boundary",
                            "events": [{"kind": "confirmed"}],
                        },
                    }
                ],
            }
        )
        save_pattern(
            {
                "pattern_id": "legacy-schema",
                "data_version": "bars-v1",
                "evidence": [
                    {
                        "code": "joint_lifecycle",
                        "value": {
                            "instance_id": "old-instance",
                            "boundary_version_id": "old-boundary",
                            "events": [{"kind": "confirmed"}],
                        },
                    }
                ],
            }
        )
        save_pattern({"pattern_id": "no-lifecycle", "data_version": "bars-v1"})
        assert store.get_lifecycle_events() == []


def test_lifecycle_rows_must_already_be_in_event_sequence_order() -> None:
    assert callable(getattr(store, "get_lifecycle_events", None))
    repo = InMemoryStorageRepository()
    with use_repository(repo):
        pattern = _lifecycle_pattern()
        lifecycle = pattern["evidence"][0]["value"]
        lifecycle["events"].reverse()
        with pytest.raises(ValueError):
            save_pattern(pattern, recognition_context={"experiment_id": "g1-v1"})
        assert store.get_lifecycle_events() == []
        assert len(repo.pattern_snapshots) == 0


def test_batch_conflict_is_rejected_before_any_pattern_write() -> None:
    repo = InMemoryStorageRepository()
    with use_repository(repo):
        first = _lifecycle_pattern("bars-v1")
        second = _lifecycle_pattern("bars-v2")
        second["pattern_id"] = "stock:W:two"
        with pytest.raises(store.LifecycleEventConflict):
            save_patterns([first, second], analysis_batch_id="same-batch")
        assert len(repo.pattern_snapshots) == 0
        assert len(repo.patterns) == 0
        assert len(repo.lifecycle_events) == 0


def test_same_instance_source_pattern_ids_are_append_only_aliases() -> None:
    assert callable(getattr(store, "get_lifecycle_event_aliases", None))
    repo = InMemoryStorageRepository()
    with use_repository(repo):
        first = _lifecycle_pattern()
        second = _lifecycle_pattern()
        second["pattern_id"] = "stock:W:alternate-source-id"
        save_patterns([first, second], analysis_batch_id="same-instance-batch")

        events = store.get_lifecycle_events(analysis_batch_id="same-instance-batch")
        aliases = store.get_lifecycle_event_aliases(
            analysis_batch_id="same-instance-batch",
            instance_id="instance-1",
        )
        assert [event["pattern_id"] for event in events] == ["stock:W:one", "stock:W:one"]
        assert {row["pattern_id"] for row in aliases} == {
            "stock:W:one",
            "stock:W:alternate-source-id",
        }
        assert len(aliases) == 4

        changed = _lifecycle_pattern()
        changed["pattern_id"] = "stock:W:third-alias"
        changed["evidence"][0]["value"]["events"][1]["reason"] = "changed_history"
        with pytest.raises(store.LifecycleEventConflict):
            save_pattern(changed, analysis_batch_id="same-instance-batch")
        aliases_after_conflict = store.get_lifecycle_event_aliases(
            analysis_batch_id="same-instance-batch",
            instance_id="instance-1",
        )
        assert {row["pattern_id"] for row in aliases_after_conflict} == {
            "stock:W:one",
            "stock:W:alternate-source-id",
        }


def test_session_prefix_future_prefix_and_terminal_lifecycle_are_append_only() -> None:
    repo = InMemoryStorageRepository()
    with use_repository(repo):
        session = DailyRecognitionSession(
            "FIXTURE",
            "stock",
            tick_size=0.01,
            provenance={"data_version": "prefix-freeze-1"},
        )
        session.append_bar(
            {"date": "2025-01-01", "open": 10.6, "high": 10.8, "low": 10.4, "close": 10.6, "volume": 100}
        )
        session.append_bar(
            {"date": "2025-01-02", "open": 10.5, "high": 10.6, "low": 10.2, "close": 10.4, "volume": 100}
        )
        points = (
            Pivot(0, "2025-01-01", 10.0, "low", 0, "2025-01-01", "2ATR|5%"),
            Pivot(1, "2025-01-02", 10.1, "low", 1, "2025-01-02", "2ATR|5%"),
        )
        pattern = Pattern(
            "session-instance",
            "FIXTURE",
            "stock",
            "1d",
            "w_bottom",
            "bullish",
            "forming",
            "2025-01-01",
            None,
            key_points={
                "pivot_1_date": "2025-01-01",
                "pivot_1_kind": "low",
                "pivot_1": 10.0,
                "pivot_2_date": "2025-01-02",
                "pivot_2_kind": "low",
                "pivot_2": 10.1,
            },
            neckline={"slope": 0.0, "intercept": 10.5},
            invalidation=9.0,
            evidence=[
                {
                    "code": "main_structure",
                    "value": {
                        "role": "main",
                        "support_lower": 9.0,
                        "structure_known_at": "2025-01-02",
                        "structure_end_date": "2025-01-02",
                    },
                },
                {
                    "code": "neckline_selection",
                    "value": {
                        "line_frozen_at": "2025-01-02",
                        "effective_start_date": "2025-01-01",
                    },
                },
                {"code": "recognition_context", "value": dict(session.recognition_context)},
            ],
            data_version="prefix-freeze-1",
            last_observed_date="2025-01-02",
            rule_version="engine-v1",
            source_rule_version="source-v1",
        )
        candidate_key = ("w_bottom", "2atr_5pct", ((0, "low"), (1, "low")))
        session.active[candidate_key] = {
            "family": "w_bottom",
            "scale": "2atr_5pct",
            "sequence": points,
            "pattern": pattern,
            "structure_known_at": 1,
        }

        attach_joint_lifecycle(pattern, discovered_at="2025-01-02", discovery_kind="session_observation")
        prefix = pattern.to_dict()
        save_pattern(prefix, analysis_batch_id="prefix-run-1")
        save_pattern(prefix, analysis_batch_id="prefix-run-1")
        original_history = store.get_lifecycle_events(analysis_batch_id="prefix-run-1")
        assert [event["kind"] for event in original_history] == ["paired"]

        session.append_bar(
            {"date": "2025-01-03", "open": 7.1, "high": 7.2, "low": 6.8, "close": 7.0, "volume": 120}
        )
        terminal = session.retired_patterns[next(iter(session.retired_patterns))]
        terminal_payload = terminal.to_dict()
        save_pattern(terminal_payload, analysis_batch_id="prefix-run-1")

        final_history = store.get_lifecycle_events(analysis_batch_id="prefix-run-1")
        assert [event["sequence"] for event in final_history] == [1, 2]
        assert [event["kind"] for event in final_history] == ["paired", "invalidated"]
        assert final_history[0]["payload"] == original_history[0]["payload"]
        assert final_history[1]["data_version"] == "prefix-freeze-1"


def test_batch_saves_patterns_and_snapshots_in_one_call() -> None:
    repo = InMemoryStorageRepository()
    with use_repository(repo):
        save_patterns(
            [
                {"pattern_id": "a", "data_version": "v1", "state": "forming"},
                {"pattern_id": "b", "data_version": "v1", "state": "confirmed"},
            ]
        )
        loaded = get_pattern("a")
        assert loaded is not None and loaded["state"] == "forming"
        assert len(repo.pattern_snapshots) == 2


def test_data_versions_are_kept_as_immutable_snapshots() -> None:
    repo = InMemoryStorageRepository()
    with use_repository(repo):
        base = {"pattern_id": "abc", "data_version": "cutoff-a", "state": "confirmed"}
        save_pattern(base)
        newer = dict(base, data_version="cutoff-b", state="invalidated")
        save_pattern(newer)
        versions = sorted(key[1] for key in repo.pattern_snapshots if key[0] == "abc")
        assert versions == ["cutoff-a", "cutoff-b"]
        assert repo.pattern_snapshots[("abc", "cutoff-a")]["payload"]["state"] == "confirmed"
        loaded = get_pattern("abc")
        assert loaded is not None and loaded["state"] == "invalidated"


def test_scan_runs_and_normalized_results_persist_and_filter() -> None:
    repo = InMemoryStorageRepository()
    with use_repository(repo):
        store.create_scan_run(
            "scan-1",
            {"kinds": ["stock"], "date_to": "2026-10-01"},
            total=2,
            rule_version="rules-v1",
            app_version="app-v1",
        )
        store.save_scan_result(
            "scan-1",
            0,
            {
                "code": "000001",
                "kind": "stock",
                "name": "样本公司",
                "category": "银行",
                "action": "WAIT",
                "patterns": [{"pattern_type": "w_bottom", "timeframe": "1d"}],
                "latest_date": "2026-10-01",
            },
        )
        store.save_scan_result(
            "scan-1",
            1,
            {
                "code": "000000",
                "kind": "stock",
                "name": "次序公司",
                "category": "银行",
                "action": "CONSIDER_BUY",
                "patterns": [],
                "latest_date": "2026-10-01",
            },
        )
        store.update_scan_run(
            "scan-1",
            status="partial_failed",
            progress=1,
            scanned=2,
            inventory={"failed_count": 1},
        )

        runs, total = store.list_scan_runs(limit=50, offset=0, include_small=True)
        results, count = store.query_scan_results(
            "scan-1",
            search="样本",
            category="银行",
            action="WAIT",
            pattern_types=["w_bottom"],
            timeframes=["1d"],
            sort_by="code",
            sort_order="asc",
            limit=50,
            offset=0,
        )
        ranked, ranked_count = store.query_scan_results("scan-1")
        etfs, etf_count = store.query_scan_results("scan-1", kind="etf")

        assert total == 1
        assert runs[0]["status"] == "partial_failed"
        assert runs[0]["params"] == {"kinds": ["stock"], "date_to": "2026-10-01"}
        assert count == 1
        assert results[0]["name"] == "样本公司"
        assert results[0]["patterns"][0]["timeframe"] == "1d"
        assert ranked_count == 2 and [row["code"] for row in ranked] == ["000001", "000000"]
        assert etf_count == 0 and etfs == []

        store.create_scan_run("scan-2", {"kinds": ["etf"]}, total=1)
        store.update_scan_run("scan-2", status="running", progress=0.5, scanned=0)
        store.save_job("scan-2", {"status": "running", "progress": 0.5}, status="running")
        assert store.interrupt_active_scan_runs() == 1
        interrupted, _ = store.list_scan_runs(limit=50, offset=0, include_small=True)
        assert next(run for run in interrupted if run["run_id"] == "scan-2")["status"] == "interrupted"
        old_job = store.get_job("scan-2")
        assert old_job is not None
        assert old_job["status"] == "interrupted" and "params" not in old_job


def test_legacy_scan_jobs_import_idempotently_and_keep_missing_metadata_explicit() -> None:
    repo = InMemoryStorageRepository()
    with use_repository(repo):
        failed_results = [
            {
                "code": "000001",
                "kind": "stock",
                "name": "样本一",
                "state": "data_error",
                "action": "INSUFFICIENT_DATA",
                "reason_codes": ["file_analysis_failed"],
                "error": "fixture failure",
            },
            {
                "code": "000002",
                "kind": "etf",
                "name": "样本二",
                "state": "data_error",
                "action": "INSUFFICIENT_DATA",
                "reason_codes": ["file_analysis_failed"],
                "error": "fixture failure",
            },
        ]
        success_results = [
            {"code": "000003", "kind": "stock", "name": "成功样本", "action": "WAIT", "patterns": []}
        ]
        store.save_job(
            "legacy-all-failed",
            {
                "status": "completed",
                "progress": 1,
                "scanned": 2,
                "total": 2,
                "results": failed_results,
                "inventory": {"source": "local_csv", "failed_count": 2},
            },
            status="completed",
        )
        store.save_job(
            "legacy-missing-failure-count",
            {
                "status": "completed",
                "progress": 1,
                "scanned": 1,
                "total": 2,
                "results": success_results,
                "inventory": {"source": "local_csv"},
            },
            status="completed",
        )
        store.save_job(
            "legacy-refresh",
            {"job_type": "data_refresh", "completed": 1, "results": []},
            status="completed",
        )
        store.save_job(
            "legacy-fixed",
            {"job_type": "fixed_backtest", "results": []},
            status="completed",
        )
        store.save_job(
            "unrelated-job",
            {"results": success_results},
            status="completed",
        )
        store.save_job(
            "legacy-running",
            {
                "status": "running",
                "progress": 0.5,
                "scanned": 1,
                "total": 2,
                "results": success_results,
                "inventory": {"source": "local_csv"},
            },
            status="running",
        )

        assert store.import_legacy_scan_jobs() == 3
        assert store.import_legacy_scan_jobs() == 0
        store.save_job(
            "after-migration",
            {
                "status": "completed",
                "progress": 1,
                "scanned": 1,
                "total": 1,
                "results": success_results,
                "inventory": {"source": "local_csv"},
            },
            status="completed",
        )
        assert store.import_legacy_scan_jobs() == 0

        runs, total = store.list_scan_runs(limit=50, offset=0, include_small=True)
        assert total == 3
        failed = next(run for run in runs if run["run_id"] == "legacy-all-failed")
        assert failed["status"] == "failed"
        assert failed["params"]["_not_recorded"] == ["scan parameters"]
        assert failed["rule_version"] is None and failed["app_version"] is None
        assert failed["inventory"]["failed_count"] == 2
        assert failed["inventory"]["failure_count_known"] is True
        old_rows, old_count = store.query_scan_results("legacy-all-failed")
        assert old_count == 2 and all(row["state"] == "data_error" for row in old_rows)
        unknown = next(run for run in runs if run["run_id"] == "legacy-missing-failure-count")
        assert unknown["inventory"]["failure_count_known"] is False
        assert store.interrupt_active_scan_runs() == 1
        interrupted, _ = store.list_scan_runs(limit=50, offset=0, include_small=True)
        assert next(run for run in interrupted if run["run_id"] == "legacy-running")["status"] == "interrupted"
        assert len(repo.jobs) == 7
        assert repo.jobs["legacy-all-failed"]["status"] == "completed"
        assert set(repo.scan_runs) == {
            "legacy-all-failed",
            "legacy-missing-failure-count",
            "legacy-running",
        }
