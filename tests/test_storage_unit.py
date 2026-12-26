"""DB-free unit tests for StorageRepository, InMemoryStorageRepository, and store/API routing."""

from __future__ import annotations

import pytest

from caisen import api, store
from caisen.storage import (
    InMemoryStorageRepository,
    LifecycleEventConflict,
    StorageRepository,
    normalize_postgres_url,
    use_repository,
)


def _sample_lifecycle_pattern(
    pattern_id: str = "stock:W:one",
    instance_id: str = "inst-1",
    reason: str = "confirmed",
) -> dict[str, object]:
    return {
        "pattern_id": pattern_id,
        "code": "600000",
        "kind": "stock",
        "timeframe": "1d",
        "data_version": "snap-v1",
        "rule_version": "rules-v1",
        "source_rule_version": "src-v1",
        "state": "confirmed",
        "evidence": [
            {
                "code": "joint_lifecycle",
                "value": {
                    "schema_version": "1.0",
                    "instance_id": instance_id,
                    "boundary_version_id": "bv-1",
                    "events": [
                        {
                            "sequence": 1,
                            "instance_id": instance_id,
                            "boundary_version_id": "bv-1",
                            "kind": "paired",
                            "date": "2026-01-05",
                        },
                        {
                            "sequence": 2,
                            "instance_id": instance_id,
                            "boundary_version_id": "bv-1",
                            "kind": reason,
                            "date": "2026-01-10",
                        },
                    ],
                },
            }
        ],
    }


def test_in_memory_repository_satisfies_protocol() -> None:
    repo = InMemoryStorageRepository()
    assert isinstance(repo, StorageRepository)


def test_normalize_postgres_url_variants() -> None:
    assert normalize_postgres_url(None) == "postgresql+psycopg://localhost:5432/caisen"
    assert (
        normalize_postgres_url("postgres://user:pw@db:5432/caisen")
        == "postgresql+psycopg://user:pw@db:5432/caisen"
    )
    assert (
        normalize_postgres_url("postgresql://localhost:5432/caisen_test")
        == "postgresql+psycopg://localhost:5432/caisen_test"
    )


def test_store_routes_patterns_and_lifecycle_through_repository() -> None:
    repo = InMemoryStorageRepository()
    with use_repository(repo):
        p1 = _sample_lifecycle_pattern("stock:W:one", "inst-1")
        p2 = _sample_lifecycle_pattern("stock:W:alias", "inst-1")
        store.save_patterns([p1, p2], analysis_batch_id="batch-1")

        loaded = store.get_pattern("stock:W:one")
        assert loaded is not None
        assert loaded["state"] == "confirmed"

        events = store.get_lifecycle_events(analysis_batch_id="batch-1")
        assert [e["sequence"] for e in events] == [1, 2]
        assert [e["kind"] for e in events] == ["paired", "confirmed"]

        aliases = store.get_lifecycle_event_aliases(
            analysis_batch_id="batch-1",
            instance_id="inst-1",
        )
        assert {a["pattern_id"] for a in aliases} == {"stock:W:one", "stock:W:alias"}
        assert len(aliases) == 4

        conflict = _sample_lifecycle_pattern("stock:W:other", "inst-1", reason="mutated")
        with pytest.raises(LifecycleEventConflict):
            store.save_pattern(conflict, analysis_batch_id="batch-1")


def test_store_routes_scans_jobs_and_backtests_through_repository() -> None:
    repo = InMemoryStorageRepository()
    with use_repository(repo):
        store.create_scan_run(
            "run-1",
            {"kinds": ["stock"], "versions": {"rule": "r1"}},
            total=2,
            rule_version="r1",
            app_version="a1",
        )
        store.save_scan_result(
            "run-1",
            0,
            {
                "code": "000001",
                "kind": "stock",
                "name": "Alpha Bank",
                "category": "bank",
                "action": "BUY",
                "patterns": [{"pattern_type": "w_bottom", "timeframe": "1d"}],
            },
        )
        store.save_scan_result(
            "run-1",
            1,
            {
                "code": "510300",
                "kind": "etf",
                "name": "CSI300 ETF",
                "category": "index",
                "action": "WATCH",
                "patterns": [{"pattern_type": "bull_flag", "timeframe": "1w"}],
            },
        )
        store.update_scan_run("run-1", status="completed", progress=1.0, scanned=2)

        assert store.scan_result_count("run-1") == 2
        run = store.get_scan_run("run-1")
        assert run is not None
        assert run["status"] == "completed"
        assert run["versions"] == {"rule": "r1"}

        items, total = store.query_scan_results(
            "run-1",
            pattern_types=["bull_flag"],
            timeframes=["1w"],
        )
        assert total == 1
        assert items[0]["code"] == "510300"

        store.rank_saved_scan_results("run-1", [1, 0])
        ranked, _ = store.query_scan_results("run-1", sort_by="rank", sort_order="asc")
        assert [r["code"] for r in ranked] == ["510300", "000001"]

        store.save_job("job-1", {"job_id": "job-1", "job_type": "daily_backtest", "status": "completed"})
        loaded_job = store.get_job("job-1")
        assert loaded_job is not None
        assert loaded_job["status"] == "completed"
        jobs, job_total = store.list_jobs(job_type="daily_backtest")
        assert job_total == 1
        assert jobs[0]["job_id"] == "job-1"

        store.save_backtest("bt-1", {"summary": {"trades": 12}})
        assert store.get_backtest("bt-1") == {"summary": {"trades": 12}}


def test_scan_results_filter_by_watch_labels_with_or_within_group_and_and_across_groups() -> None:
    repo = InMemoryStorageRepository()
    with use_repository(repo):
        store.create_scan_run("scan-labels", {}, total=6)
        rows = [
            {
                "code": "000001",
                "kind": "stock",
                "action": "WATCH",
                "patterns": [{"pattern_type": "pure_neckline_bottom", "timeframe": "1d"}],
                "watch": [{
                    "pattern_id": "p1",
                    "pattern_type": "pure_neckline_bottom",
                    "labels": [{"label_kind": "pullback_to_neckline"}],
                }],
            },
            {
                "code": "000002",
                "kind": "stock",
                "action": "WATCH",
                "patterns": [{"pattern_type": "pure_neckline_bottom", "timeframe": "1d"}],
                "watch": [{
                    "pattern_id": "p2",
                    "pattern_type": "pure_neckline_bottom",
                    "labels": [{"label_kind": "pending_breakout_confirmation"}],
                }],
            },
            {
                "code": "000003",
                "kind": "stock",
                "action": "WATCH",
                "patterns": [{"pattern_type": "support_spring", "timeframe": "1d"}],
                "watch": [{"pattern_id": "p3", "pattern_type": "support_spring"}],
            },
            {
                "code": "000004",
                "kind": "stock",
                "action": "CONSIDER_BUY",
                "patterns": [{"pattern_type": "pure_neckline_bottom", "timeframe": "1d"}],
            },
            {
                "code": "000005",
                "kind": "stock",
                "action": "WATCH",
                "patterns": [{"pattern_type": "pure_neckline_bottom", "timeframe": "1w"}],
                "watch": [{
                    "pattern_id": "p5",
                    "pattern_type": "pure_neckline_bottom",
                    "labels": [
                        {"label_kind": "pullback_to_neckline"},
                        {"label_kind": "below_boundary_proximity"},
                    ],
                }],
            },
            {
                "code": "000006",
                "kind": "stock",
                "action": "WATCH",
                "patterns": [{"pattern_type": "support_spring", "timeframe": "1d"}],
                "watch": [{
                    "pattern_id": "p6",
                    "pattern_type": "support_spring",
                    "labels": [{}],
                }],
            },
        ]
        for ordinal, row in enumerate(rows):
            store.save_scan_result("scan-labels", ordinal, row)

        by_label, total = store.query_scan_results(
            "scan-labels",
            watch_label_kinds=["pullback_to_neckline"],
        )
        assert total == 2
        assert [row["code"] for row in by_label] == ["000001", "000005"]

        combined, combined_total = store.query_scan_results(
            "scan-labels",
            watch_label_kinds=["pullback_to_neckline", "pending_breakout_confirmation"],
        )
        assert combined_total == 5
        assert [row["code"] for row in combined] == [
            "000001",
            "000002",
            "000003",
            "000005",
            "000006",
        ]

        intersected, intersected_total = store.query_scan_results(
            "scan-labels",
            watch_label_kinds=["pending_breakout_confirmation"],
            pattern_types=["pure_neckline_bottom"],
        )
        assert intersected_total == 1
        assert [row["code"] for row in intersected] == ["000002"]

        response = api.scan_results(
            "scan-labels",
            watch_label_kinds="pending_breakout_confirmation",
        )
        assert response["total"] == 3




def test_scan_results_watch_label_filter_matches_the_same_scoped_watch_entry() -> None:
    repo = InMemoryStorageRepository()
    with use_repository(repo):
        store.create_scan_run("scan-scope", {}, total=3)
        rows = [
            {
                "code": "000001",
                "kind": "stock",
                "action": "WATCH",
                "patterns": [
                    {"pattern_type": "pure_neckline_bottom", "timeframe": "1d"},
                    {"pattern_type": "support_spring", "timeframe": "1w"},
                ],
                "watch": [{
                    "pattern_type": "support_spring",
                    "timeframe": "1w",
                    "labels": [{"label_kind": "pending_breakout_confirmation"}],
                }],
            },
            {
                "code": "000002",
                "kind": "stock",
                "action": "WATCH",
                "patterns": [
                    {"pattern_type": "support_spring", "timeframe": "1d"},
                    {"pattern_type": "pure_neckline_bottom", "timeframe": "1w"},
                ],
                "watch": [
                    {
                        "pattern_type": "support_spring",
                        "timeframe": "1d",
                        "labels": [{"label_kind": "pending_breakout_confirmation"}],
                    },
                    {
                        "pattern_type": "pure_neckline_bottom",
                        "timeframe": "1w",
                        "labels": [{"label_kind": "below_boundary_proximity"}],
                    },
                ],
            },
            {
                "code": "000003",
                "kind": "stock",
                "action": "WATCH",
                "patterns": [{"pattern_type": "pure_neckline_bottom", "timeframe": "1w"}],
                "watch": [{
                    "pattern_type": "pure_neckline_bottom",
                    "timeframe": "1w",
                    "labels": [{"label_kind": "pending_breakout_confirmation"}],
                }],
            },
        ]
        for ordinal, row in enumerate(rows):
            store.save_scan_result("scan-scope", ordinal, row)

        matched, total = store.query_scan_results(
            "scan-scope",
            pattern_types=["pure_neckline_bottom"],
            watch_label_kinds=["pending_breakout_confirmation"],
        )
        assert total == 1
        assert [row["code"] for row in matched] == ["000003"]

        with_period, period_total = store.query_scan_results(
            "scan-scope",
            pattern_types=["pure_neckline_bottom"],
            timeframes=["1w"],
            watch_label_kinds=["pending_breakout_confirmation"],
        )
        assert period_total == 1
        assert [row["code"] for row in with_period] == ["000003"]

        spring, spring_total = store.query_scan_results(
            "scan-scope",
            pattern_types=["support_spring"],
            watch_label_kinds=["pending_breakout_confirmation"],
        )
        assert spring_total == 2
        assert [row["code"] for row in spring] == ["000001", "000002"]

        assert store.query_scan_results(
            "scan-scope",
            watch_label_kinds=["pending_breakout_confirmation"],
        )[1] == 3
        assert store.query_scan_results(
            "scan-scope",
            pattern_types=["pure_neckline_bottom"],
        )[1] == 3


def test_api_reads_scans_and_backtests_from_repository() -> None:
    repo = InMemoryStorageRepository()
    with use_repository(repo):
        repo.create_scan_run("scan-mem-1", {"kinds": ["stock"]}, total=1, rule_version="v1")
        repo.save_scan_result(
            "scan-mem-1",
            0,
            {
                "code": "600519",
                "kind": "stock",
                "name": "Moutai",
                "category": "liquor",
                "action": "WATCH",
                "patterns": [{"pattern_type": "support_spring", "timeframe": "1d"}],
            },
        )
        repo.update_scan_run("scan-mem-1", status="completed", progress=1.0, scanned=1)
        repo.save_job(
            "bt-mem-1",
            {
                "job_id": "bt-mem-1",
                "job_type": "daily_backtest",
                "status": "completed",
                "progress": 1.0,
                "completed": 1,
                "total": 1,
                "params": {"universe": "test"},
                "created_at": "2026-12-15 10:00:00",
                "summary": {"win_rate": 0.5},
            },
        )

        scans = api.list_scans(page=1, include_small=True)
        assert scans["items"][0]["run_id"] == "scan-mem-1"

        detail = api.scan_results("scan-mem-1")
        assert detail["items"][0]["code"] == "600519"

        bt = api.list_daily_backtests(page=1)
        assert bt["items"][0]["job_id"] == "bt-mem-1"
