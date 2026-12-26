"""PostgreSQL integration tests targeting CAISEN_TEST_DATABASE_URL / caisen_test."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text

from caisen import api, store
from caisen.storage import (
    LifecycleEventConflict,
    PostgresStorageRepository,
    clear_repository_cache,
    normalize_postgres_url,
    use_repository,
)

DEFAULT_TEST_DATABASE_URL = "postgresql+psycopg://localhost:5432/caisen_test"
REPO_ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.xdist_group("postgres")


def _test_database_url() -> str:
    return normalize_postgres_url(
        os.environ.get("CAISEN_TEST_DATABASE_URL") or DEFAULT_TEST_DATABASE_URL
    )


@pytest.fixture(scope="module")
def pg_engine():
    url = _test_database_url()
    engine = create_engine(url, pool_pre_ping=True, future=True)
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        engine.dispose()
        raise RuntimeError(
            f"PostgreSQL test database is unreachable at {url!r}. "
            "Ensure PostgreSQL 17 is running and initialize the test database "
            "(e.g. `createdb caisen_test`)."
        ) from exc

    alembic_cfg = Config(str(REPO_ROOT / "alembic.ini"))
    alembic_cfg.set_main_option("sqlalchemy.url", url)
    alembic_cfg.attributes["skip_logging_config"] = True
    command.upgrade(alembic_cfg, "head")

    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture()
def pg_repo(pg_engine, monkeypatch):
    url = _test_database_url()
    monkeypatch.setenv("CAISEN_DATABASE_URL", url)
    clear_repository_cache()
    with pg_engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE TABLE "
                "pattern_lifecycle_event_aliases, "
                "pattern_lifecycle_events, "
                "pattern_snapshots, "
                "patterns, "
                "scan_results, "
                "scan_runs, "
                "jobs, "
                "backtests, "
                "migration_runs "
                "RESTART IDENTITY CASCADE"
            )
        )
    repo = PostgresStorageRepository(url, engine=pg_engine)
    try:
        with use_repository(repo):
            yield repo
    finally:
        clear_repository_cache()
        with pg_engine.begin() as conn:
            conn.execute(
                text(
                    "TRUNCATE TABLE "
                    "pattern_lifecycle_event_aliases, "
                    "pattern_lifecycle_events, "
                    "pattern_snapshots, "
                    "patterns, "
                    "scan_results, "
                    "scan_runs, "
                    "jobs, "
                    "backtests, "
                    "migration_runs "
                    "RESTART IDENTITY CASCADE"
                )
            )


def test_postgres_patterns_lifecycle_and_conflict(pg_repo: PostgresStorageRepository) -> None:
    pattern = {
        "pattern_id": "stock:W:pg-1",
        "code": "600000",
        "kind": "stock",
        "timeframe": "1d",
        "data_version": "pg-snap-1",
        "rule_version": "r1",
        "source_rule_version": "s1",
        "state": "confirmed",
        "evidence": [
            {
                "code": "joint_lifecycle",
                "value": {
                    "schema_version": "1.0",
                    "instance_id": "pg-inst-1",
                    "boundary_version_id": "pg-bv-1",
                    "events": [
                        {
                            "sequence": 1,
                            "instance_id": "pg-inst-1",
                            "boundary_version_id": "pg-bv-1",
                            "kind": "paired",
                            "date": "2026-01-02",
                        }
                    ],
                },
            }
        ],
    }
    store.save_pattern(pattern, analysis_batch_id="pg-batch-1")
    alias_pattern = dict(pattern, pattern_id="stock:W:pg-alias")
    store.save_pattern(alias_pattern, analysis_batch_id="pg-batch-1")

    loaded = store.get_pattern("stock:W:pg-1")
    assert loaded is not None
    assert loaded["state"] == "confirmed"

    events = store.get_lifecycle_events(analysis_batch_id="pg-batch-1")
    assert len(events) == 1
    assert events[0]["kind"] == "paired"

    aliases = store.get_lifecycle_event_aliases(analysis_batch_id="pg-batch-1")
    assert {row["pattern_id"] for row in aliases} == {"stock:W:pg-1", "stock:W:pg-alias"}

    mutated = {
        **pattern,
        "pattern_id": "stock:W:pg-mutated",
        "evidence": [
            {
                "code": "joint_lifecycle",
                "value": {
                    "schema_version": "1.0",
                    "instance_id": "pg-inst-1",
                    "boundary_version_id": "pg-bv-1",
                    "events": [
                        {
                            "sequence": 1,
                            "instance_id": "pg-inst-1",
                            "boundary_version_id": "pg-bv-1",
                            "kind": "invalidated",
                            "date": "2026-01-02",
                        }
                    ],
                },
            }
        ],
    }
    with pytest.raises(LifecycleEventConflict):
        store.save_pattern(mutated, analysis_batch_id="pg-batch-1")


def test_postgres_scan_runs_jsonb_queries_and_api_end_to_end(
    pg_repo: PostgresStorageRepository,
) -> None:
    store.create_scan_run("pg-scan-1", {"kinds": ["stock", "etf"]}, total=2, rule_version="v1")
    store.save_scan_result(
        "pg-scan-1",
        0,
        {
            "code": "000001",
            "kind": "stock",
            "name": "PingAn",
            "category": "bank",
            "action": "BUY",
            "patterns": [{"pattern_type": "w_bottom", "timeframe": "1d"}],
        },
    )
    store.save_scan_result(
        "pg-scan-1",
        1,
        {
            "code": "510300",
            "kind": "etf",
            "name": "HS300",
            "category": "index",
            "action": "WATCH",
            "patterns": [{"pattern_type": "bull_flag", "timeframe": "1w"}],
        },
    )
    store.update_scan_run("pg-scan-1", status="completed", progress=1.0, scanned=2)
    store.save_job(
        "pg-bt-1",
        {
            "job_id": "pg-bt-1",
            "job_type": "daily_backtest",
            "status": "completed",
            "progress": 1.0,
            "completed": 1,
            "total": 1,
            "params": {"universe": "pg"},
            "summary": {"trades": 5},
        },
    )

    items, total = store.query_scan_results(
        "pg-scan-1",
        pattern_types=["bull_flag"],
        timeframes=["1w"],
    )
    assert total == 1
    assert items[0]["code"] == "510300"

    store.rank_saved_scan_results("pg-scan-1", [1, 0])
    ranked, _ = store.query_scan_results("pg-scan-1", sort_by="rank", sort_order="asc")
    assert [row["code"] for row in ranked] == ["510300", "000001"]

    resp = api.scan_results("pg-scan-1", pattern_types="w_bottom", timeframes="1d")
    assert resp["total"] == 1
    assert resp["items"][0]["code"] == "000001"

    store.save_scan_result(
        "pg-scan-1",
        2,
        {
            "code": "000002",
            "kind": "stock",
            "name": "Label Row",
            "action": "WATCH",
            "patterns": [{"pattern_type": "pure_neckline_bottom", "timeframe": "1d"}],
            "watch": [{
                "pattern_id": "p-label",
                "pattern_type": "pure_neckline_bottom",
                "labels": [{"label_kind": "pullback_to_neckline"}],
            }],
        },
    )
    store.save_scan_result(
        "pg-scan-1",
        3,
        {
            "code": "000003",
            "kind": "stock",
            "name": "Fallback Row",
            "action": "WATCH",
            "patterns": [{"pattern_type": "support_spring", "timeframe": "1d"}],
            "watch": [{"pattern_id": "p-fallback", "pattern_type": "support_spring"}],
        },
    )
    store.save_scan_result(
        "pg-scan-1",
        4,
        {
            "code": "000004",
            "kind": "stock",
            "name": "Invalid Label Fallback Row",
            "action": "WATCH",
            "patterns": [{"pattern_type": "support_spring", "timeframe": "1d"}],
            "watch": [{
                "pattern_id": "p-invalid-label",
                "pattern_type": "support_spring",
                "labels": [{}],
            }],
        },
    )
    labeled, labeled_total = store.query_scan_results(
        "pg-scan-1",
        watch_label_kinds=["pullback_to_neckline"],
    )
    assert labeled_total == 1
    assert labeled[0]["code"] == "000002"
    fallback_rows, fallback_total = store.query_scan_results(
        "pg-scan-1",
        watch_label_kinds=["pending_breakout_confirmation", "below_boundary_proximity"],
    )
    assert fallback_total == 2
    assert [row["code"] for row in fallback_rows] == ["000003", "000004"]
    label_resp = api.scan_results(
        "pg-scan-1",
        watch_label_kinds="pullback_to_neckline,pending_breakout_confirmation",
    )
    assert label_resp["total"] == 3
    assert {row["code"] for row in label_resp["items"]} == {"000002", "000003", "000004"}

    bt_resp = api.list_daily_backtests(page=1)
    assert bt_resp["items"][0]["job_id"] == "pg-bt-1"


def test_postgres_watch_label_filter_matches_the_same_scoped_watch_entry(
    pg_repo: PostgresStorageRepository,
) -> None:
    store.create_scan_run("pg-scope", {"kinds": ["stock"]}, total=2, rule_version="v1")
    store.save_scan_result(
        "pg-scope",
        0,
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
    )
    store.save_scan_result(
        "pg-scope",
        1,
        {
            "code": "000002",
            "kind": "stock",
            "action": "WATCH",
            "patterns": [{"pattern_type": "pure_neckline_bottom", "timeframe": "1w"}],
            "watch": [{
                "pattern_type": "pure_neckline_bottom",
                "timeframe": "1w",
                "labels": [{"label_kind": "pending_breakout_confirmation"}],
            }],
        },
    )
    rows, total = store.query_scan_results(
        "pg-scope",
        pattern_types=["pure_neckline_bottom"],
        watch_label_kinds=["pending_breakout_confirmation"],
    )
    assert total == 1
    assert [row["code"] for row in rows] == ["000002"]

    spring_rows, spring_total = store.query_scan_results(
        "pg-scope",
        pattern_types=["support_spring"],
        watch_label_kinds=["pending_breakout_confirmation"],
    )
    assert spring_total == 1
    assert [row["code"] for row in spring_rows] == ["000001"]


def test_postgres_update_scan_result_names_enables_name_search(
    pg_repo: PostgresStorageRepository,
) -> None:
    store.create_scan_run("pg-names", {}, total=2)
    store.save_scan_result(
        "pg-names",
        0,
        {"code": "000001", "kind": "stock", "name": "1", "action": "WAIT", "patterns": []},
    )
    store.save_scan_result(
        "pg-names",
        1,
        {"code": "510300", "kind": "etf", "name": "510300", "action": "WAIT", "patterns": []},
    )

    changed = store.update_scan_result_names(
        {"stock": {"000001": "平安银行"}, "etf": {"510300": "沪深300ETF"}}
    )

    assert changed == 2
    rows, total = store.query_scan_results("pg-names", search="平安银行")
    assert total == 1
    assert rows[0]["name"] == "平安银行"
