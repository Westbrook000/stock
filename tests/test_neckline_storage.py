"""Tests for 1d pure_neckline_bottom exact query, snapshots, pool, config, and dedup storage."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config

from caisen.storage import (
    Base,
    InMemoryStorageRepository,
    PostgresStorageRepository,
    StorageRepository,
    normalize_postgres_url,
)

TEST_DB_URL = os.environ.get("CAISEN_TEST_DATABASE_URL") or ""
REPO_ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.xdist_group("postgres")


def _make_memory_repo() -> InMemoryStorageRepository:
    return InMemoryStorageRepository()


def _make_repos() -> list[Any]:
    repos: list[Any] = [pytest.param("memory", id="memory")]
    if TEST_DB_URL.strip():
        repos.append(pytest.param("postgres", id="postgres"))
    return repos


@pytest.fixture
def repo(request: pytest.FixtureRequest) -> Any:
    if request.param == "memory":
        yield _make_memory_repo()
        return
    url = normalize_postgres_url(TEST_DB_URL)
    alembic_cfg = Config(str(REPO_ROOT / "alembic.ini"))
    alembic_cfg.set_main_option("sqlalchemy.url", url)
    alembic_cfg.attributes["skip_logging_config"] = True
    command.upgrade(alembic_cfg, "head")
    pg = PostgresStorageRepository(url)
    Base.metadata.create_all(pg._engine)  # type: ignore[attr-defined]
    from sqlalchemy import text as sa_text
    with pg._engine.begin() as conn:  # type: ignore[attr-defined]
        conn.execute(
            sa_text(
                "TRUNCATE TABLE feishu_callback_events, alert_dedup_ledger, "
                "feishu_delivery_state, alert_pool_config, alert_pool_entries, "
                "neckline_snapshots, scan_results, scan_runs CASCADE"
            )
        )
    try:
        yield pg
    finally:
        pg.dispose()


def _seed_mixed_scan_run(store: StorageRepository, run_id: str) -> None:
    store.create_scan_run(
        run_id,
        {"pattern_types": ["pure_neckline_bottom", "triangle_bottom"], "timeframes": ["1d", "1w"]},
        total=5,
        rule_version="caisen-v17",
        app_version="0.9.0",
    )

    # 1. Valid 1d pure_neckline_bottom CONSIDER_BUY
    store.save_scan_result(
        run_id,
        0,
        {
            "summary_version": 2,
            "code": "688320",
            "kind": "stock",
            "name": "禾川科技",
            "category": "main",
            "action": "CONSIDER_BUY",
            "latest_date": "2026-12-24",
            "selected_plan": {
                "timeframe": "1d",
                "pattern_id": "688320:pure_neckline_bottom:100-200:250",
                "entry_price": 30.0,
                "stop": 27.6,
                "measured_target_price": 39.0,
                "reward_risk": 3.75,
            },
            "patterns": [
                {
                    "pattern_id": "688320:pure_neckline_bottom:100-200:250",
                    "pattern_type": "pure_neckline_bottom",
                    "timeframe": "1d",
                    "state": "confirmed",
                    "direction": "bullish",
                    "decision_pattern": True,
                    "quality": {
                        "formation_days": 446,
                        "annualized_slope": -0.08,
                        "position_ratio": 0.25,
                        "touch_count": 5,
                    },
                },
                {
                    "pattern_id": "688320:bull_flag:210-230:240",
                    "pattern_type": "bull_flag",
                    "timeframe": "1w",
                    "state": "forming",
                    "direction": "bullish",
                    "decision_pattern": False,
                },
            ],
        },
    )

    # 2. CONSIDER_BUY triggered by triangle_bottom (must be excluded even if 1d PNB exists)
    store.save_scan_result(
        run_id,
        1,
        {
            "summary_version": 2,
            "code": "600001",
            "kind": "stock",
            "name": "三角测试",
            "category": "main",
            "action": "CONSIDER_BUY",
            "latest_date": "2026-12-24",
            "selected_plan": {
                "timeframe": "1d",
                "pattern_id": "600001:triangle_bottom:100-200:250",
                "entry_price": 10.0,
                "stop": 9.2,
                "measured_target_price": 12.0,
                "reward_risk": 2.5,
            },
            "patterns": [
                {
                    "pattern_id": "600001:triangle_bottom:100-200:250",
                    "pattern_type": "triangle_bottom",
                    "timeframe": "1d",
                    "state": "confirmed",
                    "direction": "bullish",
                    "decision_pattern": True,
                },
                {
                    "pattern_id": "600001:pure_neckline_bottom:50-180:forming",
                    "pattern_type": "pure_neckline_bottom",
                    "timeframe": "1d",
                    "state": "forming",
                    "direction": "bullish",
                    "decision_pattern": False,
                },
            ],
        },
    )

    # 3. CONSIDER_BUY triggered by weekly pure_neckline_bottom (must be excluded)
    store.save_scan_result(
        run_id,
        2,
        {
            "summary_version": 2,
            "code": "600002",
            "kind": "stock",
            "name": "周线测试",
            "category": "main",
            "action": "CONSIDER_BUY",
            "latest_date": "2026-12-24",
            "selected_plan": {
                "timeframe": "1w",
                "pattern_id": "600002:pure_neckline_bottom:10-40:50",
                "entry_price": 20.0,
                "stop": 18.4,
                "measured_target_price": 25.0,
                "reward_risk": 3.1,
            },
            "patterns": [
                {
                    "pattern_id": "600002:pure_neckline_bottom:10-40:50",
                    "pattern_type": "pure_neckline_bottom",
                    "timeframe": "1w",
                    "state": "confirmed",
                    "direction": "bullish",
                    "decision_pattern": True,
                },
            ],
        },
    )

    # 4. WATCH 113-vs-112 regression case (mirrors 512120):
    # patterns_json only keeps 1d dp=False and 1w dp=True, while watch[] references a DIFFERENT 1d PNB pattern_id
    store.save_scan_result(
        run_id,
        3,
        {
            "summary_version": 2,
            "code": "512120",
            "kind": "etf",
            "name": "医药ETF华安",
            "category": "etf",
            "action": "WATCH",
            "latest_date": "2026-12-24",
            "watch": [
                {
                    "pattern_id": "512120:pure_neckline_bottom:894-1056:1100",
                    "pattern_type": "pure_neckline_bottom",
                    "timeframe": "1d",
                    "distance_atr": 0.684,
                    "boundary": 0.42,
                    "close": 0.415,
                    "labels": [
                        {
                            "label_kind": "below_boundary_proximity",
                            "required_close": 0.43,
                        }
                    ],
                },
                {
                    "pattern_id": "512120:pure_neckline_bottom:127-336:forming",
                    "pattern_type": "pure_neckline_bottom",
                    "timeframe": "1w",
                    "distance_atr": 1.2,
                    "labels": [{"label_kind": "below_boundary_proximity"}],
                },
            ],
            "patterns": [
                {
                    "pattern_id": "512120:pure_neckline_bottom:920-1056:1101",
                    "pattern_type": "pure_neckline_bottom",
                    "timeframe": "1d",
                    "state": "confirmed",
                    "direction": "bullish",
                    "decision_pattern": False,
                },
                {
                    "pattern_id": "512120:pure_neckline_bottom:127-336:forming",
                    "pattern_type": "pure_neckline_bottom",
                    "timeframe": "1w",
                    "state": "forming",
                    "direction": "bullish",
                    "decision_pattern": True,
                },
            ],
        },
    )

    # 5. Normal WATCH with 1w only (must be excluded)
    store.save_scan_result(
        run_id,
        4,
        {
            "summary_version": 2,
            "code": "600003",
            "kind": "stock",
            "name": "纯周线观察",
            "category": "main",
            "action": "WATCH",
            "latest_date": "2026-12-24",
            "watch": [
                {
                    "pattern_id": "600003:pure_neckline_bottom:10-30:forming",
                    "pattern_type": "pure_neckline_bottom",
                    "timeframe": "1w",
                    "distance_atr": 0.5,
                    "labels": [{"label_kind": "below_boundary_proximity"}],
                }
            ],
            "patterns": [
                {
                    "pattern_id": "600003:pure_neckline_bottom:10-30:forming",
                    "pattern_type": "pure_neckline_bottom",
                    "timeframe": "1w",
                    "state": "forming",
                    "direction": "bullish",
                    "decision_pattern": True,
                }
            ],
        },
    )


@pytest.mark.parametrize("repo", _make_repos(), indirect=True)
def test_query_neckline_1d_candidates_fixes_watch_undercount_and_enforces_linkage(repo: StorageRepository) -> None:
    run_id = "test_run_113_vs_112"
    _seed_mixed_scan_run(repo, run_id)

    rows = repo.query_neckline_1d_candidates(run_id)
    by_code = {str(row["code"]): row for row in rows}

    assert set(by_code.keys()) == {"688320", "512120"}
    assert by_code["688320"]["action"] == "CONSIDER_BUY"
    assert by_code["512120"]["action"] == "WATCH"
    # Verify 1w-only and triangle_bottom trigger were excluded
    assert "600001" not in by_code
    assert "600002" not in by_code
    assert "600003" not in by_code


@pytest.mark.parametrize("repo", _make_repos(), indirect=True)
def test_neckline_snapshots_pool_config_and_idempotency_crud(repo: StorageRepository) -> None:
    run_id = "snap_run_1"
    repo.create_scan_run(run_id, {"pattern_types": ["pure_neckline_bottom"]}, total=12)

    repo.save_neckline_snapshots(
        run_id,
        [
            {
                "run_id": run_id,
                "summary_version": 2,
            "code": "688320",
                "kind": "stock",
                "name": "禾川科技",
                "action": "CONSIDER_BUY",
                "mode": "confirmed_pullback",
                "pattern_id": "688320:pure_neckline_bottom:100-200:250",
                "latest_date": "2026-12-24",
                "data_lag_days": 0,
                "quality_status": "usable",
                "data_warnings": [],
                "entry_price": 30.0,
                "stop_price": 27.6,
                "structure_exit_price": 25.5,
                "measured_target_price": 39.0,
                "reward_risk": 3.75,
                "frozen_neckline_price": 29.0,
                "required_close": None,
                "pullback_upper_edge": 29.6,
                "distance_atr": None,
                "watch_labels": [],
                "quality": {"formation_days": 446, "annualized_slope": -0.08},
                "geometry": {"formation_days": 446},
            }
        ],
    )

    snap = repo.get_neckline_snapshot(run_id, "688320")
    assert snap is not None
    assert snap["entry_price"] == pytest.approx(30.0)
    assert snap["stop_price"] == pytest.approx(27.6)
    assert snap["structure_exit_price"] == pytest.approx(25.5)
    assert snap["latest_date"] == "2026-12-24"
    assert len(repo.list_neckline_snapshots(run_id)) == 1

    # Config
    assert repo.get_alert_pool_config("default") is None
    repo.save_alert_pool_config("default", {"buffer_pct": 0.005, "expire_trading_days": 10})
    assert repo.get_alert_pool_config("default") == {"buffer_pct": 0.005, "expire_trading_days": 10}

    # Pool entries
    repo.upsert_alert_pool_entry(
        {
            "summary_version": 2,
            "code": "688320",
            "kind": "stock",
            "name": "禾川科技",
            "mode": "confirmed_pullback",
            "source_run_id": run_id,
            "pattern_id": "688320:pure_neckline_bottom:100-200:250",
            "enrolled_trading_date": "2026-12-24",
            "enrolled_via": "web",
            "upper_price": None,
            "lower_price": 29.6,
            "note": "[Caisen 已确认回踩]",
            "sync_status": "synced",
            "status": "active",
            "removal_reason": None,
            "conflict_detail": None,
        }
    )
    active = repo.list_alert_pool_entries(status="active")
    assert [e["code"] for e in active] == ["688320"]
    assert repo.mark_alert_pool_removed("688320", reason="invalidated") is True
    assert repo.list_alert_pool_entries(status="active") == []
    assert repo.get_alert_pool_entry("688320")["removal_reason"] == "invalidated"  # type: ignore[index]

    # Feishu delivery state
    repo.save_feishu_delivery_state("main", main_message_id="om_123", last_run_id=run_id, meta={"pinned": True})
    st = repo.get_feishu_delivery_state("main")
    assert st is not None and st["main_message_id"] == "om_123"

    # Alert dedup
    assert repo.has_alert_dedup("688320:pnb", "2026-12-24", "recommendation") is False
    assert repo.record_alert_dedup("688320:pnb", "2026-12-24", "recommendation", message_id="om_456") is True
    assert repo.has_alert_dedup("688320:pnb", "2026-12-24", "recommendation") is True
    assert repo.record_alert_dedup("688320:pnb", "2026-12-24", "recommendation", message_id="om_789") is False

    # Callback event dedup
    assert repo.record_callback_event_if_new("evt_1", "enroll", "ou_owner", {"ok": True}) is True
    assert repo.record_callback_event_if_new("evt_1", "enroll", "ou_owner", {"ok": True}) is False
