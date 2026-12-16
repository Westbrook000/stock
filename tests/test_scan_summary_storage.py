"""Contract tests for scan summary compaction and Beijing timestamp persistence."""

from __future__ import annotations

import json
from datetime import datetime

from caisen.scan_summary import representative_patterns
from caisen.storage import InMemoryStorageRepository, use_repository
from caisen.store import (
    BEIJING_TZ,
    create_scan_run,
    get_scan_run,
    query_scan_results,
    save_scan_result,
    update_scan_run,
)


def test_scan_storage_only_keeps_visible_patterns() -> None:
    repo = InMemoryStorageRepository()
    with use_repository(repo):
        create_scan_run("scan", {}, total=1)
        daily = {
            "pattern_id": "signal",
            "pattern_type": "w_bottom",
            "timeframe": "1d",
            "state": "confirmed",
        }
        weekly = {
            "pattern_id": "weekly",
            "pattern_type": "triangle_bottom",
            "timeframe": "1w",
            "state": "forming",
        }
        save_scan_result(
            "scan",
            0,
            {
                "code": "000123",
                "kind": "stock",
                "action": "CONSIDER_BUY",
                "selected_plan": {"pattern_id": "signal", "timeframe": "1d"},
                "patterns": [
                    daily,
                    weekly,
                    dict(daily, state="invalidated", pattern_type="bull_flag"),
                ],
                "main_structure_events": [{"evidence": "x" * 100000}],
                "mini_bars": [{"open": 1, "close": 2, "low": 1, "high": 2}] * 48,
            },
        )
        rows, total = query_scan_results("scan", pattern_types=["w_bottom"], timeframes=["1d"])
        assert total == 1 and len(rows[0]["patterns"]) == 2
        assert query_scan_results("scan", pattern_types=["bull_flag"])[1] == 0
        assert query_scan_results("scan", pattern_types=["w_bottom"], timeframes=["1w"])[1] == 0

        stored = repo.scan_results[("scan", 0)]
        pats = json.dumps(stored["patterns"], ensure_ascii=False)
        payload = json.dumps(stored["payload"], ensure_ascii=False)
        assert len(payload) < 1000 and "patterns" not in payload and "mini_bars" not in payload
        assert "evidence" not in pats and "pattern_id" not in pats


def test_scan_summary_keeps_compact_breakout_lifecycle_for_each_shape_and_period() -> None:
    daily_flag = {
        "pattern_id": "flag-d",
        "pattern_type": "bull_flag",
        "timeframe": "1d",
        "state": "forming",
        "formed_at": "2026-12-01",
        "evidence": [
            {
                "code": "flag_lifecycle",
                "value": {
                    "state": "waiting_confirmation",
                    "attempt_started_at": "2026-12-08",
                    "frozen_boundary": 10.2,
                    "atr14_previous": 0.3,
                    "required_close": 10.5,
                    "events": [
                        {
                            "kind": "attempt_started",
                            "date": "2026-12-08",
                            "boundary": 10.2,
                            "required_close": 10.5,
                        },
                        {"kind": "confirmed", "date": "2026-12-09", "close": 10.7},
                    ],
                },
            }
        ],
    }
    weekly_triangle = {
        "pattern_id": "triangle-w",
        "pattern_type": "triangle_top",
        "timeframe": "1w",
        "state": "forming",
        "formed_at": "2026-11-01",
        "evidence": [
            {
                "code": "triangle_breakout_attempt",
                "value": {
                    "state": "waiting",
                    "events": [
                        {
                            "kind": "attempt_started",
                            "date": "2026-12-07",
                            "boundary": 20.0,
                            "atr14_previous": 0.6,
                            "required_close": 20.6,
                        }
                    ],
                },
            }
        ],
    }
    representatives = list(
        representative_patterns({"patterns": [daily_flag, weekly_triangle]}, by_type=True)
    )

    assert [(p["pattern_type"], p["timeframe"]) for p in representatives] == [
        ("bull_flag", "1d"),
        ("triangle_top", "1w"),
    ]
    assert [(p["pattern_id"], p["decision_pattern"]) for p in representatives] == [
        ("flag-d", False),
        ("triangle-w", False),
    ]
    legacy = list(representative_patterns({"patterns": [daily_flag]}))
    assert "pattern_id" not in legacy[0] and "decision_pattern" not in legacy[0]
    flag = representatives[0]["breakout_attempt"]
    assert flag == {
        "state": "waiting_confirmation",
        "started_at": "2026-12-08",
        "boundary": 10.2,
        "atr14_previous": 0.3,
        "required_close": 10.5,
        "confirmed_at": "2026-12-09",
        "events": [
            {
                "kind": "attempt_started",
                "date": "2026-12-08",
                "boundary": 10.2,
                "required_close": 10.5,
            },
            {"kind": "confirmed", "date": "2026-12-09", "close": 10.7},
        ],
    }
    assert representatives[1]["breakout_attempt"]["required_close"] == 20.6
    assert all("evidence" not in pattern for pattern in representatives)


def test_store_uses_beijing_time() -> None:
    repo = InMemoryStorageRepository()
    with use_repository(repo):
        create_scan_run("bj_run", {}, total=1)
        update_scan_run("bj_run", status="completed", scanned=1)
        run = get_scan_run("bj_run")
        assert run is not None
        bj_now = datetime.now(BEIJING_TZ).replace(tzinfo=None)
        created_dt = datetime.strptime(run["created_at"], "%Y-%m-%d %H:%M:%S")
        assert abs((bj_now - created_dt).total_seconds()) < 10
