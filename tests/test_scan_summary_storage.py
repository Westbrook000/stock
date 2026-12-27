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


def test_scan_summary_strips_residual_suppression_fields_and_keeps_main_priority() -> None:
    from caisen.scan_summary import scan_summary

    summary = scan_summary({
        "summary_version": 2,
        "code": "000001",
        "kind": "stock",
        "action": "WAIT",
        "patterns": [
            {
                "pattern_id": "child",
                "pattern_type": "bull_flag",
                "timeframe": "1d",
                "state": "forming",
                "parent_id": "main",
                "execution_suppressed": True,
                "evidence": [
                    {"code": "execution_suppression", "value": {"suppressed": True}},
                    {"code": "main_children", "value": []},
                    {"code": "targets", "value": {"available": True, "prices": [12.0]}},
                ],
            },
        ],
    })
    pattern = summary["patterns"][0]
    assert "parent_id" not in pattern
    assert "execution_suppressed" not in pattern
    assert [item["code"] for item in pattern["evidence"]] == ["targets"]
    assert list(representative_patterns({"patterns": [
        {"pattern_type": "bull_flag", "timeframe": "1d", "state": "confirmed",
         "confirmation_date": "2026-12-01", "parent_id": "old"},
        {"pattern_type": "triangle_bottom", "timeframe": "1d", "state": "forming",
         "is_main_structure": True, "formed_at": "2026-11-01",
         "execution_suppressed": True},
    ]})) == [{"pattern_type": "triangle_bottom", "timeframe": "1d", "state": "forming",
              "formed_at": "2026-11-01"}]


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


def test_scan_summary_projects_confirmed_neckline_breakout_fields() -> None:
    pure_neckline = {
        "pattern_id": "pure-d",
        "pattern_type": "pure_neckline_bottom",
        "timeframe": "1d",
        "state": "confirmed",
        "formed_at": "2026-10-01",
        "confirmation_date": "2026-12-09",
        "evidence": [
            {"code": "main_structure", "value": {"role": "main", "signal_eligible": True}},
            {
                "code": "neckline_breakout",
                "value": {
                    "date": "2026-12-09",
                    "index": 42,
                    "close": 12.1,
                    "frozen_neckline": 10.4,
                    "neckline_at_confirmation": 10.8,
                    "required_close": 11.8,
                    "atr14_previous": 0.4,
                    "attempt_started_at": "2026-12-05",
                    "attempt_started_index": 38,
                    "attempt_boundary_at_start": 10.2,
                },
            },
        ],
    }
    triangle = {
        "pattern_id": "triangle-d",
        "pattern_type": "triangle_bottom",
        "timeframe": "1d",
        "state": "confirmed",
        "formed_at": "2026-09-01",
        "confirmation_date": "2026-12-10",
        "evidence": [
            {"code": "main_structure", "value": {"role": "main", "signal_eligible": True}},
            {
                "code": "neckline_breakout",
                "value": {
                    "date": "2026-12-10",
                    "index": 50,
                    "close": 22.4,
                    "frozen_neckline": 20.1,
                    "required_close": 20.9,
                    "atr14_previous": 0.55,
                    "candidate_id": "pair-1",
                    "attempt_started_index": 47,
                    "attempt_started_date": "2026-12-07",
                    "attempt_events": [
                        {
                            "kind": "attempt_started",
                            "index": 47,
                            "date": "2026-12-07",
                            "boundary": 20.0,
                            "required_close": 20.9,
                            "atr14_previous": 0.55,
                        },
                        {
                            "kind": "confirmed",
                            "index": 50,
                            "date": "2026-12-10",
                            "close": 22.4,
                            "boundary": 20.1,
                            "required_close": 20.9,
                            "attempt_started_at": "2026-12-07",
                        },
                    ],
                },
            },
        ],
    }
    representatives = list(
        representative_patterns({"patterns": [pure_neckline, triangle]}, by_type=True)
    )

    by_id = {item["pattern_id"]: item for item in representatives}
    assert set(by_id) == {"pure-d", "triangle-d"}
    pure_attempt = by_id["pure-d"]["breakout_attempt"]
    assert pure_attempt == {
        "state": "confirmed",
        "started_at": "2026-12-05",
        "boundary": 10.4,
        "atr14_previous": 0.4,
        "required_close": 11.8,
        "confirmed_at": "2026-12-09",
    }
    triangle_attempt = by_id["triangle-d"]["breakout_attempt"]
    assert triangle_attempt["state"] == "confirmed"
    assert triangle_attempt["started_at"] == "2026-12-07"
    assert triangle_attempt["boundary"] == 20.1
    assert triangle_attempt["atr14_previous"] == 0.55
    assert triangle_attempt["required_close"] == 20.9
    assert triangle_attempt["confirmed_at"] == "2026-12-10"
    assert [event["kind"] for event in triangle_attempt["events"]] == [
        "attempt_started",
        "confirmed",
    ]


def test_scan_summary_projects_forming_neckline_breakout_attempts() -> None:
    pure_forming = {
        "pattern_id": "pure-forming",
        "pattern_type": "pure_neckline_bottom",
        "timeframe": "1d",
        "state": "forming",
        "formed_at": "2026-10-01",
        "evidence": [
            {"code": "main_structure", "value": {"role": "main"}},
            {
                "code": "neckline_breakout_attempt",
                "value": {
                    "candidate_id": "candidate-pure",
                    "boundary_version": {"slope": 0.0, "intercept": 10.0},
                    "started_at": "2026-12-08",
                    "started_index": 40,
                    "boundary_at_start": 10.0,
                    "atr14_previous": 0.3,
                    "required_close": 10.3,
                    "state": "waiting",
                    "events": [
                        {
                            "kind": "attempt_started",
                            "index": 40,
                            "date": "2026-12-08",
                            "candidate_id": "candidate-pure",
                            "boundary": 10.0,
                            "required_close": 10.3,
                            "atr14_previous": 0.3,
                            "buffer": 0.3,
                        }
                    ],
                },
            },
        ],
    }
    triangle_forming = {
        "pattern_id": "triangle-forming",
        "pattern_type": "triangle_bottom",
        "timeframe": "1d",
        "state": "forming",
        "formed_at": "2026-09-01",
        "evidence": [
            {"code": "main_structure", "value": {"role": "main"}},
            {
                "code": "neckline_breakout_attempt",
                "value": {
                    "candidate_id": "candidate-triangle",
                    "boundary_version": {"slope": 0.01, "intercept": 18.0},
                    "started_at": "2026-12-09",
                    "started_index": 45,
                    "boundary_at_start": 18.45,
                    "atr14_previous": 0.6,
                    "required_close": 19.05,
                    "state": "waiting",
                    "events": [
                        {
                            "kind": "attempt_started",
                            "index": 45,
                            "date": "2026-12-09",
                            "boundary": 18.45,
                            "required_close": 19.05,
                            "atr14_previous": 0.6,
                        }
                    ],
                },
            },
        ],
    }
    representatives = list(
        representative_patterns({"patterns": [pure_forming, triangle_forming]}, by_type=True)
    )

    by_id = {item["pattern_id"]: item for item in representatives}
    assert set(by_id) == {"pure-forming", "triangle-forming"}
    pure_attempt = by_id["pure-forming"]["breakout_attempt"]
    assert pure_attempt["state"] == "waiting_confirmation"
    assert pure_attempt["started_at"] == "2026-12-08"
    assert pure_attempt["boundary"] == 10.0
    assert pure_attempt["atr14_previous"] == 0.3
    assert pure_attempt["required_close"] == 10.3
    assert "confirmed_at" not in pure_attempt
    triangle_attempt = by_id["triangle-forming"]["breakout_attempt"]
    assert triangle_attempt["state"] == "waiting_confirmation"
    assert triangle_attempt["started_at"] == "2026-12-09"
    assert triangle_attempt["boundary"] == 18.45
    assert triangle_attempt["atr14_previous"] == 0.6
    assert triangle_attempt["required_close"] == 19.05


def test_scan_summary_persists_breakout_attempt_fields_and_keeps_legacy_rows() -> None:
    from caisen.scan_summary import scan_summary

    repo = InMemoryStorageRepository()
    with use_repository(repo):
        create_scan_run("breakout-summary", {}, total=2)
        save_scan_result(
            "breakout-summary",
            0,
            scan_summary({
                "summary_version": 2,
                "code": "000001",
                "kind": "stock",
                "action": "CONSIDER_BUY",
                "patterns": [
                    {
                        "pattern_id": "confirmed-pure",
                        "pattern_type": "pure_neckline_bottom",
                        "timeframe": "1d",
                        "state": "confirmed",
                        "confirmation_date": "2026-12-09",
                        "breakout_attempt": {
                            "state": "confirmed",
                            "started_at": "2026-12-05",
                            "boundary": 10.4,
                            "atr14_previous": 0.4,
                            "required_close": 11.8,
                            "confirmed_at": "2026-12-09",
                        },
                    }
                ],
            }),
        )
        save_scan_result(
            "breakout-summary",
            1,
            scan_summary({
                "summary_version": 2,
                "code": "000002",
                "kind": "stock",
                "action": "WATCH",
                "patterns": [
                    {
                        "pattern_id": "legacy-pure",
                        "pattern_type": "pure_neckline_bottom",
                        "timeframe": "1d",
                        "state": "forming",
                        "formed_at": "2026-12-01",
                    }
                ],
            }),
        )
        rows, total = query_scan_results("breakout-summary")

    assert total == 2
    assert rows[0]["patterns"][0]["breakout_attempt"] == {
        "state": "confirmed",
        "started_at": "2026-12-05",
        "boundary": 10.4,
        "atr14_previous": 0.4,
        "required_close": 11.8,
        "confirmed_at": "2026-12-09",
    }
    assert "breakout_attempt" not in rows[1]["patterns"][0]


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


def test_scan_summary_projects_quality_for_all_active_patterns() -> None:
    from caisen.scan_summary import extract_pattern_quality

    # 2-year (730 day) neckline dropping from 10.0 to 8.0 (-20% cumulative => -10%/yr annualized)
    pure_bottom = {
        "pattern_id": "pnb-1",
        "pattern_type": "pure_neckline_bottom",
        "timeframe": "1d",
        "state": "confirmed",
        "formed_at": "2024-01-01",
        "confirmation_date": "2026-01-10",
        "key_points": {"pivot_1_index": 100, "latest_anchor_index": 600},
        "neckline": {"slope": -0.004, "intercept": 10.4},
        "evidence": [
            {
                "code": "main_structure",
                "value": {
                    "first_trough_date": "2024-01-01",
                    "frozen_at": "2025-12-31",
                    "frozen_at_index": 600,
                    "neckline_independent_test_count": 4,
                },
            },
            {
                "code": "neckline_selection",
                "value": {
                    "effective_start_date": "2024-01-01",
                    "freeze_date": "2025-12-31",
                    "coverage": {"start_index": 100, "end_index": 600},
                },
            },
            {
                "code": "low_position",
                "value": {"position_ratio": 0.22, "prepattern_drawdown": 0.48},
            },
            {
                "code": "volume_confirmation",
                "value": {"volume_ratio": 1.85},
            },
        ],
    }
    pnb_quality = extract_pattern_quality(pure_bottom)
    assert pnb_quality is not None
    assert pnb_quality["formation_days"] == 730
    assert abs(pnb_quality["annualized_slope"] - (-0.10)) < 1e-6
    assert pnb_quality["touch_count"] == 4
    assert pnb_quality["position_ratio"] == 0.22
    assert pnb_quality["prepattern_drawdown"] == 0.48
    assert pnb_quality["volume_ratio"] == 1.85

    spring = {
        "pattern_id": "spr-1",
        "pattern_type": "support_spring",
        "timeframe": "1d",
        "state": "confirmed",
        "formed_at": "2025-09-01",
        "confirmation_date": "2025-12-01",
        "evidence": [
            {"code": "support_floor", "value": {"floor": 7.5, "touch_count": 3}},
            {"code": "spring_reclaim", "value": {"base_duration_days": 85}},
            {"code": "low_position", "value": {"pos_ratio": 0.14}},
        ],
    }
    spr_quality = extract_pattern_quality(spring)
    assert spr_quality == {
        "formation_days": 85,
        "touch_count": 3,
        "position_ratio": 0.14,
    }

    flag = {
        "pattern_id": "flg-1",
        "pattern_type": "bull_flag",
        "timeframe": "1d",
        "state": "confirmed",
        "formed_at": "2025-11-01",
        "confirmation_date": "2025-11-25",
        "evidence": [
            {
                "code": "flag_geometry",
                "value": {
                    "pole_lo0_date": "2025-11-01",
                    "known_at": "2025-11-20",
                    "correction_ratio": 0.21,
                    "channel_width_ratio": 0.18,
                    "pole_gain_pct": 0.28,
                    "pole_er": 0.82,
                },
            },
            {
                "code": "flag_breakout",
                "value": {"date": "2025-11-25", "close": 15.5, "prior_high": 15.0},
            },
        ],
    }
    flg_quality = extract_pattern_quality(flag)
    assert flg_quality == {
        "formation_days": 19,
        "correction_ratio": 0.21,
        "channel_width_ratio": 0.18,
        "pole_gain_pct": 0.28,
        "pole_er": 0.82,
        "prior_high_cleared": True,
    }

    reps = list(
        representative_patterns(
            {
                "action": "CONSIDER_BUY",
                "selected_plan": {"pattern_id": "pnb-1"},
                "patterns": [pure_bottom, spring, flag],
            },
            by_type=True,
        )
    )
    by_type = {item["pattern_type"]: item for item in reps}
    assert by_type["pure_neckline_bottom"]["decision_pattern"] is True
    assert by_type["pure_neckline_bottom"]["quality"]["touch_count"] == 4
    assert by_type["support_spring"]["decision_pattern"] is False
    assert by_type["support_spring"]["quality"]["position_ratio"] == 0.14
    assert by_type["bull_flag"]["quality"]["prior_high_cleared"] is True
    assert all("evidence" not in item for item in reps)
