"""Seam tests for narrowed Main Structure scope and independent pattern execution."""

from __future__ import annotations

from typing import Any

import pandas as pd

from caisen.api.schemas import AnalysisPattern, ScanPatternSummary
from caisen.api.services.scan import _strip_legacy_pattern_fields
from caisen.decision import synthesize_decision
from caisen.pattern_engine.session import DailyRecognitionSession
from caisen.schemas import Pattern, Pivot
from caisen.store import create_scan_run, query_scan_results, save_scan_result
import caisen.api as api


def _bar(day: str, close: float = 10.0) -> dict:
    return {"date": pd.Timestamp(day), "open": close, "high": close + 0.1,
            "low": close - 0.1, "close": close, "volume": 1000}


def _triangle(pattern_id: str, *, confirmation_date: str, state: str = "confirmed", **extra) -> Pattern:
    points = extra.pop("points", {
        "pivot_1_date": "2024-02-01", "pivot_1_kind": "low", "pivot_1": 9.0,
        "pivot_2_date": "2024-03-01", "pivot_2_kind": "high", "pivot_2": 12.0,
        "pivot_3_date": "2024-04-01", "pivot_3_kind": "low", "pivot_3": 9.5,
        "pivot_4_date": "2024-05-01", "pivot_4_kind": "high", "pivot_4": 11.5,
        "pivot_5_date": "2024-06-01", "pivot_5_kind": "low", "pivot_5": 10.0,
        "pivot_scale": "3atr_8pct",
        "first_trough_date": "2024-02-01",
        "structure_end_date": "2024-06-01",
    })
    return Pattern(
        pattern_id=pattern_id,
        code="CROSS",
        kind="stock",
        timeframe="1d",
        pattern_type="triangle_bottom",
        direction="bullish",
        state=state,
        formed_at="2024-02-01",
        confirmed_at=1 if state == "confirmed" else None,
        confirmation_date=confirmation_date if state == "confirmed" else None,
        key_points=points,
        neckline=extra.pop("neckline", {"slope": 0.0, "intercept": 12.0}),
        invalidation=9.0,
        evidence=extra.pop("evidence", [
            {"code": "main_structure", "value": {
                "role": "main", "signal_eligible": state == "confirmed",
                "support_lower": 9.0}},
            {"code": "neckline_selection", "value": {
                "structure_known_at": "2024-06-01", "selected_candidate_id": pattern_id}},
        ]),
        last_observed_date=confirmation_date,
        **extra,
    )


def _session_with_active(active: dict) -> DailyRecognitionSession:
    session = DailyRecognitionSession("CROSS", "stock", tick_size=0.01)
    session.bars = [_bar("2024-09-30"), _bar("2024-10-01")]
    session.date_strings = ["2024-09-30", "2024-10-01"]
    session.high_values = [bar["high"] for bar in session.bars]
    session.low_values = [bar["low"] for bar in session.bars]
    session.close_values = [bar["close"] for bar in session.bars]
    session.atr_values = [0.2, 0.2]
    session.active = active
    return session


def test_finer_triangle_confirms_cross_day_inside_active_larger_triangle(monkeypatch):
    import caisen.pattern_engine.session as incremental

    larger = _triangle(
        "larger-forming",
        confirmation_date="",
        state="forming",
        points={
            "pivot_1_date": "2024-01-01", "pivot_1_kind": "low", "pivot_1": 8.0,
            "pivot_2_date": "2024-03-01", "pivot_2_kind": "high", "pivot_2": 14.0,
            "pivot_3_date": "2024-05-01", "pivot_3_kind": "low", "pivot_3": 8.5,
            "pivot_4_date": "2024-07-01", "pivot_4_kind": "high", "pivot_4": 13.0,
            "pivot_5_date": "2024-08-01", "pivot_5_kind": "low", "pivot_5": 9.0,
            "pivot_scale": "5atr_12pct",
            "first_trough_date": "2024-01-01",
            "structure_end_date": "2024-08-01",
        },
        neckline={"slope": 0.0, "intercept": 14.0},
        evidence=[
            {"code": "main_structure", "value": {
                "role": "main", "signal_eligible": False, "support_lower": 8.0,
                "first_trough_date": "2024-01-01", "structure_end_date": "2024-08-01",
                "pivot_scale": "5atr_12pct"}},
            {"code": "neckline_selection", "value": {"structure_known_at": "2024-01-01"}},
        ],
    )
    smaller = _triangle("smaller-confirmed", confirmation_date="2024-10-01")

    active = {
        ("triangle_bottom", "5atr_12pct", ((0, "low"),)): {
            "family": "triangle_bottom", "scale": "5atr_12pct",
            "sequence": [Pivot(0, "2024-01-01", 8.0, "low", 1, "2024-01-02", "5ATR|12%")],
            "pattern": larger, "needs_initial_eval": False, "maturity_date": "2020-01-01",
        },
        ("triangle_bottom", "3atr_8pct", ((1, "low"),)): {
            "family": "triangle_bottom", "scale": "3atr_8pct",
            "sequence": [Pivot(1, "2024-02-01", 9.0, "low", 1, "2024-02-02", "3ATR|8%")],
            "pattern": None, "needs_initial_eval": True, "maturity_date": "2020-01-01",
        },
    }
    session = _session_with_active(active)
    session._attach_session_lifecycle(smaller, discovered_at="2024-09-30")
    monkeypatch.setattr(session, "_has_pressure_test_pair", lambda _candidate: True)
    monkeypatch.setattr(incremental, "_make_main_pattern",
                        lambda *args, **kwargs: [smaller])

    emitted = session._evaluate()

    assert len(emitted) == 1
    assert emitted[0]["pattern_ids"] == ["smaller-confirmed"]
    assert emitted[0]["pattern_types"] == ["triangle_bottom"]
    assert not any(item["code"] == "execution_suppression"
                   for item in emitted[0]["pattern"]["evidence"])


def test_same_day_same_type_triangles_collapse_to_one_representative(monkeypatch):
    import caisen.pattern_engine.session as incremental

    first = _triangle("scale-2", confirmation_date="2024-10-01",
                      points={**_triangle("x", confirmation_date="2024-10-01").key_points,
                              "pivot_scale": "2atr_5pct"})
    second = _triangle("scale-5", confirmation_date="2024-10-01",
                       points={**_triangle("y", confirmation_date="2024-10-01").key_points,
                               "pivot_scale": "5atr_12pct"})
    active = {
        ("triangle_bottom", "2atr_5pct", ((0, "low"),)): {
            "family": "triangle_bottom", "scale": "2atr_5pct",
            "sequence": [Pivot(0, "2024-02-01", 9.0, "low", 1, "2024-02-02", "2ATR|5%")],
            "pattern": None, "needs_initial_eval": True, "maturity_date": "2020-01-01",
        },
        ("triangle_bottom", "5atr_12pct", ((1, "low"),)): {
            "family": "triangle_bottom", "scale": "5atr_12pct",
            "sequence": [Pivot(1, "2024-03-01", 9.2, "low", 1, "2024-03-02", "5ATR|12%")],
            "pattern": None, "needs_initial_eval": True, "maturity_date": "2020-01-01",
        },
    }
    session = _session_with_active(active)
    session._attach_session_lifecycle(first, discovered_at="2024-09-30")
    session._attach_session_lifecycle(second, discovered_at="2024-09-30")
    monkeypatch.setattr(session, "_has_pressure_test_pair", lambda _candidate: True)
    monkeypatch.setattr(incremental, "_make_main_pattern",
                        lambda _frame, _code, _kind, _tf, _family, seq, *args, **kwargs:
                        [first if seq[0].scale == "2ATR|5%" else second])

    emitted = session._evaluate()

    assert len(emitted) == 1
    assert emitted[0]["pattern_ids"] == ["scale-5"]
    assert emitted[0]["pattern_types"] == ["triangle_bottom"]


def test_scan_response_ignores_residual_suppression_fields_in_historical_rows():
    create_scan_run("legacy-suppression", {"kinds": ["stock"]}, total=1)
    save_scan_result("legacy-suppression", 0, {
        "code": "000001",
        "kind": "stock",
        "name": "legacy",
        "action": "WAIT",
        "patterns": [{
            "pattern_id": "old-child",
            "pattern_type": "triangle_bottom",
            "timeframe": "1d",
            "state": "forming",
            "parent_id": "old-parent",
            "execution_suppressed": True,
            "evidence": [
                {"code": "execution_suppression", "value": {"suppressed": True}},
                {"code": "main_children", "value": []},
                {"code": "targets", "value": {"available": True, "prices": [12.0]}},
            ],
        }],
    })
    rows, total = query_scan_results("legacy-suppression")
    assert total == 1

    response = api.scan_results("legacy-suppression", page=1)
    pattern = response["items"][0]["patterns"][0]
    assert "parent_id" not in pattern
    assert "execution_suppressed" not in pattern
    assert not any(item.get("code") in {"execution_suppression", "main_children"}
                   for item in pattern.get("evidence", []))
    cleaned = _strip_legacy_pattern_fields({
        **rows[0],
        "patterns": [{
            "pattern_type": "triangle_bottom", "timeframe": "1d",
            "parent_id": "old-parent", "execution_suppressed": True,
            "evidence": [
                {"code": "execution_suppression", "value": {"suppressed": True}},
                {"code": "main_children", "value": []},
                {"code": "targets", "value": {"available": True, "prices": [12.0]}},
            ],
        }],
    })
    assert "parent_id" not in cleaned["patterns"][0]
    assert "execution_suppressed" not in cleaned["patterns"][0]
    assert [item["code"] for item in cleaned["patterns"][0]["evidence"]] == ["targets"]

    old_payload = {
        "pattern_type": "triangle_bottom",
        "timeframe": "1d",
        "parent_id": "old-parent",
        "execution_suppressed": True,
        "evidence": [
            {"code": "execution_suppression", "value": {"suppressed": True}},
            {"code": "main_children", "value": []},
            {"code": "targets", "value": {"available": True, "prices": [12.0]}},
        ],
    }
    summary = ScanPatternSummary.model_validate(old_payload).model_dump()
    assert "parent_id" not in summary and "execution_suppressed" not in summary
    assert [item["code"] for item in summary["evidence"]] == ["targets"]
    analysis = AnalysisPattern.model_validate({
        "pattern_id": "old", "code": "000001", "kind": "stock", "timeframe": "1d",
        "pattern_type": "triangle_bottom", "direction": "bullish", "state": "forming",
        "formed_at": "2024-01-01", **old_payload,
    }).model_dump()
    assert "parent_id" not in analysis and "execution_suppressed" not in analysis
    assert [item["code"] for item in analysis["evidence"]] == ["targets"]


def test_decision_ranks_co_confirmed_main_structures_and_unblocked_flag_together(monkeypatch):
    def pattern(pattern_type: str, pattern_id: str, target: float, **extra: Any) -> dict:
        return {
            "pattern_id": pattern_id,
            "pattern_type": pattern_type,
            "direction": "bullish",
            "state": "confirmed",
            "formed_at": "2026-10-01",
            "confirmation_date": "2026-10-10",
            "invalidation": 9.5,
            "targets": [target],
            "evidence": [
                {"code": "targets", "value": {"available": True, "prices": [target]}},
                *extra.get("evidence", []),
            ],
            "flags": [],
            "volume_verified": False,
            "execution_rules_verified": False,
        }

    main_a = pattern("pure_neckline_bottom", "main-a", 12.0, evidence=[
        {"code": "main_structure", "value": {"role": "main", "signal_eligible": True}},
        {"code": "main_selection", "value": {"selected": True, "primary_pattern_id": "main-a"}},
    ])
    main_b = pattern("triangle_bottom", "main-b", 14.0, evidence=[
        {"code": "main_structure", "value": {"role": "main", "signal_eligible": True}},
        {"code": "main_selection", "value": {"selected": False, "primary_pattern_id": "main-a"}},
    ])
    enclosed_flag = pattern("bull_flag", "flag", 12.5, evidence=[
        {"code": "flag_breakout", "value": {"prior_high": 11.8, "impulse_size": 3.4}},
        {"code": "execution_suppression", "value": {"suppressed": True, "parent_id": "main-a"}},
    ])
    enclosed_flag["key_points"] = {"pivot_1": 8.4, "pivot_2": 11.8, "pivot_5": 9.6}
    bars = pd.DataFrame({"date": ["2026-10-10"], "close": [10.0], "high": [10.1], "low": [9.9]})

    result = synthesize_decision(
        "000001", "stock", {"1d": [main_a, main_b, enclosed_flag], "1w": []},
        {"1d": 10.0}, {"1d": "usable", "1w": "insufficient"},
        bars_by_timeframe={"1d": bars},
        allowed_pattern_ids_by_timeframe={"1d": {"main-a", "main-b", "flag"}},
    )

    assert result["action"] == "CONSIDER_BUY"
    assert result["selected_plan"]["pattern_id"] == "main-b"
    assert {plan["pattern_id"] for plan in result["candidate_plans"]} == {
        "main-a", "main-b", "flag"}
    assert all("nested_in_main_bottom" not in plan["reason_codes"]
               for plan in result["candidate_plans"])
    assert all("main_structure_not_selected_primary" not in plan["reason_codes"]
               for plan in result["candidate_plans"])


def test_independent_backtest_opens_each_co_confirmed_and_formerly_enclosed_pattern():
    from caisen.backtest import simulate_fixed_trades

    frame = pd.DataFrame([
        {"date": "2026-10-10", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 1000},
        {"date": "2026-10-11", "open": 10.0, "high": 13.2, "low": 9.9, "close": 13.0, "volume": 1000},
        {"date": "2026-10-12", "open": 13.0, "high": 13.3, "low": 12.8, "close": 13.1, "volume": 1000},
    ])

    def payload(pattern_id: str, pattern_type: str) -> dict:
        return {
            "pattern_id": pattern_id,
            "pattern_type": pattern_type,
            "direction": "bullish",
            "state": "confirmed",
            "confirmed_at": 0,
            "confirmation_date": "2026-10-10",
            "evidence": [{"code": "targets", "value": {"available": True, "prices": [13.0]}}],
        }

    flag = payload("enclosed-flag", "bull_flag")
    flag["key_points"] = {"pivot_1": 8.4, "pivot_2": 11.8, "pivot_5": 9.6}
    flag["evidence"].append({"code": "flag_breakout", "value": {
        "date": "2026-10-10", "prior_high": 11.8, "impulse_size": 3.4,
        "pullback_low": 9.6, "measured_target_locked": False}})
    patterns = [
        payload("main-a", "pure_neckline_bottom"),
        payload("main-b", "triangle_bottom"),
        flag,
    ]
    signal = {
        "signal_date": "2026-10-10",
        "entry_date": "2026-10-11",
        "primary_pattern_id": "main-a",
        "pattern_ids": ["main-a", "main-b", "enclosed-flag"],
        "pattern_types": ["pure_neckline_bottom", "triangle_bottom", "bull_flag"],
        "pattern_tags": [{"pattern_id": item["pattern_id"], "pattern_type": item["pattern_type"]}
                         for item in patterns],
        "pattern": patterns[0],
        "patterns": patterns,
    }

    result = simulate_fixed_trades(frame, [signal])

    assert {trade["pattern_ids"][0] for trade in result["trades"]} == {
        "main-a", "main-b", "enclosed-flag"}
    assert all(trade["exit_reason"] == "take_profit" for trade in result["trades"])
