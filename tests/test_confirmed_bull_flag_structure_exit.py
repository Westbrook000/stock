"""Confirmed bull_flag structure exit uses max(dynamic rail exit, confirmation close floor)."""

import pandas as pd
import pytest

from caisen.pattern_engine.session import recognize_daily_history
from caisen.research_config import (
    MARKET_RECOGNITION_EXPERIMENT,
    recognition_experiment,
    resolve_named_experiment,
)
from tests.flag_bars import _make_bull_flag_v2_bars


def _append_closes(frame, closes):
    last_date = pd.Timestamp(frame["date"].iloc[-1])
    dates = pd.bdate_range(last_date + pd.Timedelta(days=1), periods=len(closes))
    rows = [
        {
            "date": date.strftime("%Y-%m-%d"),
            "open": close - 0.005,
            "high": close + 0.02,
            "low": close - 0.03,
            "close": close,
            "volume": 1_000_000.0,
        }
        for date, close in zip(dates, closes)
    ]
    return pd.concat([frame, pd.DataFrame(rows)], ignore_index=True)


def _recognize(frame):
    with recognition_experiment(resolve_named_experiment(MARKET_RECOGNITION_EXPERIMENT)):
        return recognize_daily_history(
            frame, "000001", "stock", tick_size=0.01, scan_pattern_types={"bull_flag"}
        )


def _pattern_evidence(pattern):
    payload = pattern.to_dict() if hasattr(pattern, "to_dict") else pattern
    return {item["code"]: item.get("value") for item in payload["evidence"]}


def _original_flag_pattern(result):
    signal = next(item for item in result["signals"] if item["signal_date"] == "2025-02-21")
    pattern_id = signal["primary_pattern_id"]
    return next(pattern for pattern in result["patterns"] if pattern.pattern_id == pattern_id)


def test_confirmed_flag_invalidation_reference_clamps_to_floor_and_declines_invalidate():
    frame = _make_bull_flag_v2_bars(osc_scale=2.3, clear_hi0_offset=None)
    decline = [11.92 - 0.02 * step for step in range(1, 151)]
    floor = 11.9 * 0.85

    active = _recognize(_append_closes(frame, decline[:16]))
    active_pattern = _original_flag_pattern(active)
    assert active_pattern.state == "confirmed"
    reference = _pattern_evidence(active_pattern)["invalidation_reference"]
    assert reference["boundary_kind"] == "dynamic_structure_exit"
    assert reference["threshold"] == pytest.approx(floor)
    assert reference["structure_exit_floor"] == pytest.approx(floor)
    assert reference["dynamic_structure_exit_price"] < floor
    assert reference["confirmation_close"] == pytest.approx(11.9)
    assert reference["floor_fraction"] == pytest.approx(0.85)
    assert reference["threshold_basis"] == "floor"

    full_frame = _append_closes(frame, decline)
    full = _recognize(full_frame)
    invalidated = _original_flag_pattern(full)
    assert invalidated.state == "invalidated"
    evidence = _pattern_evidence(invalidated)
    assert "invalidation_reference" not in evidence
    event = next(
        event for event in evidence["flag_lifecycle"]["events"] if event["kind"] == "invalidated"
    )
    assert event["date"] == str(pd.Timestamp(full_frame["date"].iloc[150]).date())
    assert event["threshold"] == pytest.approx(floor)
    assert event["structure_exit_floor"] == pytest.approx(floor)
    assert event["dynamic_structure_exit_price"] < floor
    assert event["threshold_basis"] == "floor"
    assert event["reason"] == "close_below_dynamic_structure_exit"
    assert event["close"] < floor


def test_confirmed_flag_ignores_forming_duration_retrace_and_lower_rail_expiry():
    frame = _make_bull_flag_v2_bars(osc_scale=2.3, clear_hi0_offset=None)
    floor = 11.9 * 0.85
    follow = [11.85 - (1.6 / 28) * step for step in range(29)]
    flat = [10.20] * 50
    full_frame = _append_closes(frame, follow + flat)
    result = _recognize(full_frame)
    pattern = _original_flag_pattern(result)
    evidence = _pattern_evidence(pattern)

    assert pattern.state == "confirmed"
    events = evidence["flag_lifecycle"].get("events", [])
    assert not any(
        event.get("kind") == "pole_terminated"
        and event.get("reason") in {
            "flag_max_duration", "flag_max_retracement",
            "flag_lower_rail_breakdown", "flag_rails_intersected",
        }
        for event in events
    )
    assert not any(
        event.get("kind") in {"expired", "invalidated"} for event in events
    )
    reference = evidence["invalidation_reference"]
    assert reference["threshold"] == pytest.approx(floor)
    assert reference["threshold_basis"] == "floor"


def test_backtest_dynamic_structure_exit_uses_max_with_entry_floor_and_records_basis():
    from caisen.backtest import simulate_fixed_trades

    frame = pd.DataFrame([
        ("2024-01-01", 100, 101, 99, 100),
        ("2024-01-02", 100, 100, 94, 96),
        ("2024-01-03", 96, 96, 93, 94.78571428571429),
        ("2024-01-04", 94.78571428571429, 95, 93, 93),
        ("2024-01-05", 98.0, 98.0, 90.0, 90.0),
        ("2024-01-08", 90, 91, 89, 90),
    ], columns=pd.Index(["date", "open", "high", "low", "close"])).assign(volume=1000)
    pattern = {
        "pattern_id": "flag",
        "pattern_type": "bull_flag",
        "key_points": {"pivot_1": 70, "pivot_2": 115, "pivot_5": 89},
        "evidence": [{"code": "flag_breakout", "value": {
            "prior_high": 115,
            "measured_target_locked": True,
            "structure_exit_price": 100,
            "dynamic_structure_exit": {
                "upper_rail": {"slope": -1.0, "intercept": 200},
                "confirmation_index": 100,
                "confirmation_atr14": 3,
                "confirmation_close": 100,
                "tick_size": 0.01,
            },
        }}],
    }
    signal = {"signal_date": "2024-01-01", "entry_date": "2024-01-02",
              "pattern_ids": ["flag"], "pattern_types": ["bull_flag"], "pattern": pattern}
    [trade] = simulate_fixed_trades(frame, [signal])["trades"]
    assert trade["structure_exit_signal_price"] == pytest.approx(93.80102040816327)
    assert trade["structure_exit_signal_dynamic_price"] == pytest.approx(93.80102040816327)
    assert trade["structure_exit_signal_floor"] == pytest.approx(92.0)
    assert trade["structure_exit_signal_threshold_basis"] == "dynamic"
    assert trade["exit_reason"] == "structure_exit"


def test_trade_plan_dynamic_exit_next_session_price_respects_confirmation_close_floor():
    from caisen.plans import build_trade_plan

    bars = pd.DataFrame({
        "date": ["2025-01-10"],
        "open": [10.0], "high": [10.2], "low": [9.9], "close": [10.0],
    })
    pattern = {
        "pattern_id": "flag",
        "pattern_type": "bull_flag",
        "direction": "bullish",
        "state": "confirmed",
        "confirmation_date": "2025-01-10",
        "key_points": {"pivot_1": 8, "pivot_2": 10, "pivot_5": 8.5},
        "neckline": {"slope": 0.0, "intercept": 8.0},
        "targets": [],
        "evidence": [
            {"code": "flag_breakout", "value": {
                "date": "2025-01-10",
                "prior_high": 10,
                "impulse_size": 2,
                "pullback_low": 8.5,
                "measured_target_locked": True,
                "target": None,
                "frozen_boundary": 8.0,
                "required_close": 8.2,
                "atr14_previous": 0.1,
                "structure_exit_price": 7.9,
                "dynamic_structure_exit": {
                    "upper_rail": {"slope": 0.0, "intercept": 8.0},
                    "confirmation_index": 0,
                    "confirmation_atr14": 1.0,
                    "confirmation_close": 10.0,
                    "tick_size": 0.01,
                    "structure_exit_floor": 8.5,
                    "floor_fraction": 0.85,
                },
            }},
        ],
    }
    plan = build_trade_plan(pattern, 10.0, bars=bars)
    dynamic_exit = plan["dynamic_structure_exit"]
    assert dynamic_exit["next_session_dynamic_price"] == pytest.approx(7.0)
    assert dynamic_exit["structure_exit_floor"] == pytest.approx(8.5)
    assert dynamic_exit["next_session_price"] == pytest.approx(8.5)
    assert dynamic_exit["next_session_threshold_basis"] == "floor"


def test_confirmed_flag_reference_uses_dynamic_price_when_above_floor():
    frame = _make_bull_flag_v2_bars(osc_scale=2.3, clear_hi0_offset=None).iloc[:37].copy()
    result = _recognize(frame)
    pattern = _original_flag_pattern(result)
    reference = _pattern_evidence(pattern)["invalidation_reference"]
    floor = 11.9 * 0.85

    assert reference["threshold_basis"] == "dynamic"
    assert reference["structure_exit_floor"] == pytest.approx(floor)
    assert reference["dynamic_structure_exit_price"] > floor
    assert reference["threshold"] == pytest.approx(reference["dynamic_structure_exit_price"])
    assert reference["threshold"] == pytest.approx(
        max(reference["dynamic_structure_exit_price"], floor)
    )


def test_forming_flag_candidate_still_uses_forming_retracement_expiry():
    frame = _make_bull_flag_v2_bars(osc_scale=2.3, clear_hi0_offset=None)
    prefix = frame.iloc[:36].copy()
    dates = pd.bdate_range(
        pd.Timestamp(str(prefix["date"].iloc[-1])) + pd.Timedelta(days=1), periods=3
    )
    rows = [
        {
            "date": date.strftime("%Y-%m-%d"),
            "open": close + 0.02,
            "high": close + 0.05,
            "low": close - 0.05,
            "close": close,
            "volume": 1_000_000.0,
        }
        for date, close in zip(dates, (11.2, 10.9, 10.7))
    ]
    bars = pd.concat([prefix, pd.DataFrame(rows)], ignore_index=True)
    result = _recognize(bars)

    assert not result["signals"]
    forming = next(
        pattern for pattern in result["patterns"]
        if pattern.pattern_type == "bull_flag" and pattern.pattern_id.endswith("2025-02-20")
    )
    assert forming.state == "invalidated"
    lifecycle = _pattern_evidence(forming)["flag_lifecycle"]
    assert lifecycle["events"][-1]["kind"] == "invalidated"
    assert lifecycle["events"][-1]["reason"] == "flag_max_retracement"


@pytest.mark.parametrize(
    "profile",
    ["unified_bull_flag_complete_pole", "unified_bull_flag", "unified_bull_flag_dynamic_exit"],
)
def test_every_confirmed_flag_profile_uses_dynamic_exit_and_confirmation_floor(profile):
    frame = _make_bull_flag_v2_bars(osc_scale=2.3, clear_hi0_offset=None)
    with recognition_experiment(resolve_named_experiment(profile)):
        result = recognize_daily_history(
            frame, "000001", "stock", tick_size=0.01, scan_pattern_types={"bull_flag"}
        )
    pattern = _original_flag_pattern(result)
    evidence = _pattern_evidence(pattern)
    breakout = evidence["flag_breakout"]
    dynamic_exit = breakout["dynamic_structure_exit"]
    floor = breakout["close"] * 0.85

    assert dynamic_exit["upper_rail"] == pattern.neckline
    assert dynamic_exit["confirmation_close"] == pytest.approx(breakout["close"])
    assert dynamic_exit["structure_exit_floor"] == pytest.approx(floor)
    assert dynamic_exit["floor_fraction"] == pytest.approx(0.85)
    reference = evidence["invalidation_reference"]
    assert reference["boundary_kind"] == "dynamic_structure_exit"
    assert reference["structure_exit_floor"] == pytest.approx(floor)
    assert reference["threshold"] == pytest.approx(
        max(reference["dynamic_structure_exit_price"], floor)
    )


def test_backtrader_structure_exit_floor_uses_configured_stop_fraction():
    from caisen.backtest import BacktraderExecutionAdapter

    frame = pd.DataFrame([
        ("2024-01-01", 100, 101, 99, 100),
        ("2024-01-02", 100, 100, 94, 96),
        ("2024-01-03", 96, 96, 93, 94.78571428571429),
        ("2024-01-04", 94.78571428571429, 95, 93, 93),
        ("2024-01-05", 98.0, 98.0, 90.0, 90.0),
        ("2024-01-08", 90, 91, 89, 90),
    ], columns=pd.Index(["date", "open", "high", "low", "close"])).assign(volume=1000)
    pattern = {
        "pattern_id": "flag-policy-floor",
        "pattern_type": "bull_flag",
        "key_points": {"pivot_1": 70, "pivot_2": 115, "pivot_5": 89},
        "evidence": [{"code": "flag_breakout", "value": {
            "prior_high": 115,
            "measured_target_locked": True,
            "structure_exit_price": 100,
            "dynamic_structure_exit": {
                "upper_rail": {"slope": -1.0, "intercept": 200},
                "confirmation_index": 100,
                "confirmation_atr14": 3,
                "confirmation_close": 100,
                "tick_size": 0.01,
            },
        }}],
    }
    signal = {"signal_date": "2024-01-01", "entry_date": "2024-01-02",
              "pattern_ids": ["flag-policy-floor"], "pattern_types": ["bull_flag"],
              "pattern": pattern}
    result = BacktraderExecutionAdapter().execute_trade(
        frame,
        signal,
        policy={
            "cash": 100000.0,
            "lot_size": 100,
            "fixed_notional": 100000.0,
            "stop_fraction": 0.10,
        },
    )
    [trade] = result["trades"]
    assert trade["entry_price"] == pytest.approx(100.0)
    assert trade["stop_price"] == pytest.approx(90.0)
    assert trade["structure_exit_signal_floor"] == pytest.approx(90.0)
    assert trade["structure_exit_signal_price"] == pytest.approx(
        trade["structure_exit_signal_dynamic_price"]
    )


def test_backtest_floor_binding_keeps_intraday_stop_priority_over_structure_exit():
    from caisen.backtest import simulate_fixed_trades

    frame = pd.DataFrame([
        ("2024-01-01", 100, 101, 99, 100),
        ("2024-01-02", 100, 100, 94, 96),
        ("2024-01-03", 96, 96, 93, 94.78571428571429),
        ("2024-01-04", 93.0, 93.5, 91.0, 91.5),
        ("2024-01-05", 90.0, 91.0, 89.0, 90.0),
    ], columns=pd.Index(["date", "open", "high", "low", "close"])).assign(volume=1000)
    pattern = {
        "pattern_id": "flag-floor",
        "pattern_type": "bull_flag",
        "key_points": {"pivot_1": 70, "pivot_2": 115, "pivot_5": 89},
        "evidence": [{"code": "flag_breakout", "value": {
            "prior_high": 115,
            "measured_target_locked": True,
            "structure_exit_price": 100,
            "dynamic_structure_exit": {
                "upper_rail": {"slope": -1.0, "intercept": 197},
                "confirmation_index": 100,
                "confirmation_atr14": 3,
                "confirmation_close": 100,
                "tick_size": 0.01,
            },
        }}],
    }
    signal = {"signal_date": "2024-01-01", "entry_date": "2024-01-02",
              "pattern_ids": ["flag-floor"], "pattern_types": ["bull_flag"], "pattern": pattern}
    [trade] = simulate_fixed_trades(frame, [signal])["trades"]
    assert trade["exit_reason"] == "stop_loss"
    assert trade["exit_date"] == "2024-01-04"
    assert trade["exit_price"] == pytest.approx(92.0)
    assert "structure_exit_signal_date" not in trade
