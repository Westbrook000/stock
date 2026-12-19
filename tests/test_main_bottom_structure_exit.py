"""Confirmed main-bottom exit threshold uses 1 ATR and a fixed structure-exit floor."""

import numpy as np
import pandas as pd
import pytest

from caisen.indicators import atr
from caisen.pattern_engine import main_bottoms as bottoms
from caisen.pattern_engine.session import (
    DailyRecognitionSession,
    recognize_daily_history,
)
from caisen.pattern_engine.pure_neckline import PureNecklineTracker
from caisen.research_config import (
    pure_neckline_bottom_experiment,
    recognition_experiment,
    resolve_named_experiment,
)
from caisen.schemas import Pattern, Pivot
from tests.test_pure_neckline import _build_3touch_scenario


def _evidence(pattern):
    payload = pattern.to_dict() if hasattr(pattern, "to_dict") else pattern
    return {item["code"]: item.get("value") for item in payload["evidence"]}


def _pure_result(bars):
    with recognition_experiment(pure_neckline_bottom_experiment()):
        return recognize_daily_history(bars, "000001", "stock", recognizer="boundary_first")


def _pure_confirmed(bars):
    result = _pure_result(bars)
    return next(
        pattern for pattern in result["patterns"]
        if pattern.pattern_type == "pure_neckline_bottom" and pattern.state == "confirmed"
    )


def test_pure_neckline_invalidation_reference_uses_one_atr_and_floor_max():
    frame = _build_3touch_scenario()
    dynamic_bars = frame.iloc[:186].copy()
    dynamic_pattern = _pure_confirmed(dynamic_bars)
    dynamic_reference = _evidence(dynamic_pattern)["invalidation_reference"]
    index = len(dynamic_bars) - 1
    previous_atr = float(atr(dynamic_bars, 14).iloc[index - 1])
    boundary = dynamic_pattern.neckline["slope"] * index + dynamic_pattern.neckline["intercept"]
    floor = 14.6 * 0.85

    assert dynamic_reference["boundary_kind"] == "frozen_neckline"
    assert dynamic_reference["boundary"] == pytest.approx(boundary)
    assert dynamic_reference["atr_multiple"] == pytest.approx(1.0)
    assert dynamic_reference["atr14_previous"] == pytest.approx(previous_atr)
    assert dynamic_reference["buffer"] == pytest.approx(previous_atr)
    assert dynamic_reference["dynamic_structure_exit_price"] == pytest.approx(boundary - previous_atr)
    assert dynamic_reference["structure_exit_floor"] == pytest.approx(floor)
    assert dynamic_reference["confirmation_close"] == pytest.approx(14.6)
    assert dynamic_reference["floor_fraction"] == pytest.approx(0.85)
    assert dynamic_reference["threshold"] == pytest.approx(
        max(dynamic_reference["dynamic_structure_exit_price"], floor)
    )
    assert dynamic_reference["threshold_basis"] == "dynamic"
    assert dynamic_reference["threshold"] == pytest.approx(
        dynamic_reference["dynamic_structure_exit_price"]
    )

    floor_bars = frame.iloc[:190].copy()
    floor_pattern = _pure_confirmed(floor_bars)
    floor_reference = _evidence(floor_pattern)["invalidation_reference"]
    assert floor_reference["dynamic_structure_exit_price"] < floor
    assert floor_reference["structure_exit_floor"] == pytest.approx(floor)
    assert floor_reference["threshold"] == pytest.approx(floor)
    assert floor_reference["threshold_basis"] == "floor"


def test_pure_neckline_live_invalidation_floor_prevents_indefinite_decline():
    session = DailyRecognitionSession("600999", "stock", tick_size=0.01)
    session.date_strings = [f"2025-01-{day:02d}" for day in range(1, 13)]
    session.atr_values = [0.2] * 12
    session.close_values = [10.0] + [8.6] * 10 + [8.4]
    session.high_values = [10.1] + [8.7] * 10 + [8.5]
    session.bars = [
        {"date": date, "close": close, "high": high}
        for date, close, high in zip(session.date_strings, session.close_values, session.high_values)
    ]
    tracker = PureNecklineTracker(
        "600999", "stock", "1d", 0.01,
        resolve_named_experiment("pure_neckline_bottom_v6_max_touch"),
        {},
    )
    pattern = Pattern(
        "pure-floor", "600999", "stock", "1d", "pure_neckline_bottom", "bullish", "confirmed",
        "2024-06-01", 0, confirmation_date="2025-01-01", last_observed_date="2025-01-01",
        neckline={"slope": -0.5, "intercept": 10.5}, targets=[],
        evidence=[
            {"code": "main_structure", "value": {"role": "main"}},
            {"code": "neckline_breakout", "value": {
                "date": "2025-01-01", "index": 0, "close": 10.0,
                "dynamic_structure_exit": {
                    "neckline": {"slope": -0.5, "intercept": 10.5},
                    "confirmation_index": 0,
                    "confirmation_atr14": 0.2,
                    "confirmation_close": 10.0,
                    "structure_exit_floor": 8.5,
                    "floor_fraction": 0.85,
                    "atr_multiple": 1.0,
                },
            }},
        ],
    )
    tracker.confirmed_patterns.append(pattern)

    tracker._advance_confirmed(session, 10)
    assert pattern.state == "confirmed"

    tracker._advance_confirmed(session, 11)
    assert pattern.state == "invalidated"
    evidence = _evidence(pattern)
    invalidation = evidence["neckline_invalidation"]
    assert invalidation["date"] == "2025-01-12"
    assert invalidation["threshold"] == pytest.approx(8.5)
    assert invalidation["dynamic_structure_exit_price"] == pytest.approx(5.0 - 0.2)
    assert invalidation["structure_exit_floor"] == pytest.approx(8.5)
    assert invalidation["threshold_basis"] == "floor"
    assert invalidation["atr_buffer"] == pytest.approx(0.2)
    assert invalidation["close"] == pytest.approx(8.4)
    lifecycle = session._attach_session_lifecycle(pattern)
    event = next(item for item in lifecycle["events"] if item["kind"] == "invalidated")
    assert event["threshold"] == pytest.approx(8.5)
    assert event["structure_exit_floor"] == pytest.approx(8.5)
    assert event["dynamic_structure_exit_price"] == pytest.approx(4.8)
    assert event["threshold_basis"] == "floor"
    assert event["reason"] == "close_below_instance_frozen_boundary"


def _session_with_confirmed_triangle(*, atr_value):
    session = DailyRecognitionSession("FIXTURE", "stock", tick_size=0.01)
    session.bars = [
        {"date": pd.Timestamp("2025-01-01"), "open": 10.6, "high": 10.8,
         "low": 10.4, "close": 10.6, "volume": 100},
        {"date": pd.Timestamp("2025-01-02"), "open": 10.5, "high": 10.6,
         "low": 10.3, "close": 10.45, "volume": 100},
    ]
    session.date_strings = ["2025-01-01", "2025-01-02"]
    session.low_values = [10.4, 10.3]
    session.high_values = [10.8, 10.6]
    session.close_values = [10.6, 10.45]
    session.atr_values = [atr_value, atr_value]
    points = (
        Pivot(0, "2025-01-01", 10.0, "low", 0, "2025-01-01", "2ATR|5%"),
        Pivot(1, "2025-01-02", 10.1, "low", 1, "2025-01-02", "2ATR|5%"),
    )
    pattern = Pattern(
        "instance", "FIXTURE", "stock", "1d", "triangle_bottom", "bullish", "confirmed",
        "2025-01-01", 0, confirmation_date="2025-01-01",
        last_observed_date="2025-01-01",
        neckline={"slope": 0.0, "intercept": 10.5},
        evidence=[
            {"code": "main_structure", "value": {
                "role": "main", "signal_eligible": True, "support_lower": 9.5,
                "terminal_state": None, "structure_end_date": "2025-01-01"}},
            {"code": "neckline_breakout", "value": {"date": "2025-01-01", "index": 0, "close": 10.6}},
            {"code": "neckline_invalidation", "value": None},
        ],
    )
    key = ("triangle_bottom", "2atr_5pct", ((0, "low"), (1, "low")))
    session.active[key] = {
        "family": "triangle_bottom", "scale": "2atr_5pct",
        "sequence": points, "pattern": pattern, "structure_known_at": 0,
    }
    return session, key, pattern


def test_session_confirmed_triangle_advance_uses_one_atr_threshold():
    session, key, pattern = _session_with_confirmed_triangle(atr_value=0.4)
    # 1 * 0.4 below 10.5 = 10.1; floor 10.6 * 0.85 = 9.01 is below dynamic.
    assert 10.45 > 10.5 - 1.0 * 0.4
    session._maintain_candidates()
    assert key in session.active
    assert pattern.state == "confirmed"

    session.bars.append({"date": pd.Timestamp("2025-01-03"), "open": 10.2, "high": 10.3,
                         "low": 10.0, "close": 10.05, "volume": 100})
    session.date_strings.append("2025-01-03")
    session.low_values.append(10.0)
    session.high_values.append(10.3)
    session.close_values.append(10.05)
    session.atr_values.append(0.4)
    session._maintain_candidates()

    assert key not in session.active
    current = next(item for item in session.retired_patterns.values()
                   if item.pattern_id == "instance")
    assert current.state == "invalidated"
    invalidation = _evidence(current)["neckline_invalidation"]
    assert invalidation["threshold"] == pytest.approx(10.1)
    assert invalidation["dynamic_structure_exit_price"] == pytest.approx(10.1)
    assert invalidation["structure_exit_floor"] == pytest.approx(10.6 * 0.85)
    assert invalidation["threshold_basis"] == "dynamic"
    assert invalidation["atr_buffer"] == pytest.approx(0.4)
    lifecycle = _evidence(current)["joint_lifecycle"]
    event = next(item for item in lifecycle["events"] if item["kind"] == "invalidated")
    assert event["threshold"] == pytest.approx(10.1)
    assert event["structure_exit_floor"] == pytest.approx(10.6 * 0.85)
    assert event["dynamic_structure_exit_price"] == pytest.approx(10.1)
    assert event["threshold_basis"] == "dynamic"


def test_session_confirmed_triangle_advance_floor_keeps_pattern_confirmed():
    session, key, pattern = _session_with_confirmed_triangle(atr_value=3.0)
    # dynamic = 10.5 - 3.0 = 7.5; floor = 9.01 binds.
    session.close_values[-1] = 9.05
    session.bars[-1]["close"] = 9.05
    session._maintain_candidates()
    assert key in session.active
    assert pattern.state == "confirmed"

    session.bars.append({"date": pd.Timestamp("2025-01-03"), "open": 9.0, "high": 9.1,
                         "low": 8.9, "close": 9.0, "volume": 100})
    session.date_strings.append("2025-01-03")
    session.low_values.append(8.9)
    session.high_values.append(9.1)
    session.close_values.append(9.0)
    session.atr_values.append(3.0)
    session._maintain_candidates()

    assert key not in session.active
    current = next(item for item in session.retired_patterns.values()
                   if item.pattern_id == "instance")
    invalidation = _evidence(current)["neckline_invalidation"]
    assert invalidation["threshold"] == pytest.approx(10.6 * 0.85)
    assert invalidation["threshold_basis"] == "floor"
    assert invalidation["dynamic_structure_exit_price"] == pytest.approx(7.5)


def test_triangle_bottom_historical_recompute_uses_one_atr_and_floor(monkeypatch):
    dates = pd.DatetimeIndex(pd.bdate_range("2018-01-01", periods=222))
    date_strings = list(dates.strftime("%Y-%m-%d"))
    frame = pd.DataFrame({
        "date": dates,
        "open": 3.5,
        "high": 4.0,
        "low": 3.0,
        "close": 3.5,
        "volume": 1_000_000.0,
    })
    frame.loc[110, "high"] = 4.2
    frame.loc[155, "high"] = 4.1
    frame.loc[220, ["open", "high", "low", "close"]] = [6.1, 6.3, 6.0, 6.2]
    frame.loc[221, ["open", "high", "low", "close"]] = [4.9, 5.0, 4.7, 4.8]
    atr_values = np.full(len(frame), 2.0)
    atr_values[126] = 0.5

    def pivot(index, kind, price):
        return Pivot(
            index, date_strings[index], price, kind,
            index + 1, date_strings[index + 1], "2ATR",
        )

    sequence = [
        pivot(50, "low", 3.0),
        pivot(110, "high", 4.2),
        pivot(125, "low", 3.2),
        pivot(155, "high", 4.1),
        pivot(190, "low", 3.4),
    ]
    upper_line = bottoms._line((110, 4.2), (155, 4.1))
    candidate = {
        "line": upper_line,
        "score": (2, 45, 0.0, 156),
        "frozen_index": 156,
        "tests": [
            {
                "pair_id": "4.2",
                "pivot_index": index,
                "pivot_date": date_strings[index],
                "level": bottoms._at(upper_line, index),
                "known_index": index + 1,
                "known_date": date_strings[index + 1],
                "tolerance": 2.0,
                "coverage_start_index": 110,
                "coverage_end_index": 156,
                "coverage_start_date": date_strings[110],
                "coverage_end_date": date_strings[156],
                "coverage_max_excess": 0.0,
                "test_span_bars": 45,
                "selection_score": (2, 45, 0.0, 156),
            }
            for index in (110, 155)
        ],
    }
    monkeypatch.setattr(bottoms, "_independent_neckline_tests", lambda *args, **kwargs: [candidate])
    monkeypatch.setattr(
        bottoms, "_neckline_formation_coverage",
        lambda *args, **kwargs: {
            "passed": True, "start_index": 110, "end_index": 156,
            "maximum_excess": 0.0, "reason": "formation_covered",
        },
    )
    monkeypatch.setattr(bottoms, "_triangle_boundaries_intact", lambda *args, **kwargs: True)

    [pattern] = bottoms._make_main_pattern(
        frame, "fixture", "stock", "1d", "triangle_bottom", sequence,
        sequence, atr_values, 0.01, "2atr_5pct", "5y",
    )
    assert pattern.state == "invalidated"
    evidence = _evidence(pattern)
    invalidation = evidence["neckline_invalidation"]
    line_value = bottoms._at(upper_line, 221)
    dynamic_price = line_value - 2.0
    floor = 6.2 * 0.85
    assert invalidation["date"] == date_strings[221]
    assert invalidation["threshold"] == pytest.approx(floor)
    assert invalidation["dynamic_structure_exit_price"] == pytest.approx(dynamic_price)
    assert invalidation["structure_exit_floor"] == pytest.approx(floor)
    assert invalidation["threshold_basis"] == "floor"
    assert invalidation["atr_buffer"] == pytest.approx(2.0)
    assert invalidation["atr_multiple"] == pytest.approx(1.0)
    assert invalidation["close"] == pytest.approx(4.8)
    breakout = evidence["neckline_breakout"]
    assert breakout["dynamic_structure_exit"]["neckline"] == upper_line
    assert breakout["dynamic_structure_exit"]["confirmation_close"] == pytest.approx(6.2)


def _manual_wilder_atr(bars):
    values = []
    previous_close = None
    value = None
    for row in bars.to_dict("records"):
        high, low, close = float(row["high"]), float(row["low"]), float(row["close"])
        true_range = max(
            high - low,
            abs(high - previous_close) if previous_close is not None else 0.0,
            abs(low - previous_close) if previous_close is not None else 0.0,
        )
        value = true_range if value is None else value + (true_range - value) / 14.0
        values.append(float(value))
        previous_close = close
    return values


def _main_bottom_signal(pattern_type, pattern_id="main", **overrides):
    bars = pd.DataFrame([
        ("2024-01-01", 10.0, 10.2, 9.9, 10.0),
        ("2024-01-02", 10.0, 10.2, 9.9, 10.0),
        ("2024-01-03", 10.0, 10.4, 9.9, 10.2),
        ("2024-01-04", 10.3, 10.4, 10.1, 10.25),
        ("2024-01-05", 10.2, 10.3, 9.9, 10.0),
        ("2024-01-08", 10.0, 10.0, 9.55, 9.6),
        ("2024-01-09", 9.55, 9.7, 9.5, 9.6),
    ], columns=pd.Index(["date", "open", "high", "low", "close"])).assign(volume=1000)
    atr_values = _manual_wilder_atr(bars)
    line = {"slope": 0.0, "intercept": 10.0}
    from caisen.pattern_engine.primitives import build_main_bottom_dynamic_exit
    pattern = {
        "pattern_id": pattern_id,
        "pattern_type": pattern_type,
        "direction": "bullish",
        "state": "confirmed",
        "confirmed_at": 2,
        "confirmation_date": "2024-01-03",
        "neckline": line,
        "key_points": {},
        "targets": [20.0],
        "evidence": [
            {"code": "targets", "value": {"prices": [20.0], "available": True}},
            {"code": "main_structure", "value": {
                "role": "main", "signal_eligible": True, "support_lower": 9.0,
                "neckline": line,
            }},
            {"code": "neckline_breakout", "value": {
                "date": "2024-01-03", "index": 2, "close": 10.2,
                "frozen_neckline": 10.0, "required_close": 10.25,
                "atr14_previous": atr_values[1],
                "dynamic_structure_exit": build_main_bottom_dynamic_exit(
                    line, 2, atr_values[2], 10.2, tick_size=0.01),
            }},
        ],
    }
    pattern.update(overrides)
    signal = {
        "signal_date": "2024-01-03",
        "entry_date": "2024-01-04",
        "pattern_ids": [pattern_id],
        "pattern_types": [pattern_type],
        "pattern": pattern,
        "patterns": [pattern],
    }
    return bars, atr_values, pattern, signal


@pytest.mark.parametrize("pattern_type", ["pure_neckline_bottom", "triangle_bottom"])
def test_backtest_main_bottom_structure_exit_schedules_next_open(pattern_type):
    from caisen.backtest import simulate_fixed_trades

    bars, atr_values, pattern, signal = _main_bottom_signal(pattern_type)
    [trade] = simulate_fixed_trades(bars, [signal])["trades"]

    signal_index = 5
    expected_dynamic = 10.0 - atr_values[signal_index - 1]
    expected_floor = 10.3 * 0.92
    expected_threshold = max(expected_dynamic, expected_floor)
    assert trade["entry_price"] == pytest.approx(10.3)
    assert trade["structure_exit_signal_date"] == "2024-01-08"
    assert trade["structure_exit_signal_close"] == pytest.approx(9.6)
    assert trade["structure_exit_signal_dynamic_price"] == pytest.approx(expected_dynamic)
    assert trade["structure_exit_signal_floor"] == pytest.approx(expected_floor)
    assert trade["structure_exit_signal_price"] == pytest.approx(expected_threshold)
    assert trade["structure_exit_signal_threshold_basis"] == "dynamic"
    assert trade["exit_reason"] == "structure_exit"
    assert trade["exit_date"] == "2024-01-09"
    assert trade["exit_price"] == pytest.approx(9.55)


@pytest.mark.parametrize("pattern_type", ["pure_neckline_bottom", "triangle_bottom"])
def test_backtest_main_bottom_floor_clamps_and_preserves_gap_stop_priority(pattern_type):
    from caisen.backtest import simulate_fixed_trades

    bars, atr_values, pattern, signal = _main_bottom_signal(pattern_type)
    bars.loc[2, ["high", "low", "close"]] = [10.2, 9.9, 10.2]
    bars.loc[3, ["open", "high", "low", "close"]] = [10.3, 10.4, 9.2, 9.4]
    bars.loc[4, ["open", "high", "low", "close"]] = [9.6, 9.7, 9.5, 9.6]
    line = {"slope": 0.0, "intercept": 9.2}
    pattern["neckline"] = line
    breakout = pattern["evidence"][2]["value"]
    breakout["dynamic_structure_exit"] = {
        **breakout["dynamic_structure_exit"],
        "neckline": line,
    }
    atr_values_after = _manual_wilder_atr(bars)
    breakout["dynamic_structure_exit"]["confirmation_atr14"] = atr_values_after[2]
    [trade] = simulate_fixed_trades(bars, [signal])["trades"]
    floor = 10.3 * 0.92
    expected_dynamic = 9.2 - atr_values_after[2]

    assert expected_dynamic < floor
    assert trade["structure_exit_signal_date"] == "2024-01-04"
    assert trade["structure_exit_signal_dynamic_price"] == pytest.approx(expected_dynamic)
    assert trade["structure_exit_signal_floor"] == pytest.approx(floor)
    assert trade["structure_exit_signal_price"] == pytest.approx(floor)
    assert trade["structure_exit_signal_threshold_basis"] == "floor"
    assert trade["exit_reason"] == "structure_exit"
    assert trade["exit_date"] == "2024-01-05"
    assert trade["exit_price"] == pytest.approx(9.6)

    gapped = bars.copy()
    gapped.loc[4, ["open", "high", "low", "close"]] = [9.4, 9.5, 9.3, 9.4]
    [gap_trade] = simulate_fixed_trades(gapped, [signal])["trades"]
    assert gap_trade["structure_exit_signal_date"] == "2024-01-04"
    assert gap_trade["exit_reason"] == "stop_loss"
    assert gap_trade["exit_date"] == "2024-01-05"
    assert gap_trade["exit_price"] == pytest.approx(9.4)


@pytest.mark.parametrize(
    ("high", "low", "expected_exit"),
    [(20.5, 9.55, "take_profit"), (10.3, 9.1, "stop_loss")],
)
def test_backtest_main_bottom_intraday_target_and_stop_beat_structure_exit(
    high, low, expected_exit
):
    from caisen.backtest import simulate_fixed_trades

    bars, _, _, signal = _main_bottom_signal("pure_neckline_bottom")
    bars.loc[5, ["open", "high", "low", "close"]] = [10.0, high, low, 9.6]
    [trade] = simulate_fixed_trades(bars, [signal])["trades"]
    assert trade["exit_reason"] == expected_exit
    assert trade["exit_date"] == "2024-01-08"
    assert "structure_exit_signal_date" not in trade


def test_backtest_main_bottom_derives_dynamic_exit_without_stored_metadata():
    from caisen.backtest import simulate_fixed_trades

    bars, atr_values, pattern, signal = _main_bottom_signal("pure_neckline_bottom")
    breakout = pattern["evidence"][2]["value"]
    breakout.pop("dynamic_structure_exit")
    [trade] = simulate_fixed_trades(bars, [signal])["trades"]
    expected_dynamic = 10.0 - atr_values[4]
    assert trade["structure_exit_signal_date"] == "2024-01-08"
    assert trade["structure_exit_signal_dynamic_price"] == pytest.approx(expected_dynamic)
    assert trade["structure_exit_signal_floor"] == pytest.approx(10.3 * 0.92)


def test_trade_plan_main_bottom_exposes_dynamic_structure_exit_with_floor():
    from caisen.plans import build_trade_plan

    bars = pd.DataFrame({
        "date": ["2025-01-09", "2025-01-10"],
        "open": [10.0, 10.0],
        "high": [10.1, 10.1],
        "low": [9.9, 9.9],
        "close": [10.0, 10.0],
    })
    line = {"slope": 0.0, "intercept": 9.0}
    pattern = {
        "pattern_id": "main-plan",
        "pattern_type": "triangle_bottom",
        "direction": "bullish",
        "state": "confirmed",
        "confirmation_date": "2025-01-10",
        "confirmed_at": 1,
        "neckline": line,
        "targets": [13.0],
        "evidence": [
            {"code": "targets", "value": {"prices": [13.0], "available": True}},
            {"code": "main_structure", "value": {
                "role": "main", "signal_eligible": True, "support_lower": 8.5,
                "support_upper": 9.0, "neckline": line,
                "first_trough_date": "2024-01-01", "latest_anchor_date": "2024-09-01",
            }},
            {"code": "neckline_breakout", "value": {
                "date": "2025-01-10", "index": 1, "close": 10.0,
                "frozen_neckline": 9.0,
                "dynamic_structure_exit": {
                    "neckline": line,
                    "confirmation_index": 1,
                    "confirmation_atr14": 1.0,
                    "confirmation_close": 10.0,
                    "structure_exit_floor": 8.5,
                    "floor_fraction": 0.85,
                    "atr_multiple": 1.0,
                    "tick_size": 0.01,
                },
            }},
        ],
    }
    plan = build_trade_plan(pattern, 10.0, bars=bars)
    dynamic_exit = plan["dynamic_structure_exit"]
    assert dynamic_exit["neckline"] == line
    assert dynamic_exit["structure_exit_floor"] == pytest.approx(8.5)
    assert dynamic_exit["next_session_dynamic_price"] == pytest.approx(8.0)
    assert dynamic_exit["next_session_price"] == pytest.approx(8.5)
    assert dynamic_exit["next_session_threshold_basis"] == "floor"


def test_scan_and_backtest_main_bottom_structure_exit_match_when_floor_aligns():
    from caisen.backtest import simulate_fixed_trades

    frame = _build_3touch_scenario().iloc[:186].copy()
    confirmation_close = 14.6
    aligned_entry = confirmation_close * 0.85 / 0.92
    decline_rows = pd.DataFrame([
        {
            "date": date,
            "open": opening,
            "high": opening + 0.15,
            "low": opening - 0.15,
            "close": close,
            "volume": 1_000_000.0,
        }
        for date, opening, close in (
            ("2023-09-19", aligned_entry, 13.7),
            ("2023-09-20", 13.5, 12.2),
            ("2023-09-21", 12.5, 12.6),
        )
    ])
    full_frame = pd.concat([frame, decline_rows], ignore_index=True)
    full = _pure_result(full_frame)
    signal = next(s for s in full["signals"]
                  if "pure_neckline_bottom" in s["pattern_types"])
    pattern = next(p for p in full["patterns"]
                   if p.pattern_type == "pure_neckline_bottom"
                   and p.pattern_id == signal["primary_pattern_id"])
    assert pattern.state == "invalidated"
    evidence = _evidence(pattern)
    assert "invalidation_reference" not in evidence
    invalidation = evidence["neckline_invalidation"]
    lifecycle_event = next(item for item in evidence["joint_lifecycle"]["events"]
                           if item["kind"] == "invalidated")
    [trade] = simulate_fixed_trades(full_frame, [signal])["trades"]

    assert trade["structure_exit_signal_date"] == invalidation["date"] == "2023-09-20"
    assert trade["structure_exit_signal_price"] == pytest.approx(invalidation["threshold"])
    assert trade["structure_exit_signal_dynamic_price"] == pytest.approx(
        invalidation["dynamic_structure_exit_price"]
    )
    assert invalidation["atr_multiple"] == pytest.approx(1.0)
    assert invalidation["dynamic_structure_exit_price"] == pytest.approx(
        invalidation["boundary"] - invalidation["atr_buffer"]
    )
    assert invalidation["threshold"] == pytest.approx(confirmation_close * 0.85)
    assert trade["structure_exit_signal_floor"] == pytest.approx(invalidation["structure_exit_floor"])
    assert invalidation["threshold_basis"] == "floor"
    assert lifecycle_event["threshold"] == pytest.approx(invalidation["threshold"])
    assert lifecycle_event["dynamic_structure_exit_price"] == pytest.approx(
        invalidation["dynamic_structure_exit_price"]
    )
    assert lifecycle_event["structure_exit_floor"] == pytest.approx(
        invalidation["structure_exit_floor"]
    )
    assert lifecycle_event["threshold_basis"] == "floor"
    assert trade["exit_reason"] == "structure_exit"
    assert trade["exit_date"] == "2023-09-21"
