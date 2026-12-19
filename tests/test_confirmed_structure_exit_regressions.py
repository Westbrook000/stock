"""Cross-pattern regressions for confirmed structure exits, forming rules, and parity."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from caisen.backtest import simulate_fixed_trades
from caisen.indicators import atr
from caisen.pattern_engine import main_bottoms as bottoms
from caisen.pattern_engine.session import DailyRecognitionSession, recognize_daily_history
from caisen.plans import build_trade_plan
from caisen.research_config import (
    MARKET_RECOGNITION_EXPERIMENT,
    recognition_experiment,
    resolve_named_experiment,
)
from caisen.schemas import Pattern, Pivot
from tests.flag_bars import _make_bull_flag_v2_bars
from tests.test_support_spring import _core_spring_config, _make_spring_bars
from tests.test_support_spring_target_policy import _make_bars, _spring_pattern, _spring_signal
from tests.test_triangle_top import _make_triangle_top_bars


def _evidence(pattern):
    payload = pattern.to_dict() if hasattr(pattern, "to_dict") else pattern
    return {item["code"]: item.get("value") for item in payload["evidence"]}


def _next_business_dates(last_date, count=1):
    start = pd.Timestamp(last_date)
    return [
        str(value)[:10]
        for value in pd.bdate_range(start=start, periods=count + 1)[1:]
    ]


def _historical_triangle_pattern(frame, atr_values, monkeypatch):
    date_strings = [str(pd.Timestamp(value).date()) for value in frame["date"]]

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
    return pattern


def test_support_spring_recognition_invalidation_keeps_half_atr_without_floor():
    bars = _make_spring_bars()
    with recognition_experiment(_core_spring_config()):
        initial = recognize_daily_history(bars, "000001", "stock")
    pattern = next(
        item for item in initial["patterns"]
        if item.pattern_type == "support_spring" and item.state == "confirmed"
    )
    previous_atr = float(atr(bars, 14).iloc[-1])
    half_atr_threshold = pattern.invalidation - 0.5 * previous_atr
    one_atr_threshold = pattern.invalidation - previous_atr
    close = (half_atr_threshold + one_atr_threshold) / 2
    next_date = _next_business_dates(bars["date"].iloc[-1])[0]
    extra = pd.DataFrame([{
        "date": next_date,
        "open": close + 0.01,
        "high": close + 0.03,
        "low": close - 0.02,
        "close": close,
        "volume": 100_000.0,
    }])
    extended = pd.concat([bars, extra], ignore_index=True)
    extended.attrs["quality"] = {"tick_size": 0.01}

    with recognition_experiment(_core_spring_config()):
        result = recognize_daily_history(extended, "000001", "stock")
    updated = next(item for item in result["patterns"] if item.pattern_type == "support_spring")
    invalidation = next(
        item["value"] for item in updated.evidence if item["code"] == "structure_invalidation"
    )

    assert close > one_atr_threshold
    assert close < half_atr_threshold
    assert updated.state == "invalidated"
    assert invalidation["date"] == next_date
    assert invalidation["threshold"] == pytest.approx(half_atr_threshold)
    assert invalidation["reason"] == "close_below_spring_low"
    assert "dynamic_structure_exit_price" not in invalidation
    assert "structure_exit_floor" not in invalidation


@pytest.mark.parametrize(
    ("trigger_bar", "expected_exit", "expected_price"),
    [
        (("2025-01-07", 9.45, 12.20, 9.40, 12.10), "take_profit", 12.0),
        (("2025-01-07", 9.45, 9.50, 9.15, 9.20), "stop_loss", 9.2),
    ],
)
def test_support_spring_backtest_keeps_20pct_target_and_8pct_stop_without_structure_exit(
    trigger_bar, expected_exit, expected_price
):
    bars = _make_bars([
        ("2025-01-02", 9.95, 10.15, 9.90, 10.10),
        ("2025-01-03", 10.0, 10.2, 9.95, 10.15),
        ("2025-01-06", 10.0, 10.05, 9.35, 9.40),
        trigger_bar,
    ])
    pattern = _spring_pattern()
    before_decline = bars.iloc[:2]
    spring_threshold = 10.0 - 0.5 * float(atr(before_decline, 14).iloc[-1])
    assert bars.iloc[2]["close"] < spring_threshold
    assert bars.iloc[2]["close"] > 10.0 * 0.92

    [trade] = simulate_fixed_trades(bars, [_spring_signal(pattern)])["trades"]

    assert trade["entry_price"] == pytest.approx(10.0)
    assert trade["stop_price"] == pytest.approx(9.2)
    assert trade["target_price"] == pytest.approx(12.0)
    assert trade["exit_reason"] == expected_exit
    assert trade["exit_date"] == "2025-01-07"
    assert trade["exit_price"] == pytest.approx(expected_price)
    assert "structure_exit_signal_date" not in trade


def test_triangle_top_recognition_invalidation_keeps_half_atr_without_floor():
    bars = _make_triangle_top_bars(prior_high_spike=25.0, breakout_mode="up")
    prefix = bars.iloc[:48].copy()
    with recognition_experiment(resolve_named_experiment("v8_triangle_top_only")):
        initial = recognize_daily_history(prefix, "000001", "stock")
    pattern = next(
        item for item in initial["patterns"]
        if item.pattern_type == "triangle_top" and item.state == "confirmed"
    )
    previous_atr = float(atr(prefix, 14).iloc[-1])
    trigger_index = len(prefix)
    boundary = pattern.neckline["slope"] * trigger_index + pattern.neckline["intercept"]
    half_atr_threshold = boundary - 0.5 * previous_atr
    one_atr_threshold = boundary - previous_atr
    close = (half_atr_threshold + one_atr_threshold) / 2
    next_date = _next_business_dates(prefix["date"].iloc[-1])[0]
    extra = pd.DataFrame([{
        "date": next_date,
        "open": boundary + 0.10,
        "high": boundary + 0.15,
        "low": close - 0.05,
        "close": close,
        "volume": 100_000.0,
    }])
    extended = pd.concat([prefix, extra], ignore_index=True)
    extended.attrs["quality"] = {"tick_size": 0.01}

    with recognition_experiment(resolve_named_experiment("v8_triangle_top_only")):
        result = recognize_daily_history(extended, "000001", "stock")
    updated = next(item for item in result["patterns"] if item.pattern_type == "triangle_top")

    assert close > one_atr_threshold
    assert close < half_atr_threshold
    assert close > float(prefix["close"].iloc[-1]) * 0.85
    assert updated.state == "invalidated"
    assert updated.last_observed_date == next_date
    assert "invalidation_reference" not in _evidence(updated)


@pytest.mark.parametrize(
    ("second_day", "expected_exit", "expected_price"),
    [
        (("2025-03-12", 11.45, 13.85, 11.40, 13.80), "take_profit", 13.741809090909092),
        (("2025-03-12", 11.45, 11.55, 11.10, 11.15), "stop_loss", 11.2148),
    ],
)
def test_triangle_top_backtest_keeps_target_and_stop_without_structure_exit(
    second_day, expected_exit, expected_price
):
    bars = _make_triangle_top_bars(prior_high_spike=25.0, breakout_mode="up")
    prefix = bars.iloc[:48].copy()
    with recognition_experiment(resolve_named_experiment("v8_triangle_top_only")):
        result = recognize_daily_history(prefix, "000001", "stock")
    signal = dict(next(
        item for item in result["signals"] if "triangle_top" in item["pattern_types"]
    ))
    signal["entry_date"] = "2025-03-11"
    confirmation_close = float(prefix["close"].iloc[-1])
    full_bars = pd.concat([
        prefix,
        pd.DataFrame([
            {
                "date": "2025-03-11", "open": confirmation_close + 0.02,
                "high": confirmation_close + 0.10, "low": 11.35, "close": 11.40,
                "volume": 1_000_000.0,
            },
            {
                "date": second_day[0], "open": second_day[1], "high": second_day[2],
                "low": second_day[3], "close": second_day[4], "volume": 1_000_000.0,
            },
        ]),
    ], ignore_index=True)
    full_bars.attrs["quality"] = {"tick_size": 0.01}

    [trade] = simulate_fixed_trades(full_bars, [signal])["trades"]

    assert trade["entry_date"] == "2025-03-11"
    assert trade["entry_price"] == pytest.approx(confirmation_close + 0.02)
    assert trade["exit_reason"] == expected_exit
    assert trade["exit_date"] == "2025-03-12"
    assert trade["exit_price"] == pytest.approx(expected_price)
    assert "structure_exit_signal_date" not in trade
    assert "structure_exit_price" not in trade


def test_forming_bull_flag_still_uses_forming_duration_expiry():
    base_config = resolve_named_experiment(MARKET_RECOGNITION_EXPERIMENT)
    assert base_config is not None
    config = replace(
        base_config,
        bull_flag_v2_flag_max_bars=20,
        bull_flag_v2_pole_max_bars=30,
    )
    frame = _make_bull_flag_v2_bars(
        osc_scale=2.3, clear_hi0_offset=None, flag_bars=20,
        retrace_pct=0.35, total_days=80,
    )
    latest_channel_index = 27 + 20
    prefix = frame.iloc[: latest_channel_index + 1].copy()
    with recognition_experiment(config):
        prefix_result = recognize_daily_history(
            prefix, "000001", "stock", scan_pattern_types={"bull_flag"}
        )
    assert prefix_result["signals"] == []
    forming = next(
        item for item in prefix_result["patterns"] if item.state == "forming"
    )
    next_date = _next_business_dates(prefix["date"].iloc[-1])[0]
    extended = pd.concat([
        prefix,
        pd.DataFrame([{
            "date": next_date, "open": 11.45, "high": 11.50,
            "low": 11.35, "close": 11.40, "volume": 1_000_000.0,
        }]),
    ], ignore_index=True)

    with recognition_experiment(config):
        result = recognize_daily_history(
            extended, "000001", "stock", scan_pattern_types={"bull_flag"}
        )
    expired = next(
        item for item in result["patterns"]
        if item.pattern_type == "bull_flag" and item.state == "expired"
    )
    lifecycle = _evidence(expired)["flag_lifecycle"]
    event = lifecycle["events"][-1]

    assert event["kind"] == "expired"
    assert event["reason"] == "flag_max_duration"
    assert event["date"] == next_date
    assert forming.pattern_id.startswith("000001-1d-bull_flag-")


@pytest.mark.parametrize("pattern_type", ["pure_neckline_bottom", "triangle_bottom"])
def test_forming_main_bottom_invalidation_keeps_half_atr_structural_support(pattern_type):
    session = DailyRecognitionSession("FIXTURE", "stock", tick_size=0.01)
    session.bars = [
        {"date": pd.Timestamp("2025-01-01"), "open": 10.4, "high": 10.6,
         "low": 10.2, "close": 10.4, "volume": 100},
        {"date": pd.Timestamp("2025-01-02"), "open": 10.4, "high": 10.5,
         "low": 9.35, "close": 9.4, "volume": 100},
    ]
    session.date_strings = ["2025-01-01", "2025-01-02"]
    session.low_values = [10.2, 9.35]
    session.high_values = [10.6, 10.5]
    session.close_values = [10.4, 9.4]
    session.atr_values = [0.4, 0.4]
    pattern = Pattern(
        "forming", "FIXTURE", "stock", "1d", pattern_type, "bullish", "forming",
        "2025-01-01", None, last_observed_date="2025-01-01",
        neckline={"slope": 0.0, "intercept": 10.5},
        evidence=[
            {"code": "main_structure", "value": {
                "role": "main", "signal_eligible": False,
                "support_lower": 9.5, "terminal_state": None}},
            {"code": "neckline_invalidation", "value": None},
        ],
    )
    key = (pattern_type, "2atr_5pct", ((0, "low"), (1, "low")))
    session.active[key] = {
        "family": pattern_type,
        "scale": "2atr_5pct",
        "sequence": (
            Pivot(0, "2025-01-01", 9.0, "low", 0, "2025-01-01", "2ATR"),
            Pivot(1, "2025-01-02", 9.1, "low", 1, "2025-01-02", "2ATR"),
        ),
        "pattern": pattern,
        "structure_known_at": 0,
    }
    session._maintain_candidates()
    assert pattern.state == "forming"

    session.bars.append({
        "date": pd.Timestamp("2025-01-03"), "open": 9.3, "high": 9.35,
        "low": 9.15, "close": 9.2, "volume": 100,
    })
    session.date_strings.append("2025-01-03")
    session.low_values.append(9.15)
    session.high_values.append(9.35)
    session.close_values.append(9.2)
    session.atr_values.append(0.4)
    session._maintain_candidates()

    invalidating_close = 9.2
    assert invalidating_close < 9.5 - 0.5 * 0.4
    assert invalidating_close > 9.5 - 1.0 * 0.4
    assert pattern.state == "invalidated"
    invalidation = _evidence(pattern)["structure_invalidation"]
    assert invalidation["date"] == "2025-01-03"
    assert invalidation["level"] == pytest.approx(9.5)
    assert invalidation["threshold"] == pytest.approx(9.3)
    assert invalidation["atr_buffer"] == pytest.approx(0.2)
    assert invalidation["reason"] == "close_below_instance_structural_support"
    assert "dynamic_structure_exit_price" not in invalidation
    assert "structure_exit_floor" not in invalidation


def test_bull_flag_plan_and_backtest_floor_clamp_share_threshold_and_next_open_exit():
    pattern = {
        "pattern_id": "flag-floor-parity",
        "pattern_type": "bull_flag",
        "direction": "bullish",
        "state": "confirmed",
        "confirmation_date": "2025-01-10",
        "key_points": {"pivot_1": 8, "pivot_2": 10, "pivot_5": 8.5},
        "neckline": {"slope": 0.0, "intercept": 8.0},
        "targets": [],
        "evidence": [{"code": "flag_breakout", "value": {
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
        }}],
    }
    entry_price = 8.5 / 0.92
    bars = pd.DataFrame(
        [
            ("2025-01-10", 10.0, 10.2, 9.9, 10.0),
            ("2025-01-13", entry_price, 9.4, 8.3, 8.4),
            ("2025-01-14", 8.6, 8.7, 8.5, 8.6),
        ],
        columns=pd.Index(["date", "open", "high", "low", "close"]),
    ).assign(volume=1000)
    plan = build_trade_plan(pattern, 10.0, bars=bars.iloc[:1])
    dynamic_plan = plan["dynamic_structure_exit"]
    assert dynamic_plan["next_session_dynamic_price"] == pytest.approx(7.0)
    assert dynamic_plan["structure_exit_floor"] == pytest.approx(8.5)
    assert dynamic_plan["next_session_price"] == pytest.approx(8.5)
    assert dynamic_plan["next_session_threshold_basis"] == "floor"

    signal = {
        "signal_date": "2025-01-10",
        "entry_date": "2025-01-13",
        "pattern_ids": [pattern["pattern_id"]],
        "pattern_types": ["bull_flag"],
        "pattern": pattern,
        "patterns": [pattern],
    }
    [trade] = simulate_fixed_trades(bars, [signal])["trades"]

    assert trade["entry_price"] == pytest.approx(entry_price)
    assert trade["structure_exit_signal_date"] == "2025-01-13"
    assert trade["structure_exit_signal_price"] == pytest.approx(
        dynamic_plan["next_session_price"]
    )
    assert trade["structure_exit_signal_dynamic_price"] == pytest.approx(
        dynamic_plan["next_session_dynamic_price"]
    )
    assert trade["structure_exit_signal_floor"] == pytest.approx(
        dynamic_plan["structure_exit_floor"]
    )
    assert trade["structure_exit_signal_threshold_basis"] == "floor"
    assert trade["exit_reason"] == "structure_exit"
    assert trade["exit_date"] == "2025-01-14"
    assert trade["exit_price"] == pytest.approx(8.6)


def test_triangle_bottom_scan_and_backtest_dynamic_exit_parity():
    source = Path(__file__).parent / "fixtures" / "main_bottoms" / "R02-000008.csv"
    full_bars = pd.read_csv(source, parse_dates=["date"])
    prefix = full_bars.iloc[:429].copy()
    config = resolve_named_experiment(MARKET_RECOGNITION_EXPERIMENT)
    with recognition_experiment(config):
        prefix_result = recognize_daily_history(prefix, "000008", "stock")
    signal = next(
        item for item in prefix_result["signals"]
        if "triangle_bottom" in item["pattern_types"]
    )
    pattern = signal["patterns"][0]
    breakout = next(
        item["value"] for item in pattern["evidence"] if item["code"] == "neckline_breakout"
    )
    confirmation_close = float(breakout["close"])
    confirmation_floor = confirmation_close * 0.85
    trigger_index = int(pattern["confirmed_at"]) + 1
    previous_atr = float(atr(prefix, 14).iloc[-1])
    boundary = (
        pattern["neckline"]["slope"] * trigger_index + pattern["neckline"]["intercept"]
    )
    expected_dynamic = boundary - previous_atr
    expected_threshold = max(expected_dynamic, confirmation_floor)
    assert expected_threshold == pytest.approx(expected_dynamic)
    assert expected_dynamic > confirmation_floor
    trigger_close = (confirmation_floor + expected_dynamic) / 2
    entry_price = confirmation_floor / 0.92
    trigger_date, exit_date = _next_business_dates(prefix["date"].iloc[-1], count=2)
    appended = pd.DataFrame([
        {
            "date": trigger_date, "open": entry_price, "high": confirmation_close - 0.15,
            "low": trigger_close - 0.05, "close": trigger_close, "volume": 1_000_000.0,
        },
        {
            "date": exit_date, "open": trigger_close + 0.05, "high": trigger_close + 0.10,
            "low": trigger_close, "close": trigger_close + 0.05, "volume": 1_000_000.0,
        },
    ])
    extended = pd.concat([prefix, appended], ignore_index=True)
    extended.attrs["quality"] = {"tick_size": 0.01}

    with recognition_experiment(config):
        full_result = recognize_daily_history(extended, "000008", "stock")
    scanned = next(
        item for item in full_result["patterns"] if item.pattern_id == pattern["pattern_id"]
    )
    invalidation = _evidence(scanned)["neckline_invalidation"]
    assert scanned.state == "invalidated"
    assert scanned.last_observed_date == trigger_date
    assert invalidation["date"] == trigger_date
    assert invalidation["atr_multiple"] == pytest.approx(1.0)
    assert invalidation["dynamic_structure_exit_price"] == pytest.approx(expected_dynamic)
    assert invalidation["structure_exit_floor"] == pytest.approx(confirmation_floor)
    assert invalidation["threshold"] == pytest.approx(expected_threshold)
    assert invalidation["threshold_basis"] == "dynamic"

    signal_payload = dict(signal)
    signal_payload["entry_date"] = trigger_date
    [trade] = simulate_fixed_trades(extended, [signal_payload])["trades"]
    assert trade["entry_price"] == pytest.approx(entry_price)
    assert trade["structure_exit_signal_date"] == invalidation["date"]
    assert trade["structure_exit_signal_close"] == pytest.approx(trigger_close)
    assert trade["structure_exit_signal_price"] == pytest.approx(invalidation["threshold"])
    assert trade["structure_exit_signal_dynamic_price"] == pytest.approx(
        invalidation["dynamic_structure_exit_price"]
    )
    assert trade["structure_exit_signal_floor"] == pytest.approx(
        invalidation["structure_exit_floor"]
    )
    assert trade["structure_exit_signal_threshold_basis"] == invalidation["threshold_basis"]
    assert trade["exit_reason"] == "structure_exit"
    assert trade["exit_date"] == exit_date
    assert trade["exit_price"] == pytest.approx(trigger_close + 0.05)


def test_runtime_confirmed_triangle_attempt_metadata_survives_scan_summary():
    from caisen.scan_summary import representative_patterns

    source = Path(__file__).parent / "fixtures" / "main_bottoms" / "R02-000008.csv"
    frame = pd.read_csv(source, parse_dates=["date"]).iloc[:429].copy()
    start_index, confirmation_index = 427, 428
    frame.loc[start_index, "close"] = 3.18
    frame.loc[start_index, "high"] = 3.19
    frame.attrs["quality"] = {"tick_size": 0.01}
    config = resolve_named_experiment(MARKET_RECOGNITION_EXPERIMENT)
    with recognition_experiment(config):
        result = recognize_daily_history(frame, "000008", "stock")
    signal = next(
        item for item in result["signals"] if "triangle_bottom" in item["pattern_types"]
    )
    pattern = next(
        item for item in result["patterns"] if item.pattern_id == signal["primary_pattern_id"]
    )
    evidence = _evidence(pattern)
    breakout = evidence["neckline_breakout"]
    line = pattern.neckline
    line_at_start = line["slope"] * start_index + line["intercept"]
    line_at_confirmation = line["slope"] * confirmation_index + line["intercept"]
    started_at = str(frame["date"].iloc[start_index].date())
    confirmed_at = str(frame["date"].iloc[confirmation_index].date())

    assert abs(line_at_start - line_at_confirmation) > 1e-4
    assert breakout["attempt_started_at"] == breakout["attempt_started_date"] == started_at
    assert breakout["attempt_started_index"] == start_index
    assert breakout["candidate_id"]
    assert [event["kind"] for event in breakout["attempt_events"]] == [
        "attempt_started",
        "confirmed",
    ]
    assert breakout["frozen_neckline"] == pytest.approx(line_at_start)
    assert breakout["required_close"] > breakout["frozen_neckline"]
    assert breakout["required_close"] == pytest.approx(
        breakout["frozen_neckline"]
        + max(0.02, breakout["atr14_previous"])
    )

    [summary] = list(
        representative_patterns({"patterns": [pattern.to_dict()]}, by_type=True)
    )
    attempt = summary["breakout_attempt"]
    assert attempt["state"] == "confirmed"
    assert attempt["started_at"] == started_at
    assert attempt["boundary"] == pytest.approx(line_at_start)
    assert attempt["required_close"] == pytest.approx(breakout["required_close"])
    assert attempt["confirmed_at"] == confirmed_at


def test_triangle_bottom_scan_and_backtest_floor_clamp_parity(monkeypatch):
    dates = pd.DatetimeIndex(pd.bdate_range("2018-01-01", periods=223))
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
    confirmation_close = 6.2
    entry_price = confirmation_close * 0.85 / 0.92
    frame.loc[221, ["open", "high", "low", "close"]] = [entry_price, 5.8, 4.7, 4.8]
    frame.loc[222, ["open", "high", "low", "close"]] = [5.35, 5.4, 5.2, 5.3]
    atr_values = np.full(len(frame), 2.0)
    atr_values[126] = 0.5

    pattern = _historical_triangle_pattern(frame, atr_values, monkeypatch)
    invalidation = _evidence(pattern)["neckline_invalidation"]
    confirmation_floor = confirmation_close * 0.85
    assert pattern.state == "invalidated"
    assert pattern.confirmed_at == 220
    assert invalidation["date"] == date_strings[221]
    assert invalidation["atr_multiple"] == pytest.approx(1.0)
    assert invalidation["dynamic_structure_exit_price"] < confirmation_floor
    assert invalidation["structure_exit_floor"] == pytest.approx(confirmation_floor)
    assert invalidation["structure_exit_floor"] == pytest.approx(entry_price * 0.92)
    assert invalidation["threshold"] == pytest.approx(confirmation_floor)
    assert invalidation["threshold_basis"] == "floor"

    payload = pattern.to_dict()
    signal = {
        "signal_date": pattern.confirmation_date,
        "entry_date": date_strings[221],
        "pattern_ids": [pattern.pattern_id],
        "pattern_types": ["triangle_bottom"],
        "pattern": payload,
        "patterns": [payload],
    }
    [trade] = simulate_fixed_trades(frame, [signal])["trades"]
    assert trade["entry_price"] == pytest.approx(entry_price)
    assert trade["structure_exit_signal_date"] == invalidation["date"]
    assert trade["structure_exit_signal_close"] == pytest.approx(4.8)
    assert trade["structure_exit_signal_price"] == pytest.approx(invalidation["threshold"])
    assert trade["structure_exit_signal_dynamic_price"] == pytest.approx(
        invalidation["dynamic_structure_exit_price"]
    )
    assert trade["structure_exit_signal_floor"] == pytest.approx(
        invalidation["structure_exit_floor"]
    )
    assert trade["structure_exit_signal_threshold_basis"] == "floor"
    assert trade["exit_reason"] == "structure_exit"
    assert trade["exit_date"] == date_strings[222]
    assert trade["exit_price"] == pytest.approx(5.35)
