"""Recognition-layer invalidation reference evidence for confirmed patterns."""

import pandas as pd
import pytest

from caisen.indicators import atr
from caisen.pattern_engine.session import recognize_daily_history
from caisen.research_config import recognition_experiment, resolve_named_experiment
from tests.flag_bars import _make_bull_flag_v2_bars
from tests.test_pure_neckline import _build_3touch_scenario, pure_neckline_bottom_experiment
from tests.test_support_spring import _core_spring_config, _make_spring_bars
from tests.test_triangle_top import _make_triangle_top_bars


def _evidence(pattern):
    payload = pattern.to_dict() if hasattr(pattern, "to_dict") else pattern
    return {item["code"]: item.get("value") for item in payload["evidence"]}


def _atr_previous(bars, index):
    return float(atr(bars, 14).iloc[index - 1])


def test_confirmed_pure_neckline_exports_invalidation_reference_from_frozen_line():
    bars = _build_3touch_scenario().iloc[:186].copy()
    with recognition_experiment(pure_neckline_bottom_experiment()):
        result = recognize_daily_history(bars, "000001", "stock", recognizer="boundary_first")
    pattern = next(p for p in result["patterns"]
                   if p.pattern_type == "pure_neckline_bottom" and p.state == "confirmed")
    evidence = _evidence(pattern)
    reference = evidence["invalidation_reference"]
    index = len(bars) - 1
    expected_boundary = (pattern.neckline["slope"] * index + pattern.neckline["intercept"])
    expected_buffer = _atr_previous(bars, index)
    confirmation_close = evidence["neckline_breakout"]["close"]
    expected_floor = confirmation_close * 0.85
    expected_dynamic = expected_boundary - expected_buffer

    assert reference["boundary_kind"] == "frozen_neckline"
    assert reference["buffer_rule"] == "previous_atr14"
    assert reference["atr_multiple"] == pytest.approx(1.0)
    assert reference["as_of"] == str(pd.Timestamp(bars.iloc[-1]["date"]).date())
    assert reference["boundary"] == pytest.approx(expected_boundary)
    assert reference["buffer"] == pytest.approx(expected_buffer)
    assert reference["dynamic_structure_exit_price"] == pytest.approx(expected_dynamic)
    assert reference["structure_exit_floor"] == pytest.approx(expected_floor)
    assert reference["confirmation_close"] == pytest.approx(confirmation_close)
    assert reference["threshold"] == pytest.approx(max(expected_dynamic, expected_floor))
    assert reference["threshold_basis"] == (
        "floor" if expected_floor > expected_dynamic else "dynamic"
    )
    assert reference["trigger"] == "close_below_threshold"


def test_confirmed_support_spring_and_triangle_top_export_references():
    spring_bars = _make_spring_bars()
    with recognition_experiment(_core_spring_config()):
        spring_result = recognize_daily_history(spring_bars, "000001", "stock")
    spring = next(p for p in spring_result["patterns"]
                  if p.pattern_type == "support_spring" and p.state == "confirmed")
    spring_ref = _evidence(spring)["invalidation_reference"]
    assert spring_ref["boundary_kind"] == "breakdown_min_low"
    assert spring_ref["boundary"] == pytest.approx(spring.invalidation)
    assert spring_ref["threshold"] == pytest.approx(
        spring.invalidation - 0.5 * _atr_previous(spring_bars, len(spring_bars) - 1))

    tri_bars = _make_triangle_top_bars(prior_high_spike=25.0, breakout_mode="up")
    with recognition_experiment(resolve_named_experiment("v8_triangle_top_only")):
        tri_result = recognize_daily_history(tri_bars, "000001", "stock")
    tri = next(p for p in tri_result["patterns"]
               if p.pattern_type == "triangle_top" and p.state == "confirmed")
    tri_ref = _evidence(tri)["invalidation_reference"]
    index = len(tri_bars) - 1
    expected_boundary = tri.neckline["slope"] * index + tri.neckline["intercept"]
    assert tri_ref["boundary_kind"] == "frozen_upper_rail"
    assert tri_ref["boundary"] == pytest.approx(expected_boundary)
    assert tri_ref["threshold"] == pytest.approx(
        expected_boundary - 0.5 * _atr_previous(tri_bars, index))


def test_confirmed_bull_flag_exports_its_structure_exit_reference():
    bars = _make_bull_flag_v2_bars(osc_scale=2.3).iloc[:37].copy()
    with recognition_experiment(resolve_named_experiment("unified_bull_flag")):
        result = recognize_daily_history(bars, "000001", "stock",
                                         scan_pattern_types={"bull_flag"})
    signal = result["signals"][0]
    pattern = next(p for p in result["patterns"] if p.pattern_id == signal["primary_pattern_id"])
    evidence = _evidence(pattern)
    reference = evidence["invalidation_reference"]
    breakout = evidence["flag_breakout"]
    index = len(bars) - 1
    boundary = pattern.neckline["slope"] * index + pattern.neckline["intercept"]
    previous_atr = _atr_previous(bars, index)
    expected_dynamic = boundary - max(0.02, previous_atr)
    expected_floor = breakout["close"] * 0.85

    assert evidence["flag_breakout"]["dynamic_structure_exit"]["upper_rail"] == pattern.neckline
    assert reference["boundary_kind"] == "dynamic_structure_exit"
    assert reference["buffer_rule"] == "max_two_ticks_or_previous_atr14"
    assert reference["boundary"] == pytest.approx(boundary)
    assert reference["buffer"] == pytest.approx(max(0.02, previous_atr))
    assert reference["dynamic_structure_exit_price"] == pytest.approx(expected_dynamic)
    assert reference["structure_exit_floor"] == pytest.approx(expected_floor)
    assert reference["threshold"] == pytest.approx(max(expected_dynamic, expected_floor))
    assert reference["threshold_basis"] == "dynamic"


def test_terminal_patterns_do_not_export_a_current_invalidation_reference():
    bars = _make_bull_flag_v2_bars(osc_scale=2.3, clear_hi0_offset=None)
    bars.loc[38, ["open", "high", "low", "close"]] = [11.7, 11.75, 9.95, 10.0]
    bars.loc[39, ["open", "high", "low", "close"]] = [11.3, 11.9, 11.25, 11.9]
    with recognition_experiment(resolve_named_experiment("unified_bull_flag")):
        result = recognize_daily_history(bars, "000001", "stock",
                                         scan_pattern_types={"bull_flag"})
    signal = result["signals"][0]
    pattern = next(p for p in result["patterns"] if p.pattern_id == signal["primary_pattern_id"])
    assert pattern.state == "invalidated"
    assert "invalidation_reference" not in _evidence(pattern)
