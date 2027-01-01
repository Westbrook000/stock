from datetime import date, timedelta

import pandas as pd
import pytest

from caisen.pattern_engine.session import recognize_daily_history
from caisen.backtest import simulate_fixed_trades
from caisen.pattern_engine.pure_neckline import _refit_inlier_line, _solve_corridor_wls, _solve_high_tip_polygon_qp
from caisen.research_config import (
    RecognitionExperimentConfig,
    pure_neckline_bottom_experiment,
    pure_neckline_bottom_v2_experiment,
    pure_neckline_bottom_v3_dual_track_experiment,
    pure_neckline_bottom_v4_refit_experiment,
    pure_neckline_bottom_v5_corridor_experiment,
    pure_neckline_bottom_v5_corridor_mixed_experiment,
    pure_neckline_bottom_v6_max_touch_experiment,
    production_default_recognition_config,
    recognition_experiment,
    resolve_named_experiment,
)


def _trading_days(start: str, count: int):
    days = []
    cur = date.fromisoformat(start)
    while len(days) < count:
        if cur.weekday() < 5:
            days.append(cur.isoformat())
        cur += timedelta(days=1)
    return days


def _make_base_bars(closes, spread=0.25, high_overrides=None, low_overrides=None, start="2023-01-02"):
    high_overrides = high_overrides or {}
    low_overrides = low_overrides or {}
    dates = _trading_days(start, len(closes))
    rows = []
    for idx, (d, c) in enumerate(zip(dates, closes)):
        o = c
        h = high_overrides.get(idx, c + spread)
        low_val = low_overrides.get(idx, max(0.5, c - spread))
        if idx in high_overrides:
            o = min(o, h)
        rows.append((d, o, max(o, h, c), min(o, low_val, c), c, 100000.0))
    return pd.DataFrame(rows, columns=pd.Index(["date", "open", "high", "low", "close", "volume"]))


def _build_3touch_scenario(
    *,
    num_days=240,
    touch_indices=(35, 95, 155),
    breakout_index=185,
    neck_level=13.0,
    trough_level=10.0,
    pre_high_level=25.0,
    base_floor=10.0,
    pierce_index=None,
    post_breakout_hold=True,
    weak_first_crossing=False,
):
    closes = [11.0] * num_days
    highs = {}
    lows = {}

    # Initial decline from pre-pattern peak -> base
    for i in range(0, 15):
        frac = i / 14.0
        closes[i] = round(pre_high_level * (1 - frac) + 11.0 * frac, 2)
    closes[2] = pre_high_level
    highs[2] = pre_high_level
    lows[0] = base_floor
    closes[0] = base_floor + 0.5

    # Shape troughs around each touch
    anchors = sorted(touch_indices)
    for i in range(15, breakout_index):
        # Oscillate calmly around 11.0 with troughs near trough_level between touches
        closes[i] = 11.0
    for pos, idx in enumerate(anchors):
        for offset, val in ((-3, 11.5), (-2, 12.1), (-1, 12.6), (0, neck_level - 0.1), (1, 12.4), (2, 11.8)):
            if 15 <= idx + offset < breakout_index:
                closes[idx + offset] = val
        highs[idx] = neck_level
        if pos < len(anchors) - 1:
            mid = (idx + anchors[pos + 1]) // 2
            closes[mid] = trough_level
            lows[mid] = trough_level
    # Ensure base low occurs inside touch window
    lows[anchors[0] + 10] = trough_level
    closes[anchors[0] + 10] = trough_level

    if pierce_index is not None:
        highs[pierce_index] = neck_level + 2.0
        closes[pierce_index] = neck_level + 1.5

    # Confirm last touch drop before breakout
    if breakout_index - 5 > anchors[-1]:
        mid_after = (anchors[-1] + breakout_index) // 2
        closes[mid_after] = trough_level + 0.3
        lows[mid_after] = trough_level + 0.3

    # Buffered breakout close above neck_level + 1 ATR
    closes[breakout_index] = neck_level + (0.1 if weak_first_crossing else 1.6)
    highs[breakout_index] = neck_level + 1.8
    if post_breakout_hold:
        for i in range(breakout_index + 1, num_days):
            closes[i] = neck_level + 2.0 + (i - breakout_index) * 0.15
            highs[i] = closes[i] + 0.3
    else:
        for i in range(breakout_index + 1, num_days):
            closes[i] = neck_level + 1.4
            highs[i] = neck_level + 1.6

    return _make_base_bars(closes, spread=0.2, high_overrides=highs, low_overrides=lows)


def test_pure_neckline_emits_and_replays_cleanly():
    frame = _build_3touch_scenario()
    config = resolve_named_experiment("pure_neckline_bottom_v1")
    with recognition_experiment(config):
        rec = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")

    pure_signals = [s for s in rec["signals"] if "pure_neckline_bottom" in s["pattern_types"]]
    assert len(pure_signals) == 1
    sig = pure_signals[0]
    pat = sig["patterns"][0]
    assert pat["pattern_type"] == "pure_neckline_bottom"
    assert pat["direction"] == "bullish"
    ev = {item["code"]: item["value"] for item in pat["evidence"]}
    assert ev["low_position"]["passed"] is True
    assert ev["touch_distribution"]["independent_test_count"] >= 3
    assert ev["touch_distribution"]["touch_span_days"] >= 90
    assert ev["touch_distribution"]["last_touch_age_days"] <= 180
    assert ev["touch_distribution"]["total_duration_days"] >= 175
    assert 0.15 <= ev["neckline_selection"]["neckline_relative_height"]["relative_height"] <= 0.60

    # No W-bottom or IHS emitted in pure_neckline_mode
    all_types = {p.pattern_type for p in rec["patterns"]}
    assert "w_bottom" not in all_types
    assert "inverse_head_shoulders" not in all_types

    # Full backtest replay with fixed rules matches measured target and accounting invariants
    bt_res = simulate_fixed_trades(frame, rec["signals"])
    assert bt_res["accounting_checks"]["realized_pnl_matches_ending_equity"] is True
    assert bt_res["accounting_checks"]["cash_plus_position_equals_equity"] is True
    assert any("pure_neckline_bottom" in t["pattern_types"] for t in bt_res["trades"])


def test_pure_neckline_waits_for_frozen_confirmation_after_first_close_cross():
    frame = _build_3touch_scenario(weak_first_crossing=True)
    config = resolve_named_experiment("pure_neckline_bottom_v1")
    with recognition_experiment(config):
        rec = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")

    pattern = next(pattern for signal in rec["signals"] for pattern in signal["patterns"]
                   if pattern["pattern_type"] == "pure_neckline_bottom")
    evidence = {item["code"]: item["value"] for item in pattern["evidence"]}
    attempts = evidence["neckline_breakout_attempts"]
    attempt = next(item for item in attempts if item["state"] == "confirmed")
    assert attempt["started_index"] < pattern["confirmed_at"]
    assert attempt["required_close"] == evidence["neckline_breakout"]["required_close"]
    assert attempt["events"][-1]["kind"] == "confirmed"
    assert attempt["events"][0]["kind"] == "attempt_started"


def test_pure_neckline_rejects_fewer_than_three_touches():
    # Only 2 touches before breakout
    frame = _build_3touch_scenario(touch_indices=(35, 135), breakout_index=185)
    with recognition_experiment(pure_neckline_bottom_experiment()):
        rec = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")
    assert not [s for s in rec["signals"] if "pure_neckline_bottom" in s["pattern_types"]]


def test_pure_neckline_rejects_clustered_touches_under_90_days():
    # Touches on trading bars 35, 55, 75 (~56 calendar days < 90d), breakout far later at 185
    frame = _build_3touch_scenario(touch_indices=(35, 55, 75), breakout_index=185)
    with recognition_experiment(pure_neckline_bottom_experiment()):
        rec = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")
    assert not [s for s in rec["signals"] if "pure_neckline_bottom" in s["pattern_types"]]


def test_pure_neckline_rejects_and_consumes_premature_breakout_under_6_months():
    # First touch at bar 35; early breakout at bar 125 (~4 months), then drops back and re-crosses at bar 195
    frame = _build_3touch_scenario(
        num_days=230, touch_indices=(35, 75, 110), breakout_index=125, post_breakout_hold=False,
    )
    # Force pullback below line then second breakout after 6 months
    for i in range(130, 190):
        frame.loc[i, ["open", "high", "low", "close"]] = [11.5, 11.8, 11.2, 11.5]
    for i in range(190, 230):
        frame.loc[i, ["open", "high", "low", "close"]] = [14.5, 15.0, 14.3, 14.6]

    with recognition_experiment(pure_neckline_bottom_experiment()):
        rec = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")
    assert not [s for s in rec["signals"] if "pure_neckline_bottom" in s["pattern_types"]]


def test_pure_neckline_rejects_stale_last_touch_over_180_days():
    # Touches end at bar 120, breakout occurs at bar 290 (~238 calendar days later > 180d)
    frame = _build_3touch_scenario(
        num_days=320, touch_indices=(25, 70, 120), breakout_index=290,
    )
    with recognition_experiment(pure_neckline_bottom_experiment()):
        rec = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")
    assert not [s for s in rec["signals"] if "pure_neckline_bottom" in s["pattern_types"]]


def test_pure_neckline_rejects_high_position_without_40pct_drawdown():
    # Low=10, high before pattern=14.0, neckline=13.0 -> pos=0.75 (>0.35), dd=7.1% (<40%)
    frame = _build_3touch_scenario(
        touch_indices=(35, 95, 155), breakout_index=185, neck_level=13.0, pre_high_level=14.0, base_floor=10.0,
    )
    with recognition_experiment(pure_neckline_bottom_experiment()):
        rec = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")
    assert not [s for s in rec["signals"] if "pure_neckline_bottom" in s["pattern_types"]]


def test_pure_neckline_accepts_40pct_drawdown_even_when_full_history_pos_gt_35pct():
    # Low 2.0 at bar 0 -> spike 25.0 at bar 2 -> neckline 13.0 (pos=(13-2)/(25-2)=47.8% > 35%, dd=48% >= 40%)
    frame = _build_3touch_scenario(
        touch_indices=(35, 95, 155), breakout_index=185, neck_level=13.0, pre_high_level=25.0, base_floor=2.0,
    )
    with recognition_experiment(pure_neckline_bottom_experiment()):
        rec = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")
    pure_signals = [s for s in rec["signals"] if "pure_neckline_bottom" in s["pattern_types"]]
    assert len(pure_signals) == 1
    ev = {item["code"]: item["value"] for item in pure_signals[0]["patterns"][0]["evidence"]}
    assert ev["low_position"]["position_pass"] is False
    assert ev["low_position"]["drawdown_pass"] is True
    assert ev["low_position"]["trigger_source"] == "drawdown_only"


def test_pure_neckline_rejects_relative_height_outside_15_to_60_pct():
    # Too tall: neckline=17.0, trough=10.0 -> 70% > 60%
    tall = _build_3touch_scenario(
        touch_indices=(35, 95, 155), breakout_index=185, neck_level=17.0, trough_level=10.0, pre_high_level=35.0,
    )
    with recognition_experiment(pure_neckline_bottom_experiment()):
        rec_tall = recognize_daily_history(tall, "600999", "stock", recognizer="boundary_first")
    assert not [s for s in rec_tall["signals"] if "pure_neckline_bottom" in s["pattern_types"]]


def test_pure_neckline_rejects_formation_pierce_above_line():
    frame = _build_3touch_scenario(pierce_index=115)
    with recognition_experiment(pure_neckline_bottom_experiment()):
        rec = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")
    assert not [s for s in rec["signals"] if "pure_neckline_bottom" in s["pattern_types"]]


def test_pure_neckline_is_strictly_prefix_causal():
    frame = _build_3touch_scenario()
    config = pure_neckline_bottom_experiment()
    with recognition_experiment(config):
        full = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")
    pure_sig = next(s for s in full["signals"] if "pure_neckline_bottom" in s["pattern_types"])
    sig_date = pure_sig["signal_date"]
    cutoff_idx = next(i for i, d in enumerate(frame["date"]) if str(d)[:10] == sig_date)

    with recognition_experiment(config):
        prefix = recognize_daily_history(frame.iloc[:cutoff_idx + 1].copy(), "600999", "stock", recognizer="boundary_first")
    prefix_sig = next(s for s in prefix["signals"] if s["signal_date"] == sig_date)
    assert prefix_sig["pattern_ids"] == pure_sig["pattern_ids"]
    assert prefix_sig["patterns"][0]["neckline"] == pure_sig["patterns"][0]["neckline"]
    assert prefix_sig["patterns"][0]["targets"] == pure_sig["patterns"][0]["targets"]


def test_experiment_cache_key_preserves_baseline_when_pure_mode_disabled():
    baseline_exp = RecognitionExperimentConfig("baseline_only")
    assert len(baseline_exp.cache_key()) == 6
    assert "pure_neckline_mode" not in baseline_exp.cache_key()


def test_pure_neckline_v2_accepts_6m_span_with_right_half_interior_touch():
    # Touch span bar 25 -> 175 is ~210 calendar days (>= 6 months); interior touch at bar 130 (~70% in [50%, 100%))
    frame = _build_3touch_scenario(num_days=260, touch_indices=(25, 130, 175), breakout_index=205)
    config = resolve_named_experiment("pure_neckline_bottom_v2")
    with recognition_experiment(config):
        rec = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")

    pure_signals = [s for s in rec["signals"] if "pure_neckline_bottom" in s["pattern_types"]]
    assert len(pure_signals) == 1
    pat = pure_signals[0]["patterns"][0]
    ev = {item["code"]: item["value"] for item in pat["evidence"]}
    td = ev["touch_distribution"]
    assert td["touch_span_days"] >= 180
    assert td["min_touch_span_months"] == 6
    assert td["overall_maturity_enforced"] is False
    assert td["right_half_touch_count"] >= 2
    assert any(0.50 <= u < 1.0 for u in td["interior_touch_positions"])

    bt_res = simulate_fixed_trades(frame, rec["signals"])
    assert bt_res["accounting_checks"]["realized_pnl_matches_ending_equity"] is True
    assert bt_res["accounting_checks"]["cash_plus_position_equals_equity"] is True
    assert any("pure_neckline_bottom" in t["pattern_types"] for t in bt_res["trades"])


def test_pure_neckline_v2_rejects_touch_span_under_6m_even_when_total_duration_exceeds_6m():
    # First-to-last touch span bar 25 -> 115 is ~126d (< 6 months), even though breakout at 185 > 6m after bar 25
    frame = _build_3touch_scenario(num_days=240, touch_indices=(25, 85, 115), breakout_index=185)
    with recognition_experiment(pure_neckline_bottom_v2_experiment()):
        rec = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")
    assert not [s for s in rec["signals"] if "pure_neckline_bottom" in s["pattern_types"]]


def test_pure_neckline_v2_rejects_left_clumped_interior_touch_under_50pct():
    # Touch span bar 25 -> 175 (>= 6m), but interior touch at bar 65 is ~27% (< 50%)
    frame = _build_3touch_scenario(num_days=260, touch_indices=(25, 65, 175), breakout_index=205)
    with recognition_experiment(pure_neckline_bottom_v2_experiment()):
        rec = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")
    assert not [s for s in rec["signals"] if "pure_neckline_bottom" in s["pattern_types"]]


def test_pure_neckline_v2_is_strictly_prefix_causal():
    frame = _build_3touch_scenario(num_days=260, touch_indices=(25, 130, 175), breakout_index=205)
    config = pure_neckline_bottom_v2_experiment()
    with recognition_experiment(config):
        full = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")
    pure_sig = next(s for s in full["signals"] if "pure_neckline_bottom" in s["pattern_types"])
    sig_date = pure_sig["signal_date"]
    cutoff_idx = next(i for i, d in enumerate(frame["date"]) if str(d)[:10] == sig_date)

    with recognition_experiment(config):
        prefix = recognize_daily_history(frame.iloc[:cutoff_idx + 1].copy(), "600999", "stock", recognizer="boundary_first")
    prefix_sig = next(s for s in prefix["signals"] if s["signal_date"] == sig_date)
    assert prefix_sig["pattern_ids"] == pure_sig["pattern_ids"]
    assert prefix_sig["patterns"][0]["neckline"] == pure_sig["patterns"][0]["neckline"]
    assert prefix_sig["patterns"][0]["targets"] == pure_sig["patterns"][0]["targets"]


def test_pure_neckline_v2_cache_key_distinct_from_v1_and_baseline():
    v1 = pure_neckline_bottom_experiment()
    v2 = pure_neckline_bottom_v2_experiment()
    baseline_exp = RecognitionExperimentConfig("baseline_only")
    assert resolve_named_experiment("pure_neckline_bottom_v2") == v2
    assert v1.cache_key() != v2.cache_key()
    assert len(baseline_exp.cache_key()) == 6
    assert "pure_neckline_mode" not in baseline_exp.cache_key()


def test_pure_neckline_v3_accepts_1_to_2_wick_pierces_within_1_5_atr_when_body_stays_below():
    frame = _build_3touch_scenario(num_days=260, touch_indices=(25, 130, 175), breakout_index=205)
    # Add 2 isolated upper-wick spikes above neckline (13.0 + 0.65 <= 1.5 ATR) while bodies stay <= 12.6
    for idx in (80, 150):
        frame.loc[idx, ["open", "high", "low", "close"]] = [12.3, 13.65, 12.1, 12.5]

    with recognition_experiment(pure_neckline_bottom_v2_experiment()):
        rec_v2 = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")
    assert not [s for s in rec_v2["signals"] if "pure_neckline_bottom" in s["pattern_types"]]

    with recognition_experiment(resolve_named_experiment("pure_neckline_bottom_v3_dual_track")):
        rec_v3 = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")
    pure_signals = [s for s in rec_v3["signals"] if "pure_neckline_bottom" in s["pattern_types"]]
    assert len(pure_signals) == 1
    ev = {item["code"]: item["value"] for item in pure_signals[0]["patterns"][0]["evidence"]}
    td = ev["touch_distribution"]
    assert td["dual_track_coverage"] is True
    assert 1 <= td["wick_pierce_count"] <= 2

    bt_res = simulate_fixed_trades(frame, rec_v3["signals"])
    assert bt_res["accounting_checks"]["realized_pnl_matches_ending_equity"] is True
    assert any("pure_neckline_bottom" in t["pattern_types"] for t in bt_res["trades"])


def test_pure_neckline_v3_rejects_body_pierce_above_neckline():
    frame = _build_3touch_scenario(num_days=260, touch_indices=(25, 130, 175), breakout_index=205)
    # One bar's body close clearly pierces above neckline + tolerance during formation
    frame.loc[95, ["open", "high", "low", "close"]] = [13.2, 13.7, 13.1, 13.6]
    with recognition_experiment(pure_neckline_bottom_v3_dual_track_experiment()):
        rec = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")
    assert not [s for s in rec["signals"] if "pure_neckline_bottom" in s["pattern_types"]]


def test_pure_neckline_v3_rejects_more_than_2_wick_pierces_or_wick_over_1_5_atr():
    # Case A: 3 wick pierces > max_wick_pierce_bars (2)
    frame_3w = _build_3touch_scenario(num_days=260, touch_indices=(25, 130, 175), breakout_index=205)
    for idx in (75, 100, 155):
        frame_3w.loc[idx, ["open", "high", "low", "close"]] = [12.3, 13.65, 12.1, 12.5]
    with recognition_experiment(pure_neckline_bottom_v3_dual_track_experiment()):
        rec_3w = recognize_daily_history(frame_3w, "600999", "stock", recognizer="boundary_first")
    assert not [s for s in rec_3w["signals"] if "pure_neckline_bottom" in s["pattern_types"]]

    # Case B: 1 huge wick pierce > 1.5 ATR
    frame_big = _build_3touch_scenario(num_days=260, touch_indices=(25, 130, 175), breakout_index=205)
    frame_big.loc[95, ["open", "high", "low", "close"]] = [12.3, 15.8, 12.1, 12.5]
    with recognition_experiment(pure_neckline_bottom_v3_dual_track_experiment()):
        rec_big = recognize_daily_history(frame_big, "600999", "stock", recognizer="boundary_first")
    assert not [s for s in rec_big["signals"] if "pure_neckline_bottom" in s["pattern_types"]]


def test_pure_neckline_v3_matches_body_top_touches_despite_uneven_upper_wicks():
    frame = _build_3touch_scenario(num_days=260, touch_indices=(25, 130, 175), breakout_index=205)
    # Set body_top cleanly at 13.0 on all 3 touches, while T1 & T3 have high upper wicks (~13.95/14.00)
    # so every high-anchored line fails slope/coverage/3-touch, while body-anchored line at 13.0 matches all 3.
    frame.loc[25, ["open", "high", "low", "close"]] = [12.7, 13.65, 12.5, 13.0]
    frame.loc[130, ["open", "high", "low", "close"]] = [12.7, 13.02, 12.5, 13.0]
    frame.loc[175, ["open", "high", "low", "close"]] = [12.7, 13.70, 12.5, 13.0]
    with recognition_experiment(pure_neckline_bottom_v3_dual_track_experiment()):
        rec = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")
    pure_signals = [s for s in rec["signals"] if "pure_neckline_bottom" in s["pattern_types"]]
    assert len(pure_signals) == 1
    ev = {item["code"]: item["value"] for item in pure_signals[0]["patterns"][0]["evidence"]}
    assert ev["touch_distribution"]["anchor_mode"] == "body"
    assert ev["touch_distribution"]["body_touch_count"] >= 2


def test_pure_neckline_v3_is_strictly_prefix_causal():
    frame = _build_3touch_scenario(num_days=260, touch_indices=(25, 130, 175), breakout_index=205)
    frame.loc[95, ["open", "high", "low", "close"]] = [12.3, 13.65, 12.1, 12.5]
    config = pure_neckline_bottom_v3_dual_track_experiment()
    with recognition_experiment(config):
        full = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")
    pure_sig = next(s for s in full["signals"] if "pure_neckline_bottom" in s["pattern_types"])
    sig_date = pure_sig["signal_date"]
    cutoff_idx = next(i for i, d in enumerate(frame["date"]) if str(d)[:10] == sig_date)

    with recognition_experiment(config):
        prefix = recognize_daily_history(frame.iloc[:cutoff_idx + 1].copy(), "600999", "stock", recognizer="boundary_first")
    prefix_sig = next(s for s in prefix["signals"] if s["signal_date"] == sig_date)
    assert prefix_sig["pattern_ids"] == pure_sig["pattern_ids"]
    assert prefix_sig["patterns"][0]["neckline"] == pure_sig["patterns"][0]["neckline"]
    assert prefix_sig["patterns"][0]["targets"] == pure_sig["patterns"][0]["targets"]


def test_pure_neckline_v3_cache_key_distinct_from_v2_v1_and_baseline():
    v1 = pure_neckline_bottom_experiment()
    v2 = pure_neckline_bottom_v2_experiment()
    v3 = pure_neckline_bottom_v3_dual_track_experiment()
    baseline_exp = RecognitionExperimentConfig("baseline_only")
    assert resolve_named_experiment("pure_neckline_bottom_v3_dual_track") == v3
    assert len({v1.cache_key(), v2.cache_key(), v3.cache_key(), baseline_exp.cache_key()}) == 4
    assert len(baseline_exp.cache_key()) == 6


def test_pure_neckline_v4_rejects_rising_midpoint_flattening():
    import numpy as np
    refit = _refit_inlier_line(
        np.array([25.0, 95.0, 145.0, 195.0]),
        np.array([12.80, 12.95, 13.10, 13.25]),
        np.array([0.30, 0.30, 0.30, 0.30]),
        max_rise=0.05, max_decline=0.20, flat_snap_decline=0.0,
        tick_size=0.01, reject_rising_slope=True,
    )
    assert refit is None

    # Rising +3.1% highs must NOT be midpoint-flattened into a fake pair_direct / inlier_refit line
    frame = _build_3touch_scenario(num_days=260, touch_indices=(25, 120, 175), breakout_index=205, neck_level=13.0)
    frame.loc[25, ["open", "high", "low", "close"]] = [12.5, 12.85, 12.3, 12.7]
    frame.loc[120, ["open", "high", "low", "close"]] = [12.7, 13.05, 12.5, 12.9]
    frame.loc[175, ["open", "high", "low", "close"]] = [12.9, 13.25, 12.7, 13.1]
    with recognition_experiment(pure_neckline_bottom_v4_refit_experiment()):
        rec = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")
    pure_signals = [s for s in rec["signals"] if "pure_neckline_bottom" in s["pattern_types"]]
    assert len(pure_signals) == 0


def test_pure_neckline_v4_preserves_mild_decline_instead_of_snapping_flat():
    import numpy as np
    refit = _refit_inlier_line(
        np.array([25.0, 95.0, 145.0, 195.0]),
        np.array([13.10, 13.03, 12.98, 12.92]),
        np.array([0.30, 0.30, 0.30, 0.30]),
        max_rise=0.05, max_decline=0.20, flat_snap_decline=0.0,
        tick_size=0.01, reject_rising_slope=True,
    )
    assert refit is not None
    assert refit["slope"] < 0.0

    # Mild -1.2% decline stays genuinely downward-sloping instead of being snapped flat
    frame = _build_3touch_scenario(num_days=280, touch_indices=(25, 130, 195), breakout_index=225, neck_level=13.0)
    frame.loc[25, ["open", "high", "low", "close"]] = [12.7, 13.16, 12.5, 12.9]
    frame.loc[130, ["open", "high", "low", "close"]] = [12.6, 13.08, 12.4, 12.8]
    frame.loc[195, ["open", "high", "low", "close"]] = [12.6, 13.00, 12.4, 12.8]
    with recognition_experiment(pure_neckline_bottom_v4_refit_experiment()):
        rec = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")
    pure_signals = [s for s in rec["signals"] if "pure_neckline_bottom" in s["pattern_types"]]
    assert len(pure_signals) == 1
    assert pure_signals[0]["patterns"][0]["neckline"]["slope"] < 0.0


def test_pure_neckline_v4_inlier_refit_requires_valid_pair_and_lifts_3_to_4_touches():
    # Part A: Alternating outliers with no valid 3-touch pair_direct must NOT be fabricated by inlier_refit
    phantom = _build_3touch_scenario(num_days=280, touch_indices=(25, 95, 145, 195), breakout_index=225, neck_level=13.0)
    phantom.loc[25, ["open", "high", "low", "close"]] = [13.1, 13.45, 12.8, 13.30]
    phantom.loc[95, ["open", "high", "low", "close"]] = [12.4, 12.60, 12.2, 12.55]
    phantom.loc[145, ["open", "high", "low", "close"]] = [13.1, 13.43, 12.8, 13.28]
    phantom.loc[195, ["open", "high", "low", "close"]] = [12.4, 12.61, 12.2, 12.56]
    with recognition_experiment(pure_neckline_bottom_v4_refit_experiment()):
        rec_phantom = recognize_daily_history(phantom, "600999", "stock", recognizer="boundary_first")
    assert [s for s in rec_phantom["signals"] if "pure_neckline_bottom" in s["pattern_types"]] == []

    # Part B: A valid 3-touch pair_direct (25, 145, 195) plus a 4th touch (95) just inside 1.5*tol
    # is lifted to 4 touches by inlier_refit.
    frame = _build_3touch_scenario(num_days=280, touch_indices=(25, 95, 145, 195), breakout_index=225, neck_level=13.0)
    frame.loc[25, ["open", "high", "low", "close"]] = [13.20, 13.40, 12.5, 13.35]
    frame.loc[95, ["open", "high", "low", "close"]] = [12.50, 12.66, 12.3, 12.60]
    frame.loc[145, ["open", "high", "low", "close"]] = [12.95, 13.12, 12.4, 13.08]
    frame.loc[195, ["open", "high", "low", "close"]] = [12.80, 12.94, 12.3, 12.90]
    with recognition_experiment(pure_neckline_bottom_v4_refit_experiment()):
        rec = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")
    pure_signals = [s for s in rec["signals"] if "pure_neckline_bottom" in s["pattern_types"]]
    assert len(pure_signals) == 1
    ev = {item["code"]: item["value"] for item in pure_signals[0]["patterns"][0]["evidence"]}
    assert ev["touch_distribution"]["independent_test_count"] == 4
    assert ev["touch_distribution"]["fit_source"] == "inlier_refit"


def test_pure_neckline_v4_is_strictly_prefix_causal():
    frame = _build_3touch_scenario(num_days=260, touch_indices=(25, 130, 175), breakout_index=205)
    frame.loc[95, ["open", "high", "low", "close"]] = [12.3, 13.65, 12.1, 12.5]
    config = pure_neckline_bottom_v4_refit_experiment()
    with recognition_experiment(config):
        full = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")
    pure_sig = next(s for s in full["signals"] if "pure_neckline_bottom" in s["pattern_types"])
    sig_date = pure_sig["signal_date"]
    cutoff_idx = next(i for i, d in enumerate(frame["date"]) if str(d)[:10] == sig_date)

    with recognition_experiment(config):
        prefix = recognize_daily_history(frame.iloc[:cutoff_idx + 1].copy(), "600999", "stock", recognizer="boundary_first")
    prefix_sig = next(s for s in prefix["signals"] if s["signal_date"] == sig_date)
    assert prefix_sig["pattern_ids"] == pure_sig["pattern_ids"]
    assert prefix_sig["patterns"][0]["neckline"] == pure_sig["patterns"][0]["neckline"]
    assert prefix_sig["patterns"][0]["targets"] == pure_sig["patterns"][0]["targets"]


def test_pure_neckline_v4_cache_key_distinct_from_all_prior_versions():
    v1 = pure_neckline_bottom_experiment()
    v2 = pure_neckline_bottom_v2_experiment()
    v3 = pure_neckline_bottom_v3_dual_track_experiment()
    v4 = pure_neckline_bottom_v4_refit_experiment()
    baseline_exp = RecognitionExperimentConfig("baseline_only")
    assert resolve_named_experiment("pure_neckline_bottom_v4_refit") == v4
    assert resolve_named_experiment("pure_neckline_bottom_v4") == v4
    assert resolve_named_experiment("pure_neckline_bottom_v4_refit_kde") == v4
    assert resolve_named_experiment("baseline") is None
    assert len({v1.cache_key(), v2.cache_key(), v3.cache_key(), v4.cache_key(), baseline_exp.cache_key()}) == 5
    assert len(baseline_exp.cache_key()) == 6


def test_pure_neckline_v4_market_scan_considers_buy_and_watches_forming():
    from caisen import api
    from caisen.market_data import InstrumentFile, MarketDataResult

    # 1) Confirmed breakout on the final bar -> CONSIDER_BUY
    buy_frame = _build_3touch_scenario(num_days=260, touch_indices=(25, 130, 175), breakout_index=205)
    buy_frame = buy_frame.iloc[:206].copy().reset_index(drop=True)
    buy_frame["name"] = "纯颈线买点"
    buy_frame.attrs["quality"] = {"tick_size": 0.01, "lot_size": 100, "category": "stock"}
    buy_frame.attrs["provenance"] = {"data_version": "fixture-v1"}

    inst_buy = InstrumentFile("600901", "stock", "600901.csv")
    with api.use_runtime(
        api.ApiRuntimeContext(
            load_daily_bars=lambda item, root: MarketDataResult(item, bars=buy_frame, quality_status="usable")
        )
    ):
        buy_row, _ = api._analyze_scan_instrument(inst_buy, {"timeframes": ["1d"]})
    assert buy_row["action"] == "CONSIDER_BUY"
    assert any(p["pattern_type"] == "pure_neckline_bottom" for p in buy_row["patterns"])

    # 2) Forming pure neckline with latest close just below neckline (within 2 ATR) -> WATCH
    watch_frame = _build_3touch_scenario(num_days=260, touch_indices=(25, 130, 175), breakout_index=205)
    watch_frame = watch_frame.iloc[:205].copy().reset_index(drop=True)
    watch_frame.loc[204, ["open", "high", "low", "close"]] = [12.3, 12.6, 12.2, 12.5]
    watch_frame["name"] = "纯颈线观察"
    watch_frame.attrs["quality"] = {"tick_size": 0.01, "lot_size": 100, "category": "stock"}
    watch_frame.attrs["provenance"] = {"data_version": "fixture-v1"}

    inst_watch = InstrumentFile("600902", "stock", "600902.csv")
    with api.use_runtime(
        api.ApiRuntimeContext(
            load_daily_bars=lambda item, root: MarketDataResult(item, bars=watch_frame, quality_status="usable")
        )
    ):
        watch_row, _ = api._analyze_scan_instrument(inst_watch, {"timeframes": ["1d"]})
    assert watch_row["action"] == "WATCH"
    assert watch_row["watch"][0]["pattern_type"] == "pure_neckline_bottom"


def test_solve_corridor_wls_closed_form_cases_and_grid_optimality():
    import numpy as np

    # 1) Interior optimum matches unconstrained WLS
    xs = np.array([10.0, 65.0, 120.0])
    ys = np.array([10.20, 10.10, 10.00])
    tols = np.array([0.30, 0.30, 0.30])
    sol_int = _solve_corridor_wls(xs, ys, tols, 9.9, 10.5, 9.7, 10.3, 0.05, 0.20, 0.01, reject_rising_slope=True)
    assert sol_int is not None
    assert abs((sol_int["slope"] * 10.0 + sol_int["intercept"]) - 10.20) < 1e-6
    assert abs((sol_int["slope"] * 120.0 + sol_int["intercept"]) - 10.00) < 1e-6

    # 2) Downward interior outlier clamped to [l_min, r_min] (body_top lower bound)
    ys_low = np.array([10.20, 9.20, 10.00])
    sol_box = _solve_corridor_wls(xs, ys_low, tols, 10.0, 10.4, 9.8, 10.1, 0.05, 0.20, 0.01, reject_rising_slope=True)
    assert sol_box is not None
    yl_b = sol_box["slope"] * 10.0 + sol_box["intercept"]
    yr_b = sol_box["slope"] * 120.0 + sol_box["intercept"]
    assert yl_b >= 10.0 - 1e-9 and yr_b >= 9.8 - 1e-9

    # 3) Rising points clamped to horizontal slope edge y_R == y_L
    ys_rise = np.array([9.90, 10.05, 10.20])
    sol_flat = _solve_corridor_wls(xs, ys_rise, tols, 9.8, 10.3, 9.8, 10.3, 0.05, 0.20, 0.01, reject_rising_slope=True)
    assert sol_flat is not None
    assert sol_flat["slope"] == 0.0

    # 4) >20% decline clamped to y_R == 0.80 * y_L
    ys_steep = np.array([10.00, 8.80, 7.20])
    sol_steep = _solve_corridor_wls(xs, ys_steep, tols, 9.5, 10.5, 7.0, 8.5, 0.05, 0.20, 0.01, reject_rising_slope=True)
    assert sol_steep is not None
    yl_s = sol_steep["slope"] * 10.0 + sol_steep["intercept"]
    yr_s = sol_steep["slope"] * 120.0 + sol_steep["intercept"]
    assert abs(yr_s - 0.80 * yl_s) < 1e-6

    # 5) Infeasible polygon (r_min > l_max with reject_rising_slope=True) -> None
    assert _solve_corridor_wls(xs, ys, tols, 9.5, 9.8, 10.0, 10.5, 0.05, 0.20, 0.01, reject_rising_slope=True) is None

    # 6) Brute-force grid optimality check within 1e-6
    ys_g = np.array([10.30, 9.85, 10.05])
    l_min, l_max, r_min, r_max = 9.95, 10.35, 9.80, 10.15
    sol_g = _solve_corridor_wls(xs, ys_g, tols, l_min, l_max, r_min, r_max, 0.05, 0.20, 0.01, reject_rising_slope=True)
    assert sol_g is not None
    def loss_fn(yl, yr):
        sl = (yr - yl) / 110.0
        ic = yl - sl * 10.0
        return sum(((sl * xs[k] + ic - ys_g[k]) / tols[k]) ** 2 for k in range(3))
    yl_opt = sol_g["slope"] * 10.0 + sol_g["intercept"]
    yr_opt = sol_g["slope"] * 120.0 + sol_g["intercept"]
    opt_loss = loss_fn(yl_opt, yr_opt)
    grid_l = np.linspace(l_min, l_max, 81)
    grid_r = np.linspace(r_min, r_max, 81)
    best_grid = min(
        loss_fn(float(yl), float(yr))
        for yl in grid_l for yr in grid_r
        if 0.80 * yl - 1e-12 <= yr <= yl + 1e-12
    )
    assert opt_loss <= best_grid + 1e-6


def test_pure_neckline_v5_corridor_mixed_captures_overlap_flat_and_is_causal():
    # Overlapping wick corridors: left [10.00, 10.30], mid [9.98, 10.12], right [9.95, 10.05]
    # Overlap [10.00, 10.05] admits a clean horizontal corridor_flat line near 10.025
    frame = _build_3touch_scenario(num_days=260, touch_indices=(25, 130, 175), breakout_index=205, neck_level=10.0)
    frame.loc[25, ["open", "high", "low", "close"]] = [9.80, 10.30, 9.70, 10.00]
    frame.loc[130, ["open", "high", "low", "close"]] = [9.85, 10.12, 9.75, 9.98]
    frame.loc[175, ["open", "high", "low", "close"]] = [9.80, 10.05, 9.70, 9.95]
    frame.loc[205, ["open", "high", "low", "close"]] = [10.10, 11.20, 10.05, 11.10]

    cfg = pure_neckline_bottom_v5_corridor_mixed_experiment()
    with recognition_experiment(cfg):
        full = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")
    pure_sig = next(s for s in full["signals"] if "pure_neckline_bottom" in s["pattern_types"])
    sig_date = pure_sig["signal_date"]
    cutoff_idx = next(i for i, d in enumerate(frame["date"]) if str(d)[:10] == sig_date)

    with recognition_experiment(cfg):
        prefix = recognize_daily_history(frame.iloc[:cutoff_idx + 1].copy(), "600999", "stock", recognizer="boundary_first")
    prefix_sig = next(s for s in prefix["signals"] if s["signal_date"] == sig_date)
    assert prefix_sig["pattern_ids"] == pure_sig["pattern_ids"]
    assert prefix_sig["patterns"][0]["neckline"] == pure_sig["patterns"][0]["neckline"]

    v1 = pure_neckline_bottom_experiment()
    v2 = pure_neckline_bottom_v2_experiment()
    v3 = pure_neckline_bottom_v3_dual_track_experiment()
    v4 = pure_neckline_bottom_v4_refit_experiment()
    v5a = pure_neckline_bottom_v5_corridor_experiment()
    v5b = pure_neckline_bottom_v5_corridor_mixed_experiment()
    base = RecognitionExperimentConfig("baseline_only")
    assert resolve_named_experiment("pure_neckline_bottom_v5_corridor") == v5a
    assert resolve_named_experiment("pure_neckline_bottom_v5_corridor_mixed") == v5b
    assert resolve_named_experiment("pure_neckline_bottom_v5") == v5b
    assert len({x.cache_key() for x in (base, v1, v2, v3, v4, v5a, v5b)}) == 7


def test_pure_neckline_v6_max_touch_config_and_distinct_cache_keys():
    v1 = pure_neckline_bottom_experiment()
    v2 = pure_neckline_bottom_v2_experiment()
    v3 = pure_neckline_bottom_v3_dual_track_experiment()
    v4 = pure_neckline_bottom_v4_refit_experiment()
    v5a = pure_neckline_bottom_v5_corridor_experiment()
    v5b = pure_neckline_bottom_v5_corridor_mixed_experiment()
    v6 = pure_neckline_bottom_v6_max_touch_experiment()
    base = RecognitionExperimentConfig("baseline_only")

    assert v6.experiment_id == "pure_neckline_bottom_v6_max_touch"
    assert resolve_named_experiment("pure_neckline_bottom_v6_max_touch") == v6
    assert resolve_named_experiment("pure_neckline_bottom_v6") == v6
    prod = production_default_recognition_config()
    assert prod == resolve_named_experiment("pure_neckline_bottom_v8_pole_patterns")
    assert resolve_named_experiment("v7") != prod
    assert resolve_named_experiment("v8") == prod
    assert prod.pure_neckline_mode is True
    assert len({x.cache_key() for x in (base, v1, v2, v3, v4, v5a, v5b, v6)}) == 8


def test_solve_high_tip_polygon_qp_hugs_highs_respects_all_constraints_and_grid_opt():
    import numpy as np

    # 1) Exact high-tip hugging inside touch corridors
    xs = np.array([10.0, 50.0, 90.0, 130.0])
    highs = np.array([10.40, 10.20, 10.10, 9.90])
    lowers = np.array([9.90, 9.80, 9.70, 9.50])
    uppers = np.array([10.55, 10.35, 10.25, 10.05])
    tols = np.array([0.25, 0.25, 0.25, 0.25])
    sol = _solve_high_tip_polygon_qp(xs, highs, lowers, uppers, tols, 0.80, 1.05, 0.01)
    assert sol is not None
    for k in range(4):
        val = sol["slope"] * xs[k] + sol["intercept"]
        assert lowers[k] - 1e-9 <= val <= uppers[k] + 1e-9

    # 2) Respects extra non-touch cutting-plane lower bounds while hugging highs and matching grid optimum
    extra_cuts = [(30.0, 10.32), (110.0, 10.02)]
    sol_cut = _solve_high_tip_polygon_qp(
        xs, highs, lowers, uppers, tols, 0.85, 1.03, 0.01, extra_lower_bounds=extra_cuts,
    )
    assert sol_cut is not None
    for k in range(4):
        v = sol_cut["slope"] * xs[k] + sol_cut["intercept"]
        assert lowers[k] - 1e-9 <= v <= uppers[k] + 1e-9
    for xc, fc in extra_cuts:
        assert sol_cut["slope"] * xc + sol_cut["intercept"] >= fc - 1e-9

    def obj_fn(yl, yr):
        sl = (yr - yl) / 120.0
        ic = yl - sl * 10.0
        return sum(((sl * xs[k] + ic - highs[k]) / tols[k]) ** 2 for k in range(4))

    yl_opt = sol_cut["slope"] * 10.0 + sol_cut["intercept"]
    yr_opt = sol_cut["slope"] * 130.0 + sol_cut["intercept"]
    opt_val = obj_fn(yl_opt, yr_opt)

    best_grid = float("inf")
    for yl in np.linspace(lowers[0], uppers[0], 101):
        for yr in np.linspace(lowers[-1], uppers[-1], 101):
            if not (0.85 * yl - 1e-12 <= yr <= 1.03 * yl + 1e-12):
                continue
            sl = (yr - yl) / 120.0
            ic = yl - sl * 10.0
            if all(lowers[k] - 1e-12 <= sl * xs[k] + ic <= uppers[k] + 1e-12 for k in range(4)) and all(
                sl * xc + ic >= fc - 1e-12 for xc, fc in extra_cuts
            ):
                best_grid = min(best_grid, obj_fn(float(yl), float(yr)))
    assert opt_val <= best_grid + 1e-6

    # 3) Infeasible polygon -> None
    infeasible = _solve_high_tip_polygon_qp(
        xs, highs, lowers, uppers, tols, 0.85, 1.03, 0.01, extra_lower_bounds=[(50.0, 10.80)],
    )
    assert infeasible is None


def test_pure_neckline_v6_corridor_touch_and_unlimited_wicks_capped_at_1_atr():
    # 1) 4 touches at 13.00 plus 4 non-touch bars piercing 13.00 + tol by ~0.65 ATR (13.55)
    #    (would fail v3/v4's <=2 pierce count cap), yet v6 accepts unlimited shadow count <= 1.0 ATR
    frame = _build_3touch_scenario(num_days=280, touch_indices=(25, 95, 145, 195), breakout_index=225, neck_level=13.0)
    for idx in (25, 95, 145, 195):
        frame.loc[idx, ["open", "high", "low", "close"]] = [12.70, 13.00, 12.50, 12.85]
    for spike_idx in (147, 149, 151, 153):
        frame.loc[spike_idx - 1, ["open", "high", "low", "close"]] = [12.70, 12.90, 12.60, 12.85]
        frame.loc[spike_idx, ["open", "high", "low", "close"]] = [12.85, 13.48, 12.80, 12.90]

    cfg = pure_neckline_bottom_v6_max_touch_experiment()
    with recognition_experiment(cfg):
        rec = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")
    pure_signals = [s for s in rec["signals"] if "pure_neckline_bottom" in s["pattern_types"]]
    assert len(pure_signals) == 1
    ev = {item["code"]: item["value"] for item in pure_signals[0]["patterns"][0]["evidence"]}
    assert ev["touch_distribution"]["independent_test_count"] == 4
    assert ev["touch_distribution"]["wick_pierce_count"] >= 3

    # 2) Adding a single non-touch bar at 115 whose upper shadow pierces by >1.0 ATR -> rejected
    bad_wick = frame.copy()
    bad_wick.loc[115, ["open", "high", "low", "close"]] = [12.60, 14.50, 12.40, 12.80]
    with recognition_experiment(cfg):
        rec_bad_wick = recognize_daily_history(bad_wick, "600999", "stock", recognizer="boundary_first")
    assert [s for s in rec_bad_wick["signals"] if "pure_neckline_bottom" in s["pattern_types"]] == []

    # 3) Adding a bar at 115 whose body_top penetrates above line + tol -> rejected
    bad_body = frame.copy()
    bad_body.loc[115, ["open", "high", "low", "close"]] = [13.95, 14.05, 12.60, 14.00]
    with recognition_experiment(cfg):
        rec_bad_body = recognize_daily_history(bad_body, "600999", "stock", recognizer="boundary_first")
    assert [s for s in rec_bad_body["signals"] if "pure_neckline_bottom" in s["pattern_types"]] == []


def test_pure_neckline_v6_annualized_slope_allows_slight_rise_and_multiyear_decline() -> None:
    cfg = resolve_named_experiment("pure_neckline_bottom_v6_max_touch")

    def _run_slope_case(
        num_days: int,
        touch_indices: tuple[int, int, int],
        breakout_index: int,
        ratio: float,
        start_y: float = 14.00,
    ):
        frame = _build_3touch_scenario(
            num_days=num_days,
            touch_indices=touch_indices,
            breakout_index=breakout_index,
            neck_level=14.00,
        )
        t0, t1, t2 = touch_indices
        span = float(t2 - t0)
        end_y = start_y * ratio
        for idx in touch_indices:
            y = start_y + (end_y - start_y) * ((idx - t0) / span)
            frame.loc[idx, ["open", "high", "low", "close"]] = [y - 0.35, y, y - 0.55, y - 0.15]
        # Keep breakout bar clearly above end_y + 1 ATR
        b_y = start_y + (end_y - start_y) * ((breakout_index - t0) / span)
        frame.loc[breakout_index, ["open", "high", "low", "close"]] = [b_y + 0.30, b_y + 1.35, b_y + 0.15, b_y + 1.20]
        with recognition_experiment(cfg):
            rec = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")
        return [s for s in rec["signals"] if "pure_neckline_bottom" in s["pattern_types"]]

    # (a) +3.5%/yr rising over ~8 months (170 trading days ~ 245 calendar days) -> passes with slope > 0
    sigs_slight_rise = _run_slope_case(num_days=220, touch_indices=(25, 110, 195), breakout_index=205, ratio=1.023)
    assert len(sigs_slight_rise) >= 1
    assert sigs_slight_rise[0]["patterns"][0]["neckline"]["slope"] > 0.0

    # (b) +30%/yr rising over ~8 months -> rejected (> +5%/yr max_annual_rise even across corridor)
    sigs_steep_rise = _run_slope_case(num_days=220, touch_indices=(25, 110, 195), breakout_index=205, ratio=1.20)
    assert sigs_steep_rise == []

    # (c) ~20-month -26% cumulative (~-15.6%/yr) decline -> passes (within -25%/yr & -35% cumulative)
    sigs_multiyear = _run_slope_case(
        num_days=490, touch_indices=(30, 260, 465), breakout_index=475, ratio=0.74, start_y=18.00,
    )
    assert len(sigs_multiyear) >= 1

    # (d) ~7-month -22% cumulative (~-38%/yr) decline -> rejected (exceeds -25%/yr)
    sigs_steep_drop = _run_slope_case(
        num_days=200, touch_indices=(25, 100, 175), breakout_index=185, ratio=0.78, start_y=18.00,
    )
    assert sigs_steep_drop == []


def test_pure_neckline_v6_discovers_4_touch_corridor_without_valid_pair_and_prefers_high_tips() -> None:
    cfg_v6 = resolve_named_experiment("pure_neckline_bottom_v6_max_touch")

    # (a) 4 alternating corridor touches share a ~13.05 line inside every [body-tol, high+tol],
    #     even though no single pair's high-high or body-body hits all 4 cleanly.
    frame_a = _build_3touch_scenario(
        num_days=250, touch_indices=(25, 85, 145, 195), breakout_index=210, neck_level=13.0,
    )
    frame_a.loc[25, ["open", "high", "low", "close"]] = [12.60, 13.25, 12.50, 12.80]
    frame_a.loc[85, ["open", "high", "low", "close"]] = [12.75, 13.40, 12.60, 12.90]
    frame_a.loc[145, ["open", "high", "low", "close"]] = [12.60, 13.20, 12.50, 12.75]
    frame_a.loc[195, ["open", "high", "low", "close"]] = [12.75, 13.38, 12.60, 12.88]
    with recognition_experiment(cfg_v6):
        rec_a = recognize_daily_history(frame_a, "600999", "stock", recognizer="boundary_first")
    sigs_a = [s for s in rec_a["signals"] if "pure_neckline_bottom" in s["pattern_types"]]
    assert len(sigs_a) == 1
    ev_a = {item["code"]: item["value"] for item in sigs_a[0]["patterns"][0]["evidence"]}
    assert ev_a["touch_distribution"]["independent_test_count"] == 4
    assert ev_a["touch_distribution"]["fit_source"] == "max_touch_high_tip"

    # (b) 3-touch high-tip line (75, 155, 225) with zero high-tip residual beats longer-span
    #     3-touch line (45, 155, 225) that misses 155's high tip.
    frame_b = _build_3touch_scenario(
        num_days=270, touch_indices=(45, 75, 155, 225), breakout_index=240, neck_level=13.20,
    )
    frame_b.loc[45, ["open", "high", "low", "close"]] = [13.90, 14.30, 13.70, 14.00]
    for idx in (75, 155, 225):
        frame_b.loc[idx, ["open", "high", "low", "close"]] = [12.70, 13.20, 12.50, 12.90]
    with recognition_experiment(cfg_v6):
        rec_b = recognize_daily_history(frame_b, "600999", "stock", recognizer="boundary_first")
    sigs_b = [s for s in rec_b["signals"] if "pure_neckline_bottom" in s["pattern_types"]]
    assert len(sigs_b) == 1
    ev_b = {item["code"]: item["value"] for item in sigs_b[0]["patterns"][0]["evidence"]}
    assert ev_b["touch_distribution"]["independent_test_count"] == 3
    assert ev_b["touch_distribution"]["first_touch_date"] == str(frame_b.loc[75, "date"])


def test_pure_neckline_v6_is_strictly_prefix_causal_and_supports_scan_watch_and_backtest() -> None:
    from caisen.decision import synthesize_decision

    cfg_v6 = resolve_named_experiment("pure_neckline_bottom_v6_max_touch")
    frame = _build_3touch_scenario(
        num_days=250, touch_indices=(25, 85, 145, 195), breakout_index=210, neck_level=13.0,
    )
    # Pre-breakout bar 209 approaches neckline for WATCH test
    frame.loc[209, ["open", "high", "low", "close"]] = [12.40, 12.95, 12.30, 12.88]

    pre_frame = frame.iloc[:210].copy()
    with recognition_experiment(cfg_v6):
        rec_full = recognize_daily_history(frame, "600999", "stock", recognizer="boundary_first")
        rec_pre = recognize_daily_history(pre_frame, "600999", "stock", recognizer="boundary_first")

    # 1) Strict prefix causality: pre-breakout prefix produces zero breakout signals
    assert [s for s in rec_pre["signals"] if "pure_neckline_bottom" in s["pattern_types"]] == []

    # 2) Forming patterns at pre-breakout bar support WATCH decision with max_touch_high_tip
    pure_forming = [
        p for p in rec_pre.get("patterns", [])
        if getattr(p, "pattern_type", None) == "pure_neckline_bottom"
    ]
    assert len(pure_forming) >= 1
    ev_f = {item["code"]: item["value"] for item in pure_forming[0].evidence}
    assert ev_f["neckline_selection"]["fit_source"] == "max_touch_high_tip"
    decision = synthesize_decision(
        "600999",
        "stock",
        {"1d": pure_forming},
        {"1d": float(pre_frame.iloc[-1]["close"])},
        {"1d": "usable"},
        bars_by_timeframe={"1d": pre_frame},
        watch_by_timeframe={"1d": {"date": str(pre_frame.iloc[-1]["date"]), "index": 209, "previous_atr": 0.6}},
    )
    assert decision["action"] == "WATCH"

    # 3) Full-history breakout signal runs cleanly through simulate_fixed_trades
    pure_sigs = [s for s in rec_full["signals"] if "pure_neckline_bottom" in s["pattern_types"]]
    assert len(pure_sigs) == 1
    bt_res = simulate_fixed_trades(frame, pure_sigs)
    assert len(bt_res["trades"]) == 1
    assert bt_res["accounting_checks"]["realized_pnl_matches_ending_equity"] is True


def test_pure_neckline_and_bull_flag_invalidation_use_atr_2_5_and_half_atr_buffers() -> None:
    from caisen.pattern_engine.session import DailyRecognitionSession
    from caisen.pattern_engine.pure_neckline import PureNecklineTracker
    from caisen.schemas import Pattern

    session = DailyRecognitionSession("600999", "stock", tick_size=0.01)
    session.date_strings = ["2025-01-01", "2025-01-02", "2025-01-03"]
    session.atr_values = [0.40, 0.40, 0.40]
    session.close_values = [10.50, 9.85, 8.95]
    session.high_values = [10.60, 10.00, 9.10]
    session.bars = [
        {"date": "2025-01-01", "close": 10.50, "high": 10.60},
        {"date": "2025-01-02", "close": 9.85, "high": 10.00},
        {"date": "2025-01-03", "close": 8.95, "high": 9.10},
    ]

    # 1) Pure neckline confirmed at 10.00:
    #    2.5*ATR = 1.00 -> dynamic threshold = 9.00;
    #    confirmation-close floor 10.50 * 0.85 = 8.925 does not bind.
    tracker = PureNecklineTracker(
        "600999", "stock", "1d", 0.01,
        resolve_named_experiment("pure_neckline_bottom_v6_max_touch"),
        {},
    )
    pure_pat = Pattern(
        "pure1", "600999", "stock", "1d", "pure_neckline_bottom", "bullish", "confirmed",
        "2024-06-01", 0, confirmation_date="2025-01-01", last_observed_date="2025-01-01",
        neckline={"slope": 0.0, "intercept": 10.00}, targets=[13.0],
        evidence=[{"code": "main_structure", "value": {"role": "main"}}],
    )
    tracker.confirmed_patterns.append(pure_pat)

    # 2) Bull flag confirmed at 10.00 reverts to legacy 0.5 ATR buffer (threshold = 9.80)
    flag_pat = Pattern(
        "flag1", "600999", "stock", "1d", "bull_flag", "bullish", "confirmed",
        "2024-12-01", 0, confirmation_date="2025-01-01", last_observed_date="2025-01-01",
        neckline={"slope": 0.0, "intercept": 10.00}, targets=[13.0],
        evidence=[{"code": "flag_breakout", "value": {"measured_target_locked": False, "target": 13.0}},
                  {"code": "flag_lifecycle", "value": {"state": "confirmed", "events": []}}],
    )
    session.flag_instances["flag1"] = flag_pat

    # Bar 1 (close 9.85 >= 9.00 and >= 9.80) -> both stay confirmed
    tracker._advance_confirmed(session, 1)
    session._advance_flag_lifecycles(1)
    assert pure_pat.state == "confirmed"
    assert flag_pat.state == "confirmed"

    # Bar 2 (close 8.95 < 9.00 and < 9.80) -> both invalidate
    tracker._advance_confirmed(session, 2)
    session._advance_flag_lifecycles(2)
    assert pure_pat.state == "invalidated"
    assert flag_pat.state == "invalidated"
    pure_invalidation = next(item["value"] for item in pure_pat.evidence
                             if item.get("code") == "neckline_invalidation")
    assert pure_invalidation["threshold"] == pytest.approx(9.0)
    assert pure_invalidation["dynamic_structure_exit_price"] == pytest.approx(9.0)
    assert pure_invalidation["structure_exit_floor"] == pytest.approx(10.5 * 0.85)
    assert pure_invalidation["threshold_basis"] == "dynamic"


def test_production_default_slope_and_touch_gap_ratio_config():
    from caisen.research_config import (
        MARKET_RECOGNITION_EXPERIMENT,
        recognition_context_snapshot,
        recognition_experiment,
        resolve_named_experiment,
    )

    cfg = resolve_named_experiment(MARKET_RECOGNITION_EXPERIMENT)
    assert cfg is not None
    assert cfg.pure_neckline_max_annual_decline == pytest.approx(0.15)
    assert cfg.pure_neckline_max_cumulative_decline == pytest.approx(0.35)
    assert cfg.pure_neckline_max_touch_gap_ratio == pytest.approx(0.80)
    assert "pure_neckline_max_touch_gap_ratio" in cfg.cache_key()
    with recognition_experiment(cfg):
        snap = recognition_context_snapshot()
    exp_snap = snap["recognition_experiment"]
    assert isinstance(exp_snap, dict)
    assert exp_snap["experiment_id"] == cfg.experiment_id
    assert exp_snap["pure_neckline_params"]["max_touch_gap_ratio"] == pytest.approx(0.80)

    with pytest.raises(ValueError, match="pure_neckline_max_touch_gap_ratio"):
        from dataclasses import replace
        replace(cfg, pure_neckline_max_touch_gap_ratio=0.0)


def test_touch_gap_ratio_cap_rejects_clustered_candidate_and_preserves_parity(monkeypatch):
    from caisen import _accel
    from caisen.research_config import resolve_named_experiment

    cfg = resolve_named_experiment("pure_neckline_bottom_v6_max_touch")
    assert cfg is not None

    def _run_session(bars: pd.DataFrame, timeframe: str, disable_accel: bool):
        monkeypatch.setattr(_accel, "_LOAD_ATTEMPTED", False)
        monkeypatch.setattr(_accel, "_LIB", None)
        if disable_accel:
            monkeypatch.setenv("CAISEN_DISABLE_ACCEL", "1")
        else:
            monkeypatch.delenv("CAISEN_DISABLE_ACCEL", raising=False)
        with recognition_experiment(cfg):
            rec = recognize_daily_history(
                bars,
                "600123",
                "stock",
                timeframe=timeframe,
                scan_pattern_types={"pure_neckline_bottom"},
            )
        pure_sigs = [s for s in rec["signals"] if "pure_neckline_bottom" in s["pattern_types"]]
        return [s["primary_pattern_id"] for s in pure_sigs], len(rec.get("signals", []))

    # Clustered right-tail touches on daily bars (gap ratio ~ 0.90 > 0.80) -> rejected by both C99 & Python
    clustered_daily = _build_3touch_scenario(
        num_days=260,
        touch_indices=(20, 175, 192),
        breakout_index=210,
    )
    assert _run_session(clustered_daily, "1d", False)[0] == []
    assert _run_session(clustered_daily, "1d", True)[0] == []

    # Evenly spaced touches on daily bars (gap ratio ~ 0.50 <= 0.80) -> accepted with C99/Python parity
    even_daily = _build_3touch_scenario(
        num_days=260,
        touch_indices=(25, 105, 185),
        breakout_index=210,
    )
    c_ids, c_ev = _run_session(even_daily, "1d", False)
    py_ids, py_ev = _run_session(even_daily, "1d", True)
    assert len(c_ids) >= 1
    assert c_ids == py_ids
    assert c_ev == py_ev

    # Clustered touches on weekly bars -> rejected by both C99 & Python
    start_w = date(2020, 1, 3)
    w_rows = []
    for i in range(110):
        d = (start_w + timedelta(weeks=i)).isoformat()
        c = 11.0
        h = 11.2
        lo = 10.6
        if i == 5:
            h = 24.0
            c = 11.0
        elif i in (20, 82, 87):
            c = 12.6
            h = 13.0
        elif i >= 95:
            c = 14.5
            h = 14.8
            lo = 14.0
        else:
            lo = 9.8
        w_rows.append((d, c, max(c, h), min(c, lo), c, 100000.0))
    clustered_weekly = pd.DataFrame(w_rows, columns=pd.Index(["date", "open", "high", "low", "close", "volume"]))
    assert _run_session(clustered_weekly, "1w", False)[0] == []
    assert _run_session(clustered_weekly, "1w", True)[0] == []


def test_equal_touch_geom_rank_prefers_flatter_and_more_uniform_over_residual():
    import numpy as np
    from caisen.pattern_engine.pure_neckline import PureNecklineTracker
    from caisen.research_config import resolve_named_experiment
    from caisen.schemas import Pivot

    cfg = resolve_named_experiment("pure_neckline_bottom_v6_max_touch")
    assert cfg is not None
    tracker = PureNecklineTracker("600124", "stock", "1d", 0.01, cfg, {})

    start = pd.Timestamp("2025-01-01")
    dates = [str((start + pd.Timedelta(days=i)).date()) for i in range(380)]
    n = len(dates)
    atr_arr = np.full(n, 0.3, dtype=float)
    tolerances = np.full(n, 0.15, dtype=float)
    close_arr = np.full(n, 8.0, dtype=float)

    # Candidate A: flat (0%/yr), uniform (gap=0.50), slightly higher residual (0.10)
    flat_line = {"slope": 0.0, "intercept": 10.0}
    flat_indices = (0, 180, 360)
    flat_grouped = [
        (
            Pivot(
                index=i,
                date=dates[i],
                price=10.1,
                kind="high",
                scale="neckline_test_2ATR",
                confirmed_at=i + 2,
                confirmed_date=dates[i + 2],
            ),
            0.15,
            0.10,
            "high",
            10.1,
        )
        for i in flat_indices
    ]
    high_flat = np.full(n, 8.5, dtype=float)
    body_flat = np.full(n, 8.4, dtype=float)
    cand_flat = tracker._register_candidate(
        flat_grouped, flat_line, "supply_corridor", "max_touch_high_tip",
        n - 1, dates, high_flat, close_arr, atr_arr, body_flat, tolerances,
        {(0, 180): 8.0, (180, 360): 8.0}, {}, {}, {},
    )
    assert cand_flat is not None

    # Candidate B: steeper (-12%/yr), less uniform (gap=0.75), zero residual
    slope_b = -0.12 / 360.0 * 10.0
    steep_line = {"slope": slope_b, "intercept": 10.0}
    steep_indices = (0, 270, 360)
    steep_grouped = [
        (
            Pivot(
                index=i,
                date=dates[i],
                price=slope_b * i + 10.0,
                kind="high",
                scale="neckline_test_2ATR",
                confirmed_at=i + 2,
                confirmed_date=dates[i + 2],
            ),
            0.15,
            0.0,
            "high",
            slope_b * i + 10.0,
        )
        for i in steep_indices
    ]
    cand_steep = tracker._register_candidate(
        steep_grouped, steep_line, "supply_corridor", "max_touch_high_tip",
        n - 1, dates, high_flat, close_arr, atr_arr, body_flat, tolerances,
        {(0, 270): 7.0, (270, 360): 7.0}, {}, {}, {},
    )
    assert cand_steep is not None
    assert cand_flat["score"] < cand_steep["score"]

    # F5: 2-year+ base (span_years=2, 3 touches) outranks 1-year base (span_years=1, 4 touches)
    start_long = pd.Timestamp("2023-01-01")
    dates_long = [str((start_long + pd.Timedelta(days=i)).date()) for i in range(820)]
    nl = len(dates_long)
    arr_atr_l = np.full(nl, 0.3, dtype=float)
    arr_tol_l = np.full(nl, 0.15, dtype=float)
    arr_close_l = np.full(nl, 8.0, dtype=float)
    arr_high_l = np.full(nl, 8.5, dtype=float)
    arr_body_l = np.full(nl, 8.4, dtype=float)

    g_2y = [
        (Pivot(index=i, date=dates_long[i], price=10.0, kind="high", scale="neckline_test_2ATR",
               confirmed_at=i + 2, confirmed_date=dates_long[i + 2]), 0.15, 0.0, "high", 10.0)
        for i in (0, 400, 760)
    ]
    cand_2y = tracker._register_candidate(
        g_2y, {"slope": 0.0, "intercept": 10.0}, "supply_corridor", "max_touch_high_tip",
        nl - 1, dates_long, arr_high_l, arr_close_l, arr_atr_l, arr_body_l, arr_tol_l,
        {(0, 400): 8.0, (400, 760): 8.0}, {}, {}, {},
    )
    g_1y_4t = [
        (Pivot(index=i, date=dates_long[i], price=10.0, kind="high", scale="neckline_test_2ATR",
               confirmed_at=i + 2, confirmed_date=dates_long[i + 2]), 0.15, 0.0, "high", 10.0)
        for i in (0, 120, 260, 400)
    ]
    cand_1y_4t = tracker._register_candidate(
        g_1y_4t, {"slope": 0.0, "intercept": 10.0}, "supply_corridor", "max_touch_high_tip",
        nl - 1, dates_long, arr_high_l, arr_close_l, arr_atr_l, arr_body_l, arr_tol_l,
        {(0, 120): 8.0, (120, 260): 8.0, (260, 400): 8.0}, {}, {}, {},
    )
    assert cand_2y is not None and cand_1y_4t is not None
    assert cand_2y["score"][0] == -2
    assert cand_1y_4t["score"][0] == -1
    assert cand_2y["score"] < cand_1y_4t["score"]


def test_export_forming_patterns_exports_waiting_and_dedups_without_shadowing():
    from caisen.pattern_engine.pure_neckline import PureNecklineTracker
    from caisen.pattern_engine.session import DailyRecognitionSession
    from caisen.pattern_engine.structure_boundary import start_confirmation_attempt
    from caisen.research_config import resolve_named_experiment
    from caisen.schemas import Pivot

    cfg = resolve_named_experiment("pure_neckline_bottom_v6_max_touch")
    assert cfg is not None

    start = pd.Timestamp("2024-01-01")
    n = 300
    dates = [str((start + pd.Timedelta(days=i)).date()) for i in range(n)]
    session = DailyRecognitionSession("600888", "stock", tick_size=0.01)
    session.date_strings = dates
    session.atr_values = [0.40] * n
    session.high_values = [10.0] * n
    session.low_values = [8.0] * n
    session.close_values = [9.80] * n
    session.bars = [{"date": d, "open": 9.8, "high": 10.0, "low": 8.0, "close": 9.8} for d in dates]

    tracker = PureNecklineTracker("600888", "stock", "1d", 0.01, cfg, {})
    tracker.prefix_min_low = 8.0
    tracker.prefix_max_high = 25.0

    def _mk_cand(cid: str, idxs: tuple[int, int, int], level: float, score: tuple, waiting: bool = False):
        p0 = Pivot(idxs[0], dates[idxs[0]], level, "high", idxs[0] + 2, dates[idxs[0] + 2], scale="neckline_test_2ATR")
        p2 = Pivot(idxs[2], dates[idxs[2]], level, "high", idxs[2] + 2, dates[idxs[2] + 2], scale="neckline_test_2ATR")
        cand = {
            "candidate_id": cid,
            "line": {"slope": 0.0, "intercept": level},
            "first_pivot": p0,
            "last_pivot": p2,
            "first_date": dates[idxs[0]],
            "last_date": dates[idxs[2]],
            "frozen_index": idxs[2] + 2,
            "frozen_date": dates[idxs[2] + 2],
            "touch_span_days": idxs[2] - idxs[0],
            "tests": [
                {
                    "group_id": f"g-{cid}-{k}", "pair_id": cid, "pivot_index": k,
                    "pivot_date": dates[k], "known_index": k + 2, "known_date": dates[k + 2],
                    "pivot_scale": "neckline_test_2ATR", "level": level, "departure_atr": 2.0,
                    "tolerance": 0.2, "normalized_residual": 0.0, "valid": True,
                    "source_pivot_indices": [k],
                }
                for k in idxs
            ],
            "score": score,
            "anchor_mode": "supply_corridor",
            "fit_source": "max_touch_high_tip",
        }
        if waiting:
            att, _ = start_confirmation_attempt(
                cid, 0.0, level, n - 2, dates[n - 2], level - 0.1, level, level + 0.1, 0.40, 0.01, 1.0, 2.0
            )
            assert att is not None
            cand["_confirmation_attempt"] = att
        return cand

    # 1) Far #1 candidate (level=11.50, distance=4.25 ATR)
    # 2) Near duplicate of #1 (level=11.55, within 0.5 ATR & 100% touch overlap) -> deduped
    # 3) Near #2 WATCH candidate (level=10.20, distance=1.0 ATR <= 2 ATR) -> NOT shadowed!
    # 4) Waiting candidate (level=9.60, close 9.80 >= 9.60, attempt.state=='waiting') -> exported FIRST!
    tracker.active_candidates = [
        _mk_cand("far-1", (20, 120, 220), 11.50, (-1, -3, 0.25, 0.0, -200, -220, 20)),
        _mk_cand("far-dup", (20, 120, 220), 11.55, (-1, -3, 0.26, 0.0, -200, -220, 20)),
        _mk_cand("near-watch", (40, 140, 240), 10.20, (0, -3, 0.25, 0.0, -200, -240, 40)),
        _mk_cand("wait-brk", (60, 160, 260), 9.60, (0, -3, 0.30, 0.0, -200, -260, 60), waiting=True),
    ]
    exported = tracker.export_forming_patterns(session)
    exported_ids = [p.pattern_id for p in exported]
    assert len(exported) == 3
    assert "60-260:forming" in exported_ids[0]
    assert "40-240:forming" in exported_ids[1]
    assert "20-220:forming" in exported_ids[2]
    assert all(p.neckline is not None and p.neckline["intercept"] != 11.55 for p in exported)
    wait_ev = {e["code"]: e["value"] for e in exported[0].evidence}
    assert wait_ev["neckline_breakout_attempt"]["state"] == "waiting"


def test_post_freeze_extension_ignores_slope_recheck_and_formation_low_dip():
    from caisen.pattern_engine.pure_neckline import PureNecklineTracker
    from caisen.pattern_engine.session import DailyRecognitionSession
    from caisen.research_config import resolve_named_experiment
    from caisen.schemas import Pivot

    cfg = resolve_named_experiment("pure_neckline_bottom_v6_max_touch")
    assert cfg is not None

    # Build 260 daily bars starting 2025-01-01; frozen line drops steeply enough that by bar 259
    # cumulative decline exceeds -35%, while formation period [0..180] was valid (-15%/yr).
    start = pd.Timestamp("2025-01-01")
    n_ext = 920
    dates_ext = [str((start + pd.Timedelta(days=i)).date()) for i in range(n_ext)]
    slope = -3.4 / 800.0  # at bar 800: 6.60 (-34% <= 35%); at bar 900: 6.175 (-38.25% > 35%!)
    session = DailyRecognitionSession("600777", "stock", tick_size=0.01)
    session.date_strings = dates_ext
    session.atr_values = [0.25] * n_ext
    session.high_values = [6.0] * n_ext
    # Brief dip below formation-period low (5.0 -> 4.8) after bar 800; rel_height = (6.175-4.8)/4.8 = 0.286
    lows = [5.0] * n_ext
    lows[850] = 4.8
    session.low_values = lows
    closes = [5.8] * n_ext
    closes[-1] = 5.95
    session.close_values = closes
    session.bars = [
        {"date": dates_ext[i], "open": closes[i], "high": 6.0, "low": lows[i], "close": closes[i]}
        for i in range(n_ext)
    ]

    tracker = PureNecklineTracker("600777", "stock", "1d", 0.01, cfg, {})
    tracker.prefix_min_low = 4.8
    tracker.prefix_max_high = 20.0
    idxs = (0, 400, 800)
    p0 = Pivot(idxs[0], dates_ext[idxs[0]], 10.0, "high", 2, dates_ext[2], scale="neckline_test_2ATR")
    p2 = Pivot(idxs[2], dates_ext[idxs[2]], 6.60, "high", 802, dates_ext[802], scale="neckline_test_2ATR")
    tracker.active_candidates = [{
        "candidate_id": "ext-past-35",
        "line": {"slope": slope, "intercept": 10.0},
        "first_pivot": p0,
        "last_pivot": p2,
        "first_date": dates_ext[0],
        "last_date": dates_ext[800],
        "frozen_index": 802,
        "frozen_date": dates_ext[802],
        "touch_span_days": 800,
        "tests": [
            {
                "group_id": f"g-ext-{k}", "pair_id": "ext-past-35", "pivot_index": k,
                "pivot_date": dates_ext[k], "known_index": k + 2, "known_date": dates_ext[k + 2],
                "pivot_scale": "neckline_test_2ATR", "level": slope * k + 10.0, "departure_atr": 2.0,
                "tolerance": 0.2, "normalized_residual": 0.0, "valid": True,
                "source_pivot_indices": [k],
            }
            for k in idxs
        ],
        "score": (-2, -3, 0.40, 0.0, -800, -800, 0),
        "anchor_mode": "supply_corridor",
        "fit_source": "max_touch_high_tip",
    }]

    # Even though cumulative drop at bar 919 is -39.1% (> 35%) and bar 850 dipped below formation low 5.0,
    # forming export MUST still succeed because extension slope is no longer re-checked.
    exported = tracker.export_forming_patterns(session)
    assert len(exported) == 1
    assert exported[0].state == "forming"


def test_scan_summary_projects_max_touch_gap_ratio_for_pure_neckline_only():
    from caisen.scan_summary import extract_pattern_quality

    pure = {
        "pattern_id": "p1",
        "pattern_type": "pure_neckline_bottom",
        "direction": "bullish",
        "timeframe": "1d",
        "state": "confirmed",
        "formed_at": "2025-01-01",
        "confirmation_date": "2026-02-01",
        "neckline": {"slope": 0.0, "intercept": 10.0},
        "key_points": {"pivot_1_index": 0, "latest_anchor_index": 200},
        "evidence": [
            {"code": "touch_distribution", "value": {"independent_test_count": 4, "max_touch_gap_ratio": 0.54321}},
        ],
    }
    tri = {
        "pattern_id": "t1",
        "pattern_type": "triangle_bottom",
        "direction": "bullish",
        "timeframe": "1d",
        "state": "confirmed",
        "formed_at": "2025-01-01",
        "confirmation_date": "2026-02-01",
        "neckline": {"slope": 0.0, "intercept": 10.0},
        "key_points": {"pivot_1_index": 0, "latest_anchor_index": 200},
        "evidence": [
            {"code": "touch_distribution", "value": {"independent_test_count": 4, "max_touch_gap_ratio": 0.54321}},
        ],
    }
    pure_q = extract_pattern_quality(pure)
    tri_q = extract_pattern_quality(tri)
    assert pure_q is not None
    assert tri_q is not None
    assert pure_q["max_touch_gap_ratio"] == pytest.approx(0.54321)
    assert "max_touch_gap_ratio" not in tri_q


def test_market_profile_enables_departure_15atr_and_rel_gap_10pct() -> None:
    from dataclasses import replace

    from caisen.research_config import (
        MARKET_RECOGNITION_EXPERIMENT,
        pure_neckline_bottom_v6_max_touch_experiment,
        recognition_context_snapshot,
        recognition_experiment,
        resolve_named_experiment,
    )

    legacy = pure_neckline_bottom_v6_max_touch_experiment()
    assert legacy.pure_neckline_min_departure_atr is None
    assert legacy.pure_neckline_min_gap_span_ratio == 0.0

    market = resolve_named_experiment(MARKET_RECOGNITION_EXPERIMENT)
    assert market is not None
    assert market.pure_neckline_min_departure_atr == pytest.approx(1.5)
    assert market.pure_neckline_min_gap_span_ratio == pytest.approx(0.10)
    assert market.cache_key() != replace(market, pure_neckline_min_departure_atr=None).cache_key()
    assert market.cache_key() != replace(market, pure_neckline_min_gap_span_ratio=0.0).cache_key()

    with recognition_experiment(market):
        snap = recognition_context_snapshot()
    rec_exp = snap["recognition_experiment"]
    assert rec_exp is not None
    assert rec_exp["pure_neckline_params"]["min_departure_atr"] == pytest.approx(1.5)
    assert rec_exp["pure_neckline_params"]["min_gap_span_ratio"] == pytest.approx(0.10)

    with pytest.raises(ValueError, match="pure_neckline_min_departure_atr"):
        replace(legacy, pure_neckline_min_departure_atr=0.0)
    with pytest.raises(ValueError, match="pure_neckline_min_departure_atr"):
        replace(legacy, pure_neckline_min_departure_atr=float("nan"))
    with pytest.raises(ValueError, match="pure_neckline_min_departure_atr"):
        replace(legacy, pure_neckline_min_departure_atr=float("inf"))
    with pytest.raises(ValueError, match="pure_neckline_min_gap_span_ratio"):
        replace(legacy, pure_neckline_min_gap_span_ratio=-0.01)
    with pytest.raises(ValueError, match="pure_neckline_min_gap_span_ratio"):
        replace(legacy, pure_neckline_min_gap_span_ratio=1.0)


def test_pure_neckline_departure_15atr_and_relative_gap_grouping() -> None:
    from dataclasses import replace

    import numpy as np

    from caisen.pattern_engine.pure_neckline import PureNecklineTracker
    from caisen.research_config import pure_neckline_bottom_v6_max_touch_experiment
    from caisen.schemas import Pivot

    base_cfg = pure_neckline_bottom_v6_max_touch_experiment()
    cfg_dep15 = replace(base_cfg, pure_neckline_min_departure_atr=1.5)
    cfg_rel10 = replace(base_cfg, pure_neckline_min_gap_span_ratio=0.10)

    # Departure of 1.2 ATR passes at 1.0 ATR and is rejected at 1.5 ATR
    pivots = [
        Pivot(10, "2024-01-15", 10.0, "high", 12, "2024-01-17", "2ATR"),
        Pivot(25, "2024-02-05", 10.0, "high", 27, "2024-02-07", "2ATR"),
    ]
    atr_arr = np.full(40, 1.0, dtype=float)
    sub_prices = np.array([10.0, 10.0], dtype=float)
    sub_tol = np.array([0.5, 0.5], dtype=float)
    devs = np.array([0.0, 0.0], dtype=float)
    pair_min_low = {(10, 25): 8.8}  # departure = 1.2 ATR

    t_base = PureNecklineTracker("000001", "stock", "1d", 0.01, base_cfg, {})
    t_dep15 = PureNecklineTracker("000001", "stock", "1d", 0.01, cfg_dep15, {})
    assert len(t_base._group_independent_touches(
        pivots, 0, np.array([0, 1]), sub_prices, None, sub_tol, devs, None, 0.0, 10.0, pair_min_low, atr_arr
    )) == 2
    assert len(t_dep15._group_independent_touches(
        pivots, 0, np.array([0, 1]), sub_prices, None, sub_tol, devs, None, 0.0, 10.0, pair_min_low, atr_arr
    )) == 1

    # Relative gap: eff_gap = max(10, 20) = 20; gap=12 (10->22) is rejected, gap=25 (10->35) passes
    pivots_gap = [
        Pivot(10, "2024-01-15", 10.0, "high", 12, "2024-01-17", "2ATR"),
        Pivot(22, "2024-01-31", 10.0, "high", 24, "2024-02-02", "2ATR"),
        Pivot(35, "2024-02-19", 10.0, "high", 37, "2024-02-21", "2ATR"),
        Pivot(210, "2024-11-01", 10.0, "high", 212, "2024-11-05", "2ATR"),
    ]
    atr_gap = np.full(220, 1.0, dtype=float)
    pair_min_gap = {
        (10, 22): 7.0, (10, 35): 7.0, (10, 210): 7.0,
        (22, 35): 7.0, (22, 210): 7.0, (35, 210): 7.0,
    }
    t_rel10 = PureNecklineTracker("000001", "stock", "1d", 0.01, cfg_rel10, {})
    grouped_rel = t_rel10._group_independent_touches(
        pivots_gap, 0, np.array([0, 1, 2, 3]),
        np.array([10.0, 10.0, 10.0, 10.0]), None, np.array([0.5, 0.5, 0.5, 0.5]),
        np.array([0.0, 0.0, 0.0, 0.0]), None, 0.0, 10.0, pair_min_gap, atr_gap,
        min_gap_override=20,
    )
    assert [p[0].index for p in grouped_rel] == [10, 35, 210]

