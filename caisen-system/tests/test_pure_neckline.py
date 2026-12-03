from datetime import date, timedelta

import pandas as pd

from caisen.daily_incremental import recognize_daily_history
from caisen.fixed_backtest import simulate_fixed_trades
from caisen.pure_neckline import _refit_inlier_line
from caisen.research_config import (
    RecognitionExperimentConfig,
    pure_neckline_bottom_experiment,
    pure_neckline_bottom_v2_experiment,
    pure_neckline_bottom_v3_dual_track_experiment,
    pure_neckline_bottom_v4_refit_experiment,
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
        l = low_overrides.get(idx, max(0.5, c - spread))
        if idx in high_overrides:
            o = min(o, h)
        rows.append((d, o, max(o, h, c), min(o, l, c), c, 100000.0))
    return pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])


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
    closes[breakout_index] = neck_level + 1.6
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


def test_pure_neckline_v4_market_scan_considers_buy_and_watches_forming(monkeypatch):
    from caisen import api
    from caisen.market import InstrumentFile, MarketDataResult

    # 1) Confirmed breakout on the final bar -> CONSIDER_BUY
    buy_frame = _build_3touch_scenario(num_days=260, touch_indices=(25, 130, 175), breakout_index=205)
    buy_frame = buy_frame.iloc[:206].copy().reset_index(drop=True)
    buy_frame["name"] = "纯颈线买点"
    buy_frame.attrs["quality"] = {"tick_size": 0.01, "lot_size": 100, "category": "stock"}
    buy_frame.attrs["provenance"] = {"data_version": "fixture-v1"}

    inst_buy = InstrumentFile("600901", "stock", "600901.csv")
    monkeypatch.setattr(api, "load_daily_bars", lambda item, root: MarketDataResult(item, bars=buy_frame, quality_status="usable"))
    buy_row, _ = api._analyze_scan_instrument(inst_buy, {"timeframes": ["1d"]})
    assert buy_row["action"] == "CONSIDER_BUY"
    assert any(p["pattern_type"] == "pure_neckline_bottom" for p in buy_row["patterns"])

    # 2) Forming pure neckline with latest close just below neckline (within 3 ATR) -> WATCH
    watch_frame = _build_3touch_scenario(num_days=260, touch_indices=(25, 130, 175), breakout_index=205)
    watch_frame = watch_frame.iloc[:205].copy().reset_index(drop=True)
    watch_frame.loc[204, ["open", "high", "low", "close"]] = [12.3, 12.6, 12.2, 12.5]
    watch_frame["name"] = "纯颈线观察"
    watch_frame.attrs["quality"] = {"tick_size": 0.01, "lot_size": 100, "category": "stock"}
    watch_frame.attrs["provenance"] = {"data_version": "fixture-v1"}

    inst_watch = InstrumentFile("600902", "stock", "600902.csv")
    monkeypatch.setattr(api, "load_daily_bars", lambda item, root: MarketDataResult(item, bars=watch_frame, quality_status="usable"))
    watch_row, _ = api._analyze_scan_instrument(inst_watch, {"timeframes": ["1d"]})
    assert watch_row["action"] == "WATCH"
    assert watch_row["watch"][0]["pattern_type"] == "pure_neckline_bottom"
