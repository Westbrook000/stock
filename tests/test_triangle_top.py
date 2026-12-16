"""Tests for Ticket 03: causal Prior Rally + dual-QP Bi-Directional Converging Triangle Top."""

from __future__ import annotations

import time
import pandas as pd
import pytest

from caisen.research_config import (
    RecognitionExperimentConfig,
    production_default_recognition_config,
    recognition_context_snapshot,
    recognition_experiment,
    resolve_named_experiment,
)


def test_v8_triangle_top_config_profiles_and_cache_key_isolation():
    v8_tri = resolve_named_experiment("v8_triangle_top_only")
    v8_pole = resolve_named_experiment("v8_pole_patterns_only")
    v8_full = resolve_named_experiment("pure_neckline_bottom_v8_pole_patterns")
    prod = production_default_recognition_config()
    baseline = RecognitionExperimentConfig(experiment_id="baseline")

    assert v8_tri.experiment_id == "v8_triangle_top_only"
    assert v8_tri.triangle_top_mode is True
    assert v8_tri.bull_flag_v2_mode is False
    assert v8_tri.pure_neckline_mode is False
    assert v8_tri.admission_types == frozenset({"triangle_top"})

    assert v8_pole.experiment_id == "v8_pole_patterns_only"
    assert v8_pole.bull_flag_v2_mode is True
    assert v8_pole.triangle_top_mode is True
    assert v8_pole.pure_neckline_mode is False
    assert v8_pole.admission_types == frozenset({"bull_flag", "triangle_top"})

    assert v8_full.experiment_id == "pure_neckline_bottom_v8_pole_patterns"
    assert v8_full.pure_neckline_mode is True
    assert v8_full.support_spring_mode is True
    assert v8_full.bull_flag_v2_mode is True
    assert v8_full.triangle_top_mode is True

    assert prod == v8_full
    assert prod.triangle_top_mode is True
    assert prod.bull_flag_v2_mode is True
    assert len(baseline.cache_key()) == 6
    assert v8_tri.cache_key() != baseline.cache_key()
    assert v8_tri.cache_key() != prod.cache_key()
    assert v8_pole.cache_key() != v8_tri.cache_key()
    assert v8_full.cache_key() == prod.cache_key()

    custom_tri = RecognitionExperimentConfig(
        experiment_id="v8_triangle_top_only",
        admission_types=frozenset({"triangle_top"}),
        triangle_top_mode=True,
        triangle_top_rally_min_er=0.45,
    )
    assert custom_tri.cache_key() != v8_tri.cache_key()

    with recognition_experiment(v8_tri):
        snap = recognition_context_snapshot()["recognition_experiment"]
    assert snap["triangle_top_mode"] is True
    assert snap["triangle_top_params"]["rally_min_er"] == 0.35
    assert snap["triangle_top_params"]["rally_min_gain_pct"] == 0.12
    assert snap["triangle_top_params"]["rally_min_gain_atr"] == 4.5
    assert snap["triangle_top_params"]["min_convergence"] == 0.50
    assert snap["triangle_top_params"]["max_convergence"] == 0.825
    assert snap["triangle_top_params"]["max_second_half_amp_ratio"] == 0.65
    assert snap["triangle_top_params"]["max_wick_pierce_atr"] == 0.50


def _make_triangle_top_bars(
    *,
    lo0_idx: int = 15,
    hi0_idx: int = 30,
    lo0_price: float = 10.0,
    hi0_price: float = 12.4,
    wedge_bars: int = 16,
    base_width: float = 1.60,
    k_upper: float = -0.04,
    k_lower: float = 0.025,
    prior_high_spike: float | None = None,
    breakout_mode: str = "up",  # "up" | "down" | "none"
    breakout_offset: int = 1,
    extra_upper_wick: float | None = None,
    extra_lower_wick: float | None = None,
    body_pierce_upper: bool = False,
    body_pierce_lower: bool = False,
    flat_second_half_amp: bool = False,
    total_days: int = 70,
) -> pd.DataFrame:
    """Build deterministic OHLCV bars for Converging Triangle Top tests."""
    i_lo0 = lo0_idx
    i_hi0 = hi0_idx
    i_end = i_hi0 + wedge_bars
    i_brk = i_end + breakout_offset
    days = max(total_days, i_brk + 15)
    dates = pd.bdate_range("2025-01-02", periods=days)

    def upper_at(x: int) -> float:
        return hi0_price + k_upper * (x - i_hi0)

    def lower_at(x: int) -> float:
        return (hi0_price - base_width) + k_lower * (x - i_hi0)

    rows = []
    # Pre-rally warmup
    for idx in range(i_lo0):
        c = lo0_price + (0.04 if idx % 2 == 0 else -0.04)
        o = c - 0.01
        h = max(o, c) + 0.04
        lo = min(o, c) - 0.04
        if prior_high_spike is not None and idx == 3:
            h = prior_high_spike
            c = lo0_price + 0.2
            o = lo0_price + 0.1
        rows.append((o, h, lo, c))

    # Prior Rally: i_lo0 .. i_hi0
    rally_span = max(i_hi0 - i_lo0, 1)
    for idx in range(i_lo0, i_hi0 + 1):
        t = (idx - i_lo0) / rally_span
        c = lo0_price + 0.02 + t * (hi0_price - 0.03 - lo0_price - 0.02)
        o = c - 0.03
        h = c + 0.02
        lo = o - 0.02
        if idx == i_lo0:
            lo = lo0_price
            o = lo0_price + 0.01
            c = lo0_price + 0.02
            h = c + 0.02
        elif idx == i_hi0:
            h = hi0_price
            c = hi0_price - 0.03
            o = c - 0.04
            lo = o - 0.03
        rows.append((o, h, lo, c))

    # Converging wedge bars: i_hi0 + 1 .. i_end
    # Schedule 4 clear alternating swings across the wedge:
    # trough1 ~ 0.25, peak2 ~ 0.55, trough2 ~ 0.85 of wedge_bars
    t1 = i_hi0 + max(4, round(0.25 * wedge_bars))
    p2 = i_hi0 + max(8, round(0.56 * wedge_bars))
    t2 = i_hi0 + max(12, round(0.86 * wedge_bars))
    for idx in range(i_hi0 + 1, i_end + 1):
        u = upper_at(idx)
        low_val = lower_at(idx)
        gap = max(u - low_val, 0.10)
        mid = 0.5 * (u + low_val)
        step = idx - i_hi0
        is_second_half = step > (wedge_bars // 2)
        if idx == t1 or idx == t2:
            lo = low_val
            o = low_val + 0.06
            c = low_val + 0.04
            h = low_val + (0.28 * gap if not is_second_half else 0.16 * gap)
        elif idx == p2:
            h = u
            c = u - 0.03
            o = u - 0.05
            lo = u - (0.22 * gap if not is_second_half else 0.14 * gap)
        else:
            # Smoothly interpolate between touches while staying strictly inside rails
            if idx < t1:
                frac = (idx - i_hi0) / max(t1 - i_hi0, 1)
                center = u * (1 - frac) + low_val * frac
            elif idx < p2:
                frac = (idx - t1) / max(p2 - t1, 1)
                center = low_val * (1 - frac) + u * frac
            elif idx < t2:
                frac = (idx - p2) / max(t2 - p2, 1)
                center = u * (1 - frac) + low_val * frac
            else:
                frac = (idx - t2) / max(i_end - t2, 1)
                center = low_val * (1 - frac) + mid * frac
            half_bar = 0.22 * gap if not is_second_half else (0.45 * gap if flat_second_half_amp else 0.10 * gap)
            c = min(max(center, low_val + 0.05), u - 0.05)
            o = min(max(c - 0.02, low_val + 0.03), u - 0.03)
            h = min(u - 0.01, max(o, c) + half_bar)
            lo = max(low_val + 0.01, min(o, c) - half_bar)
            if flat_second_half_amp and is_second_half:
                # Stretch wicks inside rails in 2nd half so amplitude doesn't decay
                h = u - 0.005
                lo = low_val + 0.005

        if extra_upper_wick is not None and idx == p2:
            h = u + extra_upper_wick
        if extra_lower_wick is not None and idx == t2:
            lo = low_val - extra_lower_wick
        if body_pierce_upper and idx == i_hi0 + 6:
            o = u + 0.08
            c = u + 0.10
            h = c + 0.02
        if body_pierce_lower and idx == i_hi0 + 12:
            o = low_val + 0.04
            c = low_val - 0.35
            lo = c - 0.03
        rows.append((o, h, lo, c))

    # Post-wedge bars
    for idx in range(i_end + 1, days):
        u = upper_at(idx)
        low_val = lower_at(idx)
        if idx < i_brk:
            mid = 0.5 * (u + low_val)
            rows.append((mid - 0.02, mid + 0.03, mid - 0.03, mid))
        elif breakout_mode == "up":
            if idx == i_brk:
                c = u + 0.45
                o = u - 0.02
                rows.append((o, c + 0.05, o - 0.02, c))
            else:
                prev_c = rows[-1][3]
                c = prev_c + 0.02
                rows.append((prev_c, c + 0.03, prev_c - 0.02, c))
        elif breakout_mode == "down":
            if idx == i_brk:
                c = low_val - 0.45
                o = low_val + 0.02
                rows.append((o, o + 0.02, c - 0.05, c))
            else:
                prev_c = rows[-1][3]
                c = prev_c - 0.02
                rows.append((prev_c, prev_c + 0.02, c - 0.03, c))
        else:
            mid = 0.5 * (u + low_val)
            rows.append((mid - 0.01, mid + 0.02, mid - 0.02, mid))

    frame = pd.DataFrame(
        [
            {
                "date": dt.strftime("%Y-%m-%d"),
                "open": float(o),
                "high": float(h),
                "low": float(lo),
                "close": float(c),
                "volume": 1_000_000.0,
            }
            for dt, (o, h, lo, c) in zip(dates, rows)
        ]
    )
    frame.attrs["quality"] = {"tick_size": 0.01}
    return frame


def test_triangle_top_upward_breakout_emits_bullish_signal_without_high_zone_gate():
    from caisen.pattern_engine.session import recognize_daily_history

    v8_tri = resolve_named_experiment("v8_triangle_top_only")
    # Include a prior historical peak at 25.0 so the Prior Rally (10.0 -> 12.4) starts at low prior_position_ratio.
    bars = _make_triangle_top_bars(prior_high_spike=25.0, breakout_mode="up")
    with recognition_experiment(v8_tri):
        result = recognize_daily_history(bars, "000001", "stock")

    tri_signals = [s for s in result["signals"] if "triangle_top" in s.get("pattern_types", [])]
    assert len(tri_signals) == 1
    sig = tri_signals[0]
    assert sig["signal_date"] == str(bars.iloc[47]["date"])
    pat = sig["patterns"][0]
    assert pat["pattern_type"] == "triangle_top"
    assert pat["direction"] == "bullish"
    assert pat["state"] == "confirmed"
    assert pat["neckline"]["slope"] <= 0.0

    ev = {item["code"]: item["value"] for item in pat["evidence"]}
    geom = ev["triangle_geometry"]
    brk = ev["neckline_breakout"]
    assert geom["version"] == "v8"
    assert geom["rally_bars"] == 15
    assert geom["rally_er"] >= 0.35
    assert geom["upper_rail"]["slope"] <= 0.0
    assert geom["lower_rail"]["slope"] > 0.0
    assert len(geom["upper_touches"]) >= 2
    assert geom["upper_touches"][0] == geom["rally_hi0_index"]

    assert len(geom["lower_touches"]) >= 2
    assert geom["prior_position_ratio"] is not None
    assert geom["prior_position_ratio"] < 0.25
    assert 0.50 <= brk["convergence_ratio"] <= 0.825
    assert geom["second_half_amp_ratio"] <= 0.65

    expected_target = float(bars.iloc[47]["close"]) + geom["base_width"]
    assert pat["targets"] == [pytest.approx(expected_target)]
    assert ev["targets"]["prices"] == [pytest.approx(expected_target)]
    assert any(k.startswith("pivot_") and k.endswith("_index") and isinstance(v, int) for k, v in pat["key_points"].items())


def test_triangle_top_rejects_bad_rallies_wick_body_and_convergence_violations():
    from caisen.pattern_engine.session import recognize_daily_history

    v8_tri = resolve_named_experiment("v8_triangle_top_only")

    def _run(bars: pd.DataFrame) -> list[dict]:
        with recognition_experiment(v8_tri):
            return [
                s
                for s in recognize_daily_history(bars, "000001", "stock")["signals"]
                if "triangle_top" in s.get("pattern_types", [])
            ]

    # 1. Sub-12% Prior Rally (e.g. 8% gain) must be rejected
    weak_rally = _make_triangle_top_bars(lo0_price=10.0, hi0_price=10.8, base_width=0.55, k_upper=-0.014, k_lower=0.009)
    assert _run(weak_rally) == []

    # 2. Short Prior Rally (< 10 bars, e.g. 6 bars) must be rejected
    short_rally = _make_triangle_top_bars(lo0_idx=2, hi0_idx=8)
    assert _run(short_rally) == []

    # 3. ATR-adaptive Prior Rally: 15% rally passes in low ATR, fails when pre-rally ATR >= 4% (4.5 * 4% = 18%)
    low_atr_rally = _make_triangle_top_bars(
        lo0_price=10.0, hi0_price=11.5, base_width=1.0, k_upper=-0.025, k_lower=0.016
    )
    assert len(_run(low_atr_rally)) == 1
    high_atr_rally = low_atr_rally.copy()
    for idx in range(0, 31):
        c = float(high_atr_rally.loc[idx, "close"])
        high_atr_rally.loc[idx, "high"] = c + 0.55
        high_atr_rally.loc[idx, "low"] = c - 0.55
    assert _run(high_atr_rally) == []

    # 4. A horizontal or slightly rising lower rail can confirm.
    flat_bottom = _make_triangle_top_bars(k_upper=-0.065, k_lower=0.0)
    pseudo_flat = _make_triangle_top_bars(k_upper=-0.062, k_lower=0.002)
    assert len(_run(flat_bottom)) == 1
    assert len(_run(pseudo_flat)) == 1

    # 5. Upper rail cumulative decline > 20% must be rejected
    steep_upper = _make_triangle_top_bars(
        lo0_price=10.0, hi0_price=14.0, base_width=4.0, k_upper=-0.19, k_lower=0.05
    )
    assert _run(steep_upper) == []

    # 6. Body-Strict Coverage violation on upper or lower rail must be rejected
    assert _run(_make_triangle_top_bars(body_pierce_upper=True)) == []
    assert _run(_make_triangle_top_bars(body_pierce_lower=True)) == []

    # 7. Wick Piercing Cap (> 0.5 ATR) on upper or lower rail must be rejected
    assert _run(_make_triangle_top_bars(extra_upper_wick=0.35)) == []
    assert _run(_make_triangle_top_bars(extra_lower_wick=0.35)) == []

    # 8. Second-half amplitude decay > 65% must be rejected
    assert _run(_make_triangle_top_bars(flat_second_half_amp=True)) == []

    # 9. Convergence outside [0.50, 0.825] at breakout (both < 0.50 early and > 0.825 late) must be rejected
    too_early = _make_triangle_top_bars(k_upper=-0.020, k_lower=0.012, base_width=1.60)
    too_late = _make_triangle_top_bars(k_upper=-0.054, k_lower=0.034, base_width=1.60)
    for idx in range(47, len(too_late)):
        too_late.loc[idx, "open"] = 12.45 + (idx - 47) * 0.05
        too_late.loc[idx, "close"] = 12.65 + (idx - 47) * 0.05
        too_late.loc[idx, "high"] = 12.70 + (idx - 47) * 0.05
        too_late.loc[idx, "low"] = 12.40 + (idx - 47) * 0.05
    assert _run(too_early) == []
    assert _run(too_late) == []


def test_triangle_top_downward_breakdown_retires_silently_without_any_signal_or_risk_alert():
    from caisen.pattern_engine.session import recognize_daily_history
    from caisen.decision import synthesize_decision

    v8_tri = resolve_named_experiment("v8_triangle_top_only")
    bars = _make_triangle_top_bars(breakout_mode="down", total_days=70)
    # After breaking down on bar 47, bounce strongly back above upper rail on bar 52
    # to verify Consumed Boundary Phase prevents re-emission.
    for idx in range(51, 56):
        bars.loc[idx, "open"] = 12.2
        bars.loc[idx, "close"] = 12.6
        bars.loc[idx, "high"] = 12.7
        bars.loc[idx, "low"] = 12.1

    with recognition_experiment(v8_tri):
        res_at_breakdown = recognize_daily_history(bars.iloc[:48].copy(), "000001", "stock")
        res_full = recognize_daily_history(bars, "000001", "stock")

    assert res_at_breakdown["signals"] == []
    assert res_at_breakdown["patterns"] == []
    assert res_full["signals"] == []
    assert [p for p in res_full["patterns"] if p.pattern_type == "triangle_top"] == []

    # Even with an open position (has_position=True), downward breakdown emits ZERO SELL_IF_HELD / risk warning.
    decision = synthesize_decision(
        "000001",
        "stock",
        {"1d": res_at_breakdown["patterns"], "1w": []},
        {"1d": float(bars.iloc[47]["close"])},
        {"1d": "usable", "1w": "insufficient"},
        bars_by_timeframe={"1d": bars.iloc[:48].copy()},
        has_position=True,
    )
    assert decision["action"] == "WAIT"
    assert decision["action"] != "SELL_IF_HELD"
    assert decision["candidate_plans"] == []
    assert decision["watch"] == []


def test_triangle_top_upward_consumed_boundary_phase_prevents_repeat_triggers():
    from caisen.pattern_engine.session import recognize_daily_history

    v8_tri = resolve_named_experiment("v8_triangle_top_only")
    bars = _make_triangle_top_bars(breakout_mode="up", total_days=70)
    # Dip back inside on bar 48, then break above upper rail again on bar 49
    bars.loc[48, "open"] = 11.45
    bars.loc[48, "close"] = 11.40
    bars.loc[48, "high"] = 11.50
    bars.loc[48, "low"] = 11.35
    bars.loc[49, "open"] = 11.45
    bars.loc[49, "close"] = 12.25
    bars.loc[49, "high"] = 12.30
    bars.loc[49, "low"] = 11.42

    with recognition_experiment(v8_tri):
        res = recognize_daily_history(bars, "000001", "stock")
    tri_sigs = [s for s in res["signals"] if "triangle_top" in s.get("pattern_types", [])]
    assert len(tri_sigs) == 1
    assert tri_sigs[0]["signal_date"] == str(bars.iloc[47]["date"])


def test_triangle_top_fractional_apex_expires_waiting_attempt_before_geometry_retirement():
    from types import SimpleNamespace
    import numpy as np
    from caisen.pattern_engine.pole_patterns import ConvergingTriangleTop, PolePatternTracker
    from caisen.pattern_engine.structure_boundary import FrozenConfirmationAttempt

    cfg = resolve_named_experiment("v8_triangle_top_only")
    tracker = PolePatternTracker("000001", "stock", "1d", 0.01, cfg)
    tri = ConvergingTriangleTop(
        start_idx=0, start_date="2025-01-02", frozen_idx=0, frozen_date="2025-01-02",
        wedge_bars=10, upper_slope=-0.1, upper_intercept=12.0,
        lower_slope=0.02, lower_intercept=10.0, base_width=2.0,
        gap_at_frozen=2.0, convergence_at_frozen=0.5, upper_decline_pct=0.1,
        lower_rise_pct=0.02, lower_rise_share=0.2, second_half_amp_ratio=0.5,
        max_wick_pierce_atr=0.0, upper_touches=(0, 1), lower_touches=(0, 1),
        invalidation_low=9.0)
    attempt = FrozenConfirmationAttempt(
        "30:0", -0.1, 12.0, 15, "2025-01-23", 10.5, 0.1, 10.7,
        events=[{"kind": "attempt_started", "index": 15, "date": "2025-01-23"}],
        last_index=16)
    tracker.active_triangle_peaks[30] = {
        "triangle": tri, "rally": SimpleNamespace(er=0.8), "hi0_price": 12.4,
        "confirmation_attempt": attempt,
    }
    dates = pd.bdate_range("2025-01-02", periods=18).strftime("%Y-%m-%d").tolist()
    session = SimpleNamespace(date_strings=dates, coordinate_offset=0, atr_values=np.full(18, 0.1))
    prices = np.full(18, 11.0)
    tracker._step_triangle_top(session, 17, prices, prices, prices, prices, prices,
                               np.full(18, 0.1))

    assert attempt.state == "expired"
    assert attempt.events[-1]["kind"] == "attempt_expired"
    assert tracker.consumed_triangle_phases[-1]["reason"] == "triangle_attempt_expired"


def test_triangle_top_main_sleeve_integration_plans_api_watch_and_backtest():
    from caisen.api.services.recognition import (
        _STANDALONE_NEW_PATH_TYPES,
        _decision_patterns_by_timeframe,
        _supported_main_patterns,
    )
    from caisen.decision import synthesize_decision
    from caisen.pattern_engine.session import recognize_daily_history
    from caisen.backtest import PATTERN_TYPES, simulate_fixed_trades
    from caisen.migration import SUPPORTED_NEW_PATH_TYPES
    from caisen.pattern_engine.patterns import current_pattern_snapshot
    from caisen.plans import BUY_CANDIDATE_PATTERN_TYPES, build_trade_plan
    from caisen.schemas import Pattern

    assert "triangle_top" in SUPPORTED_NEW_PATH_TYPES
    assert "triangle_top" in BUY_CANDIDATE_PATTERN_TYPES
    assert "triangle_top" in _STANDALONE_NEW_PATH_TYPES
    assert "triangle_top" in PATTERN_TYPES

    v8_tri = resolve_named_experiment("v8_triangle_top_only")
    bars = _make_triangle_top_bars(breakout_mode="up", total_days=70)
    # 1. Forming WATCH near upper rail (stop at bar 46 and place close within 1.0 ATR below upper(46))
    forming_bars = bars.iloc[:47].copy()
    upper_46 = 12.4 - 0.04 * 16
    forming_bars.loc[46, "open"] = upper_46 - 0.12
    forming_bars.loc[46, "close"] = upper_46 - 0.06
    forming_bars.loc[46, "high"] = upper_46 - 0.02
    forming_bars.loc[46, "low"] = upper_46 - 0.14

    with recognition_experiment(v8_tri):
        forming_res = recognize_daily_history(forming_bars, "000001", "stock")
    forming_pats = [p for p in forming_res["patterns"] if p.pattern_type == "triangle_top" and p.state == "forming"]
    assert len(forming_pats) == 1
    snap = current_pattern_snapshot(forming_res["patterns"])
    assert any(p.pattern_type == "triangle_top" and p.state == "forming" for p in snap)
    assert len(_supported_main_patterns(forming_pats)) == 1
    assert len(_decision_patterns_by_timeframe({"1d": forming_pats, "1w": []})["1d"]) == 1

    watch_dec = synthesize_decision(
        "000001",
        "stock",
        {"1d": forming_pats, "1w": []},
        {"1d": float(forming_bars.iloc[-1]["close"])},
        {"1d": "usable", "1w": "insufficient"},
        bars_by_timeframe={"1d": forming_bars},
        watch_by_timeframe={"1d": forming_res["latest_bar"]},
    )
    assert watch_dec["action"] == "WATCH"
    assert watch_dec["reason_codes"] == ["forming_near_frozen_boundary"]
    assert watch_dec["watch"][0]["pattern_type"] == "triangle_top"

    # 2. Confirmed bullish triangle_top -> CONSIDER_BUY plan & Backtrader trade with close + base_width target
    with recognition_experiment(v8_tri):
        full_res = recognize_daily_history(bars, "000001", "stock")
    tri_sigs = [s for s in full_res["signals"] if "triangle_top" in s.get("pattern_types", [])]
    assert len(tri_sigs) == 1
    confirmed_pat = tri_sigs[0]["patterns"][0]
    ev = {i["code"]: i["value"] for i in confirmed_pat["evidence"]}
    expected_target = float(bars.iloc[47]["close"]) + ev["triangle_geometry"]["base_width"]

    confirm_bars = bars.iloc[:48].copy()
    plan = build_trade_plan(confirmed_pat, float(confirm_bars.iloc[-1]["close"]), bars=confirm_bars)
    assert plan["decision"] == "CONSIDER_BUY"
    assert plan["targets"] == [pytest.approx(expected_target)]

    # Set bar 48 open above upper(48) inside 3*ATR band and bar 50 high >= expected_target
    bt_bars = bars.copy()
    bt_bars.loc[48, "open"] = float(bars.iloc[47]["close"]) + 0.02
    bt_bars.loc[48, "high"] = bt_bars.loc[48, "open"] + 0.15
    bt_bars.loc[48, "low"] = bt_bars.loc[48, "open"] - 0.05
    bt_bars.loc[48, "close"] = bt_bars.loc[48, "open"] + 0.08
    bt_bars.loc[50, "high"] = expected_target + 0.10
    bt_res = simulate_fixed_trades(bt_bars, tri_sigs)
    assert len(bt_res["trades"]) == 1
    trade = bt_res["trades"][0]
    assert trade["pattern_types"] == ["triangle_top"]
    assert trade["measured_target_source_pattern_id"] == confirmed_pat["pattern_id"]
    assert trade["measured_target_price"] == pytest.approx(expected_target)
    assert trade["exit_reason"] == "take_profit"

    # 3. Bearish triangle_top MUST be strictly rejected from Backtrader and trade plans
    bearish_pat = Pattern(
        pattern_id="000001-1d-triangle_top-bear",
        code="000001",
        kind="stock",
        timeframe="1d",
        pattern_type="triangle_top",
        direction="bearish",
        state="confirmed",
        formed_at="2025-02-13",
        confirmed_at=47,
        confirmation_date=str(bars.iloc[47]["date"]),
        neckline=confirmed_pat["neckline"],
        targets=[8.0],
        evidence=[
            {"code": "neckline_breakout", "value": ev["neckline_breakout"]},
            {"code": "targets", "value": {"prices": [8.0], "available": True}},
        ],
    )
    bear_plan = build_trade_plan(bearish_pat, float(confirm_bars.iloc[-1]["close"]), bars=confirm_bars)
    assert bear_plan["decision"] == "WAIT"
    assert "pattern_not_confirmed_bullish" in bear_plan["reason_codes"]

    bear_sig = {
        "signal_date": str(bars.iloc[47]["date"]),
        "entry_date": str(bars.iloc[48]["date"]),
        "pattern_ids": [bearish_pat.pattern_id],
        "pattern_types": ["triangle_top"],
        "pattern_tags": [{"pattern_id": bearish_pat.pattern_id, "pattern_type": "triangle_top"}],
        "pattern": bearish_pat.to_dict(),
        "patterns": [bearish_pat.to_dict()],
    }
    bear_bt = simulate_fixed_trades(bt_bars, [bear_sig])
    assert bear_bt["trades"] == []


def test_triangle_top_exempt_from_pure_neckline_bottom_nested_suppression():
    from caisen.pattern_engine.session import DailyRecognitionSession
    from caisen.schemas import Pattern

    parent = Pattern(
        pattern_id="parent-pure",
        code="000001",
        kind="stock",
        timeframe="1d",
        pattern_type="pure_neckline_bottom",
        direction="bullish",
        state="confirmed",
        formed_at="2024-06-01",
        confirmed_at=200,
        confirmation_date="2025-03-10",
        key_points={
            "pivot_1_index": 10,
            "pivot_1_date": "2024-06-01",
            "pivot_2_index": 180,
            "pivot_2_date": "2025-03-05",
            "pivot_scale": "pure_neckline",
        },
        neckline={"slope": 0.0, "intercept": 15.0},
        evidence=[
            {
                "code": "main_structure",
                "value": {
                    "role": "main",
                    "first_trough_date": "2024-06-01",
                    "structure_end_date": "2025-03-10",
                    "support_lower": 8.0,
                    "pivot_scale": "pure_neckline",
                },
            },
            {"code": "neckline_selection", "value": {"structure_known_at": "2025-03-05"}},
        ],
    )
    child_tri = Pattern(
        pattern_id="child-tri",
        code="000001",
        kind="stock",
        timeframe="1d",
        pattern_type="triangle_top",
        direction="bullish",
        state="confirmed",
        formed_at="2025-02-13",
        confirmed_at=195,
        confirmation_date="2025-03-07",
        key_points={
            "pivot_1_index": 150,
            "pivot_1_date": "2025-02-13",
            "pivot_2_index": 165,
            "pivot_2_date": "2025-03-04",
            "pivot_scale": "triangle_top_v8",
        },
        neckline={"slope": -0.04, "intercept": 18.0},
        invalidation=10.8,
        evidence=[],
    )
    nested = DailyRecognitionSession._nested_ids([parent, child_tri], "2025-03-10")
    assert "child-tri" not in nested


def test_triangle_top_preserves_strict_prefix_causality_and_2500_bar_speed():
    from caisen.pattern_engine.session import recognize_daily_history

    v8_tri = resolve_named_experiment("v8_triangle_top_only")
    full_bars = _make_triangle_top_bars(breakout_mode="up", total_days=70)
    with recognition_experiment(v8_tri):
        full_res = recognize_daily_history(full_bars, "000001", "stock")

    for k in (46, 47, 48, 55):
        prefix = full_bars.iloc[:k].copy()
        cutoff = str(prefix.iloc[-1]["date"])
        with recognition_experiment(v8_tri):
            pref_res = recognize_daily_history(prefix, "000001", "stock")
        assert [s["signal_date"] for s in pref_res["signals"]] == [
            s["signal_date"] for s in full_res["signals"] if s["signal_date"] <= cutoff
        ]

    # 2,500-bar synthetic speed benchmark under v8_pole_patterns_only
    n_bars = 2500
    dates = pd.bdate_range("2015-01-02", periods=n_bars)
    base_rows = []
    for i, dt in enumerate(dates):
        wave = 10.0 + 2.0 * (1.0 if (i // 40) % 2 == 0 else -1.0) * ((i % 40) / 40.0)
        base_rows.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "open": wave - 0.05,
                "high": wave + 0.12,
                "low": wave - 0.12,
                "close": wave,
                "volume": 1_000_000.0,
            }
        )
    long_df = pd.DataFrame(base_rows)
    long_df.attrs["quality"] = {"tick_size": 0.01}

    v8_pole = resolve_named_experiment("v8_pole_patterns_only")
    t0 = time.perf_counter()
    with recognition_experiment(v8_pole):
        recognize_daily_history(long_df, "000001", "stock")
    elapsed = time.perf_counter() - t0
    # 1,000 symbols * elapsed <= 60 min (3600s) -> single symbol must stay well below 3.6s (target < 1.5s)
    assert elapsed < 2.0, f"2500-bar v8_pole_patterns_only took {elapsed:.3f}s"
