"""Tests for Ticket 04 & Ticket 05: causal horizontal Support Spring recognition."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from caisen.pattern_engine.session import (
    generate_daily_signals_boundary_first,
    recognize_daily_history,
)
from caisen.backtest import simulate_fixed_trades
from caisen.research_config import (
    RecognitionExperimentConfig,
    production_default_recognition_config,
    pure_neckline_bottom_v6_max_touch_experiment,
    recognition_experiment,
    resolve_named_experiment,
)


def _core_spring_config() -> RecognitionExperimentConfig:
    """Opt-in Support Spring config with low-position/recency disabled for geometric tests."""
    return RecognitionExperimentConfig(
        experiment_id="support_spring_core_test",
        pure_neckline_mode=True,
        pure_neckline_min_touch_span_months=6,
        pure_neckline_enforce_overall_maturity=False,
        pure_neckline_interior_pos_min=0.50,
        pure_neckline_interior_pos_max=1.0,
        pure_neckline_dual_track_coverage=True,
        pure_neckline_max_wick_pierce_bars=0,
        pure_neckline_max_wick_pierce_atr=1.0,
        pure_neckline_unlimited_wick_pierce_bars=True,
        pure_neckline_use_annualized_slope=True,
        pure_neckline_max_annual_decline=0.25,
        pure_neckline_max_annual_rise=0.05,
        pure_neckline_max_cumulative_decline=0.35,
        pure_neckline_max_cumulative_rise=0.08,
        pure_neckline_max_touch_mode=True,
        pure_neckline_reject_rising_slope=False,
        pure_neckline_flat_snap_decline=0.0,
        support_spring_mode=True,
        support_spring_enforce_low_position=False,
        support_spring_max_last_touch_age_days=0,
    )


def _make_spring_bars(
    *,
    floor: float = 10.0,
    second_touch: bool = True,
    break_close: float = 9.75,
    break_low: float = 9.50,
    reclaim_close: float = 10.10,
    reclaim_offset: int = 3,
    second_dip_and_reclaim: bool = False,
    post_reclaim_invalidation: bool = False,
    reclaim_confirms_break_pivot: bool = False,
    followthrough_to_20pct: bool = False,
) -> pd.DataFrame:
    """Build a synthetic daily series with small ATR (~0.15) and two 2-ATR support pivots."""
    # Warmup 0..15 at 11.2, touch1 at 18 (low=floor), bounce to 11.2 at 25,
    # touch2 at 32 (low=floor) if second_touch else 10.8, bounce to 11.0 at 39,
    # drift to 10.15 at 43, breakdown at 45, reclaim at 45 + reclaim_offset.
    anchors = {
        0: 11.20,
        14: 11.20,
        18: floor,
        25: 11.20,
        32: floor if second_touch else 10.80,
        39: 11.00,
        43: 10.15,
    }
    total_bars = 95
    xs = sorted(anchors)
    closes = []
    for idx in range(total_bars):
        if idx <= xs[-1]:
            left = max(x for x in xs if x <= idx)
            right = min(x for x in xs if x > idx) if idx < xs[-1] else left
            t = 0.0 if left == right else (idx - left) / (right - left)
            closes.append(anchors[left] * (1.0 - t) + anchors[right] * t)
        else:
            closes.append(10.15)

    reclaim_idx = 45 + reclaim_offset
    for idx in range(44, total_bars):
        if idx == 44:
            closes[idx] = floor + 0.08
        elif idx == 45:
            closes[idx] = break_close
        elif 45 < idx < reclaim_idx:
            closes[idx] = break_close
        elif idx == reclaim_idx:
            closes[idx] = reclaim_close
        else:
            closes[idx] = reclaim_close + 0.05

    if second_dip_and_reclaim:
        dip_idx = reclaim_idx + 6
        closes[dip_idx] = floor - 0.25
        closes[dip_idx + 1] = floor - 0.25
        closes[dip_idx + 2] = floor + 0.15

    if post_reclaim_invalidation:
        closes[reclaim_idx + 3] = break_low - 0.35

    if followthrough_to_20pct:
        for idx in range(reclaim_idx + 1, min(total_bars, reclaim_idx + 8)):
            closes[idx] = reclaim_close + (idx - reclaim_idx) * 0.35

    dates = pd.bdate_range("2025-01-02", periods=total_bars)
    rows = []
    for idx, (dt, close) in enumerate(zip(dates, closes)):
        pad = 0.04
        high = close + pad
        low = close - pad
        open_p = close - 0.01
        if idx in (18, 32) and (idx == 18 or second_touch):
            low = floor
            open_p = floor + 0.03
            close = floor + 0.02
            high = close + pad
        elif idx == 45:
            low = break_low
            open_p = floor + 0.02
            high = max(open_p, close) + 0.02
        elif idx == reclaim_idx and reclaim_confirms_break_pivot:
            # Large enough rebound on reclaim bar to confirm break_low as a 2-ATR pivot
            open_p = floor - 0.05
            high = reclaim_close + 0.05
            low = open_p - 0.02
        rows.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "open": open_p,
                "high": high,
                "low": low,
                "close": close,
                "volume": 1_000_000.0,
            }
        )
    return pd.DataFrame(rows)


def _spring_signals(bars: pd.DataFrame, config) -> list[dict]:
    with recognition_experiment(config):
        signals = generate_daily_signals_boundary_first(bars, "000001", "stock")
    return [s for s in signals if "support_spring" in s.get("pattern_types", [])]


def test_support_spring_tracer_bullet_recognizes_and_executes_20pct_target():
    cfg = _core_spring_config()
    bars = _make_spring_bars(followthrough_to_20pct=True)

    with recognition_experiment(cfg):
        history = recognize_daily_history(bars, "000001", "stock")
    spring_signals = [s for s in history["signals"] if "support_spring" in s.get("pattern_types", [])]
    assert len(spring_signals) == 1
    sig = spring_signals[0]
    pat = sig["pattern"]
    assert pat["pattern_type"] == "support_spring"
    assert pat["neckline"]["slope"] == 0.0
    assert pat["targets"] == []

    bt = simulate_fixed_trades(bars, spring_signals)
    assert bt["rejections"] == []
    assert len(bt["trades"]) == 1
    assert bt["trades"][0]["exit_reason"] == "take_profit"
    assert bt["trades"][0]["target_method"] == "fixed_20pct_entry_target"


def test_support_spring_enabled_in_production_default_and_flag_a1_disabled():
    prod = production_default_recognition_config()
    v6 = pure_neckline_bottom_v6_max_touch_experiment()
    assert prod == resolve_named_experiment("pure_neckline_bottom_v8_pole_patterns")
    assert prod.experiment_id == "pure_neckline_bottom_v8_pole_patterns"
    assert prod.bull_flag_v2_mode is True
    assert prod.triangle_top_mode is True
    assert prod.support_spring_mode is True
    assert prod.support_spring_reclaim_buffer_atr == 0.75
    assert prod.support_spring_allow_drawdown_only is False
    assert prod.support_spring_touch_gap_atr == 0.0
    assert prod.support_spring_touch_body_tol_atr == 0.50
    assert prod.support_spring_min_breakdown_depth == 0.03
    assert prod.support_spring_min_base_duration_days == 30
    assert prod.support_spring_max_base_duration_days == 365
    assert prod.support_spring_min_base_duration_weekly_days == 60
    assert prod.support_spring_max_base_duration_weekly_days == 730
    assert prod.bull_flag_min_impulse_ratio == 0.0
    assert v6.support_spring_mode is False
    bars = _make_spring_bars(reclaim_close=10.30)
    assert len(_spring_signals(bars, prod)) == 1
    assert _spring_signals(bars, v6) == []


def test_support_spring_rejects_single_touch_too_shallow_too_deep_and_expired_window():
    cfg = _core_spring_config()

    # 1. Only 1 support pivot -> no horizontal Support Floor
    assert _spring_signals(_make_spring_bars(second_touch=False), cfg) == []

    # 2. Breakdown depth < 0.5 ATR (tiny 0.03 dip below 10.0) -> rejected
    assert _spring_signals(
        _make_spring_bars(break_close=9.98, break_low=9.97, reclaim_close=10.10),
        cfg,
    ) == []

    # 3. Breakdown depth > 12% (10.0 -> 8.50 = 15% deep) -> rejected & consumed
    assert _spring_signals(
        _make_spring_bars(break_close=8.80, break_low=8.50, reclaim_close=10.10),
        cfg,
    ) == []

    # 4. Reclaim after > 25 daily sessions (offset 28 > 25) -> rejected & consumed
    assert _spring_signals(
        _make_spring_bars(reclaim_offset=28),
        cfg,
    ) == []


def test_support_spring_consumed_boundary_phase_and_post_reclaim_invalidation():
    cfg = _core_spring_config()

    # Consumed boundary phase prevents second dip & reclaim on same floor
    bars_twice = _make_spring_bars(second_dip_and_reclaim=True)
    assert len(_spring_signals(bars_twice, cfg)) == 1

    # Reclaim bar confirming break_low as a new 2-ATR pivot must NOT erase breakdown candidate
    bars_pivot_on_reclaim = _make_spring_bars(
        break_close=9.60,
        break_low=9.40,
        reclaim_close=10.25,
        reclaim_offset=2,
        reclaim_confirms_break_pivot=True,
    )
    assert len(_spring_signals(bars_pivot_on_reclaim, cfg)) == 1

    # Post-reclaim close below floor (9.80) but above break_low - 0.5*ATR stays confirmed
    bars_floor_dip = _make_spring_bars()
    bars_floor_dip.loc[bars_floor_dip.index[-2], ["open", "high", "low", "close"]] = [9.85, 9.90, 9.75, 9.80]
    with recognition_experiment(cfg):
        hist_dip = recognize_daily_history(bars_floor_dip, "000001", "stock")
    dip_springs = [p for p in hist_dip["patterns"] if p.pattern_type == "support_spring"]
    assert len(dip_springs) == 1 and dip_springs[0].state == "confirmed"

    # Post-reclaim close below breakdown_min_low - 0.5*ATR transitions pattern to invalidated
    bars_inv = _make_spring_bars(post_reclaim_invalidation=True)
    with recognition_experiment(cfg):
        history = recognize_daily_history(bars_inv, "000001", "stock")
    springs = [p for p in history["patterns"] if p.pattern_type == "support_spring"]
    assert len(springs) == 1
    assert springs[0].state == "invalidated"
    inv_ev = [e for e in springs[0].evidence if e.get("code") == "structure_invalidation"]
    assert len(inv_ev) == 1
    assert inv_ev[0]["value"]["reason"] == "close_below_spring_low"


def test_support_spring_preserves_prefix_causality():
    cfg = _core_spring_config()
    full_bars = _make_spring_bars()
    prefix_bars = full_bars.iloc[:52].copy()
    cutoff = str(prefix_bars.iloc[-1]["date"])

    prefix_dates = [s["signal_date"] for s in _spring_signals(prefix_bars, cfg)]
    full_dates = [
        s["signal_date"]
        for s in _spring_signals(full_bars, cfg)
        if s["signal_date"] <= cutoff
    ]
    assert prefix_dates == full_dates


def test_support_spring_named_experiment_enforces_low_position_and_180d_recency():
    cfg = resolve_named_experiment("pure_neckline_bottom_v6_support_spring")
    v6 = pure_neckline_bottom_v6_max_touch_experiment()
    assert cfg.support_spring_mode is True
    assert cfg.support_spring_enforce_low_position is True
    assert cfg.support_spring_max_last_touch_age_days == 180
    assert cfg.cache_key() != v6.cache_key()

    # 1. High-position floor (> 35% full-history and < 40% 2y drawdown) -> rejected
    high_pos_bars = _make_spring_bars(floor=10.0)
    # Place an early low at 4.0 so floor=10.0 sits at (10-4)/(11.2-4) = 83% > 35%
    high_pos_bars.loc[1, ["open", "high", "low", "close"]] = [4.05, 4.10, 4.00, 4.05]
    assert _spring_signals(high_pos_bars, cfg) == []

    # 2. Low-position via 2y pre-touch drawdown >= 40% (18.0 -> 10.0 = 44.4%) -> admitted
    # Even with short 14-bar touch separation (no 6-month maturity!)
    low_pos_bars = _make_spring_bars(floor=10.0)
    low_pos_bars.loc[1, ["open", "high", "low", "close"]] = [17.90, 18.00, 17.80, 17.90]
    assert len(_spring_signals(low_pos_bars, cfg)) == 1

    # 3. Last touch > 180 calendar days before breakdown -> rejected
    stale_bars = low_pos_bars.copy()
    dates = list(pd.bdate_range("2024-01-02", periods=len(stale_bars)))
    # Stretch dates from index 33 onward by +200 calendar days
    shifted = []
    for idx, dt in enumerate(dates):
        if idx >= 33:
            dt = dt + pd.Timedelta(days=200)
        shifted.append(dt.strftime("%Y-%m-%d"))
    stale_bars["date"] = shifted
    assert _spring_signals(stale_bars, cfg) == []


def test_support_spring_not_nested_suppressed_and_same_day_priority():
    from caisen.pattern_engine.session import DailyRecognitionSession
    from caisen.schemas import Pattern

    cfg = resolve_named_experiment("pure_neckline_bottom_v6_support_spring")
    with recognition_experiment(cfg):
        session = DailyRecognitionSession("000001", "stock", boundary_first=True)

    def _pat(ptype: str, pid: str, scale: str = "pure_neckline") -> Pattern:
        return Pattern(
            pattern_id=pid,
            code="000001",
            kind="stock",
            timeframe="1d",
            pattern_type=ptype,
            direction="bullish",
            state="confirmed",
            formed_at="2025-01-02",
            confirmed_at=50,
            key_points={
                "pivot_1_date": "2025-01-10",
                "pivot_2_date": "2025-02-10",
                "pivot_scale": scale,
            },
            neckline={"slope": 0.0, "intercept": 10.0},
            invalidation=9.5,
            evidence=[
                {
                    "code": "main_structure",
                    "value": {
                        "first_trough_date": "2025-01-02",
                        "structure_end_date": "2025-03-01",
                        "support_lower": 8.0,
                    },
                }
            ],
            data_version="test",
            last_observed_date="2025-03-05",
            rule_version="test",
            confirmation_date="2025-03-05",
        )

    pure_p = _pat("pure_neckline_bottom", "p1", "pure_neckline")
    tri_p = _pat("triangle_bottom", "t1", "2atr_5pct")
    spring_p = _pat("support_spring", "s1", "support_spring_2ATR")
    flag_p = _pat("bull_flag", "f1", "flag")

    # Never nested-suppressed by pure_neckline_bottom or triangle_bottom
    nested = session._nested_ids([pure_p, tri_p, spring_p, flag_p], "2025-03-05")
    assert "s1" not in nested

    # Strict same-day rank: pure_neckline_bottom > triangle_bottom > support_spring > bull_flag
    ranked = sorted([flag_p, spring_p, tri_p, pure_p], key=session._main_rank, reverse=True)
    assert [p.pattern_type for p in ranked] == [
        "pure_neckline_bottom",
        "triangle_bottom",
        "support_spring",
        "bull_flag",
    ]


def _make_weekly_spring_bars(
    *,
    n: int = 80,
    touch_1: int = 12,
    touch_2: int = 24,
    break_bar: int = 34,
    reclaim_bar: int = 37,
    floor: float = 10.0,
) -> pd.DataFrame:
    dates = pd.bdate_range("2022-01-07", periods=n, freq="W-FRI")
    rows = []
    for i, dt in enumerate(dates):
        o = h = low_val = c = 11.4
        if i == touch_1 or i == touch_2:
            o, h, low_val, c = 10.2, 10.5, floor, 10.3
        elif i == touch_1 + 2 or i == touch_2 + 2:
            o, h, low_val, c = 11.2, 12.2, 11.1, 12.0
        elif break_bar <= i < reclaim_bar:
            o, h, low_val, c = 9.9, 9.95, 9.5, 9.75
        elif i == reclaim_bar:
            o, h, low_val, c = 9.8, 10.25, 9.75, 10.15
        elif i > reclaim_bar:
            o, h, low_val, c = 10.3, 10.7, 10.2, 10.6
        rows.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "open": o,
                "high": h,
                "low": low_val,
                "close": c,
                "volume": 500000.0,
            }
        )
    df = pd.DataFrame(rows)
    df.attrs["quality"] = {"tick_size": 0.01}
    return df


def test_support_spring_weekly_parity_and_reclaim_window():
    from caisen.pattern_engine.session import recognize_weekly_history

    cfg = _core_spring_config()
    bars_ok = _make_weekly_spring_bars(break_bar=34, reclaim_bar=37)  # 3 weekly bars <= 5
    bars_expired = _make_weekly_spring_bars(break_bar=34, reclaim_bar=40)  # 6 weekly bars > 5

    with recognition_experiment(cfg):
        res_ok = recognize_weekly_history(bars_ok, "000001", "stock")
        res_exp = recognize_weekly_history(bars_expired, "000001", "stock")

    springs_ok = [s for s in res_ok["signals"] if "support_spring" in s.get("pattern_types", [])]
    springs_exp = [s for s in res_exp["signals"] if "support_spring" in s.get("pattern_types", [])]
    assert len(springs_ok) == 1
    assert springs_ok[0]["pattern"]["timeframe"] == "1w"
    assert springs_ok[0]["pattern_ids"][0].startswith("000001:support_spring:1w:")
    assert springs_exp == []


def test_support_spring_weekly_buffered_reclaim_confirms_after_waiting():
    from dataclasses import replace
    from caisen.pattern_engine.session import recognize_weekly_history

    bars = _make_weekly_spring_bars(break_bar=34, reclaim_bar=37)
    bars.loc[38, ["open", "high", "low", "close"]] = [10.2, 12.0, 10.1, 11.5]
    cfg = replace(_core_spring_config(), support_spring_reclaim_buffer_atr=0.75)

    with recognition_experiment(cfg):
        history = recognize_weekly_history(bars.iloc[:39].copy(), "000001", "stock")

    springs = [p for p in history["patterns"] if p.pattern_type == "support_spring"]
    assert len(springs) == 1
    assert springs[0].timeframe == "1w"
    assert springs[0].confirmation_date == bars.loc[38, "date"]
    reclaim = next(e["value"] for e in springs[0].evidence if e.get("code") == "spring_reclaim")
    assert reclaim["reclaim_attempt_date"] == bars.loc[37, "date"]


def test_support_spring_weekly_prefix_causality():
    from caisen.pattern_engine.session import recognize_weekly_history

    cfg = _core_spring_config()
    bars = _make_weekly_spring_bars(break_bar=34, reclaim_bar=37)
    with recognition_experiment(cfg):
        full = recognize_weekly_history(bars, "000001", "stock")
        sig = next(s for s in full["signals"] if "support_spring" in s["pattern_types"])
        conf_idx = next(i for i, d in enumerate(bars["date"]) if d == sig["signal_date"])
        prefix = recognize_weekly_history(bars.iloc[: conf_idx + 1].copy(), "000001", "stock")

    pref_sig = next(s for s in prefix["signals"] if "support_spring" in s["pattern_types"])
    assert pref_sig["signal_date"] == sig["signal_date"]
    assert pref_sig["pattern_ids"] == sig["pattern_ids"]


def test_support_spring_windowed_invalidation_uses_coordinate_offset():
    cfg = _core_spring_config()
    bars = _make_spring_bars()
    # Add post-reclaim breakdown bar below breakdown_min_low - 0.5*ATR so confirmed support_spring invalidates
    last_dt = pd.Timestamp(bars["date"].iloc[-1]) + pd.offsets.BDay(1)
    extra = pd.DataFrame(
        [
            {
                "date": last_dt.strftime("%Y-%m-%d"),
                "open": 9.3,
                "high": 9.4,
                "low": 8.9,
                "close": 9.0,
                "volume": 100000.0,
            }
        ]
    )
    bars_with_inv = pd.concat([bars, extra], ignore_index=True)
    bars_with_inv.attrs["quality"] = {"tick_size": 0.01}
    bars_with_inv.attrs["chart_offset"] = 100

    with recognition_experiment(cfg):
        res = recognize_daily_history(bars_with_inv, "000001", "stock")

    springs = [p for p in res["patterns"] if p.pattern_type == "support_spring"]
    assert len(springs) == 1
    assert springs[0].state == "invalidated"
    assert springs[0].invalidation == pytest.approx(9.50)
    inv_ev = [e for e in springs[0].evidence if e.get("code") == "structure_invalidation"]
    assert len(inv_ev) == 1
    assert inv_ev[0]["value"]["reason"] == "close_below_spring_low"
    assert inv_ev[0]["value"]["date"] == last_dt.strftime("%Y-%m-%d")
    assert inv_ev[0]["value"]["index"] == 100 + len(bars_with_inv) - 1


def test_support_spring_reclaim_buffer_atr_blocks_weak_reclaim_and_confirms_strong_reclaim():
    from dataclasses import replace

    # 1. Named experiments & cache key isolation
    prod = production_default_recognition_config()
    assert prod.support_spring_reclaim_buffer_atr == 0.75
    cfg00 = resolve_named_experiment("pure_neckline_bottom_v6_support_spring")
    cfg05 = resolve_named_experiment("pure_neckline_bottom_v6_support_spring_reclaim_05atr")
    cfg075 = resolve_named_experiment("pure_neckline_bottom_v6_support_spring_reclaim_075atr")
    cfg10 = resolve_named_experiment("pure_neckline_bottom_v6_support_spring_reclaim_10atr")
    assert cfg05.support_spring_reclaim_buffer_atr == 0.5
    assert cfg075.support_spring_reclaim_buffer_atr == 0.75
    assert cfg10.support_spring_reclaim_buffer_atr == 1.0
    assert len({cfg00.cache_key(), cfg05.cache_key(), cfg075.cache_key(), cfg10.cache_key()}) == 4

    # 2. Construct bars with weak reclaim (floor + 0.05) on bar 48 followed by strong reclaim on bar 49
    bars = _make_spring_bars(reclaim_close=10.05)
    bars.loc[49, "close"] = 11.20
    bars.loc[49, "high"] = 11.30

    cfg_zero = _core_spring_config()
    cfg_one = replace(
        _core_spring_config(),
        experiment_id="support_spring_reclaim_10atr_test",
        support_spring_reclaim_buffer_atr=1.0,
    )

    sigs_zero = _spring_signals(bars, cfg_zero)
    sigs_one = _spring_signals(bars, cfg_one)
    assert len(sigs_zero) == 1
    assert len(sigs_one) == 1
    # Zero buffer confirms on bar 48 (10.05); 1.0x ATR buffer waits until bar 49 (11.20)
    assert sigs_zero[0]["signal_date"] == bars.loc[48, "date"]
    assert sigs_one[0]["signal_date"] == bars.loc[49, "date"]

    reclaim_ev = next(
        e["value"]
        for e in sigs_one[0]["pattern"]["evidence"]
        if e.get("code") == "spring_reclaim"
    )
    assert reclaim_ev["reclaim_buffer_atr"] == 1.0
    assert reclaim_ev["reclaim_atr_previous"] > 0.0
    assert reclaim_ev["reclaim_required_close"] > 10.05

    # 3. Prefix causality with 1.0x ATR buffer
    with recognition_experiment(cfg_one):
        prefix = recognize_daily_history(bars.iloc[:50].copy(), "000001", "stock")
    pref_sigs = [s for s in prefix["signals"] if "support_spring" in s.get("pattern_types", [])]
    assert len(pref_sigs) == 1
    assert pref_sigs[0]["signal_date"] == sigs_one[0]["signal_date"]
    assert pref_sigs[0]["pattern_ids"] == sigs_one[0]["pattern_ids"]


def test_support_spring_reclaim_confirmation_uses_buffer_frozen_at_first_close_above_floor():
    from dataclasses import replace

    bars = _make_spring_bars(reclaim_close=10.05, reclaim_offset=3)
    # The first close is above support but below the initial reclaim threshold.
    # A later wide range raises ATR; the close then clears the original threshold
    # but not a threshold recalculated from the later ATR.
    bars.loc[48, ["open", "high", "low", "close"]] = [9.75, 11.00, 9.74, 10.05]
    bars.loc[49, ["open", "high", "low", "close"]] = [10.05, 10.30, 9.95, 10.25]
    bars.loc[50, ["open", "high", "low", "close"]] = [10.25, 10.30, 9.90, 10.25]
    cfg = replace(_core_spring_config(), support_spring_reclaim_buffer_atr=0.75)

    with recognition_experiment(cfg):
        history = recognize_daily_history(bars.iloc[:51].copy(), "000001", "stock")

    springs = [p for p in history["patterns"] if p.pattern_type == "support_spring"]
    assert len(springs) == 1
    assert springs[0].confirmed_at == 49
    reclaim = next(e["value"] for e in springs[0].evidence if e.get("code") == "spring_reclaim")
    assert reclaim["reclaim_required_close"] < 10.25


def test_support_spring_reclaim_below_floor_cancels_attempt_and_allows_retry():
    from dataclasses import replace

    bars = _make_spring_bars(reclaim_close=10.05, reclaim_offset=3)
    bars.loc[48, "close"] = 10.05  # first shallow reclaim starts waiting
    bars.loc[49, ["open", "high", "low", "close"]] = [10.0, 10.05, 9.70, 9.75]
    bars.loc[50, ["open", "high", "low", "close"]] = [9.75, 10.60, 9.70, 10.50]

    cfg = replace(_core_spring_config(), support_spring_reclaim_buffer_atr=0.75)
    with recognition_experiment(cfg):
        history = recognize_daily_history(bars.iloc[:51].copy(), "000001", "stock")

    springs = [p for p in history["patterns"] if p.pattern_type == "support_spring"]
    assert len(springs) == 1
    assert springs[0].confirmed_at == 50
    reclaim = next(e["value"] for e in springs[0].evidence if e.get("code") == "spring_reclaim")
    assert reclaim["reclaim_attempt_date"] == bars.loc[50, "date"]
    assert [event["kind"] for event in reclaim["attempt_events"]] == [
        "attempt_started", "attempt_cancelled", "attempt_started", "confirmed"
    ]
    from caisen.paired_replay import _event_stats
    stats, _ = _event_stats([], [springs[0].to_dict()])
    assert stats["support_spring"]["attempt_started"] == 2
    assert stats["support_spring"]["confirmed"] == 1
    assert stats["support_spring"]["cancelled"] == 1


def test_support_spring_pos_only_rejects_dd_only_and_keeps_low_position():
    prod = production_default_recognition_config()
    assert prod.experiment_id == "pure_neckline_bottom_v8_pole_patterns"
    assert prod.support_spring_allow_drawdown_only is False

    cfg_075 = resolve_named_experiment("pure_neckline_bottom_v6_support_spring_reclaim_075atr")
    cfg_pos_only = resolve_named_experiment("pure_neckline_bottom_v6_support_spring_reclaim_075atr_pos_only")
    assert cfg_pos_only.support_spring_reclaim_buffer_atr == 0.75
    assert cfg_pos_only.support_spring_allow_drawdown_only is False
    assert cfg_pos_only.cache_key() != cfg_075.cache_key()

    # Construct dd_only scenario: range_low=2.0, pre_high=20.0, floor=10.0
    # -> pos_ratio = (10-2)/(20-2) = 44.4% (> 35%, position_pass=False)
    # -> pre_drawdown = (20-10)/20 = 50.0% (>= 40%, drawdown_pass=True)
    bars = _make_spring_bars(reclaim_close=10.30)
    bars.attrs["prior_price_context"] = {
        "low": 2.0,
        "high": 20.0,
        "two_year_high": {bars.iloc[18]["date"]: 20.0},
    }

    sigs_with_dd = _spring_signals(bars, cfg_075)
    sigs_prod = _spring_signals(bars, prod)
    sigs_pos_only = _spring_signals(bars, cfg_pos_only)
    assert len(sigs_with_dd) == 1
    low_pos_ev = next(
        e["value"] for e in sigs_with_dd[0]["pattern"]["evidence"] if e.get("code") == "low_position"
    )
    assert low_pos_ev["position_pass"] is False
    assert low_pos_ev["drawdown_pass"] is True
    assert sigs_prod == []
    assert sigs_pos_only == []


def test_support_spring_strict_corridor_requires_every_touch_on_candle():
    from caisen.pattern_engine.session import recognize_weekly_history
    from caisen.market_data import aggregate_weekly, default_china_calendar

    cfg_v7_only = resolve_named_experiment("v7_spring_only")
    cfg_050 = resolve_named_experiment("v7_spring_only_corridor_050")
    cfg_025 = resolve_named_experiment("v7_spring_only_corridor_025")
    assert cfg_050.support_spring_touch_gap_atr == 0.0
    assert cfg_050.support_spring_touch_body_tol_atr == 0.50
    assert cfg_025.support_spring_touch_gap_atr == 0.0
    assert cfg_025.support_spring_touch_body_tol_atr == 0.25
    assert len({cfg_v7_only.cache_key(), cfg_050.cache_key(), cfg_025.cache_key()}) == 3

    # Synthetic check: when touch 1 is higher than touch 2, V7's weighted floor
    # hovers below touch 1's low, whereas strict corridor locks floor >= max(low)
    # when intervals still intersect, and rejects when body_bottom + tol falls below max(low).
    bars = _make_spring_bars(reclaim_close=10.55)
    # Touch 1 is at idx=18 (low=9.96) and Touch 2 is at idx=32 (low=9.96, body_bot=10.00), ATR ~ 0.15-0.16.
    # Raise touch 1 to low=10.08 (body_bot=10.09):
    # - Under V7 (gap=0.5*ATR), floor settles below 10.08 (touch 1 hovers above floor).
    # - Under 0.50*ATR strict corridor [low, body_bot + 0.50*ATR], 10.00 + 0.50*ATR >= 10.08 -> floor = 10.08.
    # - Under 0.25*ATR strict corridor [low, body_bot + 0.25*ATR], 10.00 + 0.25*ATR < 10.08 -> rejected.
    bars.loc[18, ["open", "high", "low", "close"]] = [10.11, 10.13, 10.08, 10.09]

    c_v7 = resolve_named_experiment("v7_spring_only")
    c_050 = resolve_named_experiment("v7_spring_only_corridor_050")
    c_025 = resolve_named_experiment("v7_spring_only_corridor_025")

    s_v7 = _spring_signals(bars, c_v7)
    s_050 = _spring_signals(bars, c_050)
    s_025 = _spring_signals(bars, c_025)
    assert len(s_v7) == 1
    assert len(s_050) == 1
    assert s_025 == []  # 10.06 + 0.25*~0.30 < 10.18 -> no intersection under 0.25*ATR

    ev_v7 = next(e["value"] for e in s_v7[0]["pattern"]["evidence"] if e.get("code") == "support_floor")
    ev_050 = next(e["value"] for e in s_050[0]["pattern"]["evidence"] if e.get("code") == "support_floor")
    assert any(t["low"] > ev_v7["floor"] + 1e-6 for t in ev_v7["touches"])
    assert all(t["low"] <= ev_050["floor"] + 1e-12 for t in ev_050["touches"])

    # Real 510680 ETF verification (weekly & daily)
    csv_path = Path(__file__).parents[1] / "data" / "etfs" / "510680.csv"
    if not csv_path.exists():
        pytest.skip("510680.csv not present")
    daily = pd.read_csv(csv_path, parse_dates=["date"])
    weekly = aggregate_weekly(daily, calendar=default_china_calendar())

    full_v8 = production_default_recognition_config()
    cfg_p0_d3 = resolve_named_experiment("v7_spring_only_p0_depth3")
    with recognition_experiment(full_v8):
        full_1d = [s for s in recognize_daily_history(daily, "510680", "etf")["signals"] if "support_spring" in s.get("pattern_types", [])]
        full_1w = [s for s in recognize_weekly_history(weekly, "510680", "etf")["signals"] if "support_spring" in s.get("pattern_types", [])]
    with recognition_experiment(cfg_p0_d3):
        only_1d = [s for s in recognize_daily_history(daily, "510680", "etf")["signals"] if "support_spring" in s.get("pattern_types", [])]
        only_1w = [s for s in recognize_weekly_history(weekly, "510680", "etf")["signals"] if "support_spring" in s.get("pattern_types", [])]
    assert [s["signal_date"] for s in only_1d] == [s["signal_date"] for s in full_1d]
    assert [s["signal_date"] for s in only_1w] == [s["signal_date"] for s in full_1w]

    for cfg in (full_v8, cfg_050, cfg_025):
        with recognition_experiment(cfg):
            res_1d = recognize_daily_history(daily, "510680", "etf")
            res_1w = recognize_weekly_history(weekly, "510680", "etf")
        for res in (res_1d, res_1w):
            for pat in res["patterns"]:
                if pat.pattern_type != "support_spring":
                    continue
                floor_ev = next(e["value"] for e in pat.evidence if e.get("code") == "support_floor")
                floor = float(floor_ev["floor"])
                assert all(float(t["low"]) <= floor + 1e-12 for t in floor_ev["touches"]), (
                    f"{cfg.experiment_id} {pat.pattern_id} had uncontacted touch: floor={floor}, touches={floor_ev['touches']}"
                )


def test_support_spring_min_breakdown_depth_rejects_shallow_without_consuming_floor():
    from dataclasses import replace

    cfg_base = resolve_named_experiment("v7_spring_only_corridor_050")
    cfg_d2 = resolve_named_experiment("v7_spring_only_p0_depth2")
    cfg_d3 = resolve_named_experiment("v7_spring_only_p0_depth3")
    assert cfg_d2.support_spring_min_breakdown_depth == 0.02
    assert cfg_d3.support_spring_min_breakdown_depth == 0.03
    assert len({cfg_base.cache_key(), cfg_d2.cache_key(), cfg_d3.cache_key()}) == 3

    # First breakdown at bar 45..48 is ~2.0% deep (floor=9.96, min_low=9.76 -> 2.01% < 3%).
    # Subsequent breakdown at dip_idx=54 is ~5.1% deep (low=9.45) and reclaims at 56.
    bars = _make_spring_bars(
        break_close=9.79,
        break_low=9.76,
        reclaim_close=10.30,
        second_dip_and_reclaim=True,
    )
    bars.loc[54, ["open", "high", "low", "close"]] = [9.75, 9.78, 9.45, 9.55]
    bars.loc[55, ["open", "high", "low", "close"]] = [9.55, 9.80, 9.50, 9.65]
    bars.loc[56, ["open", "high", "low", "close"]] = [9.70, 10.35, 9.68, 10.32]

    cfg_0 = replace(_core_spring_config(), support_spring_min_breakdown_depth=0.0)
    cfg_3 = replace(_core_spring_config(), support_spring_min_breakdown_depth=0.03)

    sigs_0 = _spring_signals(bars, cfg_0)
    sigs_3 = _spring_signals(bars, cfg_3)
    assert len(sigs_0) == 1
    assert len(sigs_3) == 1
    assert sigs_0[0]["signal_date"] == bars.loc[48, "date"]
    assert sigs_3[0]["signal_date"] == bars.loc[56, "date"]
    reclaim_ev = next(
        e["value"] for e in sigs_3[0]["pattern"]["evidence"] if e.get("code") == "spring_reclaim"
    )
    assert reclaim_ev["min_breakdown_depth_ratio"] == 0.03
    assert reclaim_ev["breakdown_depth_ratio"] >= 0.03


def test_support_spring_base_duration_bounds_daily_weekly_and_causality():
    from dataclasses import replace
    from caisen.pattern_engine.session import recognize_weekly_history

    # 1. Daily: first_touch=18 (2025-01-28), break=45 (2025-03-06 -> 37 calendar days).
    # Premature dip at bar 39 (2025-02-26 -> 29 days < 30) must NOT enter breakdown or consume floor;
    # subsequent breakdown at bar 45 (37 days >= 30) and reclaim at 48 emits cleanly.
    bars_premature = _make_spring_bars(reclaim_close=10.30)
    bars_premature.loc[39, ["open", "high", "low", "close"]] = [9.95, 10.02, 9.60, 9.75]
    bars_premature.loc[40, ["open", "high", "low", "close"]] = [9.80, 10.25, 9.78, 10.15]

    cfg_daily_bounds = replace(
        _core_spring_config(),
        support_spring_min_base_duration_days=30,
        support_spring_max_base_duration_days=365,
    )
    sigs_premature = _spring_signals(bars_premature, cfg_daily_bounds)
    assert len(sigs_premature) == 1
    assert sigs_premature[0]["signal_date"] == bars_premature.loc[48, "date"]
    ev_prem = next(
        e["value"] for e in sigs_premature[0]["pattern"]["evidence"] if e.get("code") == "spring_reclaim"
    )
    assert ev_prem["base_duration_days"] == 37

    # Prefix causality with P0 base duration bounds
    with recognition_experiment(cfg_daily_bounds):
        prefix = recognize_daily_history(bars_premature.iloc[:49].copy(), "000001", "stock")
    pref_sigs = [s for s in prefix["signals"] if "support_spring" in s.get("pattern_types", [])]
    assert len(pref_sigs) == 1
    assert pref_sigs[0]["signal_date"] == sigs_premature[0]["signal_date"]

    # Daily > max_base_duration_days (37 > 35) consumes floor even if second dip follows
    bars_plain = _make_spring_bars(reclaim_close=10.30, second_dip_and_reclaim=True)
    cfg_daily_max = replace(
        _core_spring_config(),
        support_spring_min_base_duration_days=30,
        support_spring_max_base_duration_days=35,
    )
    assert _spring_signals(bars_plain, cfg_daily_max) == []

    # 2. Weekly [60, 730]: 154 days passes; 49 days (<60) and 756 days (>730) reject.
    cfg_weekly_bounds = replace(
        _core_spring_config(),
        support_spring_min_base_duration_weekly_days=60,
        support_spring_max_base_duration_weekly_days=730,
    )
    w_ok = _make_weekly_spring_bars(touch_1=12, touch_2=24, break_bar=34, reclaim_bar=37)
    w_short = _make_weekly_spring_bars(n=60, touch_1=12, touch_2=16, break_bar=19, reclaim_bar=21)
    w_long = _make_weekly_spring_bars(n=140, touch_1=12, touch_2=24, break_bar=120, reclaim_bar=122)

    with recognition_experiment(cfg_weekly_bounds):
        res_ok = [s for s in recognize_weekly_history(w_ok, "000001", "stock")["signals"] if "support_spring" in s.get("pattern_types", [])]
        res_short = [s for s in recognize_weekly_history(w_short, "000001", "stock")["signals"] if "support_spring" in s.get("pattern_types", [])]
        res_long = [s for s in recognize_weekly_history(w_long, "000001", "stock")["signals"] if "support_spring" in s.get("pattern_types", [])]
    assert len(res_ok) == 1
    assert res_short == []
    assert res_long == []

    # 3. Real-symbol (510680) P0 gate invariants under both 2% and 3% ablation configs
    csv_path = Path(__file__).parents[1] / "data" / "etfs" / "510680.csv"
    if csv_path.exists():
        from caisen.market_data import aggregate_weekly, default_china_calendar
        daily = pd.read_csv(csv_path, parse_dates=["date"])
        weekly = aggregate_weekly(daily, calendar=default_china_calendar())
        for name in ("v7_spring_only_p0_depth2", "v7_spring_only_p0_depth3"):
            cfg = resolve_named_experiment(name)
            with recognition_experiment(cfg):
                for res, min_d, max_d in (
                    (recognize_daily_history(daily, "510680", "etf"), 30, 365),
                    (recognize_weekly_history(weekly, "510680", "etf"), 60, 730),
                ):
                    for pat in res["patterns"]:
                        if pat.pattern_type != "support_spring" or pat.state != "confirmed":
                            continue
                        ev = {e["code"]: e["value"] for e in pat.evidence}
                        floor = float(ev["support_floor"]["floor"])
                        assert all(float(t["low"]) <= floor + 1e-12 for t in ev["support_floor"]["touches"])
                        assert ev["spring_reclaim"]["breakdown_depth_ratio"] >= cfg.support_spring_min_breakdown_depth
                        assert min_d <= ev["spring_reclaim"]["base_duration_days"] <= max_d
