"""Tests for Ticket 04 & Ticket 05: causal horizontal Support Spring recognition."""

from __future__ import annotations

import pandas as pd
import pytest

from caisen.daily_incremental import (
    generate_daily_signals_boundary_first,
    recognize_daily_history,
)
from caisen.fixed_backtest import simulate_fixed_trades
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
    assert prod == resolve_named_experiment("pure_neckline_bottom_v7_support_spring")
    assert prod.experiment_id == "pure_neckline_bottom_v7_support_spring"
    assert prod.support_spring_mode is True
    assert prod.support_spring_reclaim_buffer_atr == 0.75
    assert prod.support_spring_allow_drawdown_only is False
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
    from caisen.daily_incremental import DailyRecognitionSession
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
        o = h = l = c = 11.4
        if i == touch_1 or i == touch_2:
            o, h, l, c = 10.2, 10.5, floor, 10.3
        elif i == touch_1 + 2 or i == touch_2 + 2:
            o, h, l, c = 11.2, 12.2, 11.1, 12.0
        elif break_bar <= i < reclaim_bar:
            o, h, l, c = 9.9, 9.95, 9.5, 9.75
        elif i == reclaim_bar:
            o, h, l, c = 9.8, 10.25, 9.75, 10.15
        elif i > reclaim_bar:
            o, h, l, c = 10.3, 10.7, 10.2, 10.6
        rows.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": 500000.0,
            }
        )
    df = pd.DataFrame(rows)
    df.attrs["quality"] = {"tick_size": 0.01}
    return df


def test_support_spring_weekly_parity_and_reclaim_window():
    from caisen.daily_incremental import recognize_weekly_history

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


def test_support_spring_weekly_prefix_causality():
    from caisen.daily_incremental import recognize_weekly_history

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


def test_support_spring_pos_only_rejects_dd_only_and_keeps_low_position():
    prod = production_default_recognition_config()
    assert prod.experiment_id == "pure_neckline_bottom_v7_support_spring"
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
    sigs_v7 = _spring_signals(bars, prod)
    sigs_pos_only = _spring_signals(bars, cfg_pos_only)
    assert len(sigs_with_dd) == 1
    low_pos_ev = next(
        e["value"] for e in sigs_with_dd[0]["pattern"]["evidence"] if e.get("code") == "low_position"
    )
    assert low_pos_ev["position_pass"] is False
    assert low_pos_ev["drawdown_pass"] is True
    assert sigs_v7 == []
    assert sigs_pos_only == []
