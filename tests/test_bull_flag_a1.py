"""Tests for Ticket 01: opt-in >=15% flagpole gain gate for bull_flag (A1)."""

from __future__ import annotations

import pandas as pd

from caisen.daily_incremental import generate_daily_signals_boundary_first
from caisen.research_config import (
    RecognitionExperimentConfig,
    production_default_recognition_config,
    pure_neckline_bottom_v6_max_touch_experiment,
    recognition_experiment,
    resolve_named_experiment,
)


def _make_bull_flag_bars(lo0: float = 10.0, hi0: float = 11.0, days: int = 70) -> pd.DataFrame:
    """Build a causal bull-flag series with configurable flagpole impulse (hi0 - lo0)."""
    dates = pd.bdate_range("2025-01-02", periods=days)
    # Anchor indices:
    # warmup 0..19 around lo0 + 0.3
    # lo0 at 20, hi0 at 28 (8 bars >= 4), lo1 at 33, hi1 at 38, lo2 at 43
    # then breakout above upper rail at 48
    impulse = hi0 - lo0
    lo1 = hi0 - 0.42 * impulse
    hi1 = hi0 - 0.10 * impulse
    lo2 = hi0 - 0.46 * impulse
    anchors = {
        0: lo0 + 0.30,
        17: lo0 + 0.25,
        20: lo0,
        28: hi0,
        33: lo1,
        38: hi1,
        43: lo2,
        46: lo2 + 0.08 * impulse,
        48: hi0 + 0.25 * impulse,
        55: hi0 + 0.40 * impulse,
    }
    xs = sorted(anchors)
    closes = []
    for idx in range(days):
        if idx >= xs[-1]:
            closes.append(anchors[xs[-1]])
            continue
        left = max(x for x in xs if x <= idx)
        right = min(x for x in xs if x > idx)
        t = (idx - left) / max(right - left, 1)
        closes.append(anchors[left] * (1.0 - t) + anchors[right] * t)

    rows = []
    for idx, (dt, close) in enumerate(zip(dates, closes)):
        pad = 0.04
        high = close + pad
        low = close - pad
        if idx == 20:
            low = lo0
            close = lo0 + 0.02
        elif idx == 28:
            high = hi0
            close = hi0 - 0.02
        elif idx == 33:
            low = lo1
            close = lo1 + 0.02
        elif idx == 38:
            high = hi1
            close = hi1 - 0.02
        elif idx == 43:
            low = lo2
            close = lo2 + 0.02
        rows.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "open": close - 0.01,
                "high": high,
                "low": low,
                "close": close,
                "volume": 1_000_000.0,
            }
        )
    return pd.DataFrame(rows)


def _flag_signals(bars: pd.DataFrame, config) -> list[dict]:
    with recognition_experiment(config):
        signals = generate_daily_signals_boundary_first(bars, "000001", "stock")
    return [s for s in signals if "bull_flag" in s.get("pattern_types", [])]


def test_flag_a1_experiment_config_and_cache_key_isolation():
    a1 = resolve_named_experiment("pure_neckline_bottom_v6_flag_a1")
    v6 = pure_neckline_bottom_v6_max_touch_experiment()
    prod = production_default_recognition_config()
    baseline = RecognitionExperimentConfig(experiment_id="baseline")

    assert a1.pure_neckline_mode is True
    assert a1.bull_flag_min_impulse_ratio == 0.15
    assert prod.bull_flag_min_impulse_ratio == 0.0
    assert a1.cache_key() != v6.cache_key()
    assert a1.cache_key() != prod.cache_key()
    assert len(baseline.cache_key()) == 6


def test_flag_a1_rejects_10pct_flagpole_and_accepts_exact_15pct_and_20pct_flagpole():
    # Compare the A1 threshold against its V7 baseline. Production now defaults
    # to full V8, which also enables the independent V2 flag recognizer.
    prod = resolve_named_experiment("v7")
    a1 = resolve_named_experiment("pure_neckline_bottom_v6_flag_a1")

    small_bars = _make_bull_flag_bars(lo0=10.0, hi0=11.0)  # 10% flagpole
    exact_bars = _make_bull_flag_bars(lo0=10.0, hi0=11.5)  # exact 15% flagpole
    large_bars = _make_bull_flag_bars(lo0=10.0, hi0=12.0)  # 20% flagpole

    assert len(_flag_signals(small_bars, prod)) >= 1
    assert _flag_signals(small_bars, a1) == []
    assert len(_flag_signals(exact_bars, a1)) >= 1

    prod_large = _flag_signals(large_bars, prod)
    a1_large = _flag_signals(large_bars, a1)
    assert len(prod_large) >= 1
    assert [s["signal_date"] for s in a1_large] == [s["signal_date"] for s in prod_large]


def test_flag_a1_preserves_prefix_causality():
    a1 = resolve_named_experiment("pure_neckline_bottom_v6_flag_a1")
    full_bars = _make_bull_flag_bars(lo0=10.0, hi0=12.0, days=70)
    prefix_bars = full_bars.iloc[:52].copy()
    cutoff = str(prefix_bars.iloc[-1]["date"])

    prefix_dates = [s["signal_date"] for s in _flag_signals(prefix_bars, a1)]
    full_dates_up_to_cutoff = [
        s["signal_date"]
        for s in _flag_signals(full_bars, a1)
        if s["signal_date"] <= cutoff
    ]
    assert prefix_dates == full_dates_up_to_cutoff
