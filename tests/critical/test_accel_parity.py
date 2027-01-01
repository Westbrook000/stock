"""Parity tests ensuring C99 native kernels match pure-Python fallback bit-for-bit."""

from __future__ import annotations

import pandas as pd

from caisen import _accel
from caisen.pattern_engine.session import generate_daily_signals_boundary_first
from caisen.research_config import (
    MARKET_RECOGNITION_EXPERIMENT,
    RecognitionExperimentConfig,
    recognition_experiment,
    resolve_named_experiment,
)
from tests.flag_bars import _make_bull_flag_bars
from tests.test_support_spring import _make_spring_bars


def _make_pure_neckline_and_triangle_bars() -> pd.DataFrame:
    """Build a multi-year synthetic series with multiple pressure pivots and a breakout."""
    total = 260
    dates = pd.bdate_range("2023-01-03", periods=total)
    # Pre-drop from 20 -> 10, then 3 touches near 12.0 separated by >= 15 bars, then breakout
    anchors = {
        0: 20.0,
        20: 10.0,
        40: 12.0,
        55: 9.8,
        80: 11.95,
        105: 9.9,
        140: 12.05,
        165: 10.2,
        195: 12.0,
        215: 10.5,
        235: 13.5,
        259: 14.0,
    }
    xs = sorted(anchors)
    rows = []
    for idx in range(total):
        left = max(x for x in xs if x <= idx)
        right = min(x for x in xs if x > idx) if idx < xs[-1] else left
        t = 0.0 if left == right else (idx - left) / (right - left)
        close = anchors[left] * (1.0 - t) + anchors[right] * t
        rows.append(
            {
                "date": dates[idx].strftime("%Y-%m-%d"),
                "open": close - 0.05,
                "high": close + 0.12,
                "low": close - 0.12,
                "close": close,
                "volume": 1_000_000.0,
            }
        )
    return pd.DataFrame(rows)


def _run_with_accel_flag(bars: pd.DataFrame, cfg: RecognitionExperimentConfig, monkeypatch, disabled: bool):
    if disabled:
        monkeypatch.setenv("CAISEN_DISABLE_ACCEL", "1")
    else:
        monkeypatch.delenv("CAISEN_DISABLE_ACCEL", raising=False)
    _accel._LOAD_ATTEMPTED = False
    _accel._LIB = None
    with recognition_experiment(cfg):
        return generate_daily_signals_boundary_first(bars, "000001", "stock")


def test_c99_accel_matches_pure_python_across_all_active_patterns(monkeypatch):
    assert _accel.accel_available() is True

    spring_cfg = resolve_named_experiment("pure_neckline_bottom_v6_support_spring")
    flag_cfg = resolve_named_experiment("pure_neckline_bottom_v6_flag_a1")
    market_cfg = resolve_named_experiment(MARKET_RECOGNITION_EXPERIMENT)

    for bars, cfg in [
        (_make_pure_neckline_and_triangle_bars(), spring_cfg),
        (_make_pure_neckline_and_triangle_bars(), market_cfg),
        (_make_spring_bars(), spring_cfg),
        (_make_bull_flag_bars(lo0=10.0, hi0=12.0), flag_cfg),
    ]:
        sig_py = _run_with_accel_flag(bars, cfg, monkeypatch, disabled=True)
        sig_c = _run_with_accel_flag(bars, cfg, monkeypatch, disabled=False)
        assert [
            (s["signal_date"], s["pattern_ids"], s["pattern_types"])
            for s in sig_c
        ] == [
            (s["signal_date"], s["pattern_ids"], s["pattern_types"])
            for s in sig_py
        ]
