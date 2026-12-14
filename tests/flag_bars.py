"""Synthetic OHLCV shared by continuation recognizer and execution tests."""

from __future__ import annotations

import pandas as pd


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


def _make_bull_flag_v2_bars(
    *,
    lo0_idx: int = 15,
    hi0_idx: int = 27,
    lo0_price: float = 10.0,
    hi0_price: float = 12.0,
    flag_bars: int = 8,
    retrace_pct: float = 0.35,
    channel_half_width: float = 0.14,
    pre_flat_bars: int = 0,
    breakout_above_hi0: bool = False,
    clear_hi0_offset: int | None = 3,
    extra_wick_atr: float | None = None,
    body_pierce: bool = False,
    flat_channel: bool = False,
    osc_scale: float = 1.0,
    noise_scale: float | None = None,
    total_days: int = 60,
) -> pd.DataFrame:
    """Build deterministic OHLCV bars for Bull Flag V2 tests."""
    shift = pre_flat_bars
    i_lo0 = lo0_idx + shift
    i_hi0 = hi0_idx + shift
    i_end = i_hi0 + flag_bars
    i_brk = i_end + 1
    days = max(total_days, i_brk + 15)
    dates = pd.bdate_range("2025-01-02", periods=days)
    pole_height = hi0_price - lo0_price
    pullback_target = hi0_price - retrace_pct * pole_height

    closes = [lo0_price] * days
    # Warmup / optional long flat pre-base before i_lo0
    for idx in range(i_lo0):
        closes[idx] = lo0_price + 0.12 + (0.06 if idx % 2 == 0 else -0.06)

    # Flagpole ramp from i_lo0 to i_hi0
    pole_span = max(i_hi0 - i_lo0, 1)
    for idx in range(i_lo0, i_hi0 + 1):
        t = (idx - i_lo0) / pole_span
        closes[idx] = lo0_price + 0.02 + t * (pole_height - 0.04)

    # Parallel flag channel from i_hi0 + 1 to i_end
    for step in range(1, flag_bars + 1):
        idx = i_hi0 + step
        if flat_channel:
            # Horizontal box: repeated flat tops near hi0 - 0.04 and flat bottoms at pullback_target
            closes[idx] = (hi0_price - 0.05) if step % 2 == 1 else (pullback_target + 0.05)
            continue
        t = step / max(flag_bars, 1)
        # Linear downward drift from near hi0 - half_width down to pullback_target + half_width
        top_center = hi0_price - channel_half_width
        bot_center = pullback_target + channel_half_width
        center = top_center * (1.0 - t) + bot_center * t
        # Small internal oscillation inside channel so upper & lower bounds stay parallel
        osc = (0.08 if step % 2 == 1 else -0.08) * channel_half_width * 4.0 * osc_scale
        closes[idx] = center + osc

    # Breakout bar i_brk and follow-through
    brk_close = hi0_price + 0.25 * pole_height if breakout_above_hi0 else hi0_price - 0.05 * pole_height
    closes[i_brk] = brk_close
    for idx in range(i_brk + 1, days):
        if clear_hi0_offset is not None and idx >= i_brk + clear_hi0_offset:
            closes[idx] = hi0_price + 0.25 * pole_height + (idx - (i_brk + clear_hi0_offset)) * 0.05
        else:
            closes[idx] = brk_close + 0.02

    if noise_scale is not None:
        # Compress entire price series to tiny oscillation around 1.000
        base = 1.0
        closes = [base + (c - lo0_price) * noise_scale for c in closes]

    rows = []
    for idx, (dt, close) in enumerate(zip(dates, closes)):
        pad = 0.03 * (noise_scale if noise_scale is not None else 1.0)
        open_p = close - 0.01 * (noise_scale if noise_scale is not None else 1.0)
        high = max(open_p, close) + pad
        low = min(open_p, close) - pad
        if noise_scale is None:
            if idx == i_lo0:
                low = lo0_price
                open_p = lo0_price + 0.01
                close = lo0_price + 0.02
                high = close + 0.02
            elif idx == i_hi0:
                high = hi0_price
                close = hi0_price - 0.02
                open_p = close - 0.03
                low = open_p - 0.02
            elif i_hi0 < idx <= i_end:
                open_p = close - 0.01
                high = close + channel_half_width * 0.55
                low = close - channel_half_width * 0.55
                if idx == i_end and not flat_channel:
                    low = pullback_target
                    close = pullback_target + 0.04
                    open_p = close + 0.01
                    high = close + 0.03
                if extra_wick_atr is not None and idx == i_hi0 + 5:
                    # Add explicit upper wick at bar i_hi0 + 5 (late enough not to start a new 5-bar flag)
                    high = close + extra_wick_atr
                if body_pierce and idx == i_hi0 + 5:
                    # Tall body near hi0 inside formation inflating channel above 35% / breaking downward slope
                    open_p = hi0_price - 0.05
                    close = hi0_price - 0.04
                    high = hi0_price - 0.03
            elif idx == i_brk:
                open_p = closes[i_brk - 1] + 0.01
                high = brk_close + 0.04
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
    frame = pd.DataFrame(rows)
    frame.attrs["quality"] = {"tick_size": 0.001 if noise_scale else 0.01}
    return frame
