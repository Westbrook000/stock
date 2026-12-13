"""Causal recognizer for Flagpole + Parallel Flag Channel (Bull Flag V2) and Prior-Rally structures."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import combinations
import math
from typing import Optional

import numpy as np

from .main_bottoms import MAIN_RULES
from .patterns import _at, invalidation_atr_buffer
from .pure_neckline import _clip_convex_polygon_halfplane, _solve_high_tip_polygon_qp
from .schemas import Pattern
from .structure_boundary import advance_confirmation_attempt, start_confirmation_attempt

SOURCE_RULE_VERSION = str(MAIN_RULES.get("source_rule_version", "unknown"))
_INV_PHI = (math.sqrt(5.0) - 1.0) / 2.0
_INV_PHI2 = 1.0 - _INV_PHI
_MAX_TOUCH_RAIL_CANDIDATES = 32


@dataclass(frozen=True)
class PriorThrust:
    """Causal upward thrust (Flagpole or Prior Rally) selected by maximum close-based Kaufman ER."""

    lo0_idx: int
    hi0_idx: int
    lo0_date: str
    hi0_date: str
    lo0_price: float
    hi0_price: float
    lo0_close: float
    hi0_close: float
    pole_bars: int
    pole_height: float
    gain_pct: float
    er: float
    prior_position_ratio: Optional[float]


@dataclass(frozen=True)
class FlagChannel:
    """Parallel or converging rails fitted after a Flagpole."""

    frozen_idx: int
    frozen_date: str
    flag_bars: int
    slope: float
    upper_intercept: float
    lower_intercept: float
    width: float
    width_ratio: float
    pullback_low: float
    pullback_low_idx: int
    pullback_low_date: str
    retrace_ratio: float
    max_wick_pierce_atr: float
    upper_touches: tuple[int, ...] = ()
    lower_touches: tuple[int, ...] = ()
    upper_touch_error: float = 0.0
    lower_touch_error: float = 0.0
    lower_slope: Optional[float] = None


@dataclass(frozen=True)
class ConvergingTriangleTop:
    """Dual-QP converging wedge fitted after a Prior Rally."""

    start_idx: int
    start_date: str
    frozen_idx: int
    frozen_date: str
    wedge_bars: int
    upper_slope: float
    upper_intercept: float
    lower_slope: float
    lower_intercept: float
    base_width: float
    gap_at_frozen: float
    convergence_at_frozen: float
    upper_decline_pct: float
    lower_rise_pct: float
    lower_rise_share: float
    second_half_amp_ratio: float
    max_wick_pierce_atr: float
    upper_touches: tuple[int, ...]
    lower_touches: tuple[int, ...]
    invalidation_low: float
    upper_touch_error: float = 0.0
    lower_touch_error: float = 0.0


def compute_prior_position_ratio(
    ref_price: float,
    upto_idx: int,
    prefix_min_low: list[float],
    prefix_max_high: list[float],
    prior_price_context: Optional[dict] = None,
) -> Optional[float]:
    """Return causal historical position ratio in [0, 1] at `upto_idx` for attribution."""
    if upto_idx < 0 or upto_idx >= len(prefix_min_low) or not math.isfinite(ref_price):
        return None
    ctx = prior_price_context or {}
    try:
        ctx_low = float(ctx.get("low", math.inf))
    except (TypeError, ValueError):
        ctx_low = math.inf
    try:
        ctx_high = float(ctx.get("high", -math.inf))
    except (TypeError, ValueError):
        ctx_high = -math.inf
    range_low = min(float(prefix_min_low[upto_idx]), ctx_low)
    range_high = max(float(prefix_max_high[upto_idx]), ctx_high)
    if not (math.isfinite(range_low) and math.isfinite(range_high) and range_high > range_low):
        return None
    ratio = (float(ref_price) - range_low) / (range_high - range_low)
    return float(min(max(ratio, 0.0), 1.0))


def _confirmed_pole_swings(values, first_index, peak_index, direction):
    """Yield the last index of each confirmed swing, including flat extremes."""
    while first_index > 0 and values[first_index] == values[first_index - 1]:
        first_index -= 1
    index = max(1, first_index)
    while index < peak_index:
        level = values[index]
        if direction * (level - values[index - 1]) > 0:
            end = index
            while end < peak_index and values[end + 1] == level:
                end += 1
            if end < peak_index and direction * (level - values[end + 1]) > 0:
                yield end
            index = end
        index += 1


def _pole_crosses_interruption(origin, origin_low, swings):
    highest = origin_low
    for index, high, low in swings:
        if index <= origin:
            continue
        if low is not None and highest > origin_low:
            if highest - low > 0.5 * (highest - origin_low) + 1e-12:
                return True
        if high is not None:
            highest = max(highest, high)
    return False


def find_best_prior_thrust(
    hi0_idx: int,
    close_arr: list[float],
    high_arr: list[float],
    low_arr: list[float],
    atr_arr: list[float],
    date_strings: list[str],
    close_abs_diff_prefix: list[float],
    prefix_min_low: list[float],
    prefix_max_high: list[float],
    *,
    prior_price_context: Optional[dict] = None,
    min_bars: int = 4,
    max_bars: int = 25,
    min_er: float = 0.45,
    min_gain_pct: float = 0.08,
    min_gain_atr: float = 4.0,
    prefer_complete_pole: bool = False,
) -> Optional[PriorThrust]:
    """Choose a causal origin whose highest wick is at `hi0_idx`."""
    if hi0_idx < min_bars or hi0_idx >= len(close_arr):
        return None
    hi_close = float(close_arr[hi0_idx])
    hi_price = float(high_arr[hi0_idx])
    hi_atr = float(atr_arr[hi0_idx]) if hi0_idx < len(atr_arr) else math.nan
    if not (math.isfinite(hi_close) and hi_close > 0.0 and math.isfinite(hi_price) and hi_price > 0.0):
        return None
    atr_pct = (hi_atr / hi_close) if (math.isfinite(hi_atr) and hi_atr > 0.0) else 0.0
    required_gain = max(float(min_gain_pct), float(min_gain_atr) * atr_pct)

    best_score: Optional[tuple[float, ...]] = None
    best_lo0: Optional[int] = None
    best_gain = 0.0
    best_er = 0.0
    best_lo_price = 0.0
    best_lo_close = 0.0

    start_lo = max(0, hi0_idx - int(max_bars))
    end_lo = hi0_idx - int(min_bars)
    hi_prefix = float(close_abs_diff_prefix[hi0_idx])
    swing_lows = set()
    swings = []
    if prefer_complete_pole:
        swing_lows = set(_confirmed_pole_swings(low_arr, start_lo, hi0_idx, -1))
        swing_highs = _confirmed_pole_swings(high_arr, start_lo + 1, hi0_idx, 1)
        by_index = {index: (high_arr[index], None) for index in swing_highs}
        for index in swing_lows:
            high, _ = by_index.get(index, (None, None))
            by_index[index] = high, low_arr[index]
        swings = [(index, *by_index[index]) for index in sorted(by_index)]

    for lo0_idx in range(hi0_idx - 1, start_lo - 1, -1):
        # Any earlier origin would also include this higher high.
        if high_arr[lo0_idx] > hi_price + 1e-12:
            break
        if lo0_idx > end_lo:
            continue
        lo_close = float(close_arr[lo0_idx])
        lo_price = float(low_arr[lo0_idx])
        if not (math.isfinite(lo_close) and lo_close > 0.0 and math.isfinite(lo_price) and lo_price > 0.0):
            continue
        net = hi_close - lo_close
        if net <= 0.0 or hi_price <= lo_price:
            continue
        gain_pct = net / lo_close
        if gain_pct < required_gain - 1e-12:
            continue
        path = hi_prefix - float(close_abs_diff_prefix[lo0_idx])
        er = (net / path) if path > 1e-15 else 1.0
        er = min(max(er, 0.0), 1.0)
        if er < float(min_er) - 1e-12:
            continue
        if prefer_complete_pole and _pole_crosses_interruption(lo0_idx, lo_price, swings):
            continue
        if lo0_idx in swing_lows:
            score = (1, -lo0_idx)
        else:
            score = (0, er, gain_pct, lo0_idx)
        if best_score is None or score > best_score:
            best_score = score
            best_lo0 = lo0_idx
            best_gain = gain_pct
            best_er = er
            best_lo_price = lo_price
            best_lo_close = lo_close

    if best_lo0 is None:
        return None

    prior_pos = compute_prior_position_ratio(
        best_lo_close, best_lo0, prefix_min_low, prefix_max_high, prior_price_context
    )
    return PriorThrust(
        lo0_idx=int(best_lo0),
        hi0_idx=int(hi0_idx),
        lo0_date=date_strings[best_lo0],
        hi0_date=date_strings[hi0_idx],
        lo0_price=float(best_lo_price),
        hi0_price=float(hi_price),
        lo0_close=float(best_lo_close),
        hi0_close=float(hi_close),
        pole_bars=int(hi0_idx - best_lo0),
        pole_height=float(hi_price - best_lo_price),
        gain_pct=float(best_gain),
        er=float(best_er),
        prior_position_ratio=prior_pos,
    )


def check_dual_track_rail_coverage(
    body_arr: np.ndarray,
    extreme_arr: np.ndarray,
    atr_arr: np.ndarray,
    slope: float,
    intercept: float,
    start_idx: int,
    end_idx: int,
    *,
    is_upper: bool,
    tick_size: float,
    max_wick_pierce_atr: float,
    wick_start_idx: Optional[int] = None,
) -> tuple[bool, float]:
    """Validate Body-Strict Coverage and per-bar ATR Wick Piercing Cap along a rail."""
    if end_idx < start_idx:
        return False, math.inf
    xs = np.arange(start_idx, end_idx + 1, dtype=float)
    line_vals = float(slope) * xs + float(intercept)
    bodies = body_arr[start_idx : end_idx + 1]
    if is_upper:
        if np.any(np.isfinite(bodies) & (bodies > line_vals + 1e-12)):
            return False, math.inf
    else:
        if np.any(np.isfinite(bodies) & (bodies < line_vals - 1e-12)):
            return False, math.inf

    w_start = start_idx if wick_start_idx is None else max(start_idx, int(wick_start_idx))
    if w_start > end_idx:
        return True, 0.0
    w_offset = w_start - start_idx
    w_line = line_vals[w_offset:]
    w_ext = extreme_arr[w_start : end_idx + 1]
    w_atr = atr_arr[w_start : end_idx + 1]
    pierces = (w_ext - w_line) if is_upper else (w_line - w_ext)

    max_ratio = 0.0
    min_tick_cap = 2.0 * max(float(tick_size), 1e-6)
    for k in range(len(pierces)):
        p_val = float(pierces[k])
        if not math.isfinite(p_val) or p_val <= 1e-12:
            continue
        atr_k = float(w_atr[k]) if math.isfinite(w_atr[k]) else 0.0
        cap = max(min_tick_cap, float(max_wick_pierce_atr) * atr_k) if atr_k > 0.0 else min_tick_cap
        if p_val > cap + 1e-12:
            return False, math.inf
        if atr_k > 0.0:
            max_ratio = max(max_ratio, p_val / atr_k)
    return True, float(max_ratio)


def _confirmed_rail_pivots(
    start_idx: int,
    end_idx: int,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    *,
    is_upper: bool,
    required_anchor: Optional[int] = None,
) -> list[int]:
    pivots = [int(required_anchor)] if required_anchor is not None else []
    for idx in range(int(start_idx), int(end_idx)):
        if is_upper:
            is_pivot = (
                float(high_arr[idx]) >= float(high_arr[idx - 1]) - 1e-12
                and float(high_arr[idx]) >= float(high_arr[idx + 1]) - 1e-12
            )
        else:
            is_pivot = (
                float(low_arr[idx]) <= float(low_arr[idx - 1]) + 1e-12
                and float(low_arr[idx]) <= float(low_arr[idx + 1]) + 1e-12
            )
        if is_pivot and idx not in pivots:
            pivots.append(idx)
    return sorted(pivots)


def _score_fixed_rail_touches(
    slope: float,
    intercept: float,
    pivots: list[int],
    body_arr: np.ndarray,
    extreme_arr: np.ndarray,
    atr_arr: np.ndarray,
    *,
    is_upper: bool,
    tick_size: float,
) -> tuple[int, ...]:
    """Return every causally confirmed pivot contact in its ATR contact corridor."""
    min_buf = 2.0 * max(float(tick_size), 1e-6)
    hits: list[int] = []
    for idx in pivots:
        atr_val = float(atr_arr[idx]) if idx < len(atr_arr) else 0.0
        tolerance = max(min_buf, 0.5 * atr_val) if math.isfinite(atr_val) and atr_val > 0 else min_buf
        body = float(body_arr[idx])
        extreme = float(extreme_arr[idx])
        value = float(slope) * idx + float(intercept)
        if is_upper:
            lo = max(body, extreme - tolerance)
            hi = extreme
        else:
            lo = extreme
            hi = min(body, extreme + tolerance)
        if lo - 1e-12 <= value <= hi + 1e-12:
            hits.append(int(idx))

    if not hits:
        return ()
    # Keep every eligible contact here. Spacing and departure are pair-dependent
    # and must be solved together after the other rail has fixed channel width.
    return tuple(hits)


def _rail_touch_error(
    slope: float,
    intercept: float,
    touches: tuple[int, ...],
    extremes: np.ndarray,
    atr_arr: np.ndarray,
    tick_size: float,
) -> float:
    errors = _rail_touch_errors_by_index(slope, intercept, touches, extremes, atr_arr, tick_size)
    return float(np.mean(list(errors.values()))) if errors else math.inf


def _rail_touch_errors_by_index(
    slope: float,
    intercept: float,
    touches: tuple[int, ...] | list[int],
    extremes: np.ndarray,
    atr_arr: np.ndarray,
    tick_size: float,
) -> dict[int, float]:
    min_buf = 2.0 * max(float(tick_size), 1e-6)
    errors = {}
    for idx in touches:
        atr_val = float(atr_arr[idx]) if idx < len(atr_arr) else 0.0
        tolerance = max(min_buf, 0.5 * atr_val) if math.isfinite(atr_val) and atr_val > 0 else min_buf
        errors[int(idx)] = ((float(slope) * idx + float(intercept) - float(extremes[idx])) / tolerance) ** 2
    return errors


def _rail_touches_have_departure(
    touches: tuple[int, ...],
    upper_slope: float,
    upper_intercept: float,
    lower_slope: float,
    lower_intercept: float,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    *,
    is_upper: bool,
    min_departure_ratio: float,
    touch_gap_bars: int,
) -> bool:
    selected = _best_independent_touch_sequence(
        touches,
        upper_slope,
        upper_intercept,
        lower_slope,
        lower_intercept,
        high_arr,
        low_arr,
        is_upper=is_upper,
        min_departure_ratio=min_departure_ratio,
        touch_gap_bars=touch_gap_bars,
        required_first=touches[0] if is_upper and touches else None,
    )
    return selected == tuple(touches)


def _best_independent_touch_sequence(
    touches: tuple[int, ...] | list[int],
    upper_slope: float,
    upper_intercept: float,
    lower_slope: float,
    lower_intercept: float,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    *,
    is_upper: bool,
    min_departure_ratio: float,
    touch_gap_bars: int,
    required_first: Optional[int] = None,
    per_touch_errors: Optional[dict[int, float]] = None,
) -> tuple[int, ...]:
    """Choose the largest valid touch subset, then minimize its normalized touch error."""
    indices = sorted(set(int(index) for index in touches))
    errors = per_touch_errors or {}

    def _path_rank(path: tuple[int, ...]):
        return (-len(path), sum(float(errors.get(index, 0.0)) for index in path), path)

    if required_first is not None:
        if required_first not in indices:
            return ()
        indices = [index for index in indices if index >= required_first]
        paths: dict[int, tuple[int, ...]] = {int(required_first): (int(required_first),)}
    else:
        paths = {index: (index,) for index in indices}

    def _edge_is_valid(left: int, right: int) -> bool:
        if right - left < int(touch_gap_bars):
            return False
        width_left = (upper_slope - lower_slope) * left + upper_intercept - lower_intercept
        width_right = (upper_slope - lower_slope) * right + upper_intercept - lower_intercept
        local_width = 0.5 * (width_left + width_right)
        if local_width <= 0.0:
            return False
        if is_upper:
            departure = min(
                upper_slope * left + upper_intercept,
                upper_slope * right + upper_intercept,
            ) - float(np.min(low_arr[left + 1 : right]))
        else:
            departure = float(np.max(high_arr[left + 1 : right])) - max(
                lower_slope * left + lower_intercept,
                lower_slope * right + lower_intercept,
            )
        return departure >= float(min_departure_ratio) * local_width - 1e-12

    for right in indices:
        if right == required_first:
            continue
        best_path = paths.get(right)
        for left in indices:
            if left >= right or left not in paths or not _edge_is_valid(left, right):
                continue
            candidate = paths[left] + (right,)
            if best_path is None or _path_rank(candidate) < _path_rank(best_path):
                best_path = candidate
        if best_path is not None:
            paths[right] = best_path
    if not paths:
        return ()
    return min(paths.values(), key=_path_rank)


def fit_parallel_flag_channel(
    pole: PriorThrust,
    frozen_idx: int,
    body_top_arr: np.ndarray,
    body_bot_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
    atr_arr: np.ndarray,
    date_strings: list[str],
    *,
    tick_size: float,
    flag_min_bars: int = 5,
    flag_max_bars: int = 20,
    min_retrace: float = 0.12,
    max_retrace: float = 0.50,
    max_channel_width_ratio: float = 0.35,
    max_wick_pierce_atr: float = 0.50,
) -> Optional[FlagChannel]:
    """Solve 1D convex minimum-width downward-sloping parallel channel over `[hi0+1, frozen_idx]`."""
    hi0_idx = pole.hi0_idx
    flag_bars = frozen_idx - hi0_idx
    if flag_bars < int(flag_min_bars) or flag_bars > int(flag_max_bars) or flag_bars > pole.pole_bars:
        return None
    pole_height = pole.pole_height
    if pole_height <= 0.0 or frozen_idx >= len(low_arr):
        return None

    pb_start = hi0_idx + 1
    pb_end = frozen_idx
    pb_highs = high_arr[pb_start : pb_end + 1]
    pb_closes = close_arr[pb_start : pb_end + 1]
    pb_lows = low_arr[pb_start : pb_end + 1]
    if not (np.all(np.isfinite(pb_highs)) and np.all(np.isfinite(pb_lows)) and np.all(np.isfinite(pb_closes))):
        return None
    if float(np.max(pb_highs)) > pole.hi0_price + 1e-12 or float(np.max(pb_closes)) > pole.hi0_price + 1e-12:
        return None

    rel_min = int(np.argmin(pb_lows))
    pullback_low_idx = pb_start + rel_min
    pullback_low = float(pb_lows[rel_min])
    retrace_ratio = (pole.hi0_price - pullback_low) / pole_height
    if retrace_ratio < float(min_retrace) - 1e-12 or retrace_ratio > float(max_retrace) + 1e-12:
        return None

    xs_u = np.arange(hi0_idx, pb_end + 1, dtype=float)
    bt_u = body_top_arr[hi0_idx : pb_end + 1]
    xs_l = np.arange(pb_start, pb_end + 1, dtype=float)
    bb_l = body_bot_arr[pb_start : pb_end + 1]
    if not (np.all(np.isfinite(bt_u)) and np.all(np.isfinite(bb_l))):
        return None

    a_min = -1.2 * pole_height / float(flag_bars)
    a_max = -1e-6 * max(pole_height, float(tick_size)) / float(flag_bars)
    if not (a_min < a_max < 0.0):
        return None

    def _eval(slope_val: float) -> tuple[float, float, float]:
        b_top = float(np.max(bt_u - slope_val * xs_u))
        b_bot = float(np.min(bb_l - slope_val * xs_l))
        return b_top - b_bot, b_top, b_bot

    lo = a_min
    hi = a_max
    x1 = lo + _INV_PHI2 * (hi - lo)
    x2 = lo + _INV_PHI * (hi - lo)
    w1, _, _ = _eval(x1)
    w2, _, _ = _eval(x2)
    for _ in range(16):
        if w1 <= w2:
            hi = x2
            x2 = x1
            w2 = w1
            x1 = lo + _INV_PHI2 * (hi - lo)
            w1, _, _ = _eval(x1)
        else:
            lo = x1
            x1 = x2
            w1 = w2
            x2 = lo + _INV_PHI * (hi - lo)
            w2, _, _ = _eval(x2)

    a_mid = 0.5 * (lo + hi)
    candidates = [(w1, x1), (w2, x2), (_eval(a_mid)[0], a_mid)]
    _, slope_best = min(candidates, key=lambda item: item[0])
    width, b_top, b_bot = _eval(slope_best)

    # Require genuine downward slope (reject flat horizontal boxes).
    if -slope_best * float(flag_bars) < max(float(tick_size), 0.01 * pole_height):
        return None

    width_ratio = width / pole_height
    if width < 0.0 or width_ratio > float(max_channel_width_ratio) + 1e-12:
        return None

    upper_ok, upper_pierce = check_dual_track_rail_coverage(
        body_top_arr,
        high_arr,
        atr_arr,
        slope_best,
        b_top,
        hi0_idx,
        pb_end,
        is_upper=True,
        tick_size=tick_size,
        max_wick_pierce_atr=max_wick_pierce_atr,
        wick_start_idx=pb_start,
    )
    if not upper_ok:
        return None
    lower_ok, lower_pierce = check_dual_track_rail_coverage(
        body_bot_arr,
        low_arr,
        atr_arr,
        slope_best,
        b_bot,
        pb_start,
        pb_end,
        is_upper=False,
        tick_size=tick_size,
        max_wick_pierce_atr=max_wick_pierce_atr,
        wick_start_idx=pb_start,
    )
    if not lower_ok:
        return None

    return FlagChannel(
        frozen_idx=int(frozen_idx),
        frozen_date=date_strings[frozen_idx],
        flag_bars=int(flag_bars),
        slope=float(slope_best),
        upper_intercept=float(b_top),
        lower_intercept=float(b_bot),
        width=float(width),
        width_ratio=float(width_ratio),
        pullback_low=float(pullback_low),
        pullback_low_idx=int(pullback_low_idx),
        pullback_low_date=date_strings[pullback_low_idx],
        retrace_ratio=float(retrace_ratio),
        max_wick_pierce_atr=float(max(upper_pierce, lower_pierce)),
    )


def _parallel_lower_touch_candidates(
    slope: float,
    upper_intercept: float,
    pivot_indices: list[int],
    low_arr: np.ndarray,
    body_bot_arr: np.ndarray,
    corridor_lo: np.ndarray,
    corridor_hi: np.ndarray,
    tolerances: np.ndarray,
    coverage_ceil: np.ndarray,
    high_arr: np.ndarray,
    upper_touch_indices: tuple[int, ...],
    *,
    cov_start: int,
    cov_end: int,
    min_touches: int,
    upper_touch_gap_bars: int,
    lower_touch_gap_bars: int,
    min_departure_ratio: float,
    max_candidates: int = _MAX_TOUCH_RAIL_CANDIDATES,
) -> list[tuple[float, tuple[int, ...], float]]:
    """Find intercepts with the most independent lower touches at a fixed parallel slope."""
    if len(pivot_indices) < min_touches or cov_end < cov_start:
        return []
    cov_xs = np.arange(cov_start, cov_end + 1, dtype=float)
    cov_bounds = coverage_ceil[cov_start : cov_end + 1] - float(slope) * cov_xs
    if not np.all(np.isfinite(cov_bounds)):
        return []
    intercept_max = float(np.min(cov_bounds))

    intervals: list[tuple[int, float, float]] = []
    for idx in pivot_indices:
        lo = float(corridor_lo[idx]) - float(slope) * float(idx)
        hi = min(
            float(corridor_hi[idx]) - float(slope) * float(idx),
            intercept_max,
        )
        if math.isfinite(lo) and math.isfinite(hi) and lo <= hi + 1e-12:
            intervals.append((int(idx), lo, hi))
    if len(intervals) < min_touches:
        return []

    breakpoints = {value for _, lo, hi in intervals for value in (lo, hi)}
    ratio = float(min_departure_ratio)
    for left, right in combinations(upper_touch_indices, 2):
        if right - left < upper_touch_gap_bars:
            continue
        departure = min(
            float(slope) * left + float(upper_intercept),
            float(slope) * right + float(upper_intercept),
        ) - float(np.min(low_arr[left + 1 : right]))
        breakpoints.add(float(upper_intercept) - departure / ratio if ratio > 0.0 else intercept_max)
    if ratio < 1.0:
        for left, right in combinations(pivot_indices, 2):
            if right - left < lower_touch_gap_bars:
                continue
            departure_without_intercept = float(np.max(high_arr[left + 1 : right])) - max(
                float(slope) * left, float(slope) * right
            )
            breakpoints.add(
                (departure_without_intercept - ratio * float(upper_intercept)) / (1.0 - ratio)
            )
    low_bound = min(lo for _, lo, _ in intervals)
    breakpoints = sorted(
        value for value in breakpoints
        if math.isfinite(value) and low_bound - 1e-12 <= value <= intercept_max + 1e-12
    )
    if not breakpoints:
        return []

    def _independent_touches(intercept: float) -> tuple[int, ...]:
        hits = [idx for idx, lo, hi in intervals if lo - 1e-12 <= intercept <= hi + 1e-12]
        return _best_independent_touch_sequence(
            hits,
            slope,
            upper_intercept,
            slope,
            intercept,
            high_arr,
            low_arr,
            is_upper=False,
            min_departure_ratio=min_departure_ratio,
            touch_gap_bars=lower_touch_gap_bars,
            per_touch_errors={
                idx: ((float(slope) * idx + intercept - float(low_arr[idx]))
                      / max(float(tolerances[idx]), 1e-12)) ** 2
                for idx in hits
            },
        )

    def _error(intercept: float, touches: tuple[int, ...]) -> float:
        errors = []
        for idx in touches:
            tol = max(float(tolerances[idx]), 1e-12)
            errors.append(((float(slope) * idx + intercept - float(low_arr[idx])) / tol) ** 2)
        return float(np.mean(errors)) if errors else math.inf

    candidates: set[float] = set(breakpoints)
    for left, right in zip(breakpoints, breakpoints[1:]):
        if right - left <= 1e-12:
            continue
        middle = 0.5 * (left + right)
        touches = _independent_touches(middle)
        if len(touches) < min_touches:
            continue
        weights = [1.0 / max(float(tolerances[idx]), 1e-12) ** 2 for idx in touches]
        targets = [float(low_arr[idx]) - float(slope) * idx for idx in touches]
        optimum = sum(w * target for w, target in zip(weights, targets)) / sum(weights)
        candidates.add(min(max(optimum, left), right))
        candidates.add(middle)

    best_by_intercept: dict[float, tuple[tuple[int, ...], float]] = {}
    for intercept in candidates:
        touches = _independent_touches(intercept)
        if len(touches) < min_touches:
            continue
        error = _error(intercept, touches)
        best_by_intercept[float(intercept)] = (touches, error)
    ordered = sorted(
        ((intercept, touches, error) for intercept, (touches, error) in best_by_intercept.items()),
        key=lambda item: (-len(item[1]), item[2], item[1], item[0]),
    )
    return ordered[:max(0, int(max_candidates))]


def fit_parallel_flag_channel_max_touch(
    pole: PriorThrust,
    frozen_idx: int,
    body_top_arr: np.ndarray,
    body_bot_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
    atr_arr: np.ndarray,
    date_strings: list[str],
    *,
    tick_size: float,
    flag_min_bars: int = 5,
    flag_max_bars: int = 20,
    min_retrace: float = 0.12,
    max_retrace: float = 0.50,
    max_channel_width_ratio: float = 0.35,
    max_wick_pierce_atr: float = 0.50,
    min_touches: int = 2,
    touch_gap_bars: int = 4,
    min_departure_ratio: float = 0.35,
    lower_touch_gap_bars: Optional[int] = None,
) -> Optional[FlagChannel]:
    """Fit one common descending slope, fixing the Flagpole peak as an upper touch."""
    if lower_touch_gap_bars is None:
        lower_touch_gap_bars = touch_gap_bars
    hi0_idx = int(pole.hi0_idx)
    flag_bars = int(frozen_idx) - hi0_idx
    if flag_bars < int(flag_min_bars) or flag_bars > int(flag_max_bars) or flag_bars > pole.pole_bars:
        return None
    if frozen_idx >= len(low_arr) or pole.pole_height <= 0.0:
        return None

    pb_start = hi0_idx + 1
    pb_end = int(frozen_idx)
    pb_highs = high_arr[pb_start : pb_end + 1]
    pb_closes = close_arr[pb_start : pb_end + 1]
    pb_lows = low_arr[pb_start : pb_end + 1]
    if not (
        np.all(np.isfinite(pb_highs))
        and np.all(np.isfinite(pb_lows))
        and np.all(np.isfinite(pb_closes))
    ):
        return None
    if float(np.max(pb_highs)) > pole.hi0_price + 1e-12 or float(np.max(pb_closes)) > pole.hi0_price + 1e-12:
        return None

    rel_min = int(np.argmin(pb_lows))
    pullback_low_idx = pb_start + rel_min
    pullback_low = float(pb_lows[rel_min])
    retrace_ratio = (pole.hi0_price - pullback_low) / pole.pole_height
    if retrace_ratio < float(min_retrace) - 1e-12 or retrace_ratio > float(max_retrace) + 1e-12:
        return None

    xs_u = np.arange(hi0_idx, pb_end + 1, dtype=float)
    xs_l = np.arange(pb_start, pb_end + 1, dtype=float)
    bt = body_top_arr[hi0_idx : pb_end + 1]
    bb = body_bot_arr[pb_start : pb_end + 1]
    if not (np.all(np.isfinite(bt)) and np.all(np.isfinite(bb))):
        return None

    n_len = pb_end + 1
    min_buf = 2.0 * max(float(tick_size), 1e-6)
    safe_atr = np.where(np.isfinite(atr_arr[:n_len]) & (atr_arr[:n_len] > 0.0), atr_arr[:n_len], 0.0)
    tolerances = np.maximum(min_buf, 0.5 * safe_atr)
    wick_caps = np.maximum(min_buf, float(max_wick_pierce_atr) * safe_atr)
    upper_contact_lo = np.maximum(body_top_arr[:n_len], high_arr[:n_len] - tolerances)
    upper_contact_hi = high_arr[:n_len]
    lower_contact_lo = low_arr[:n_len]
    lower_contact_hi = np.minimum(body_bot_arr[:n_len], low_arr[:n_len] + tolerances)
    upper_coverage_floor = np.maximum(body_top_arr[:n_len], high_arr[:n_len] - wick_caps)
    lower_coverage_ceil = np.minimum(body_bot_arr[:n_len], low_arr[:n_len] + wick_caps)

    upper_pivots = _confirmed_rail_pivots(
        hi0_idx + 1, pb_end, high_arr, low_arr, is_upper=True, required_anchor=hi0_idx
    )
    lower_pivots = _confirmed_rail_pivots(
        pb_start, pb_end, high_arr, low_arr, is_upper=False
    )

    upper_candidates = _enumerate_rail_touch_candidates(
        upper_pivots,
        high_arr,
        body_top_arr,
        upper_contact_lo,
        upper_contact_hi,
        tolerances,
        is_upper=True,
        min_touches=int(min_touches),
        touch_gap_bars=int(touch_gap_bars),
        alpha_min=1e-6,
        alpha_max=1.0 - 1e-9,
        tick_size=tick_size,
        cov_start=hi0_idx,
        cov_end=pb_end,
        bar_bounds=upper_coverage_floor,
        max_results=_MAX_TOUCH_RAIL_CANDIDATES,
        required_touch_indices=frozenset({hi0_idx}),
        seed_corridor_endpoints=True,
        rank_actual_touches=True,
    )
    if not upper_candidates or len(lower_pivots) < int(min_touches):
        return None

    best: Optional[tuple[tuple[float, float, float, float], FlagChannel]] = None
    for upper_line, upper_candidate_touches in upper_candidates:
        slope = float(upper_line["slope"])
        if slope >= -1e-12:
            continue
        if -slope * float(flag_bars) < max(float(tick_size), 0.01 * pole.pole_height) - 1e-12:
            continue
        upper_intercept = float(upper_line["intercept"])
        upper_at_start = slope * hi0_idx + upper_intercept
        if upper_at_start <= 0.0:
            continue

        upper_ok, upper_pierce = check_dual_track_rail_coverage(
            body_top_arr,
            high_arr,
            atr_arr,
            slope,
            upper_intercept,
            hi0_idx,
            pb_end,
            is_upper=True,
            tick_size=tick_size,
            max_wick_pierce_atr=max_wick_pierce_atr,
            wick_start_idx=pb_start,
        )
        if not upper_ok:
            continue

        lower_candidates = _parallel_lower_touch_candidates(
            slope,
            upper_intercept,
            lower_pivots,
            low_arr,
            body_bot_arr,
            lower_contact_lo,
            lower_contact_hi,
            tolerances,
            lower_coverage_ceil,
            high_arr,
            upper_candidate_touches,
            cov_start=pb_start,
            cov_end=pb_end,
            min_touches=int(min_touches),
            upper_touch_gap_bars=int(touch_gap_bars),
            lower_touch_gap_bars=int(lower_touch_gap_bars),
            min_departure_ratio=float(min_departure_ratio),
            max_candidates=_MAX_TOUCH_RAIL_CANDIDATES,
        )
        for lower_intercept, lower_touches, lower_error in lower_candidates:
            upper_touches = _best_independent_touch_sequence(
                upper_candidate_touches, slope, upper_intercept, slope, lower_intercept,
                high_arr, low_arr, is_upper=True,
                min_departure_ratio=min_departure_ratio,
                touch_gap_bars=touch_gap_bars,
                required_first=hi0_idx,
                per_touch_errors={
                    idx: ((slope * idx + upper_intercept - float(high_arr[idx]))
                          / max(float(tolerances[idx]), 1e-12)) ** 2
                    for idx in upper_candidate_touches
                },
            )
            if len(upper_touches) < int(min_touches):
                continue
            upper_error = float(np.mean([
                ((slope * idx + upper_intercept - float(high_arr[idx]))
                 / max(float(tolerances[idx]), 1e-12)) ** 2
                for idx in upper_touches
            ]))
            width = upper_intercept - lower_intercept
            width_ratio = width / pole.pole_height
            if width <= 0.0 or width_ratio > float(max_channel_width_ratio) + 1e-12:
                continue

            lower_ok, lower_pierce = check_dual_track_rail_coverage(
                body_bot_arr,
                low_arr,
                atr_arr,
                slope,
                lower_intercept,
                pb_start,
                pb_end,
                is_upper=False,
                tick_size=tick_size,
                max_wick_pierce_atr=max_wick_pierce_atr,
                wick_start_idx=pb_start,
            )
            if not lower_ok:
                continue

            channel = FlagChannel(
                frozen_idx=int(frozen_idx),
                frozen_date=date_strings[frozen_idx],
                flag_bars=int(flag_bars),
                slope=slope,
                upper_intercept=upper_intercept,
                lower_intercept=float(lower_intercept),
                width=float(width),
                width_ratio=float(width_ratio),
                pullback_low=float(pullback_low),
                pullback_low_idx=int(pullback_low_idx),
                pullback_low_date=date_strings[pullback_low_idx],
                retrace_ratio=float(retrace_ratio),
                max_wick_pierce_atr=float(max(upper_pierce, lower_pierce)),
                upper_touches=tuple(int(x) for x in upper_touches),
                lower_touches=tuple(int(x) for x in lower_touches),
                upper_touch_error=upper_error,
                lower_touch_error=float(lower_error),
            )
            rank = (
                -float(len(upper_touches)),
                upper_error,
                -float(len(lower_touches)),
                float(lower_error),
            )
            if best is None or rank < best[0]:
                best = (rank, channel)
    return best[1] if best is not None else None


def _parallel_flag_rank_on_window(
    channel: FlagChannel,
    pole: PriorThrust,
    frozen_idx: int,
    body_top_arr: np.ndarray,
    body_bot_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
    atr_arr: np.ndarray,
    *,
    tick_size: float,
    flag_min_bars: int,
    flag_max_bars: int,
    min_retrace: float,
    max_retrace: float,
    max_channel_width_ratio: float,
    max_wick_pierce_atr: float,
    touch_gap_bars: int,
    min_departure_ratio: float,
    lower_touch_gap_bars: Optional[int] = None,
) -> Optional[tuple[float, float, float, float]]:
    """Re-score an existing pair on today's complete window for strict refit comparisons."""
    hi0_idx = int(pole.hi0_idx)
    pb_start = hi0_idx + 1
    pb_end = int(frozen_idx)
    flag_bars = pb_end - hi0_idx
    if flag_bars < flag_min_bars or flag_bars > flag_max_bars or flag_bars > pole.pole_bars:
        return None
    pb_highs = high_arr[pb_start : pb_end + 1]
    pb_closes = close_arr[pb_start : pb_end + 1]
    pb_lows = low_arr[pb_start : pb_end + 1]
    if not (len(pb_lows) and np.all(np.isfinite(pb_highs)) and np.all(np.isfinite(pb_lows))
            and np.all(np.isfinite(pb_closes))):
        return None
    if float(np.max(pb_highs)) > pole.hi0_price + 1e-12 or float(np.max(pb_closes)) > pole.hi0_price + 1e-12:
        return None
    pullback_low = float(np.min(pb_lows))
    retrace = (pole.hi0_price - pullback_low) / pole.pole_height
    if retrace < min_retrace - 1e-12 or retrace > max_retrace + 1e-12:
        return None
    width = float(channel.upper_intercept - channel.lower_intercept)
    if width <= 0.0 or width / pole.pole_height > max_channel_width_ratio + 1e-12:
        return None
    if channel.slope >= -1e-12 or -channel.slope * flag_bars < max(tick_size, 0.01 * pole.pole_height) - 1e-12:
        return None

    upper_ok, _ = check_dual_track_rail_coverage(
        body_top_arr, high_arr, atr_arr, channel.slope, channel.upper_intercept,
        hi0_idx, pb_end, is_upper=True, tick_size=tick_size,
        max_wick_pierce_atr=max_wick_pierce_atr, wick_start_idx=pb_start,
    )
    lower_ok, _ = check_dual_track_rail_coverage(
        body_bot_arr, low_arr, atr_arr, channel.slope, channel.lower_intercept,
        pb_start, pb_end, is_upper=False, tick_size=tick_size,
        max_wick_pierce_atr=max_wick_pierce_atr, wick_start_idx=pb_start,
    )
    if not upper_ok or not lower_ok:
        return None

    upper_pivots = _confirmed_rail_pivots(
        hi0_idx + 1, pb_end, high_arr, low_arr, is_upper=True, required_anchor=hi0_idx
    )
    lower_pivots = _confirmed_rail_pivots(
        pb_start, pb_end, high_arr, low_arr, is_upper=False
    )
    upper_hits = _score_fixed_rail_touches(
        channel.slope, channel.upper_intercept, upper_pivots, body_top_arr, high_arr, atr_arr,
        is_upper=True, tick_size=tick_size,
    )
    lower_hits = _score_fixed_rail_touches(
        channel.slope, channel.lower_intercept, lower_pivots, body_bot_arr, low_arr, atr_arr,
        is_upper=False, tick_size=tick_size,
    )
    upper_touches = _best_independent_touch_sequence(
        upper_hits, channel.slope, channel.upper_intercept, channel.slope,
        channel.lower_intercept, high_arr, low_arr, is_upper=True,
        min_departure_ratio=min_departure_ratio, touch_gap_bars=touch_gap_bars,
        required_first=hi0_idx,
        per_touch_errors=_rail_touch_errors_by_index(
            channel.slope, channel.upper_intercept, upper_hits, high_arr, atr_arr, tick_size
        ),
    )
    lower_touches = _best_independent_touch_sequence(
        lower_hits, channel.slope, channel.upper_intercept, channel.slope,
        channel.lower_intercept, high_arr, low_arr, is_upper=False,
        min_departure_ratio=min_departure_ratio,
        touch_gap_bars=touch_gap_bars if lower_touch_gap_bars is None else lower_touch_gap_bars,
        per_touch_errors=_rail_touch_errors_by_index(
            channel.slope, channel.lower_intercept, lower_hits, low_arr, atr_arr, tick_size
        ),
    )
    if len(upper_touches) < 2 or len(lower_touches) < 2:
        return None
    upper_error = _rail_touch_error(
        channel.slope, channel.upper_intercept, upper_touches, high_arr, atr_arr, tick_size
    )
    lower_error = _rail_touch_error(
        channel.slope, channel.lower_intercept, lower_touches, low_arr, atr_arr, tick_size
    )
    return (-float(len(upper_touches)), upper_error, -float(len(lower_touches)), lower_error)


def _solve_low_tip_polygon_qp(
    xs,
    lows,
    lowers,
    uppers,
    tols,
    alpha_min: float,
    alpha_max: float,
    tick_size: float,
    extra_upper_bounds=(),
) -> Optional[dict[str, float]]:
    """Mirrored 2D QP minimizing weighted distance to `lows` over the exact feasible polygon."""
    n = len(xs)
    if n < 2:
        return None
    x0 = float(xs[0])
    x1 = float(xs[-1])
    span = x1 - x0
    if span <= 0.0:
        return None
    l_min = float(lowers[0])
    l_max = float(uppers[0])
    r_min = float(lowers[-1])
    r_max = float(uppers[-1])
    if not (
        math.isfinite(l_min) and math.isfinite(l_max)
        and math.isfinite(r_min) and math.isfinite(r_max)
        and math.isfinite(alpha_min) and math.isfinite(alpha_max)
    ):
        return None
    if l_min <= 0.0 or r_min <= 0.0 or l_min > l_max + 1e-12 or r_min > r_max + 1e-12:
        return None
    if l_max < l_min:
        l_max = l_min
    if r_max < r_min:
        r_max = r_min
    if alpha_min > alpha_max + 1e-12:
        return None

    poly: list[tuple[float, float]] = [
        (l_min, r_min),
        (l_max, r_min),
        (l_max, r_max),
        (l_min, r_max),
    ]
    poly = _clip_convex_polygon_halfplane(poly, alpha_min, -1.0, 0.0)
    poly = _clip_convex_polygon_halfplane(poly, -alpha_max, 1.0, 0.0)
    if not poly:
        return None

    for i in range(1, n - 1):
        t_i = (float(xs[i]) - x0) / span
        s_i = 1.0 - t_i
        lo_i = float(lowers[i])
        hi_i = float(uppers[i])
        if not (math.isfinite(lo_i) and math.isfinite(hi_i)) or lo_i > hi_i + 1e-12:
            return None
        poly = _clip_convex_polygon_halfplane(poly, -s_i, -t_i, -lo_i)
        if not poly:
            return None
        poly = _clip_convex_polygon_halfplane(poly, s_i, t_i, hi_i)
        if not poly:
            return None

    # Extra non-touch cutting-plane upper bounds: s_c * yL + t_c * yR <= ceil_c
    for xc, ceil_c in extra_upper_bounds:
        t_c = (float(xc) - x0) / span
        s_c = 1.0 - t_c
        poly = _clip_convex_polygon_halfplane(poly, s_c, t_c, float(ceil_c))
        if not poly:
            return None

    a_coef = 0.0
    b_coef = 0.0
    c_coef = 0.0
    d_l = 0.0
    d_r = 0.0
    for i in range(n):
        t_i = (float(xs[i]) - x0) / span
        s_i = 1.0 - t_i
        tol = max(float(tols[i]), tick_size, 1e-9)
        w = 1.0 / (tol * tol)
        lo_val = float(lows[i])
        if not (math.isfinite(w) and math.isfinite(lo_val)):
            return None
        a_coef += w * s_i * s_i
        b_coef += w * s_i * t_i
        c_coef += w * t_i * t_i
        d_l += w * s_i * lo_val
        d_r += w * t_i * lo_val

    def _obj(yl: float, yr: float) -> float:
        return (
            a_coef * yl * yl
            + 2.0 * b_coef * yl * yr
            + c_coef * yr * yr
            - 2.0 * d_l * yl
            - 2.0 * d_r * yr
        )

    def _is_feasible(yl: float, yr: float) -> bool:
        eps = 1e-11
        if not (l_min - eps <= yl <= l_max + eps and r_min - eps <= yr <= r_max + eps):
            return False
        if not (alpha_min * yl - eps <= yr <= alpha_max * yl + eps):
            return False
        for i in range(1, n - 1):
            t_i = (float(xs[i]) - x0) / span
            val = (1.0 - t_i) * yl + t_i * yr
            if val < float(lowers[i]) - eps or val > float(uppers[i]) + eps:
                return False
        for xc, ceil_c in extra_upper_bounds:
            t_c = (float(xc) - x0) / span
            val = (1.0 - t_c) * yl + t_c * yr
            if val > float(ceil_c) + eps:
                return False
        return True

    det = a_coef * c_coef - b_coef * b_coef
    best_yl = None
    best_yr = None
    if det > 1e-18:
        yl_u = (c_coef * d_l - b_coef * d_r) / det
        yr_u = (a_coef * d_r - b_coef * d_l) / det
        if _is_feasible(yl_u, yr_u):
            best_yl, best_yr = yl_u, yr_u

    if best_yl is None:
        best_val = math.inf
        m = len(poly)
        for idx in range(m):
            x_a, y_a = poly[idx]
            val_a = _obj(x_a, y_a)
            if val_a < best_val:
                best_val = val_a
                best_yl, best_yr = x_a, y_a
            if m >= 2:
                x_b, y_b = poly[(idx + 1) % m]
                dx = x_b - x_a
                dy = y_b - y_a
                quad_a = a_coef * dx * dx + 2.0 * b_coef * dx * dy + c_coef * dy * dy
                if quad_a > 1e-18:
                    grad_0 = (a_coef * x_a + b_coef * y_a - d_l) * dx + (b_coef * x_a + c_coef * y_a - d_r) * dy
                    u = -grad_0 / quad_a
                    if 0.0 < u < 1.0:
                        xu = x_a + u * dx
                        yu = y_a + u * dy
                        val_u = _obj(xu, yu)
                        if val_u < best_val:
                            best_val = val_u
                            best_yl, best_yr = xu, yu

    if best_yl is None or best_yr is None:
        return None
    if abs(best_yr - best_yl) <= 1e-12:
        return {"slope": 0.0, "intercept": float(best_yl)}
    slope = (best_yr - best_yl) / span
    intercept = best_yl - slope * x0
    return {"slope": float(slope), "intercept": float(intercept)}


def _solve_rail_with_cutting_planes(
    xs: list[int],
    targets: list[float],
    lowers: list[float],
    uppers: list[float],
    tols: list[float],
    *,
    is_upper: bool,
    alpha_min: float,
    alpha_max: float,
    tick_size: float,
    cov_start: int,
    cov_end: int,
    bar_bounds: np.ndarray,
) -> Optional[dict[str, float]]:
    """Run up to 6 cutting-plane rounds around the 2D polygon QP to enforce window-wide coverage."""
    cuts: list[tuple[int, float]] = []
    idx_arr = np.arange(cov_start, cov_end + 1, dtype=float)
    bound_slice = bar_bounds[cov_start : cov_end + 1]
    finite_bounds = np.isfinite(bound_slice)
    for _ in range(6):
        if is_upper:
            cand = _solve_high_tip_polygon_qp(
                xs, targets, lowers, uppers, tols, alpha_min, alpha_max, tick_size, extra_lower_bounds=cuts
            )
        else:
            cand = _solve_low_tip_polygon_qp(
                xs, targets, lowers, uppers, tols, alpha_min, alpha_max, tick_size, extra_upper_bounds=cuts
            )
        if cand is None:
            return None
        line_vals = cand["slope"] * idx_arr + cand["intercept"]
        if not np.any(finite_bounds):
            return cand
        viol = (bound_slice - line_vals) if is_upper else (line_vals - bound_slice)
        worst_rel = int(np.argmax(np.where(finite_bounds, viol, -np.inf)))
        if float(viol[worst_rel]) <= 1e-9:
            return cand
        xc = cov_start + worst_rel
        fc = float(bound_slice[worst_rel])
        if (xc, fc) in cuts:
            return None
        cuts.append((xc, fc))
    return None


def _enumerate_rail_touch_candidates(
    pivot_indices: list[int],
    extremes: np.ndarray,
    bodies: np.ndarray,
    corridor_lo: np.ndarray,
    corridor_hi: np.ndarray,
    tols: np.ndarray,
    *,
    is_upper: bool,
    min_touches: int,
    touch_gap_bars: int,
    alpha_min: float,
    alpha_max: float,
    tick_size: float,
    cov_start: int,
    cov_end: int,
    bar_bounds: np.ndarray,
    max_results: Optional[int] = 4,
    required_touch_indices: frozenset[int] = frozenset(),
    seed_corridor_endpoints: bool = False,
    rank_actual_touches: bool = False,
) -> list[tuple[dict[str, float], tuple[int, ...]]]:
    """Find top-ranked Max-Touch feasible rails over candidate local extreme indices."""
    m = len(pivot_indices)
    if m < min_touches:
        return []
    p_arr = np.asarray(pivot_indices, dtype=float)
    p_ext = extremes[pivot_indices]
    p_bod = bodies[pivot_indices]
    p_lo = corridor_lo[pivot_indices]
    p_hi = corridor_hi[pivot_indices]

    discovered = {}
    for l_pos in range(m - 1):
        lx = pivot_indices[l_pos]
        for r_pos in range(l_pos + 1, m):
            rx = pivot_indices[r_pos]
            span = rx - lx
            if span < touch_gap_bars:
                continue
            sub_x = p_arr[l_pos : r_pos + 1]
            sub_lo = p_lo[l_pos : r_pos + 1]
            sub_hi = p_hi[l_pos : r_pos + 1]
            if seed_corridor_endpoints:
                probe_pairs = [
                    (float(p_lo[l_pos]), float(p_lo[r_pos])),
                    (float(p_hi[l_pos]), float(p_hi[r_pos])),
                    (float(p_lo[l_pos]), float(p_hi[r_pos])),
                    (float(p_hi[l_pos]), float(p_lo[r_pos])),
                ]
            else:
                probe_pairs = [
                    (float(p_ext[l_pos]), float(p_ext[r_pos])),
                    (float(p_bod[l_pos]), float(p_bod[r_pos])),
                    (float(p_ext[l_pos]), float(p_bod[r_pos])),
                    (float(p_bod[l_pos]), float(p_ext[r_pos])),
                ]
            for lv, rv in probe_pairs:
                if lv <= 0.0 or rv <= 0.0:
                    continue
                ratio = rv / lv
                if ratio < alpha_min - 1e-9 or ratio > alpha_max + 1e-9:
                    continue
                slope = (rv - lv) / float(span)
                intercept = lv - slope * float(lx)
                line_vals = slope * sub_x + intercept
                hits = ((line_vals >= sub_lo - 1e-9) & (line_vals <= sub_hi + 1e-9)).nonzero()[0]
                if len(hits) < min_touches:
                    continue
                if rank_actual_touches:
                    # Defer spacing and departure to the pair-aware selector.
                    # Removing close contacts here can discard a valid later pair.
                    sig = tuple(pivot_indices[l_pos + int(h_off)] for h_off in hits)
                else:
                    kept: list[int] = []
                    for h_off in hits:
                        px = pivot_indices[l_pos + int(h_off)]
                        if not kept or px - kept[-1] >= touch_gap_bars:
                            kept.append(px)
                    sig = tuple(kept)
                if len(sig) >= min_touches:
                    discovered[sig] = None

    ordered_sigs = sorted(
        discovered,
        key=lambda s: (-len(s), -(s[-1] - s[0]), -s[-1], s[0]),
    )
    if rank_actual_touches and max_results is not None:
        if required_touch_indices:
            ordered_sigs = [
                sig for sig in ordered_sigs if required_touch_indices.issubset(sig)
            ]
        ordered_sigs = ordered_sigs[:max_results]
    feasible_supersets: list[frozenset[int]] = []
    results: list[tuple[dict[str, float], tuple[int, ...]]] = []
    for sig in ordered_sigs:
        if not required_touch_indices.issubset(sig):
            continue
        sig_set = frozenset(sig)
        if not rank_actual_touches and any(sig_set < sup for sup in feasible_supersets):
            continue
        xs = list(sig)
        targets = [float(extremes[x]) for x in xs]
        lowers = [float(corridor_lo[x]) for x in xs]
        uppers = [float(corridor_hi[x]) for x in xs]
        tol_list = [float(tols[x]) for x in xs]
        line = _solve_rail_with_cutting_planes(
            xs,
            targets,
            lowers,
            uppers,
            tol_list,
            is_upper=is_upper,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
            tick_size=tick_size,
            cov_start=cov_start,
            cov_end=cov_end,
            bar_bounds=bar_bounds,
        )
        if line is None:
            continue
        if not rank_actual_touches:
            feasible_supersets.append(sig_set)
        if rank_actual_touches:
            actual_touches = tuple(
                idx for idx in pivot_indices
                if float(corridor_lo[idx]) - 1e-9
                <= float(_at(line, idx))
                <= float(corridor_hi[idx]) + 1e-9
            )
            if not required_touch_indices.issubset(actual_touches):
                continue
            if len(actual_touches) < int(min_touches):
                continue
            results.append((line, actual_touches))
        else:
            results.append((line, sig))
        if not rank_actual_touches and max_results is not None and len(results) >= max_results:
            break
    if rank_actual_touches:
        def _normalized_error(item):
            line, touches = item
            errors = []
            for idx in touches:
                tol = max(float(tols[idx]), 1e-12)
                errors.append(((float(_at(line, idx)) - float(extremes[idx])) / tol) ** 2)
            return (len(errors), float(np.mean(errors)) if errors else math.inf, touches)

        results.sort(key=lambda item: (-_normalized_error(item)[0], _normalized_error(item)[1], item[1]))
        if max_results is not None:
            results = results[:max_results]
    return results


def fit_converging_triangle(
    rally: PriorThrust,
    frozen_idx: int,
    body_top_arr: np.ndarray,
    body_bot_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    atr_arr: np.ndarray,
    date_strings: list[str],
    *,
    tick_size: float,
    min_bars: int = 10,
    max_bars: int = 60,
    min_touches: int = 2,
    touch_gap_bars: int = 4,
    min_departure_ratio: float = 0.35,
    max_upper_decline: float = 0.20,
    min_convergence: float = 0.50,
    max_convergence: float = 0.825,
    max_second_half_amp_ratio: float = 0.65,
    max_wick_pierce_atr: float = 0.50,
    require_high_anchor: bool = False,
    max_touch_ranked: bool = False,
    unified_flag: bool = False,
    right_confirmation_idx: Optional[int] = None,
) -> Optional[ConvergingTriangleTop]:
    """Fit dual-QP converging upper/lower rails over `[hi0_idx, frozen_idx]` after a Prior Rally."""
    hi0_idx = rally.hi0_idx
    wedge_bars = frozen_idx - hi0_idx
    if wedge_bars < int(min_bars) or wedge_bars > int(max_bars) or frozen_idx >= len(low_arr):
        return None

    win_highs = high_arr[hi0_idx : frozen_idx + 1]
    win_lows = low_arr[hi0_idx : frozen_idx + 1]
    win_bt = body_top_arr[hi0_idx : frozen_idx + 1]
    win_bb = body_bot_arr[hi0_idx : frozen_idx + 1]
    if not (
        np.all(np.isfinite(win_highs))
        and np.all(np.isfinite(win_lows))
        and np.all(np.isfinite(win_bt))
        and np.all(np.isfinite(win_bb))
    ):
        return None

    if unified_flag:
        pullback = float(np.min(win_lows[1:]))
        retrace = (rally.hi0_price - pullback) / rally.pole_height
        if not 0.12 - 1e-12 <= retrace <= 0.50 + 1e-12:
            return None

    # Second-half amplitude decay check over consolidation bars [hi0_idx + 1, frozen_idx].
    consol_ranges = win_highs[1:] - win_lows[1:]
    half_n = len(consol_ranges) // 2
    if half_n < 2:
        return None
    mean_amp_1 = float(np.mean(consol_ranges[:half_n]))
    mean_amp_2 = float(np.mean(consol_ranges[half_n:]))
    if not unified_flag and not (math.isfinite(mean_amp_1) and mean_amp_1 > 0.0 and math.isfinite(mean_amp_2)):
        return None
    second_half_amp_ratio = mean_amp_2 / mean_amp_1 if mean_amp_1 > 0.0 else 0.0
    if not unified_flag and second_half_amp_ratio > float(max_second_half_amp_ratio) + 1e-12:
        return None

    # Per-bar tolerances & wick-capped bounds up to frozen_idx.
    n_len = frozen_idx + 1
    min_buf = 2.0 * max(float(tick_size), 1e-6)
    atr_slice = atr_arr[:n_len]
    safe_atr = np.where(np.isfinite(atr_slice) & (atr_slice > 0.0), atr_slice, 0.0)
    tols = np.maximum(min_buf, 0.5 * safe_atr)
    wick_caps = np.maximum(min_buf, float(max_wick_pierce_atr) * safe_atr)
    bar_floor = np.maximum(body_top_arr[:n_len], high_arr[:n_len] - wick_caps)
    bar_ceil = np.minimum(body_bot_arr[:n_len], low_arr[:n_len] + wick_caps)
    if unified_flag and np.any(bar_floor[hi0_idx:n_len] > rally.hi0_price + 1e-9):
        # An anchored horizontal or descending upper rail can never cover this window.
        return None
    contact_floor = np.maximum(body_top_arr[:n_len], high_arr[:n_len] - tols)
    contact_ceil = np.minimum(body_bot_arr[:n_len], low_arr[:n_len] + tols)
    upper_corridor_hi = (
        high_arr[:n_len]
        if require_high_anchor
        else high_arr[:n_len] + tols
    )
    upper_corridor_lo = contact_floor if require_high_anchor else bar_floor
    lower_corridor_lo = (
        low_arr[:n_len]
        if require_high_anchor
        else np.maximum(1e-6, low_arr[:n_len] - tols)
    )
    lower_corridor_hi = contact_ceil if require_high_anchor else bar_ceil

    # Pivots require one completed right-hand bar; the original Prior Rally high is always an upper touch.
    pivot_end = frozen_idx if right_confirmation_idx is None else right_confirmation_idx
    upper_pivots = _confirmed_rail_pivots(
        hi0_idx + 1, pivot_end, high_arr, low_arr, is_upper=True, required_anchor=hi0_idx
    )
    lower_pivots = _confirmed_rail_pivots(
        hi0_idx + 1, pivot_end, high_arr, low_arr, is_upper=False
    )
    if unified_flag and len(lower_pivots) < min_touches:
        return None

    upper_cands = _enumerate_rail_touch_candidates(
        upper_pivots,
        high_arr,
        body_top_arr,
        upper_corridor_lo,
        upper_corridor_hi,
        tols,
        is_upper=True,
        min_touches=int(min_touches),
        touch_gap_bars=int(touch_gap_bars),
        alpha_min=max(1e-6, 1.0 - float(max_upper_decline)),
        alpha_max=1.0,
        tick_size=tick_size,
        cov_start=hi0_idx,
        cov_end=frozen_idx,
        bar_bounds=bar_floor,
        max_results=_MAX_TOUCH_RAIL_CANDIDATES if max_touch_ranked else 4,
        required_touch_indices=frozenset({hi0_idx}),
        seed_corridor_endpoints=require_high_anchor,
        rank_actual_touches=max_touch_ranked,
    )
    if not upper_cands:
        return None

    lower_cands = _enumerate_rail_touch_candidates(
        lower_pivots,
        low_arr,
        body_bot_arr,
        lower_corridor_lo,
        lower_corridor_hi,
        tols,
        is_upper=False,
        min_touches=int(min_touches),
        touch_gap_bars=int(touch_gap_bars),
        alpha_min=1e-6 if unified_flag else 1.0,
        alpha_max=max(1.0, float(np.max(win_highs)) / max(float(np.min(win_lows)), 1e-6))
        if unified_flag else 1.80,
        tick_size=tick_size,
        cov_start=hi0_idx + 1,
        cov_end=frozen_idx,
        bar_bounds=bar_ceil,
        max_results=_MAX_TOUCH_RAIL_CANDIDATES if max_touch_ranked else 4,
        seed_corridor_endpoints=require_high_anchor,
        rank_actual_touches=max_touch_ranked,
    )
    if not lower_cands and not unified_flag:
        return None

    best_ranked: Optional[tuple[tuple[float, float, float, float], ConvergingTriangleTop]] = None

    def _touch_error(line: dict[str, float], touches: tuple[int, ...], extremes: np.ndarray) -> float:
        errors = []
        for touch_idx in touches:
            tolerance = max(float(tols[touch_idx]), 1e-12)
            errors.append(((float(_at(line, touch_idx)) - float(extremes[touch_idx])) / tolerance) ** 2)
        return float(np.mean(errors)) if errors else math.inf

    for upper_line, upper_candidate_touches in upper_cands:
        k_u = float(upper_line["slope"])
        if k_u > 1e-12:
            continue
        k_u = min(k_u, 0.0)
        u_start = float(_at(upper_line, hi0_idx))
        u_end = float(_at(upper_line, frozen_idx))
        if u_start <= 0.0:
            continue
        upper_decline_pct = (u_start - u_end) / u_start
        if upper_decline_pct < -1e-12 or upper_decline_pct > float(max_upper_decline) + 1e-12:
            continue

        upper_ok, upper_pierce = check_dual_track_rail_coverage(
            body_top_arr,
            high_arr,
            atr_arr,
            float(upper_line["slope"]),
            float(upper_line["intercept"]),
            hi0_idx,
            frozen_idx,
            is_upper=True,
            tick_size=tick_size,
            max_wick_pierce_atr=max_wick_pierce_atr,
            wick_start_idx=hi0_idx,
        )
        if not upper_ok:
            continue

        paired_lowers = lower_cands
        if unified_flag and k_u < -1e-12:
            parallel_lowers = _parallel_lower_touch_candidates(
                k_u, upper_line["intercept"], lower_pivots, low_arr, body_bot_arr,
                lower_corridor_lo, lower_corridor_hi, tols, bar_ceil, high_arr,
                upper_candidate_touches, cov_start=hi0_idx + 1, cov_end=frozen_idx,
                min_touches=min_touches, upper_touch_gap_bars=touch_gap_bars,
                lower_touch_gap_bars=touch_gap_bars, min_departure_ratio=min_departure_ratio,
            )
            paired_lowers = [
                *lower_cands,
                *(({"slope": k_u, "intercept": intercept}, touches)
                  for intercept, touches, _ in parallel_lowers),
            ]
        for lower_line, lower_candidate_touches in paired_lowers:
            k_l = float(lower_line["slope"])
            if unified_flag:
                if k_l < k_u - 1e-12 or (abs(k_u) <= 1e-12 and abs(k_l) <= 1e-12):
                    continue
            elif k_l < 0.0 or k_u >= k_l:
                continue
            l_start = float(_at(lower_line, hi0_idx))
            l_end = float(_at(lower_line, frozen_idx))
            if l_start <= 0.0:
                continue
            gap_start = u_start - l_start
            gap_end = u_end - l_end
            if gap_start <= 0.0 or gap_end <= 0.0:
                continue
            if unified_flag and (gap_start > rally.pole_height * 0.35 + 1e-12
                                 or gap_end > gap_start + 1e-12):
                continue
            delta_gap = gap_start - gap_end
            lower_rise = l_end - l_start
            convergence_at_frozen = 1.0 - (gap_end / gap_start)
            if convergence_at_frozen > float(max_convergence) + 1e-12:
                continue

            lower_ok, lower_pierce = check_dual_track_rail_coverage(
                body_bot_arr,
                low_arr,
                atr_arr,
                float(lower_line["slope"]),
                float(lower_line["intercept"]),
                hi0_idx + 1,
                frozen_idx,
                is_upper=False,
                tick_size=tick_size,
                max_wick_pierce_atr=max_wick_pierce_atr,
                wick_start_idx=hi0_idx + 1,
            )
            if not lower_ok:
                continue

            if max_touch_ranked:
                u_touches = _best_independent_touch_sequence(
                    upper_candidate_touches, upper_line["slope"], upper_line["intercept"],
                    lower_line["slope"], lower_line["intercept"], high_arr, low_arr,
                    is_upper=True, min_departure_ratio=min_departure_ratio,
                    touch_gap_bars=touch_gap_bars,
                    required_first=hi0_idx,
                    per_touch_errors={
                        idx: ((float(_at(upper_line, idx)) - float(high_arr[idx]))
                              / max(float(tols[idx]), 1e-12)) ** 2
                        for idx in upper_candidate_touches
                    },
                )
                l_touches = _best_independent_touch_sequence(
                    lower_candidate_touches, upper_line["slope"], upper_line["intercept"],
                    lower_line["slope"], lower_line["intercept"], high_arr, low_arr,
                    is_upper=False, min_departure_ratio=min_departure_ratio,
                    touch_gap_bars=touch_gap_bars,
                    per_touch_errors={
                        idx: ((float(_at(lower_line, idx)) - float(low_arr[idx]))
                              / max(float(tols[idx]), 1e-12)) ** 2
                        for idx in lower_candidate_touches
                    },
                )
                if len(u_touches) < int(min_touches) or len(l_touches) < int(min_touches):
                    continue
            else:
                u_touches = upper_candidate_touches
                l_touches = lower_candidate_touches
                if not _rail_touches_have_departure(
                    u_touches, float(upper_line["slope"]), float(upper_line["intercept"]),
                    float(lower_line["slope"]), float(lower_line["intercept"]),
                    high_arr, low_arr, is_upper=True, min_departure_ratio=min_departure_ratio,
                    touch_gap_bars=touch_gap_bars,
                ):
                    continue
                if not _rail_touches_have_departure(
                    l_touches, float(upper_line["slope"]), float(upper_line["intercept"]),
                    float(lower_line["slope"]), float(lower_line["intercept"]),
                    high_arr, low_arr, is_upper=False, min_departure_ratio=min_departure_ratio,
                    touch_gap_bars=touch_gap_bars,
                ):
                    continue

            upper_touch_error = _touch_error(upper_line, u_touches, high_arr)
            lower_touch_error = _touch_error(lower_line, l_touches, low_arr)
            candidate = ConvergingTriangleTop(
                start_idx=int(hi0_idx),
                start_date=date_strings[hi0_idx],
                frozen_idx=int(frozen_idx),
                frozen_date=date_strings[frozen_idx],
                wedge_bars=int(wedge_bars),
                upper_slope=float(upper_line["slope"]),
                upper_intercept=float(upper_line["intercept"]),
                lower_slope=float(lower_line["slope"]),
                lower_intercept=float(lower_line["intercept"]),
                base_width=float(gap_start),
                gap_at_frozen=float(gap_end),
                convergence_at_frozen=float(convergence_at_frozen),
                upper_decline_pct=float(upper_decline_pct),
                lower_rise_pct=float((l_end - l_start) / l_start),
                lower_rise_share=float(lower_rise / delta_gap) if delta_gap > 0 else 0.0,
                second_half_amp_ratio=float(second_half_amp_ratio),
                max_wick_pierce_atr=float(max(upper_pierce, lower_pierce)),
                upper_touches=tuple(int(x) for x in u_touches),
                lower_touches=tuple(int(x) for x in l_touches),
                invalidation_low=float(np.min(win_lows[1:])),
                upper_touch_error=upper_touch_error,
                lower_touch_error=lower_touch_error,
            )
            if not max_touch_ranked:
                return candidate
            rank = (
                -float(len(u_touches)),
                upper_touch_error,
                -float(len(l_touches)),
                lower_touch_error,
            )
            if best_ranked is None or rank < best_ranked[0]:
                best_ranked = (rank, candidate)
    return best_ranked[1] if best_ranked is not None else None


def _triangle_rank_on_window(
    tri: ConvergingTriangleTop,
    rally: PriorThrust,
    frozen_idx: int,
    body_top_arr: np.ndarray,
    body_bot_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    atr_arr: np.ndarray,
    *,
    tick_size: float,
    min_bars: int,
    max_bars: int,
    touch_gap_bars: int,
    min_departure_ratio: float,
    max_upper_decline: float,
    max_convergence: float,
    max_second_half_amp_ratio: float,
    max_wick_pierce_atr: float,
) -> Optional[tuple[float, float, float, float]]:
    """Re-evaluate an existing wedge against today's same completed-bar window."""
    start_idx = int(rally.hi0_idx)
    end_idx = int(frozen_idx)
    wedge_bars = end_idx - start_idx
    if wedge_bars < min_bars or wedge_bars > max_bars or end_idx >= len(low_arr):
        return None
    win_high = high_arr[start_idx : end_idx + 1]
    win_low = low_arr[start_idx : end_idx + 1]
    if not (np.all(np.isfinite(win_high)) and np.all(np.isfinite(win_low))):
        return None
    ranges = win_high[1:] - win_low[1:]
    half_n = len(ranges) // 2
    if half_n < 2:
        return None
    mean_first = float(np.mean(ranges[:half_n]))
    mean_second = float(np.mean(ranges[half_n:]))
    if mean_first <= 0.0 or mean_second / mean_first > max_second_half_amp_ratio + 1e-12:
        return None

    min_buf = 2.0 * max(float(tick_size), 1e-6)
    upper_start = tri.upper_slope * start_idx + tri.upper_intercept
    upper_end = tri.upper_slope * end_idx + tri.upper_intercept
    lower_start = tri.lower_slope * start_idx + tri.lower_intercept
    lower_end = tri.lower_slope * end_idx + tri.lower_intercept
    if upper_start <= 0.0 or lower_start <= 0.0 or upper_start <= lower_start or upper_end <= lower_end:
        return None
    upper_decline = (upper_start - upper_end) / upper_start
    if tri.upper_slope > 1e-12 or upper_decline > max_upper_decline + 1e-12:
        return None
    if tri.lower_slope < 0.0 or tri.upper_slope >= tri.lower_slope:
        return None
    gap_start = upper_start - lower_start
    gap_end = upper_end - lower_end
    if gap_start <= 0.0 or gap_end <= 0.0:
        return None
    if 1.0 - gap_end / gap_start > max_convergence + 1e-12:
        return None

    upper_ok, _ = check_dual_track_rail_coverage(
        body_top_arr, high_arr, atr_arr, tri.upper_slope, tri.upper_intercept,
        start_idx, end_idx, is_upper=True, tick_size=tick_size,
        max_wick_pierce_atr=max_wick_pierce_atr, wick_start_idx=start_idx,
    )
    lower_ok, _ = check_dual_track_rail_coverage(
        body_bot_arr, low_arr, atr_arr, tri.lower_slope, tri.lower_intercept,
        start_idx + 1, end_idx, is_upper=False, tick_size=tick_size,
        max_wick_pierce_atr=max_wick_pierce_atr, wick_start_idx=start_idx + 1,
    )
    if not upper_ok or not lower_ok:
        return None
    upper_pivots = _confirmed_rail_pivots(
        start_idx + 1, end_idx, high_arr, low_arr, is_upper=True, required_anchor=start_idx
    )
    lower_pivots = _confirmed_rail_pivots(
        start_idx + 1, end_idx, high_arr, low_arr, is_upper=False
    )
    upper_hits = _score_fixed_rail_touches(
        tri.upper_slope, tri.upper_intercept, upper_pivots, body_top_arr, high_arr, atr_arr,
        is_upper=True, tick_size=tick_size,
    )
    lower_hits = _score_fixed_rail_touches(
        tri.lower_slope, tri.lower_intercept, lower_pivots, body_bot_arr, low_arr, atr_arr,
        is_upper=False, tick_size=tick_size,
    )
    upper_touches = _best_independent_touch_sequence(
        upper_hits, tri.upper_slope, tri.upper_intercept, tri.lower_slope,
        tri.lower_intercept, high_arr, low_arr, is_upper=True,
        min_departure_ratio=min_departure_ratio, touch_gap_bars=touch_gap_bars,
        required_first=start_idx,
        per_touch_errors=_rail_touch_errors_by_index(
            tri.upper_slope, tri.upper_intercept, upper_hits, high_arr, atr_arr, tick_size
        ),
    )
    lower_touches = _best_independent_touch_sequence(
        lower_hits, tri.upper_slope, tri.upper_intercept, tri.lower_slope,
        tri.lower_intercept, high_arr, low_arr, is_upper=False,
        min_departure_ratio=min_departure_ratio, touch_gap_bars=touch_gap_bars,
        per_touch_errors=_rail_touch_errors_by_index(
            tri.lower_slope, tri.lower_intercept, lower_hits, low_arr, atr_arr, tick_size
        ),
    )
    if len(upper_touches) < 2 or len(lower_touches) < 2:
        return None
    upper_error = _rail_touch_error(
        tri.upper_slope, tri.upper_intercept, upper_touches, high_arr, atr_arr, tick_size
    )
    lower_error = _rail_touch_error(
        tri.lower_slope, tri.lower_intercept, lower_touches, low_arr, atr_arr, tick_size
    )
    return (-float(len(upper_touches)), upper_error, -float(len(lower_touches)), lower_error)


class PolePatternTracker:
    """Causal tracker for Bull Flag V2 (and future Prior-Rally Pole patterns)."""

    def __init__(
        self,
        code: str,
        kind: str,
        timeframe: str,
        tick_size: float,
        config,
        recognition_context: Optional[dict] = None,
        prior_price_context: Optional[dict] = None,
    ):
        self.code = str(code)
        self.kind = str(kind)
        self.timeframe = str(timeframe)
        self.tick_size = max(float(tick_size), 1e-6)
        self.config = config
        self.recognition_context = deepcopy(recognition_context or {})
        self.prior_price_context = prior_price_context or {}

        self.unified_bull_flag = bool(getattr(config, "unified_bull_flag", False))
        self.flag_stop_reentry = bool(getattr(config, "flag_stop_reentry", False))
        self.flag_pole_accounts = None
        self.bull_flag_v2_mode = bool(getattr(config, "bull_flag_v2_mode", False))
        self.pole_min_bars = int(getattr(config, "bull_flag_v2_pole_min_bars", 4))
        self.pole_max_bars = int(getattr(config, "bull_flag_v2_pole_max_bars", 25))
        self.pole_min_er = float(getattr(config, "bull_flag_v2_pole_min_er", 0.45))
        self.pole_min_gain_pct = float(getattr(config, "bull_flag_v2_pole_min_gain_pct", 0.08))
        self.pole_min_gain_atr = float(getattr(config, "bull_flag_v2_pole_min_gain_atr", 4.0))
        self.flag_min_bars = int(getattr(config, "bull_flag_v2_flag_min_bars", 5))
        self.flag_max_bars = int(getattr(config, "bull_flag_v2_flag_max_bars", 20))
        self.min_retrace = float(getattr(config, "bull_flag_v2_min_retrace", 0.12))
        self.max_retrace = float(getattr(config, "bull_flag_v2_max_retrace", 0.50))
        self.max_channel_width_ratio = float(getattr(config, "bull_flag_v2_max_channel_width_ratio", 0.35))
        self.max_wick_pierce_atr = float(getattr(config, "bull_flag_v2_max_wick_pierce_atr", 0.50))
        self.flag_max_touch_fit = bool(getattr(config, "bull_flag_max_touch_fit", False))
        self.flag_lower_touch_gap_bars = int(getattr(config, "bull_flag_lower_touch_gap_bars", 4))
        self.flag_refit_before_attempt = bool(getattr(config, "bull_flag_refit_before_attempt", False))

        self.triangle_top_mode = bool(getattr(config, "triangle_top_mode", False))
        self.tri_rally_min_bars = int(getattr(config, "triangle_top_rally_min_bars", 10))
        self.tri_rally_max_bars = int(getattr(config, "triangle_top_rally_max_bars", 60))
        self.tri_rally_min_er = float(getattr(config, "triangle_top_rally_min_er", 0.35))
        self.tri_rally_min_gain_pct = float(getattr(config, "triangle_top_rally_min_gain_pct", 0.12))
        self.tri_rally_min_gain_atr = float(getattr(config, "triangle_top_rally_min_gain_atr", 4.5))
        self.tri_min_bars = int(getattr(config, "triangle_top_min_bars", 10))
        self.tri_max_bars = int(getattr(config, "triangle_top_max_bars", 60))
        self.tri_min_touches = int(getattr(config, "triangle_top_min_touches", 2))
        self.tri_touch_gap_bars = int(getattr(config, "triangle_top_touch_gap_bars", 4))
        self.tri_min_departure_ratio = float(getattr(config, "triangle_top_min_departure_ratio", 0.35))
        self.tri_max_upper_decline = float(getattr(config, "triangle_top_max_upper_decline", 0.20))
        self.tri_min_convergence = float(getattr(config, "triangle_top_min_convergence", 0.50))
        self.tri_max_convergence = float(getattr(config, "triangle_top_max_convergence", 0.825))
        self.tri_max_second_half_amp_ratio = float(getattr(config, "triangle_top_max_second_half_amp_ratio", 0.65))
        self.tri_max_wick_pierce_atr = float(getattr(config, "triangle_top_max_wick_pierce_atr", 0.50))
        self.tri_max_touch_fit = bool(getattr(config, "triangle_top_max_touch_fit", False))

        self.close_abs_diff_prefix: list[float] = []
        self.body_top_values: list[float] = []
        self.body_bot_values: list[float] = []
        self.prefix_min_low: list[float] = []
        self.prefix_max_high: list[float] = []
        self._last_close: Optional[float] = None
        self._synced_through: int = -1

        # Active peak candidates keyed by hi0_idx:
        # {"hi0_idx": int, "hi0_price": float, "pole": Optional[PriorThrust],
        #  "pole_checked": bool, "channel": Optional[FlagChannel]}
        self.active_peaks: dict[int, dict] = {}
        self.consumed_peak_indices: set[int] = set()
        self.consumed_flag_phases: list[dict] = []
        self._consumed_by_bin: dict[int, list[dict]] = defaultdict(list)

        self.active_triangle_peaks: dict[int, dict] = {}
        self.consumed_triangle_peaks: set[int] = set()
        self.consumed_triangle_phases: list[dict] = []
        self._consumed_triangle_by_bin: dict[int, list[dict]] = defaultdict(list)

        self.confirmed_patterns: list[Pattern] = []
        self.confirmed_triangle_patterns: list[Pattern] = []
        self.invalidated_patterns: list[Pattern] = []

    def on_bar(self, index: int, open_p: float, high_p: float, low_p: float, close_p: float):
        """Incrementally update O(1) prefix difference sum, candle bodies, and causal price bounds."""
        idx = int(index)
        if idx <= self._synced_through:
            return
        o_val = float(open_p)
        h_val = float(high_p)
        l_val = float(low_p)
        c_val = float(close_p)
        if idx == 0:
            self.close_abs_diff_prefix.append(0.0)
            self.prefix_min_low.append(l_val if math.isfinite(l_val) else math.inf)
            self.prefix_max_high.append(h_val if math.isfinite(h_val) else -math.inf)
        else:
            prev_c = self._last_close
            diff = abs(c_val - prev_c) if (prev_c is not None and math.isfinite(c_val) and math.isfinite(prev_c)) else 0.0
            self.close_abs_diff_prefix.append(self.close_abs_diff_prefix[-1] + diff)
            prev_min = self.prefix_min_low[-1]
            prev_max = self.prefix_max_high[-1]
            self.prefix_min_low.append(min(prev_min, l_val) if math.isfinite(l_val) else prev_min)
            self.prefix_max_high.append(max(prev_max, h_val) if math.isfinite(h_val) else prev_max)
        if math.isfinite(o_val) and math.isfinite(c_val):
            self.body_top_values.append(max(o_val, c_val))
            self.body_bot_values.append(min(o_val, c_val))
        else:
            self.body_top_values.append(c_val)
            self.body_bot_values.append(c_val)
        self._last_close = c_val if math.isfinite(c_val) else self._last_close
        self._synced_through = idx

    def _ensure_synced(self, session, current_index: int):
        if self._synced_through >= current_index:
            return
        for idx in range(self._synced_through + 1, current_index + 1):
            self.on_bar(
                idx,
                session.open_values[idx],
                session.high_values[idx],
                session.low_values[idx],
                session.close_values[idx],
            )

    def _boundary_bin(self, val: float) -> int:
        return int(math.floor(float(val) / max(self.tick_size, 1e-6)))

    def _is_flag_phase_consumed(self, upper_line: dict, hi0_idx: int, frozen_idx: int,
                                *, ignore_same_pole=False) -> bool:
        mid_idx = 0.5 * (hi0_idx + frozen_idx)
        mid_val = _at(upper_line, mid_idx)
        b = self._boundary_bin(mid_val)
        for db in (-2, -1, 0, 1, 2):
            for phase in self._consumed_by_bin.get(b + db, ()):
                tol = float(phase["tolerance"])
                p_line = phase["line"]
                p_hi0 = int(phase["hi0_idx"])
                if ignore_same_pole and p_hi0 == hi0_idx:
                    continue
                p_end = int(phase["frozen_idx"])
                cmp_left = max(hi0_idx, p_hi0)
                cmp_right = min(frozen_idx, p_end)
                if cmp_right < cmp_left:
                    continue
                if (
                    abs(_at(upper_line, cmp_left) - _at(p_line, cmp_left)) <= tol
                    and abs(_at(upper_line, cmp_right) - _at(p_line, cmp_right)) <= tol
                ):
                    return True
        return False

    def _remember_consumed_flag_phase(
        self, upper_line: dict, hi0_idx: int, frozen_idx: int, atr_val: float, reason: str
    ):
        tol = max(2.0 * self.tick_size, 0.5 * max(float(atr_val), 0.0))
        mid_val = _at(upper_line, 0.5 * (hi0_idx + frozen_idx))
        phase = {
            "line": dict(upper_line),
            "hi0_idx": int(hi0_idx),
            "frozen_idx": int(frozen_idx),
            "tolerance": float(tol),
            "reason": str(reason),
        }
        self.consumed_flag_phases.append(phase)
        self._consumed_by_bin[self._boundary_bin(mid_val)].append(phase)

    def _is_triangle_phase_consumed(self, upper_line: dict, hi0_idx: int, frozen_idx: int) -> bool:
        mid_idx = 0.5 * (hi0_idx + frozen_idx)
        mid_val = _at(upper_line, mid_idx)
        b = self._boundary_bin(mid_val)
        for db in (-2, -1, 0, 1, 2):
            for phase in self._consumed_triangle_by_bin.get(b + db, ()):
                tol = float(phase["tolerance"])
                p_line = phase["line"]
                p_hi0 = int(phase["hi0_idx"])
                p_end = int(phase["frozen_idx"])
                cmp_left = max(hi0_idx, p_hi0)
                cmp_right = min(frozen_idx, p_end)
                if cmp_right < cmp_left:
                    continue
                if (
                    abs(_at(upper_line, cmp_left) - _at(p_line, cmp_left)) <= tol
                    and abs(_at(upper_line, cmp_right) - _at(p_line, cmp_right)) <= tol
                ):
                    return True
        return False

    def _remember_consumed_triangle_phase(
        self, upper_line: dict, hi0_idx: int, frozen_idx: int, atr_val: float, reason: str
    ):
        tol = max(2.0 * self.tick_size, 0.5 * max(float(atr_val), 0.0))
        mid_val = _at(upper_line, 0.5 * (hi0_idx + frozen_idx))
        phase = {
            "line": dict(upper_line),
            "hi0_idx": int(hi0_idx),
            "frozen_idx": int(frozen_idx),
            "tolerance": float(tol),
            "reason": str(reason),
        }
        self.consumed_triangle_phases.append(phase)
        self._consumed_triangle_by_bin[self._boundary_bin(mid_val)].append(phase)

    def _build_triangle_pattern(
        self,
        session,
        rally: PriorThrust,
        tri: ConvergingTriangleTop,
        *,
        state: str,
        confirmed_idx: Optional[int] = None,
        breakout_close: Optional[float] = None,
        required_close: Optional[float] = None,
        prior_atr: Optional[float] = None,
        upper_at_confirm: Optional[float] = None,
        convergence_at_confirm: Optional[float] = None,
        attempt_events: Optional[list[dict]] = None,
    ) -> Pattern:
        offset = int(session.coordinate_offset)
        u_slope = float(tri.upper_slope)
        u_intercept_global = float(tri.upper_intercept - u_slope * offset)
        l_slope = float(tri.lower_slope)
        l_intercept_global = float(tri.lower_intercept - l_slope * offset)
        upper_line = {"slope": u_slope, "intercept": u_intercept_global}
        lower_line = {"slope": l_slope, "intercept": l_intercept_global}

        pivot_entries: list[tuple[int, str, float, str]] = []
        for idx in tri.upper_touches:
            pivot_entries.append((int(idx), session.date_strings[idx], float(session.high_values[idx]), "high"))
        for idx in tri.lower_touches:
            pivot_entries.append((int(idx), session.date_strings[idx], float(session.low_values[idx]), "low"))
        pivot_entries.sort(key=lambda item: (item[0], 0 if item[3] == "high" else 1))

        key_points = {}
        for n, (p_idx, p_date, p_price, p_kind) in enumerate(pivot_entries, 1):
            key_points[f"pivot_{n}_index"] = int(p_idx + offset)
            key_points[f"pivot_{n}_date"] = str(p_date)
            key_points[f"pivot_{n}"] = float(p_price)
            key_points[f"pivot_{n}_kind"] = str(p_kind)
        key_points["first_trough_index"] = int(rally.lo0_idx + offset)
        key_points["latest_anchor_index"] = int(tri.frozen_idx + offset)
        key_points["pivot_scale"] = "triangle_top_v8"

        anchors = [
            {"date": p_date, "price": float(p_price), "kind": p_kind}
            for _, p_date, p_price, p_kind in pivot_entries
        ]
        geometry = {
            "version": "max_touch_v1" if self.tri_max_touch_fit else "v8",
            "known_at": tri.frozen_date,
            "rally_lo0_index": int(rally.lo0_idx + offset),
            "rally_lo0_date": rally.lo0_date,
            "rally_hi0_index": int(rally.hi0_idx + offset),
            "rally_hi0_date": rally.hi0_date,
            "rally_bars": int(rally.pole_bars),
            "rally_gain_pct": float(rally.gain_pct),
            "rally_er": float(rally.er),
            "prior_position_ratio": rally.prior_position_ratio,
            "wedge_bars": int(tri.wedge_bars),
            "base_width": float(tri.base_width),
            "gap_at_frozen": float(tri.gap_at_frozen),
            "convergence_at_frozen": float(tri.convergence_at_frozen),
            "upper_rail": upper_line,
            "lower_rail": lower_line,
            "upper_touches": [int(x + offset) for x in tri.upper_touches],
            "lower_touches": [int(x + offset) for x in tri.lower_touches],
            "upper_decline_pct": float(tri.upper_decline_pct),
            "lower_rise_pct": float(tri.lower_rise_pct),
            "lower_rise_share": float(tri.lower_rise_share),
            "second_half_amp_ratio": float(tri.second_half_amp_ratio),
            "max_wick_pierce_atr": float(tri.max_wick_pierce_atr),
            "anchors": anchors,
        }
        if self.tri_max_touch_fit:
            geometry["rail_touch_errors"] = {
                "upper_normalized_mse": float(tri.upper_touch_error),
                "lower_normalized_mse": float(tri.lower_touch_error),
            }
            geometry["rail_search"] = {
                "strategy": "confirmed_pivot_pair_endpoint_probes_with_qp_refinement",
                "seed_probes_per_pivot_pair": 4,
                "candidate_signature_limit_per_rail": _MAX_TOUCH_RAIL_CANDIDATES,
                "maximum_candidate_pairs": (_MAX_TOUCH_RAIL_CANDIDATES ** 2
                                            * (2 if self.unified_bull_flag else 1)),
                "coverage_cut_round_limit": 6,
                "global_optimum_guaranteed": False,
                "known_limit": "Endpoint probes and bounded signatures can miss feasible rails.",
                "anchor_index": int(rally.hi0_idx + offset),
            }

        pattern_id = f"{self.code}-{self.timeframe}-triangle_top-{rally.lo0_date}-{rally.hi0_date}-{tri.frozen_date}"
        data_version = session.provenance.get("data_version", "unknown")
        engine_version = self.recognition_context.get("engine_version", "caisen-pole-patterns-v2")

        if state == "forming":
            final_attempt_kind = (attempt_events or [{}])[-1].get("kind")
            attempt_state = {"attempt_started": "waiting", "attempt_cancelled": "cancelled",
                             "attempt_expired": "expired", "confirmed": "confirmed"}.get(
                                 final_attempt_kind, "none")
            evidence = [
                {"code": "triangle_geometry", "value": geometry},
                {"code": "triangle_breakout_attempt", "value": {
                    "state": attempt_state,
                    "events": deepcopy(attempt_events or []),
                }},
                {"code": "recognition_context", "value": deepcopy(self.recognition_context)},
            ]
            return Pattern(
                pattern_id=pattern_id,
                code=self.code,
                kind=self.kind,
                timeframe=self.timeframe,
                pattern_type="triangle_top",
                direction="bullish",
                state="forming",
                formed_at=tri.start_date,
                confirmed_at=None,
                key_points=key_points,
                neckline=upper_line,
                invalidation=float(tri.invalidation_low),
                targets=[],
                evidence=evidence,
                data_version=data_version,
                last_observed_date=tri.frozen_date,
                rule_version=engine_version,
                source_rule_version=SOURCE_RULE_VERSION,
            )

        confirm_idx = int(confirmed_idx)
        confirm_date = session.date_strings[confirm_idx]
        close_val = float(breakout_close)
        measured_target = float(close_val + tri.base_width)
        targets = [measured_target]
        evidence = [
            {"code": "triangle_geometry", "value": geometry},
            {
                "code": "neckline_breakout",
                "value": {
                    "date": confirm_date,
                    "close": close_val,
                    "frozen_neckline": float(upper_at_confirm),
                    "frozen_boundary": float(upper_at_confirm),
                    "required_close": float(required_close),
                    "atr14_previous": float(prior_atr),
                    "convergence_ratio": float(convergence_at_confirm),
                    "base_width": float(tri.base_width),
                    "prior_position_ratio": rally.prior_position_ratio,
                    "attempt_events": deepcopy(attempt_events or []),
                },
            },
            {
                "code": "targets",
                "value": {
                    "prices": targets,
                    "available": True,
                    "formula": "breakout_close_plus_base_width",
                    "base_width": float(tri.base_width),
                },
            },
            {"code": "recognition_context", "value": deepcopy(self.recognition_context)},
        ]
        return Pattern(
            pattern_id=pattern_id,
            code=self.code,
            kind=self.kind,
            timeframe=self.timeframe,
            pattern_type="triangle_top",
            direction="bullish",
            state="confirmed",
            formed_at=tri.start_date,
            confirmed_at=confirm_idx + offset,
            key_points=key_points,
            neckline=upper_line,
            invalidation=float(tri.invalidation_low),
            targets=targets,
            evidence=evidence,
            data_version=data_version,
            confirmation_date=confirm_date,
            last_observed_date=confirm_date,
            rule_version=engine_version,
            source_rule_version=SOURCE_RULE_VERSION,
        )

    def _build_flag_pattern(
        self,
        session,
        pole: PriorThrust,
        channel: FlagChannel,
        *,
        state: str,
        confirmed_idx: Optional[int] = None,
        breakout_close: Optional[float] = None,
        required_close: Optional[float] = None,
        prior_atr: Optional[float] = None,
        upper_at_confirm: Optional[float] = None,
        confirmation_attempt=None,
    ) -> Pattern:
        offset = int(session.coordinate_offset)
        slope = float(channel.slope)
        upper_intercept_global = float(channel.upper_intercept - slope * offset)
        lower_slope = slope if channel.lower_slope is None else channel.lower_slope
        lower_intercept_global = float(channel.lower_intercept - lower_slope * offset)
        upper_line = {"slope": slope, "intercept": upper_intercept_global}
        lower_line = {"slope": lower_slope, "intercept": lower_intercept_global}

        anchors = [
            {"date": pole.lo0_date, "price": float(pole.lo0_price), "kind": "low"},
            {"date": pole.hi0_date, "price": float(pole.hi0_price), "kind": "high"},
            {"date": channel.pullback_low_date, "price": float(channel.pullback_low), "kind": "low"},
        ]
        if channel.frozen_idx != channel.pullback_low_idx:
            anchors.append(
                {
                    "date": channel.frozen_date,
                    "price": float(session.close_values[channel.frozen_idx]),
                    "kind": "high",
                }
            )

        key_points = {}
        pivot_entries = [
            (pole.lo0_idx, pole.lo0_date, pole.lo0_price, "low"),
            (pole.hi0_idx, pole.hi0_date, pole.hi0_price, "high"),
            (channel.pullback_low_idx, channel.pullback_low_date, channel.pullback_low, "low"),
        ]
        if channel.frozen_idx != channel.pullback_low_idx:
            pivot_entries.append(
                (
                    channel.frozen_idx,
                    channel.frozen_date,
                    float(session.close_values[channel.frozen_idx]),
                    "high",
                )
            )
        for n, (p_idx, p_date, p_price, p_kind) in enumerate(pivot_entries, 1):
            key_points[f"pivot_{n}_index"] = int(p_idx + offset)
            key_points[f"pivot_{n}_date"] = str(p_date)
            key_points[f"pivot_{n}"] = float(p_price)
            key_points[f"pivot_{n}_kind"] = str(p_kind)
        key_points["first_trough_index"] = int(pole.lo0_idx + offset)
        key_points["latest_anchor_index"] = int(channel.frozen_idx + offset)
        key_points["pivot_scale"] = "flag_v2"
        key_points["pullback_low"] = float(channel.pullback_low)

        geometry = {
            "version": ("unified_v1" if self.unified_bull_flag else
                        "max_touch_v1" if self.flag_max_touch_fit else "v2"),
            "impulse": float(pole.pole_height),
            "correction_ratio": float(channel.retrace_ratio),
            "known_at": channel.frozen_date,
            "pole_lo0_index": int(pole.lo0_idx + offset),
            "pole_lo0_date": pole.lo0_date,
            "pole_hi0_index": int(pole.hi0_idx + offset),
            "pole_hi0_date": pole.hi0_date,
            "pole_bars": int(pole.pole_bars),
            "pole_gain_pct": float(pole.gain_pct),
            "pole_er": float(pole.er),
            "flag_bars": int(channel.flag_bars),
            "pullback_low": float(channel.pullback_low),
            "pullback_low_index": int(channel.pullback_low_idx + offset),
            "pullback_low_date": channel.pullback_low_date,
            "channel_slope": slope,
            "channel_upper_intercept": upper_intercept_global,
            "channel_lower_intercept": lower_intercept_global,
            "channel_width": float(channel.width),
            "channel_width_ratio": float(channel.width_ratio),
            "max_wick_pierce_atr": float(channel.max_wick_pierce_atr),
            "prior_position_ratio": pole.prior_position_ratio,
            "lower_rail": lower_line,
            "anchors": anchors,
        }
        if self.flag_max_touch_fit or self.unified_bull_flag:
            geometry["rail_touch_fit"] = {
                "upper_touches": [int(x + offset) for x in channel.upper_touches],
                "lower_touches": [int(x + offset) for x in channel.lower_touches],
                "upper_normalized_mse": float(channel.upper_touch_error),
                "lower_normalized_mse": float(channel.lower_touch_error),
                "parallel": abs(lower_slope - slope) <= 1e-12,
                "refit_before_attempt": self.unified_bull_flag or self.flag_refit_before_attempt,
            }
            geometry["rail_search"] = {
                "strategy": "fixed_anchor_pair_endpoint_probes_plus_departure_breakpoint_search",
                "seed_probes_per_pivot_pair": 4,
                "candidate_signature_limit_per_rail": _MAX_TOUCH_RAIL_CANDIDATES,
                "maximum_candidate_pairs": _MAX_TOUCH_RAIL_CANDIDATES ** 2,
                "coverage_cut_round_limit": 6,
                "global_optimum_guaranteed": False,
                "known_limit": "Endpoint probes and bounded signatures can miss feasible rails.",
                "anchor_index": int(pole.hi0_idx + offset),
            }

        pattern_id = f"{self.code}-{self.timeframe}-bull_flag-{pole.lo0_date}-{pole.hi0_date}-{channel.frozen_date}"
        data_version = session.provenance.get("data_version", "unknown")
        engine_version = self.recognition_context.get("engine_version", "caisen-pole-patterns-v2")

        if state == "forming":
            evidence = [
                {"code": "flag_geometry", "value": geometry},
                {
                    "code": "flag_lifecycle",
                    "value": {
                        "state": "forming",
                        "known_at": channel.frozen_date,
                        "anchors": anchors,
                        "events": [],
                    },
                },
                {"code": "recognition_context", "value": deepcopy(self.recognition_context)},
            ]
            return Pattern(
                pattern_id=pattern_id,
                code=self.code,
                kind=self.kind,
                timeframe=self.timeframe,
                pattern_type="bull_flag",
                direction="bullish",
                state="forming",
                formed_at=pole.lo0_date,
                confirmed_at=None,
                key_points=key_points,
                neckline=upper_line,
                invalidation=float(channel.pullback_low),
                targets=[],
                evidence=evidence,
                data_version=data_version,
                last_observed_date=channel.frozen_date,
                rule_version=engine_version,
                source_rule_version=SOURCE_RULE_VERSION,
            )

        confirm_idx = int(confirmed_idx)
        confirm_date = session.date_strings[confirm_idx]
        close_val = float(breakout_close)
        prior_high_cleared = close_val > float(pole.hi0_price)
        unlocked = prior_high_cleared
        pullback_low = float(channel.pullback_low)
        invalidation = pullback_low
        if self.unified_bull_flag:
            pullback_low = min(session.low_values[pole.hi0_idx + 1 : confirm_idx])
            invalidation = float(upper_at_confirm) - max(2 * self.tick_size, 0.5 * float(prior_atr))
        first_target = pullback_low + pole.pole_height if unlocked else None
        targets = [first_target] if first_target is not None else []
        evidence = [
            {"code": "flag_geometry", "value": geometry},
            {
                "code": "flag_breakout",
                "value": {
                    "date": confirm_date,
                    "close": close_val,
                    "frozen_boundary": float(upper_at_confirm),
                    "required_close": float(required_close),
                    "atr14_previous": float(prior_atr),
                    "prior_high": float(pole.hi0_price),
                    "impulse_size": float(pole.pole_height),
                    "pullback_low": pullback_low,
                    "measured_target_locked": not unlocked,
                    "flag_breakout_stage": "prior_high_cleared" if prior_high_cleared else "channel_breakout",
                    "target": first_target,
                    "target_unlocked_date": confirm_date if unlocked else None,
                    "prior_position_ratio": pole.prior_position_ratio,
                    "attempt_started_at": (confirmation_attempt.start_date
                                           if confirmation_attempt is not None else confirm_date),
                    "confirmation_index": int(confirm_idx + offset),
                    "boundary_version_id": (confirmation_attempt.candidate_id
                                             if confirmation_attempt is not None else pattern_id),
                },
            },
            {
                "code": "flag_lifecycle",
                "value": {
                    "state": "confirmed",
                    "known_at": channel.frozen_date,
                    "entry_eligible_at_confirmation": True,
                    "entry_eligibility_at_confirmation_status": "known",
                    "confirmation_selected_at": confirm_date,
                    "target": first_target,
                    "anchors": anchors,
                    "events": ([dict(event, index=int(event["index"] + offset))
                                for event in confirmation_attempt.events]
                               if confirmation_attempt is not None else [
                                   {"date": confirm_date, "kind": "confirmed",
                                    "boundary": float(upper_at_confirm)}
                               ]),
                },
            },
            {"code": "recognition_context", "value": deepcopy(self.recognition_context)},
        ]
        if self.unified_bull_flag:
            evidence[1]["value"]["structure_exit_price"] = invalidation
            if not unlocked:
                confirmation_low = min(pullback_low, float(session.low_values[confirm_idx]))
                evidence[1]["value"].update({"pullback_low": confirmation_low,
                                              "pullback_low_at_confirmation": confirmation_low})
        return Pattern(
            pattern_id=pattern_id,
            code=self.code,
            kind=self.kind,
            timeframe=self.timeframe,
            pattern_type="bull_flag",
            direction="bullish",
            state="confirmed",
            formed_at=pole.lo0_date,
            confirmed_at=confirm_idx + offset,
            key_points=key_points,
            neckline=upper_line,
            invalidation=invalidation,
            targets=targets,
            evidence=evidence,
            data_version=data_version,
            confirmation_date=confirm_date,
            last_observed_date=confirm_date,
            rule_version=engine_version,
            source_rule_version=SOURCE_RULE_VERSION,
        )

    def _fit_unified_flag(self, pole, index, body_top, body_bottom, highs, lows, atr, dates,
                          *, use_last_bar_as_right_confirmation=False):
        start = pole.hi0_idx
        end = index - int(use_last_bar_as_right_confirmation)
        window = slice(start, index + 1)
        local_pole = replace(pole, hi0_idx=0)
        fit = fit_converging_triangle(
            local_pole, end - start, body_top[window], body_bottom[window],
            highs[window], lows[window], atr[window], dates[window],
            tick_size=self.tick_size, min_bars=self.flag_min_bars, max_bars=self.flag_max_bars,
            touch_gap_bars=2, min_departure_ratio=0.25, max_upper_decline=1.0,
            require_high_anchor=True, max_touch_ranked=True, unified_flag=True,
            right_confirmation_idx=index - start,
        )
        if fit is None:
            return None
        low_idx = start + 1 + int(np.argmin(lows[start + 1 : end + 1]))
        low = float(lows[low_idx])
        return FlagChannel(
            frozen_idx=index, frozen_date=dates[index], flag_bars=end - start,
            slope=fit.upper_slope, upper_intercept=fit.upper_intercept - fit.upper_slope * start,
            lower_slope=fit.lower_slope, lower_intercept=fit.lower_intercept - fit.lower_slope * start,
            width=fit.base_width, width_ratio=fit.base_width / pole.pole_height,
            pullback_low=low, pullback_low_idx=low_idx, pullback_low_date=dates[low_idx],
            retrace_ratio=(pole.hi0_price - low) / pole.pole_height,
            max_wick_pierce_atr=fit.max_wick_pierce_atr,
            upper_touches=tuple(start + idx for idx in fit.upper_touches),
            lower_touches=tuple(start + idx for idx in fit.lower_touches),
            upper_touch_error=fit.upper_touch_error, lower_touch_error=fit.lower_touch_error,
        )

    @staticmethod
    def _unified_flag_rank(pole, channel):
        return (-len(channel.upper_touches), channel.upper_touch_error, -pole.er, -pole.hi0_idx)

    def _unified_flag_boundary_id(self, session, peak, channel):
        offset = session.coordinate_offset
        return f"{self.code}:{self.timeframe}:unified_bull_flag:{peak + offset}:{channel.frozen_idx + offset}"

    def _flag_pole_id(self, pole):
        return f"{self.code}:{self.timeframe}:bull_flag:{pole.lo0_date}:{pole.hi0_date}"

    def _unified_flag_events(self, session, pattern, entry):
        lifecycle = next(item["value"] for item in pattern.evidence if item["code"] == "flag_lifecycle")
        attempt = entry.get("confirmation_attempt")
        events = entry["events"] + (attempt.events if attempt is not None else [])
        lifecycle["events"] = [dict(event, index=event["index"] + session.coordinate_offset)
                               for event in events]
        if self.flag_stop_reentry:
            pole = entry["pole"]
            channel = entry["channel"]
            boundary_id = self._unified_flag_boundary_id(session, pole.hi0_idx, channel)
            for event in lifecycle["events"]:
                if event["kind"] == "attempt_started":
                    attempt_id = f'{event["candidate_id"]}:{event["index"]}'
                if event["kind"] in {"attempt_started", "confirmed", "attempt_cancelled"}:
                    event["attempt_id"] = attempt_id
            pattern.evidence.append({"code": "flag_reentry", "value": {
                "pole_id": self._flag_pole_id(pole),
                "rail_known_at": channel.frozen_date,
                "boundary_version_id": boundary_id,
                "attempt_id": f"{boundary_id}:{attempt.start_index + session.coordinate_offset}"
                if attempt is not None else None,
                "account_eligibility": "requires_actual_fills",
                "prior_confirmations": entry.get("confirmation_count", 0),
            }})
        return lifecycle

    def _step_unified_flag(self, session, index, body_top, body_bottom, highs, lows, closes, atr):
        dates = session.date_strings
        close = float(closes[index])
        high = float(highs[index])
        low = float(lows[index])
        prev_atr = float(atr[index - 1]) if index else math.nan
        usable_atr = math.isfinite(prev_atr) and prev_atr > 0
        buffer = max(2 * self.tick_size, prev_atr) if usable_atr else 2 * self.tick_size
        valid_bar = all(math.isfinite(value) for value in (close, high, low, body_top[index], body_bottom[index]))
        confirmed = []
        for peak, entry in list(self.active_peaks.items()):
            pole = entry["pole"]
            elapsed = index - peak
            channel = entry["channel"]
            attempt = entry["confirmation_attempt"]
            needs_refit = entry.get("needs_refit", False)
            reason = None
            if not valid_bar:
                reason = "invalid_bar"
            elif elapsed > self.flag_max_bars:
                reason = "flag_max_duration"
            elif (pole.hi0_price - low) / pole.pole_height > self.max_retrace + 1e-12:
                reason = "flag_max_retracement"
            if channel is not None and reason is None:
                upper = channel.slope * index + channel.upper_intercept
                lower = channel.lower_slope * index + channel.lower_intercept
                if upper <= lower + 1e-12:
                    reason = "flag_rails_intersected"
                elif close < lower - buffer:
                    reason = "flag_lower_rail_breakdown"
            if reason is not None:
                self.active_peaks.pop(peak)
                if needs_refit and entry.get("confirmed_pattern_id") in session.flag_instances:
                    pattern = session.flag_instances[entry["confirmed_pattern_id"]]
                    lifecycle = next(item["value"] for item in pattern.evidence
                                     if item["code"] == "flag_lifecycle")
                    lifecycle["events"].append({
                        "kind": "pole_terminated", "reason": reason, "date": dates[index],
                        "index": index + session.coordinate_offset,
                    })
                elif channel is not None:
                    pattern = self._build_flag_pattern(session, pole, channel, state="forming")
                    state = "expired" if reason in {"flag_max_duration", "flag_rails_intersected"} else "invalidated"
                    pattern.state = state
                    pattern.last_observed_date = dates[index]
                    lifecycle = self._unified_flag_events(session, pattern, entry)
                    lifecycle["state"] = state
                    lifecycle["events"].append({"kind": state, "reason": reason, "date": dates[index],
                                                "index": index + session.coordinate_offset})
                    self.invalidated_patterns.append(pattern)
                continue
            if self.flag_stop_reentry and self.flag_pole_accounts is not None:
                account = self.flag_pole_accounts.get(self._flag_pole_id(pole))
                if account is not None:
                    exit_reason = account.get("exit_reason")
                    if account["fills"] >= 3 or exit_reason in {"take_profit", "measured_target_already_passed"}:
                        self.active_peaks.pop(peak)
                        continue
                    if exit_reason is None:
                        continue
            if channel is not None:
                upper_line = {"slope": channel.slope, "intercept": channel.upper_intercept}
                if self._is_flag_phase_consumed(
                        upper_line, peak, channel.frozen_idx,
                        ignore_same_pole=self.flag_stop_reentry and entry.get("confirmation_count", 0) > 0):
                    self.active_peaks.pop(peak)
                    continue
                if attempt is not None:
                    advance_confirmation_attempt(attempt, index, dates[index], close)
                    if attempt.state == "cancelled":
                        entry["events"].extend(attempt.events)
                        entry["confirmation_attempt"] = None
                elif (not needs_refit and usable_atr
                      and 1.0 - (upper - lower) / channel.width <= 0.825 + 1e-12):
                    attempt, _ = start_confirmation_attempt(
                        self._unified_flag_boundary_id(session, peak, channel),
                        channel.slope, channel.upper_intercept, index, dates[index], closes[index - 1],
                        upper - channel.slope, close, prev_atr, self.tick_size,
                        buffer_multiple=0.5,
                        previous_close_above_refitted_rail=entry["refit_observation"] == index - 1,
                    )
                    entry["confirmation_attempt"] = attempt
                if attempt is not None and attempt.state == "confirmed":
                    confirmed.append((self._unified_flag_rank(pole, channel), peak, entry, upper_line))
                    continue
                if attempt is not None and attempt.state == "waiting":
                    continue

            entry["refit_observation"] = None
            if elapsed < self.flag_min_bars:
                continue
            fitted = self._fit_unified_flag(pole, index, body_top, body_bottom, highs, lows, atr, dates)
            if fitted is None and elapsed > self.flag_min_bars:
                fitted = self._fit_unified_flag(
                    pole, index, body_top, body_bottom, highs, lows, atr, dates,
                    use_last_bar_as_right_confirmation=True,
                )
                if fitted is not None and close <= fitted.slope * index + fitted.upper_intercept:
                    fitted = None
            if fitted is None:
                continue
            unchanged_upper = channel is not None and (
                math.isclose(channel.slope, fitted.slope, rel_tol=0.0, abs_tol=1e-12)
                and math.isclose(channel.upper_intercept, fitted.upper_intercept,
                                 rel_tol=0.0, abs_tol=1e-9)
            )
            if needs_refit and unchanged_upper:
                continue
            entry["channel"] = fitted
            entry["needs_refit"] = False
            if self.flag_stop_reentry and entry.get("confirmation_count", 0):
                entry["events"].append({
                    "kind": "rail_refitted", "date": dates[index], "index": index,
                    "candidate_id": self._unified_flag_boundary_id(session, peak, fitted),
                })
            if close > fitted.slope * index + fitted.upper_intercept:
                if not unchanged_upper:
                    entry["refit_observation"] = index
                    entry["events"].append({
                        "kind": "refit_above_rail", "date": dates[index], "index": index,
                        "close": close, "boundary": fitted.slope * index + fitted.upper_intercept,
                        "candidate_id": self._unified_flag_boundary_id(session, peak, fitted),
                    })

        if (valid_bar and index >= self.pole_min_bars and high > 0
                and (not math.isfinite(highs[index - 1]) or high >= highs[index - 1] - 1e-12)):
            pole = find_best_prior_thrust(
                index, closes, highs, lows, atr, dates, self.close_abs_diff_prefix,
                self.prefix_min_low, self.prefix_max_high, prior_price_context=self.prior_price_context,
                min_bars=self.pole_min_bars, max_bars=self.pole_max_bars, min_er=self.pole_min_er,
                min_gain_pct=self.pole_min_gain_pct, min_gain_atr=self.pole_min_gain_atr,
                prefer_complete_pole=getattr(self.config, "complete_flag_pole", False),
            )
            if pole is not None:
                self.active_peaks[index] = {"pole": pole, "channel": None, "events": [],
                                            "confirmation_attempt": None, "refit_observation": None}
        if not confirmed:
            return []
        _, peak, entry, upper_line = min(confirmed, key=lambda candidate: candidate[0])
        channel = entry["channel"]
        attempt = entry["confirmation_attempt"]
        pattern = self._build_flag_pattern(
            session, entry["pole"], channel, state="confirmed", confirmed_idx=index,
            breakout_close=close, required_close=attempt.required_close, prior_atr=attempt.atr_reference,
            upper_at_confirm=attempt.boundary_at_start, confirmation_attempt=attempt,
        )
        lifecycle = self._unified_flag_events(session, pattern, entry)
        if pattern.targets:
            lifecycle["events"].append({"kind": "target_unlocked", "date": dates[index],
                                        "index": index + session.coordinate_offset,
                                        "price": pattern.targets[0]})
        for _, confirmed_peak, confirmed_entry, confirmed_upper in confirmed:
            frozen = confirmed_entry["channel"].frozen_idx
            self._remember_consumed_flag_phase(confirmed_upper, confirmed_peak, frozen,
                                               confirmed_entry["confirmation_attempt"].atr_reference,
                                               "confirmed" if confirmed_peak == peak else "not_selected")
            if self.flag_stop_reentry and confirmed_peak == peak:
                confirmed_entry["confirmation_count"] = confirmed_entry.get("confirmation_count", 0) + 1
                confirmed_entry["confirmed_pattern_id"] = pattern.pattern_id
                confirmed_entry["confirmation_attempt"] = None
                confirmed_entry["refit_observation"] = None
                confirmed_entry["needs_refit"] = True
                confirmed_entry["events"] = []
            else:
                self.active_peaks.pop(confirmed_peak)
        self.confirmed_patterns.append(pattern)
        return [pattern]

    def _step_bull_flag_v2(
        self,
        session,
        current_index: int,
        body_top_arr: np.ndarray,
        body_bot_arr: np.ndarray,
        high_arr: np.ndarray,
        low_arr: np.ndarray,
        close_arr: np.ndarray,
        atr_arr: np.ndarray,
    ) -> list[Pattern]:
        confirmed_candidates: list[tuple[tuple[float, float, int], int, dict]] = []
        close_curr = float(close_arr[current_index])
        high_curr = float(high_arr[current_index])
        low_curr = float(low_arr[current_index])
        date_strings = session.date_strings
        usable_atr = (
            current_index >= 1
            and (current_index - 1) < len(atr_arr)
            and math.isfinite(atr_arr[current_index - 1])
            and float(atr_arr[current_index - 1]) > 0.0
        )
        prior_atr = float(atr_arr[current_index - 1]) if usable_atr else 0.0
        inv_buf = invalidation_atr_buffer(session.atr_values, current_index)

        # A close below a frozen consolidation floor ends that flag phase before breakout evaluation.
        for hi0_idx, entry in list(self.active_peaks.items()):
            channel: Optional[FlagChannel] = entry.get("channel")
            if (channel is not None
                    and close_curr < channel.pullback_low - inv_buf):
                self.active_peaks.pop(hi0_idx, None)

        # 1. Start or advance a close-cross attempt on a channel known before this bar.
        if usable_atr and math.isfinite(close_curr):
            for hi0_idx, entry in list(self.active_peaks.items()):
                channel: Optional[FlagChannel] = entry.get("channel")
                pole: Optional[PriorThrust] = entry.get("pole")
                if channel is None or pole is None or hi0_idx in self.consumed_peak_indices:
                    continue
                if current_index <= channel.frozen_idx:
                    continue
                upper_local = {"slope": channel.slope, "intercept": channel.upper_intercept}
                if self._is_flag_phase_consumed(upper_local, hi0_idx, channel.frozen_idx):
                    self.consumed_peak_indices.add(hi0_idx)
                    self.active_peaks.pop(hi0_idx, None)
                    continue
                attempt = entry.get("confirmation_attempt")
                if attempt is not None:
                    advance_confirmation_attempt(
                        attempt, current_index, date_strings[current_index], close_curr,
                        direct_confirmation_price=pole.hi0_price,
                    )
                    if attempt.state == "cancelled":
                        entry["confirmation_attempt"] = None
                        continue
                    if attempt.state != "confirmed":
                        continue
                    upper_at_curr = attempt.boundary_at_start
                    required_curr = attempt.required_close
                else:
                    if current_index <= channel.frozen_idx or current_index == 0:
                        continue
                    previous_close = float(close_arr[current_index - 1])
                    previous_boundary = float(_at(upper_local, current_index - 1))
                    offset = int(session.coordinate_offset)
                    attempt, _ = start_confirmation_attempt(
                        f"{self.code}:{self.timeframe}:bull_flag:{hi0_idx + offset}:{channel.frozen_idx + offset}",
                        channel.slope, channel.upper_intercept, current_index,
                        date_strings[current_index], previous_close, previous_boundary,
                        close_curr, prior_atr, self.tick_size, buffer_multiple=1.0,
                        minimum_ticks=2.0, direct_confirmation_price=pole.hi0_price,
                    )
                    if attempt is None:
                        continue
                    entry["confirmation_attempt"] = attempt
                    if attempt.state != "confirmed":
                        continue
                    upper_at_curr = attempt.boundary_at_start
                    required_curr = attempt.required_close
                if attempt.state == "confirmed":
                    score = (pole.er, -channel.width_ratio, hi0_idx)
                    confirmed_candidates.append(
                        (
                            score,
                            hi0_idx,
                            {
                                "pole": pole,
                                "channel": channel,
                                "upper_local": upper_local,
                                "upper_at_curr": upper_at_curr,
                                "required_curr": required_curr,
                                "attempt": attempt,
                            },
                        )
                    )

        emitted: list[Pattern] = []
        if confirmed_candidates:
            confirmed_candidates.sort(key=lambda item: item[0], reverse=True)
            _, best_hi0, info = confirmed_candidates[0]
            pole = info["pole"]
            channel = info["channel"]
            pattern = self._build_flag_pattern(
                session,
                pole,
                channel,
                state="confirmed",
                confirmed_idx=current_index,
                breakout_close=close_curr,
                required_close=info["required_curr"],
                prior_atr=info["attempt"].atr_reference,
                upper_at_confirm=info["upper_at_curr"],
                confirmation_attempt=info["attempt"],
            )
            self._remember_consumed_flag_phase(
                info["upper_local"], best_hi0, channel.frozen_idx,
                info["attempt"].atr_reference, "confirmed"
            )
            for _, hi0_idx, _ in confirmed_candidates:
                self.consumed_peak_indices.add(hi0_idx)
                self.active_peaks.pop(hi0_idx, None)
            self.confirmed_patterns.append(pattern)
            emitted.append(pattern)

        # 2. Update surviving active peaks with bar `current_index` and retire breached peaks.
        for hi0_idx, entry in list(self.active_peaks.items()):
            if hi0_idx in self.consumed_peak_indices:
                self.active_peaks.pop(hi0_idx, None)
                continue
            hi0_price = float(entry["hi0_price"])
            elapsed = current_index - hi0_idx
            if (
                not math.isfinite(high_curr)
                or not math.isfinite(low_curr)
                or not math.isfinite(close_curr)
                or high_curr > hi0_price + 1e-12
                or elapsed > self.flag_max_bars
            ):
                self.active_peaks.pop(hi0_idx, None)
                continue

            if elapsed >= self.flag_min_bars and not entry["pole_checked"]:
                entry["pole_checked"] = True
                pole = find_best_prior_thrust(
                    hi0_idx,
                    close_arr,
                    high_arr,
                    low_arr,
                    atr_arr,
                    date_strings,
                    self.close_abs_diff_prefix,
                    self.prefix_min_low,
                    self.prefix_max_high,
                    prior_price_context=self.prior_price_context,
                    min_bars=self.pole_min_bars,
                    max_bars=self.pole_max_bars,
                    min_er=self.pole_min_er,
                    min_gain_pct=self.pole_min_gain_pct,
                    min_gain_atr=self.pole_min_gain_atr,
                )
                entry["pole"] = pole
                if pole is not None:
                    # Verify bars (hi0_idx + 1 .. current_index - 1) did not already breach pole floor or max retrace.
                    pb_slice_low = low_arr[hi0_idx + 1 : current_index]
                    pb_slice_close = close_arr[hi0_idx + 1 : current_index]
                    if len(pb_slice_low):
                        min_pb_low = float(np.min(pb_slice_low))
                        if (pole.hi0_price - min_pb_low) / pole.pole_height > self.max_retrace + 1e-12:
                            entry["pole"] = None
                        else:
                            for j in range(hi0_idx + 1, current_index):
                                if float(close_arr[j]) < pole.lo0_price - invalidation_atr_buffer(session.atr_values, j):
                                    entry["pole"] = None
                                    break
                if entry["pole"] is None:
                    self.active_peaks.pop(hi0_idx, None)
                    continue

            pole = entry.get("pole")
            if pole is None:
                continue

            if elapsed > pole.pole_bars:
                self.active_peaks.pop(hi0_idx, None)
                continue
            channel: Optional[FlagChannel] = entry.get("channel")
            invalidation_low = channel.pullback_low if channel is not None else pole.lo0_price
            if close_curr < invalidation_low - inv_buf:
                self.active_peaks.pop(hi0_idx, None)
                continue
            if (pole.hi0_price - low_curr) / pole.pole_height > self.max_retrace + 1e-12:
                self.active_peaks.pop(hi0_idx, None)
                continue

            pending_attempt = entry.get("confirmation_attempt")
            attempt_waiting = pending_attempt is not None and pending_attempt.state == "waiting"
            should_fit = channel is None or (self.flag_refit_before_attempt and not attempt_waiting)
            if elapsed >= self.flag_min_bars and should_fit and not attempt_waiting:
                if self.flag_max_touch_fit:
                    fitted = fit_parallel_flag_channel_max_touch(
                        pole,
                        current_index,
                        body_top_arr,
                        body_bot_arr,
                        high_arr,
                        low_arr,
                        close_arr,
                        atr_arr,
                        date_strings,
                        tick_size=self.tick_size,
                        flag_min_bars=self.flag_min_bars,
                        flag_max_bars=self.flag_max_bars,
                        min_retrace=self.min_retrace,
                        max_retrace=self.max_retrace,
                        max_channel_width_ratio=self.max_channel_width_ratio,
                        max_wick_pierce_atr=self.max_wick_pierce_atr,
                        min_touches=2,
                        touch_gap_bars=4,
                        min_departure_ratio=0.35,
                        lower_touch_gap_bars=self.flag_lower_touch_gap_bars,
                    )
                else:
                    fitted = fit_parallel_flag_channel(
                        pole,
                        current_index,
                        body_top_arr,
                        body_bot_arr,
                        high_arr,
                        low_arr,
                        close_arr,
                        atr_arr,
                        date_strings,
                        tick_size=self.tick_size,
                        flag_min_bars=self.flag_min_bars,
                        flag_max_bars=self.flag_max_bars,
                        min_retrace=self.min_retrace,
                        max_retrace=self.max_retrace,
                        max_channel_width_ratio=self.max_channel_width_ratio,
                        max_wick_pierce_atr=self.max_wick_pierce_atr,
                    )
                if fitted is not None:
                    if channel is None:
                        entry["channel"] = fitted
                    elif self.flag_refit_before_attempt:
                        old_rank = _parallel_flag_rank_on_window(
                            channel,
                            pole,
                            current_index,
                            body_top_arr,
                            body_bot_arr,
                            high_arr,
                            low_arr,
                            close_arr,
                            atr_arr,
                            tick_size=self.tick_size,
                            flag_min_bars=self.flag_min_bars,
                            flag_max_bars=self.flag_max_bars,
                            min_retrace=self.min_retrace,
                            max_retrace=self.max_retrace,
                            max_channel_width_ratio=self.max_channel_width_ratio,
                            max_wick_pierce_atr=self.max_wick_pierce_atr,
                            touch_gap_bars=4,
                            min_departure_ratio=0.35,
                            lower_touch_gap_bars=self.flag_lower_touch_gap_bars,
                        )
                        new_rank = (
                            -len(fitted.upper_touches), fitted.upper_touch_error,
                            -len(fitted.lower_touches), fitted.lower_touch_error,
                        )
                        if old_rank is None or new_rank < old_rank:
                            entry["channel"] = fitted

        # 3. Register current bar as a new candidate peak if it is >= previous bar's high.
        if current_index >= self.pole_min_bars and math.isfinite(high_curr) and high_curr > 0.0:
            prev_high = float(high_arr[current_index - 1])
            if not math.isfinite(prev_high) or high_curr >= prev_high - 1e-12:
                self.active_peaks[current_index] = {
                    "hi0_idx": int(current_index),
                    "hi0_price": float(high_curr),
                    "pole": None,
                    "pole_checked": False,
                    "channel": None,
                }

        return emitted

    def _advance_confirmed_triangles(self, session, current_index: int, close_curr: float, high_curr: float):
        date_str = session.date_strings[current_index]
        inv_buf = invalidation_atr_buffer(session.atr_values, current_index)
        offset = int(session.coordinate_offset)
        global_idx = current_index + offset
        for pat in self.confirmed_triangle_patterns:
            if pat.state != "confirmed":
                continue
            if pat.confirmed_at is not None and global_idx <= int(pat.confirmed_at):
                continue
            if pat.neckline and math.isfinite(close_curr):
                level = float(_at(pat.neckline, global_idx))
                if close_curr < level - inv_buf:
                    pat.state = "invalidated"
                    pat.last_observed_date = date_str
                    continue
            if pat.targets and math.isfinite(high_curr) and high_curr >= float(pat.targets[0]):
                pat.state = "target_reached"
                pat.last_observed_date = date_str

    def _step_triangle_top(
        self,
        session,
        current_index: int,
        body_top_arr: np.ndarray,
        body_bot_arr: np.ndarray,
        high_arr: np.ndarray,
        low_arr: np.ndarray,
        close_arr: np.ndarray,
        atr_arr: np.ndarray,
    ) -> list[Pattern]:
        close_curr = float(close_arr[current_index])
        high_curr = float(high_arr[current_index])
        low_curr = float(low_arr[current_index])
        self._advance_confirmed_triangles(session, current_index, close_curr, high_curr)

        date_strings = session.date_strings
        usable_atr = (
            current_index >= 1
            and (current_index - 1) < len(atr_arr)
            and math.isfinite(atr_arr[current_index - 1])
            and float(atr_arr[current_index - 1]) > 0.0
        )
        prior_atr = float(atr_arr[current_index - 1]) if usable_atr else 0.0
        min_buf = 2.0 * self.tick_size
        curr_buf = max(min_buf, prior_atr)

        # 1. Check bi-directional resolution on frozen wedges from t - 1:
        #    downward close < lower - buf -> silent invalidation + Consumed Boundary Phase
        #    upward close > upper + buf -> bullish Buffered Breakout if convergence in [0.50, 0.825]
        confirmed_candidates: list[tuple[tuple[float, int, int], int, dict]] = []
        if usable_atr and math.isfinite(close_curr):
            for hi0_idx, entry in list(self.active_triangle_peaks.items()):
                tri: Optional[ConvergingTriangleTop] = entry.get("triangle")
                rally: Optional[PriorThrust] = entry.get("rally")
                if tri is None or rally is None or hi0_idx in self.consumed_triangle_peaks:
                    continue
                if current_index <= tri.frozen_idx:
                    continue
                upper_local = {"slope": tri.upper_slope, "intercept": tri.upper_intercept}
                lower_local = {"slope": tri.lower_slope, "intercept": tri.lower_intercept}
                if self._is_triangle_phase_consumed(upper_local, hi0_idx, tri.frozen_idx):
                    self.consumed_triangle_peaks.add(hi0_idx)
                    self.active_triangle_peaks.pop(hi0_idx, None)
                    continue

                lower_at_curr = float(_at(lower_local, current_index))
                upper_at_curr = float(_at(upper_local, current_index))
                if close_curr < lower_at_curr - curr_buf:
                    self._remember_consumed_triangle_phase(
                        upper_local, hi0_idx, tri.frozen_idx, prior_atr, "downward_breakdown_silent_invalidation"
                    )
                    self.consumed_triangle_peaks.add(hi0_idx)
                    self.active_triangle_peaks.pop(hi0_idx, None)
                    continue

                gap_curr = upper_at_curr - lower_at_curr
                convergence_curr = 1.0 - (gap_curr / tri.base_width) if tri.base_width > 0.0 else 1.0
                apex_denominator = tri.upper_slope - tri.lower_slope
                apex_index = ((tri.lower_intercept - tri.upper_intercept) / apex_denominator
                              if abs(apex_denominator) > 1e-12 else math.inf)
                expiry_index = min(int(math.ceil(apex_index)), tri.start_idx + self.tri_max_bars)
                attempt = entry.get("confirmation_attempt")
                # Expiry must win at the locked apex bar, including when a
                # fractional apex makes the projected rails cross between bars.
                if attempt is not None and current_index >= expiry_index:
                    attempt.state = "expired"
                    attempt.events.append({"kind": "attempt_expired", "index": current_index,
                        "date": date_strings[current_index], "reason": "triangle_apex_or_max_duration"})
                    entry["confirmation_attempt"] = None
                    self._remember_consumed_triangle_phase(
                        upper_local, hi0_idx, tri.frozen_idx, prior_atr, "triangle_attempt_expired"
                    )
                    self.consumed_triangle_peaks.add(hi0_idx)
                    self.active_triangle_peaks.pop(hi0_idx, None)
                    continue
                # With no waiting attempt, geometry failure retires the candidate.
                if gap_curr <= 0.0:
                    entry["triangle"] = None
                    entry["confirmation_attempt"] = None
                    continue

                confirmation_events = []
                if attempt is not None:
                    confirmation_events = advance_confirmation_attempt(
                        attempt, current_index, date_strings[current_index], close_curr)
                    if attempt.state == "cancelled":
                        entry["last_attempt_events"] = list(attempt.events)
                        entry["attempt_events"] = list(attempt.events)
                        entry["confirmation_attempt"] = None
                        entry["attempt_failed_at"] = int(current_index)
                        attempt = None
                if (attempt is None and current_index > tri.frozen_idx and usable_atr
                        and entry.get("attempt_failed_at") != current_index):
                    previous_upper = float(_at(upper_local, current_index - 1))
                    is_fresh_close_cross = float(close_arr[current_index - 1]) <= previous_upper and close_curr > upper_at_curr
                    if (is_fresh_close_cross
                            and (close_curr > upper_at_curr + curr_buf
                                 or body_top_arr[current_index] <= upper_at_curr + 1e-12)
                            and self.tri_min_convergence - 1e-12 <= convergence_curr <= self.tri_max_convergence + 1e-12):
                        attempt, confirmation_events = start_confirmation_attempt(
                            f"{hi0_idx}:{tri.frozen_idx}", tri.upper_slope, tri.upper_intercept,
                            current_index, date_strings[current_index], float(close_arr[current_index - 1]),
                            previous_upper, close_curr, prior_atr, self.tick_size)
                        if attempt is not None:
                            attempt.events[-1]["convergence_ratio"] = float(convergence_curr)
                            entry["confirmation_attempt"] = attempt
                            entry["attempt_events"] = list(attempt.events)
                if attempt is not None and attempt.state == "confirmed":
                    required_curr = attempt.required_close
                    confirmation = next((event for event in reversed(attempt.events)
                                         if event.get("kind") == "confirmed"), {})
                    if confirmation.get("index") == current_index:
                        score = (
                            rally.er,
                            len(tri.upper_touches) + len(tri.lower_touches),
                            hi0_idx,
                        )
                        confirmed_candidates.append((score, hi0_idx, {
                            "rally": rally, "tri": tri, "upper_local": upper_local,
                            "upper_at_curr": upper_at_curr, "required_curr": required_curr,
                            "convergence_curr": convergence_curr,
                            "attempt_events": list(attempt.events),
                        }))

        emitted: list[Pattern] = []
        if confirmed_candidates:
            confirmed_candidates.sort(key=lambda item: item[0], reverse=True)
            _, best_hi0, info = confirmed_candidates[0]
            tri = info["tri"]
            pattern = self._build_triangle_pattern(
                session,
                info["rally"],
                tri,
                state="confirmed",
                confirmed_idx=current_index,
                breakout_close=close_curr,
                required_close=info["required_curr"],
                prior_atr=prior_atr,
                upper_at_confirm=info["upper_at_curr"],
                convergence_at_confirm=info["convergence_curr"],
                attempt_events=info.get("attempt_events"),
            )
            self._remember_consumed_triangle_phase(
                info["upper_local"], best_hi0, tri.frozen_idx, prior_atr, "confirmed_upward_breakout"
            )
            for _, hi0_idx, _ in confirmed_candidates:
                self.consumed_triangle_peaks.add(hi0_idx)
                self.active_triangle_peaks.pop(hi0_idx, None)
            self.confirmed_triangle_patterns.append(pattern)
            emitted.append(pattern)

        # 2. Update surviving active triangle peaks and retire invalid peaks.
        inv_buf = invalidation_atr_buffer(session.atr_values, current_index)
        curr_atr = (
            float(atr_arr[current_index])
            if current_index < len(atr_arr) and math.isfinite(atr_arr[current_index])
            else 0.0
        )
        curr_wick_cap = max(min_buf, self.tri_max_wick_pierce_atr * max(curr_atr, 0.0))
        body_top_curr = float(body_top_arr[current_index])
        body_bot_curr = float(body_bot_arr[current_index])

        for hi0_idx, entry in list(self.active_triangle_peaks.items()):
            if hi0_idx in self.consumed_triangle_peaks:
                self.active_triangle_peaks.pop(hi0_idx, None)
                continue
            hi0_price = float(entry["hi0_price"])
            elapsed = current_index - hi0_idx
            if (
                not math.isfinite(high_curr)
                or not math.isfinite(low_curr)
                or not math.isfinite(close_curr)
                or high_curr > hi0_price + curr_wick_cap + 1e-12
                or body_top_curr > hi0_price + 1e-12
                or elapsed > self.tri_max_bars
            ):
                self.active_triangle_peaks.pop(hi0_idx, None)
                continue

            if elapsed >= self.tri_min_bars and not entry["rally_checked"]:
                entry["rally_checked"] = True
                rally = find_best_prior_thrust(
                    hi0_idx,
                    close_arr,
                    high_arr,
                    low_arr,
                    atr_arr,
                    date_strings,
                    self.close_abs_diff_prefix,
                    self.prefix_min_low,
                    self.prefix_max_high,
                    prior_price_context=self.prior_price_context,
                    min_bars=self.tri_rally_min_bars,
                    max_bars=self.tri_rally_max_bars,
                    min_er=self.tri_rally_min_er,
                    min_gain_pct=self.tri_rally_min_gain_pct,
                    min_gain_atr=self.tri_rally_min_gain_atr,
                )
                entry["rally"] = rally
                if rally is None:
                    self.active_triangle_peaks.pop(hi0_idx, None)
                    continue
                for j in range(hi0_idx + 1, current_index):
                    if float(close_arr[j]) < rally.lo0_price - invalidation_atr_buffer(session.atr_values, j):
                        entry["rally"] = None
                        break
                if entry["rally"] is None:
                    self.active_triangle_peaks.pop(hi0_idx, None)
                    continue

            rally = entry.get("rally")
            if rally is None:
                continue
            if close_curr < rally.lo0_price - inv_buf:
                self.active_triangle_peaks.pop(hi0_idx, None)
                continue

            pending_attempt = entry.get("confirmation_attempt")
            if pending_attempt is not None and pending_attempt.state == "waiting":
                # Preserve the original rails from first crossing through confirmation/cancellation.
                continue

            if elapsed >= self.tri_min_bars:
                prev_tri: Optional[ConvergingTriangleTop] = entry.get("triangle")
                fitted = fit_converging_triangle(
                    rally,
                    current_index,
                    body_top_arr,
                    body_bot_arr,
                    high_arr,
                    low_arr,
                    atr_arr,
                    date_strings,
                    tick_size=self.tick_size,
                    min_bars=self.tri_min_bars,
                    max_bars=self.tri_max_bars,
                    min_touches=self.tri_min_touches,
                    touch_gap_bars=self.tri_touch_gap_bars,
                    min_departure_ratio=self.tri_min_departure_ratio,
                    max_upper_decline=self.tri_max_upper_decline,
                    min_convergence=self.tri_min_convergence,
                    max_convergence=self.tri_max_convergence,
                    max_second_half_amp_ratio=self.tri_max_second_half_amp_ratio,
                    max_wick_pierce_atr=self.tri_max_wick_pierce_atr,
                    require_high_anchor=self.tri_max_touch_fit,
                    max_touch_ranked=self.tri_max_touch_fit,
                )
                if fitted is not None:
                    if self.tri_max_touch_fit and prev_tri is not None:
                        old_rank = _triangle_rank_on_window(
                            prev_tri,
                            rally,
                            current_index,
                            body_top_arr,
                            body_bot_arr,
                            high_arr,
                            low_arr,
                            atr_arr,
                            tick_size=self.tick_size,
                            min_bars=self.tri_min_bars,
                            max_bars=self.tri_max_bars,
                            touch_gap_bars=self.tri_touch_gap_bars,
                            min_departure_ratio=self.tri_min_departure_ratio,
                            max_upper_decline=self.tri_max_upper_decline,
                            max_convergence=self.tri_max_convergence,
                            max_second_half_amp_ratio=self.tri_max_second_half_amp_ratio,
                            max_wick_pierce_atr=self.tri_max_wick_pierce_atr,
                        )
                        new_rank = (
                            -len(fitted.upper_touches), fitted.upper_touch_error,
                            -len(fitted.lower_touches), fitted.lower_touch_error,
                        )
                        if old_rank is None or new_rank < old_rank:
                            entry["triangle"] = fitted
                    else:
                        entry["triangle"] = fitted
                elif prev_tri is not None and self.tri_max_touch_fit:
                    # Keep the last pair only while its shape still passes every
                    # current-window geometry and coverage gate. In particular,
                    # a newly failed amplitude gate must retire the candidate.
                    old_rank = _triangle_rank_on_window(
                        prev_tri,
                        rally,
                        current_index,
                        body_top_arr,
                        body_bot_arr,
                        high_arr,
                        low_arr,
                        atr_arr,
                        tick_size=self.tick_size,
                        min_bars=self.tri_min_bars,
                        max_bars=self.tri_max_bars,
                        touch_gap_bars=self.tri_touch_gap_bars,
                        min_departure_ratio=self.tri_min_departure_ratio,
                        max_upper_decline=self.tri_max_upper_decline,
                        max_convergence=self.tri_max_convergence,
                        max_second_half_amp_ratio=self.tri_max_second_half_amp_ratio,
                        max_wick_pierce_atr=self.tri_max_wick_pierce_atr,
                    )
                    entry["triangle"] = prev_tri if old_rank is not None else None
                elif prev_tri is not None:
                    upper_prev = prev_tri.upper_slope * current_index + prev_tri.upper_intercept
                    lower_prev = prev_tri.lower_slope * current_index + prev_tri.lower_intercept
                    # Keep the frozen wedge only when close_curr is inside the weak-crossing breakout buffer zone.
                    if not (
                        close_curr > upper_prev + 1e-12
                        and close_curr <= upper_prev + curr_buf + 1e-12
                        and body_bot_curr >= lower_prev - 1e-12
                    ):
                        entry["triangle"] = None

        # 3. Register current bar as a new candidate peak if it is >= previous bar's high.
        if current_index >= self.tri_rally_min_bars and math.isfinite(high_curr) and high_curr > 0.0:
            prev_high = float(high_arr[current_index - 1])
            if not math.isfinite(prev_high) or high_curr >= prev_high - 1e-12:
                self.active_triangle_peaks[current_index] = {
                    "hi0_idx": int(current_index),
                    "hi0_price": float(high_curr),
                    "rally": None,
                    "rally_checked": False,
                    "triangle": None,
                }

        return emitted

    def step_bar(self, session, current_index: int) -> list[Pattern]:
        """Advance causal pole-pattern tracking through `current_index` and return newly confirmed patterns."""
        if current_index < 0 or current_index >= len(session.bars):
            return []
        session._ensure_bar_views()
        self._ensure_synced(session, current_index)
        if not self.bull_flag_v2_mode and not self.triangle_top_mode:
            return []

        body_top_arr = session._cached_float_array("_pole_body_top_arr", self.body_top_values)
        body_bot_arr = session._cached_float_array("_pole_body_bot_arr", self.body_bot_values)
        high_arr = session._cached_float_array("_pole_high_arr", session.high_values)
        low_arr = session._cached_float_array("_pole_low_arr", session.low_values)
        close_arr = session._cached_float_array("_pole_close_arr", session.close_values)
        atr_arr = session._cached_float_array("_pole_atr_arr", session.atr_values)

        emitted: list[Pattern] = []
        if self.bull_flag_v2_mode:
            flag_step = self._step_unified_flag if self.unified_bull_flag else self._step_bull_flag_v2
            emitted.extend(
                flag_step(
                    session, current_index, body_top_arr, body_bot_arr, high_arr, low_arr, close_arr, atr_arr
                )
            )
        if self.triangle_top_mode:
            emitted.extend(
                self._step_triangle_top(
                    session, current_index, body_top_arr, body_bot_arr, high_arr, low_arr, close_arr, atr_arr
                )
            )
        return emitted

    def export_forming_patterns(self, session) -> list[Pattern]:
        """Export active forming Bull Flag V2 and Converging Triangle Top candidates for WATCH synthesis."""
        if not session.date_strings:
            return []
        last_idx = len(session.date_strings) - 1
        out: list[Pattern] = []
        if self.bull_flag_v2_mode and self.active_peaks:
            flag_candidates: list[tuple[tuple, Pattern]] = []
            for hi0_idx, entry in self.active_peaks.items():
                pole: Optional[PriorThrust] = entry.get("pole")
                channel: Optional[FlagChannel] = entry.get("channel")
                if (pole is None or channel is None or hi0_idx in self.consumed_peak_indices
                        or entry.get("needs_refit")):
                    continue
                upper_local = {"slope": channel.slope, "intercept": channel.upper_intercept}
                if self._is_flag_phase_consumed(
                        upper_local, hi0_idx, channel.frozen_idx,
                        ignore_same_pole=self.flag_stop_reentry and entry.get("confirmation_count", 0) > 0):
                    continue
                pattern = self._build_flag_pattern(session, pole, channel, state="forming")
                pattern.last_observed_date = session.date_strings[last_idx]
                attempt = entry.get("confirmation_attempt")
                if attempt is not None and attempt.state == "waiting":
                    lifecycle = next(item["value"] for item in pattern.evidence
                                     if item["code"] == "flag_lifecycle")
                    lifecycle.update({
                        "state": "waiting_confirmation",
                        "attempt_started_at": attempt.start_date,
                        "boundary_version_id": attempt.candidate_id,
                        "frozen_boundary": attempt.boundary_at_start,
                        "atr14_previous": attempt.atr_reference,
                        "required_close": attempt.required_close,
                        "events": [dict(event, index=int(event["index"] + session.coordinate_offset))
                                   for event in attempt.events],
                    })
                if self.unified_bull_flag:
                    lifecycle = self._unified_flag_events(session, pattern, entry)
                    if entry["refit_observation"] is not None:
                        lifecycle["state"] = "refit_above_rail"
                    rank = self._unified_flag_rank(pole, channel)
                    flag_candidates.append((rank, pattern))
                else:
                    flag_candidates.append(((-pole.er, channel.width_ratio, -hi0_idx), pattern))
            if flag_candidates:
                flag_candidates.sort(key=lambda item: item[0])
                out.append(flag_candidates[0][1])

        if self.triangle_top_mode and self.active_triangle_peaks:
            tri_candidates: list[tuple[tuple[float, int, int], Pattern]] = []
            for hi0_idx, entry in self.active_triangle_peaks.items():
                rally: Optional[PriorThrust] = entry.get("rally")
                tri: Optional[ConvergingTriangleTop] = entry.get("triangle")
                if rally is None or tri is None or hi0_idx in self.consumed_triangle_peaks:
                    continue
                upper_local = {"slope": tri.upper_slope, "intercept": tri.upper_intercept}
                if self._is_triangle_phase_consumed(upper_local, hi0_idx, tri.frozen_idx):
                    continue
                lower_local = {"slope": tri.lower_slope, "intercept": tri.lower_intercept}
                gap_now = float(_at(upper_local, last_idx)) - float(_at(lower_local, last_idx))
                if gap_now <= 0.0 or tri.base_width <= 0.0:
                    continue
                conv_now = 1.0 - (gap_now / tri.base_width)
                if conv_now < 0.35 or conv_now > self.tri_max_convergence + 1e-12:
                    continue
                attempt = entry.get("confirmation_attempt")
                pattern = self._build_triangle_pattern(session, rally, tri, state="forming",
                    attempt_events=list(attempt.events) if attempt is not None else entry.get("attempt_events", []))
                pattern.last_observed_date = session.date_strings[last_idx]
                tri_candidates.append(((rally.er, len(tri.upper_touches) + len(tri.lower_touches), hi0_idx), pattern))
            if tri_candidates:
                tri_candidates.sort(key=lambda item: item[0], reverse=True)
                out.append(tri_candidates[0][1])
        return out
