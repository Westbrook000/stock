"""Shared geometry, ATR, corridor, coverage, and polygon-QP primitives for pattern_engine.

All functions in this module are pure, causal-boundary safe, and shared across
batch and incremental pattern recognizers to eliminate duplicated math.
"""

from __future__ import annotations

from collections import OrderedDict
from datetime import date
import math
from typing import Any, Mapping, MutableMapping, Optional, Sequence, cast

import numpy as np
from numpy.typing import NDArray

INVALIDATION_ATR_MULTIPLE = 0.5
PURE_NECKLINE_INVALIDATION_ATR_MULTIPLE = 2.5
CONFIRMED_STRUCTURE_EXIT_FLOOR_FRACTION = 0.85

_DAYS_IN_MONTH = (0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def previous_atr14(
    atr_values: Sequence[float] | NDArray[np.float64], index: int
) -> float:
    """Return the causal previous-bar ATR14, falling back to the current bar only at index 0."""
    n = len(atr_values)
    val: Optional[float] = None
    if index > 0 and index - 1 < n and math.isfinite(float(atr_values[index - 1])):
        val = float(atr_values[index - 1])
    elif 0 <= index < n and math.isfinite(float(atr_values[index])):
        val = float(atr_values[index])
    return float(val) if val is not None and val > 0.0 else 0.0


def invalidation_atr_buffer(atr_values: Sequence[float] | NDArray[np.float64], index: int) -> float:
    """Return causal 0.5 * ATR14 buffer using previous completed bar's ATR when available."""
    return INVALIDATION_ATR_MULTIPLE * previous_atr14(atr_values, index)


def pure_neckline_structure_exit_buffer(
    atr_values: Sequence[float] | NDArray[np.float64], index: int
) -> float:
    """Return causal 2.5 * previous ATR14 buffer for confirmed pure-neckline bottoms."""
    return PURE_NECKLINE_INVALIDATION_ATR_MULTIPLE * previous_atr14(atr_values, index)


def main_bottom_structure_exit_buffer(
    atr_values: Sequence[float] | NDArray[np.float64], index: int
) -> float:
    """Backward-compatible alias for the pure-neckline structure-exit buffer."""
    return pure_neckline_structure_exit_buffer(atr_values, index)


def confirmed_structure_exit_floor(
    confirmation_close: float | None,
    fraction: float = CONFIRMED_STRUCTURE_EXIT_FLOOR_FRACTION,
) -> float | None:
    """Return the fixed structure-exit floor, or None when confirmation close is unavailable."""
    if confirmation_close is None:
        return None
    close = float(confirmation_close)
    if not math.isfinite(close) or close <= 0.0:
        return None
    return close * float(fraction)


def breakout_structure_exit_floor(
    breakout: Any,
    fallback_close: float | None = None,
    fraction: float = CONFIRMED_STRUCTURE_EXIT_FLOOR_FRACTION,
) -> float | None:
    """Resolve a confirmed breakout's fixed floor from stored dynamic evidence or its close."""
    if not isinstance(breakout, Mapping):
        return confirmed_structure_exit_floor(fallback_close, fraction)
    breakout_map: Mapping[str, Any] = cast(Mapping[str, Any], breakout)
    dynamic_raw = breakout_map.get("dynamic_structure_exit")
    if isinstance(dynamic_raw, Mapping):
        dynamic: Mapping[str, Any] = cast(Mapping[str, Any], dynamic_raw)
        floor = dynamic.get("structure_exit_floor")
        if floor is not None and math.isfinite(float(floor)):
            return float(floor)
        close = dynamic.get("confirmation_close")
        if close is None:
            close = breakout_map.get("close")
        if close is None:
            close = fallback_close
        used_fraction = dynamic.get("floor_fraction", fraction)
        return confirmed_structure_exit_floor(
            float(close) if close is not None else None, float(used_fraction))
    close = breakout_map.get("close")
    if close is None:
        close = fallback_close
    return confirmed_structure_exit_floor(
        float(close) if close is not None else None, fraction)


def build_main_bottom_dynamic_exit(
    neckline: Mapping[str, float],
    confirmation_index: int,
    confirmation_atr14: float,
    confirmation_close: float,
    *,
    tick_size: float = 0.01,
    floor_fraction: float = CONFIRMED_STRUCTURE_EXIT_FLOOR_FRACTION,
    atr_multiple: float = PURE_NECKLINE_INVALIDATION_ATR_MULTIPLE,
) -> dict[str, Any]:
    """Build frozen pure-neckline structure-exit metadata shared by scan, plan, and backtest."""
    close = float(confirmation_close)
    return {
        "neckline": {"slope": float(neckline["slope"]), "intercept": float(neckline["intercept"])},
        "confirmation_index": int(confirmation_index),
        "confirmation_atr14": float(confirmation_atr14),
        "confirmation_close": close,
        "structure_exit_floor": confirmed_structure_exit_floor(close, floor_fraction),
        "floor_fraction": float(floor_fraction),
        "atr_multiple": float(atr_multiple),
        "tick_size": float(tick_size),
    }


def flag_structure_exit_buffer(previous_atr: float, tick_size: float) -> float:
    """Return the causal exit buffer max(2 * tick_size, previous_atr) for bull_flag."""
    return max(2.0 * float(tick_size), float(previous_atr))


def confirmed_structure_exit_threshold(
    dynamic_price: float, floor_price: float | None
) -> tuple[float, str]:
    """Return max(dynamic structure exit, fixed floor) and which side binds."""
    dynamic = float(dynamic_price)
    if floor_price is not None and float(floor_price) > dynamic:
        return float(floor_price), "floor"
    return dynamic, "dynamic"


def line_from_points(
    p1: tuple[int | float, float],
    p2: tuple[int | float, float],
) -> dict[str, float]:
    """Construct a slope/intercept line dict from two (index, price) points."""
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    if x1 == x2:
        return {"slope": 0.0, "intercept": y1}
    slope = (y2 - y1) / (x2 - x1)
    return {"slope": float(slope), "intercept": float(y1 - slope * x1)}


def line_value_at(line: Mapping[str, float], index: Any) -> Any:
    """Evaluate a slope/intercept line dict at bar `index` (scalar or ndarray)."""
    return float(line["slope"]) * index + float(line["intercept"])


def add_calendar_months_str(date_str: str, months: int) -> str:
    """Add whole calendar months to a YYYY-MM-DD string, matching pd.DateOffset(months=N)."""
    y = int(date_str[:4])
    m = int(date_str[5:7]) - 1 + int(months)
    d = int(date_str[8:10])
    y += m // 12
    m = (m % 12) + 1
    is_leap = y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)
    max_d = 29 if (m == 2 and is_leap) else _DAYS_IN_MONTH[m]
    return f"{y:04d}-{m:02d}-{min(d, max_d):02d}"


def subtract_calendar_years_str(date_str: str, years: int) -> str:
    """Subtract whole calendar years from a YYYY-MM-DD string, matching DateOffset(years=N)."""
    year = int(date_str[:4]) - int(years)
    month_day = date_str[4:]
    if month_day == "-02-29" and not (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)):
        return f"{year:04d}-02-28"
    return f"{year:04d}{month_day}"


def days_between_str(d1: str, d2: str) -> int:
    """Return calendar days between two YYYY-MM-DD strings (d2 - d1)."""
    return (date.fromisoformat(d2) - date.fromisoformat(d1)).days


def mid_date_str(d1: str, d2: str) -> str:
    """Return the midpoint YYYY-MM-DD date string between two dates."""
    dt1 = date.fromisoformat(d1)
    dt2 = date.fromisoformat(d2)
    return (dt1 + (dt2 - dt1) / 2).isoformat()


def date_text(dates: Any, index: int, date_strings: Optional[Sequence[str]] = None) -> str:
    """Format a bar date without repeatedly boxing a Timestamp from an index."""
    idx = int(index)
    return date_strings[idx] if date_strings is not None else str(dates[idx].date())


def weighted_median(values: NDArray[np.float64], weights: NDArray[np.float64]) -> float:
    """Return the weighted median of `values` given non-negative `weights`."""
    if len(values) == 1:
        return float(values[0])
    order = np.argsort(values)
    sorted_vals = values[order]
    sorted_weights = weights[order]
    total_weight = float(np.sum(sorted_weights))
    if total_weight <= 0.0:
        return float(np.median(values))
    cum = np.cumsum(sorted_weights)
    pos = int(np.searchsorted(cum, 0.5 * total_weight, side="left"))
    pos = min(max(pos, 0), len(sorted_vals) - 1)
    return float(sorted_vals[pos])


def clip_convex_polygon_halfplane(
    poly: list[tuple[float, float]],
    a: float,
    b: float,
    c: float,
) -> list[tuple[float, float]]:
    """Clip a 2D convex polygon against half-plane a*x + b*y <= c."""
    if not poly:
        return []
    eps = 1e-12
    out: list[tuple[float, float]] = []
    m = len(poly)
    for i in range(m):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % m]
        d1 = a * x1 + b * y1 - c
        d2 = a * x2 + b * y2 - c
        in1 = d1 <= eps
        in2 = d2 <= eps
        if in1 and in2:
            out.append((x2, y2))
        elif in1 and not in2:
            denom = d1 - d2
            t = d1 / denom if abs(denom) > 1e-18 else 0.0
            t = min(max(t, 0.0), 1.0)
            out.append((x1 + t * (x2 - x1), y1 + t * (y2 - y1)))
        elif not in1 and in2:
            denom = d1 - d2
            t = d1 / denom if abs(denom) > 1e-18 else 0.0
            t = min(max(t, 0.0), 1.0)
            out.append((x1 + t * (x2 - x1), y1 + t * (y2 - y1)))
            out.append((x2, y2))
        if m == 1:
            break
    deduped: list[tuple[float, float]] = []
    for px, py in out:
        if not deduped or abs(px - deduped[-1][0]) > 1e-12 or abs(py - deduped[-1][1]) > 1e-12:
            deduped.append((px, py))
    if len(deduped) > 1 and abs(deduped[0][0] - deduped[-1][0]) <= 1e-12 and abs(deduped[0][1] - deduped[-1][1]) <= 1e-12:
        deduped.pop()
    return deduped


def _solve_tip_polygon_qp(
    xs: Sequence[float] | NDArray[Any],
    targets: Sequence[float] | NDArray[Any],
    lowers: Sequence[float] | NDArray[Any],
    uppers: Sequence[float] | NDArray[Any],
    tols: Sequence[float] | NDArray[Any],
    alpha_min: float,
    alpha_max: float,
    tick_size: float,
    extra_bounds: Sequence[tuple[float, float]],
    is_upper_cut: bool,
) -> Optional[dict[str, float]]:
    """Minimize sum w_i * (line(x_i) - target_i)^2 over the exact 2D convex feasible polygon."""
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
        math.isfinite(l_min)
        and math.isfinite(l_max)
        and math.isfinite(r_min)
        and math.isfinite(r_max)
        and math.isfinite(alpha_min)
        and math.isfinite(alpha_max)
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
    poly = clip_convex_polygon_halfplane(poly, alpha_min, -1.0, 0.0)
    poly = clip_convex_polygon_halfplane(poly, -alpha_max, 1.0, 0.0)
    if not poly:
        return None

    for i in range(1, n - 1):
        t_i = (float(xs[i]) - x0) / span
        s_i = 1.0 - t_i
        lo_i = float(lowers[i])
        hi_i = float(uppers[i])
        if not (math.isfinite(lo_i) and math.isfinite(hi_i)) or lo_i > hi_i + 1e-12:
            return None
        poly = clip_convex_polygon_halfplane(poly, -s_i, -t_i, -lo_i)
        if not poly:
            return None
        poly = clip_convex_polygon_halfplane(poly, s_i, t_i, hi_i)
        if not poly:
            return None

    for xc, bound_c in extra_bounds:
        t_c = (float(xc) - x0) / span
        s_c = 1.0 - t_c
        if is_upper_cut:
            poly = clip_convex_polygon_halfplane(poly, s_c, t_c, float(bound_c))
        else:
            poly = clip_convex_polygon_halfplane(poly, -s_c, -t_c, -float(bound_c))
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
        tgt_val = float(targets[i])
        if not (math.isfinite(w) and math.isfinite(tgt_val)):
            return None
        a_coef += w * s_i * s_i
        b_coef += w * s_i * t_i
        c_coef += w * t_i * t_i
        d_l += w * s_i * tgt_val
        d_r += w * t_i * tgt_val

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
        for xc, bound_c in extra_bounds:
            t_c = (float(xc) - x0) / span
            val = (1.0 - t_c) * yl + t_c * yr
            if is_upper_cut and val > float(bound_c) + eps:
                return False
            if not is_upper_cut and val < float(bound_c) - eps:
                return False
        return True

    det = a_coef * c_coef - b_coef * b_coef
    best_yl: Optional[float] = None
    best_yr: Optional[float] = None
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


def solve_high_tip_polygon_qp(
    xs: Sequence[float] | NDArray[Any],
    highs: Sequence[float] | NDArray[Any],
    lowers: Sequence[float] | NDArray[Any],
    uppers: Sequence[float] | NDArray[Any],
    tols: Sequence[float] | NDArray[Any],
    alpha_min: float,
    alpha_max: float,
    tick_size: float,
    extra_lower_bounds: Sequence[tuple[float, float]] = (),
) -> Optional[dict[str, float]]:
    """Minimize sum w_i * (line(x_i) - high_i)^2 over the exact 2D convex feasible polygon."""
    return _solve_tip_polygon_qp(
        xs=xs,
        targets=highs,
        lowers=lowers,
        uppers=uppers,
        tols=tols,
        alpha_min=alpha_min,
        alpha_max=alpha_max,
        tick_size=tick_size,
        extra_bounds=extra_lower_bounds,
        is_upper_cut=False,
    )


def solve_low_tip_polygon_qp(
    xs: Sequence[float] | NDArray[Any],
    lows: Sequence[float] | NDArray[Any],
    lowers: Sequence[float] | NDArray[Any],
    uppers: Sequence[float] | NDArray[Any],
    tols: Sequence[float] | NDArray[Any],
    alpha_min: float,
    alpha_max: float,
    tick_size: float,
    extra_upper_bounds: Sequence[tuple[float, float]] = (),
) -> Optional[dict[str, float]]:
    """Mirrored 2D QP minimizing weighted distance to `lows` over the exact feasible polygon."""
    return _solve_tip_polygon_qp(
        xs=xs,
        targets=lows,
        lowers=lowers,
        uppers=uppers,
        tols=tols,
        alpha_min=alpha_min,
        alpha_max=alpha_max,
        tick_size=tick_size,
        extra_bounds=extra_upper_bounds,
        is_upper_cut=True,
    )


def build_range_minimum_index(values: Sequence[float] | NDArray[np.float64]) -> tuple[NDArray[np.float64], ...]:
    """Build an immutable sparse table for exact O(1) inclusive range minima."""
    arr = np.asarray(values, dtype=float)
    levels: list[NDArray[np.float64]] = [arr]
    width = 1
    while width * 2 <= len(arr):
        previous = levels[-1]
        levels.append(np.minimum(previous[:-width], previous[width:]))
        width *= 2
    return tuple(levels)


def range_minimum(index: tuple[NDArray[np.float64], ...], start: int, end: int) -> Optional[float]:
    """Return the minimum on the half-open interval [start, end)."""
    length = int(end) - int(start)
    if length <= 0:
        return None
    level = length.bit_length() - 1
    width = 1 << level
    return float(min(index[level][start], index[level][end - width]))


def line_coverage_prefixes(
    high_values: Sequence[float] | NDArray[np.float64],
    tolerances: Sequence[float] | NDArray[np.float64],
    slope: float,
    intercept: float,
    start: int,
    coverage_ends: Sequence[int],
    cache: Optional[MutableMapping[Any, Any]] = None,
) -> dict[int, tuple[float, Optional[int]]]:
    """Check requested prefixes, extending cached append-only line scans when available."""
    ends = sorted({int(end) for end in coverage_ends})
    if not ends:
        return {}
    first, last = int(start), ends[-1]
    if first < 0 or last >= len(high_values) or first > last:
        return {end: (0.0, None) for end in ends}
    line_key = (first, float(slope), float(intercept))
    checkpoints: Optional[dict[int, tuple[float, Optional[int]]]] = None
    if cache is not None:
        entry: dict[str, Any] | None = cache.get(line_key)
        if entry is None:
            entry = {"checkpoints": {}}
            cache[line_key] = entry
        elif isinstance(cache, OrderedDict) or hasattr(cache, "move_to_end"):
            getattr(cache, "move_to_end")(line_key)
        checkpoints = entry["checkpoints"]
    result: dict[int, tuple[float, Optional[int]]] = {}
    high_arr = (
        high_values
        if isinstance(high_values, np.ndarray) and high_values.dtype == np.float64
        else np.asarray(high_values, dtype=float)
    )
    tol_arr = (
        tolerances
        if isinstance(tolerances, np.ndarray) and tolerances.dtype == np.float64
        else np.asarray(tolerances, dtype=float)
    )
    for end in ends:
        cached = checkpoints.get(end) if checkpoints is not None else None
        if cached is not None:
            maximum, worst_index = cached
        else:
            prior_ends = [value for value in checkpoints if value < end] if checkpoints is not None else []
            if prior_ends and checkpoints is not None:
                prior_end = max(prior_ends)
                maximum, worst_index = checkpoints[prior_end]
                scan_start = prior_end + 1
            else:
                maximum, worst_index = -math.inf, None
                scan_start = first
            indexes = np.arange(scan_start, end + 1, dtype=int)
            highs = high_arr[scan_start : end + 1]
            allowances = tol_arr[scan_start : end + 1]
            excesses = highs - (float(slope) * indexes + float(intercept)) - allowances
            excesses = np.where(np.isfinite(highs) & np.isfinite(allowances), excesses, -math.inf)
            if len(excesses):
                local_position = int(np.argmax(excesses))
                local_maximum = float(excesses[local_position])
                if local_maximum > maximum:
                    maximum = local_maximum
                    worst_index = scan_start + local_position
            if checkpoints is not None:
                checkpoints[end] = (float(maximum), worst_index)
        result[end] = (max(0.0, float(maximum)), worst_index)
    if cache is not None and hasattr(cache, "popitem"):
        while len(cache) > 512:
            try:
                cache.popitem(last=False)  # type: ignore[call-arg]
            except TypeError:
                break
    return result
