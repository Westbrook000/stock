"""Causal detector for structure-free pure neckline bottoms."""

from __future__ import annotations

from bisect import bisect_left
import calendar
from collections import defaultdict
from copy import deepcopy
from datetime import date as _date
import math

import numpy as np

from ._accel import (
    accel_available,
    create_max_touch_cache,
    discover_and_solve_max_touch_candidates,
    discover_max_touch_sets,
    free_max_touch_cache,
    solve_high_tip_cutting_plane,
)
from .indicators import volume_ratio
from .patterns import invalidation_atr_buffer
from .main_bottoms import (
    MAIN_RULES,
    _line_coverage_prefixes,
    _same_neckline_boundary_phase,
    _subtract_calendar_years_str,
)
from .patterns import _at, _line
from .schemas import Pattern, Pivot
from .structure_boundary import FrozenBoundary, first_buffered_crossing

SOURCE_RULE_VERSION = str(MAIN_RULES.get("source_rule_version", "unknown"))


def _add_calendar_months_str(date_str: str, months: int) -> str:
    year, month, day = map(int, str(date_str)[:10].split("-"))
    total_months = year * 12 + (month - 1) + int(months)
    target_year = total_months // 12
    target_month = (total_months % 12) + 1
    max_day = calendar.monthrange(target_year, target_month)[1]
    return f"{target_year:04d}-{target_month:02d}-{min(day, max_day):02d}"


def _days_between_str(d1: str, d2: str) -> int:
    return (_date.fromisoformat(str(d2)[:10]) - _date.fromisoformat(str(d1)[:10])).days


def _mid_date_str(d1: str, d2: str) -> str:
    start = _date.fromisoformat(str(d1)[:10])
    end = _date.fromisoformat(str(d2)[:10])
    return _date.fromordinal(start.toordinal() + max((end - start).days // 2, 0)).isoformat()


def _pivot_scale_strength(pivot: Pivot) -> float:
    try:
        return float(str(pivot.scale).split("ATR")[0])
    except (TypeError, ValueError):
        return 0.0


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = weights[order]
    total_w = float(np.sum(w_sorted))
    if total_w <= 0:
        return float(np.median(v_sorted))
    cum_w = np.cumsum(w_sorted)
    idx = int(np.searchsorted(cum_w, 0.5 * total_w, side="left"))
    idx = min(max(idx, 0), len(v_sorted) - 1)
    return float(v_sorted[idx])


def _refit_inlier_line(
    xs,
    ys,
    tols,
    max_rise: float,
    max_decline: float,
    flat_snap_decline: float,
    tick_size: float,
    reject_rising_slope: bool = False,
):
    n = len(xs)
    if n < 2:
        return None
    ws = [0.0] * n
    sw = 0.0
    sx = 0.0
    sy = 0.0
    for i in range(n):
        t = float(tols[i])
        if t < tick_size:
            t = tick_size
        w = 1.0 / (t * t)
        ws[i] = w
        sw += w
        sx += w * float(xs[i])
        sy += w * float(ys[i])
    if sw <= 0.0:
        return None
    xm = sx / sw
    ym = sy / sw
    denom = 0.0
    num = 0.0
    for i in range(n):
        dx = float(xs[i]) - xm
        w = ws[i]
        denom += w * dx * dx
        num += w * dx * (float(ys[i]) - ym)
    if denom <= 1e-12:
        return {"slope": 0.0, "intercept": _weighted_median(np.asarray(ys, dtype=float), np.asarray(ws, dtype=float))}
    slope = num / denom
    intercept = ym - slope * xm
    start_v = slope * float(xs[0]) + intercept
    end_v = slope * float(xs[-1]) + intercept
    if start_v <= 0.0 or end_v <= 0.0:
        return None
    rel_change = (end_v - start_v) / start_v
    rise_limit = 0.0 if reject_rising_slope else max_rise
    if rel_change > rise_limit or -rel_change > max_decline:
        return None
    if flat_snap_decline > 0.0 and rel_change >= -flat_snap_decline:
        return {"slope": 0.0, "intercept": _weighted_median(np.asarray(ys, dtype=float), np.asarray(ws, dtype=float))}
    return {"slope": slope, "intercept": intercept}


def _solve_corridor_wls(
    xs,
    ys,
    tols,
    l_min: float,
    l_max: float,
    r_min: float,
    r_max: float,
    max_rise: float,
    max_decline: float,
    tick_size: float,
    reject_rising_slope: bool = True,
):
    """Exact closed-form 2D convex QP WLS constrained to [l_min, l_max] x [r_min, r_max] and slope bounds."""
    n = len(xs)
    if n < 2:
        return None
    x0 = float(xs[0])
    x1 = float(xs[-1])
    span = x1 - x0
    if span <= 0.0:
        return None
    l_min = float(l_min)
    l_max = float(l_max)
    r_min = float(r_min)
    r_max = float(r_max)
    if l_min <= 0.0 or r_min <= 0.0 or l_min > l_max + 1e-12 or r_min > r_max + 1e-12:
        return None
    if l_max < l_min:
        l_max = l_min
    if r_max < r_min:
        r_max = r_min

    alpha_min = max(1e-6, 1.0 - float(max_decline))
    alpha_max = 1.0 if reject_rising_slope else (1.0 + float(max_rise))
    if alpha_min > alpha_max + 1e-12:
        return None
    if max(l_min, r_min / alpha_max) > min(l_max, r_max / alpha_min) + 1e-12:
        return None

    a_coef = 0.0
    b_coef = 0.0
    c_coef = 0.0
    d_l = 0.0
    d_r = 0.0
    for i in range(n):
        t = (float(xs[i]) - x0) / span
        s = 1.0 - t
        tol = float(tols[i])
        if tol < tick_size:
            tol = tick_size
        w = 1.0 / (tol * tol)
        yi = float(ys[i])
        a_coef += w * s * s
        b_coef += w * s * t
        c_coef += w * t * t
        d_l += w * s * yi
        d_r += w * t * yi

    det = a_coef * c_coef - b_coef * b_coef
    if det <= 1e-18 or a_coef <= 1e-18 or c_coef <= 1e-18:
        return None

    def _feasible(yl: float, yr: float) -> bool:
        return (
            l_min - 1e-12 <= yl <= l_max + 1e-12
            and r_min - 1e-12 <= yr <= r_max + 1e-12
            and alpha_min * yl - 1e-12 <= yr <= alpha_max * yl + 1e-12
        )

    def _obj(yl: float, yr: float) -> float:
        return (
            a_coef * yl * yl
            + 2.0 * b_coef * yl * yr
            + c_coef * yr * yr
            - 2.0 * d_l * yl
            - 2.0 * d_r * yr
        )

    yl_u = (c_coef * d_l - b_coef * d_r) / det
    yr_u = (a_coef * d_r - b_coef * d_l) / det
    if _feasible(yl_u, yr_u):
        best_yl, best_yr = yl_u, yr_u
    else:
        best_val = math.inf
        best_yl = None
        best_yr = None

        def _consider(yl: float, yr: float):
            nonlocal best_val, best_yl, best_yr
            if _feasible(yl, yr):
                val = _obj(yl, yr)
                if val < best_val:
                    best_val = val
                    best_yl = yl
                    best_yr = yr

        # Edges y_L = l_min and y_L = l_max
        for yl_fixed in (l_min, l_max):
            lo = max(r_min, alpha_min * yl_fixed)
            hi = min(r_max, alpha_max * yl_fixed)
            if lo <= hi + 1e-12:
                hi_c = max(lo, hi)
                yr_opt = (d_r - b_coef * yl_fixed) / c_coef
                _consider(yl_fixed, min(max(yr_opt, lo), hi_c))

        # Edges y_R = r_min and y_R = r_max
        for yr_fixed in (r_min, r_max):
            lo = max(l_min, yr_fixed / alpha_max)
            hi = min(l_max, yr_fixed / alpha_min)
            if lo <= hi + 1e-12:
                hi_c = max(lo, hi)
                yl_opt = (d_l - b_coef * yr_fixed) / a_coef
                _consider(min(max(yl_opt, lo), hi_c), yr_fixed)

        # Slope edges y_R = alpha_min * y_L and y_R = alpha_max * y_L
        for alpha in (alpha_min, alpha_max):
            lo = max(l_min, r_min / alpha)
            hi = min(l_max, r_max / alpha)
            if lo <= hi + 1e-12:
                hi_c = max(lo, hi)
                q = a_coef + 2.0 * alpha * b_coef + alpha * alpha * c_coef
                if q > 1e-18:
                    yl_opt = min(max((d_l + alpha * d_r) / q, lo), hi_c)
                    _consider(yl_opt, alpha * yl_opt)

        if best_yl is None or best_yr is None:
            return None

    if abs(best_yr - best_yl) <= 1e-12:
        return {"slope": 0.0, "intercept": float(best_yl)}
    slope = (best_yr - best_yl) / span
    intercept = best_yl - slope * x0
    return {"slope": float(slope), "intercept": float(intercept)}


def _clip_convex_polygon_halfplane(poly: list[tuple[float, float]], a: float, b: float, c: float):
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


def _solve_high_tip_polygon_qp(
    xs,
    highs,
    lowers,
    uppers,
    tols,
    alpha_min: float,
    alpha_max: float,
    tick_size: float,
    extra_lower_bounds=(),
):
    """Minimize sum w_i * (line(x_i) - high_i)^2 over the exact 2D convex feasible polygon."""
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
    # Slope bounds: alpha_min * yL <= yR <= alpha_max * yL
    poly = _clip_convex_polygon_halfplane(poly, alpha_min, -1.0, 0.0)
    poly = _clip_convex_polygon_halfplane(poly, -alpha_max, 1.0, 0.0)
    if not poly:
        return None

    # Interior touch corridor bounds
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

    # Extra non-touch cutting-plane lower bounds: s_c * yL + t_c * yR >= floor_c
    for xc, floor_c in extra_lower_bounds:
        t_c = (float(xc) - x0) / span
        s_c = 1.0 - t_c
        poly = _clip_convex_polygon_halfplane(poly, -s_c, -t_c, -float(floor_c))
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
        hi_val = float(highs[i])
        if not (math.isfinite(w) and math.isfinite(hi_val)):
            return None
        a_coef += w * s_i * s_i
        b_coef += w * s_i * t_i
        c_coef += w * t_i * t_i
        d_l += w * s_i * hi_val
        d_r += w * t_i * hi_val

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
        for xc, floor_c in extra_lower_bounds:
            t_c = (float(xc) - x0) / span
            val = (1.0 - t_c) * yl + t_c * yr
            if val < float(floor_c) - eps:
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


class PureNecklineTracker:
    """Strictly causal pure-neckline bottom recognizer with zero W/IHS structure rules."""

    def __init__(self, code, kind, timeframe, tick_size, config, recognition_context,
                 prior_price_context=None):
        self.code = str(code)
        self.kind = str(kind)
        self.timeframe = str(timeframe)
        self.tick_size = max(float(tick_size), 1e-6)
        self.config = config
        self.recognition_context = deepcopy(recognition_context or {})
        self.prior_price_context = prior_price_context or {}

        self.weekly = self.timeframe in {"1w", "weekly", "week"}
        self.window_years = int(MAIN_RULES.get("timeframes", {}).get(self.timeframe, {}).get(
            "structure_window_calendar_years", 10 if self.weekly else 5))
        neckline_rules = MAIN_RULES.get("neckline_tests", {})
        self.min_gap = int(neckline_rules.get(
            "minimum_separation_weekly_bars" if self.weekly else "minimum_separation_daily_sessions",
            2 if self.weekly else 10))
        self.min_departure_atr = float(neckline_rules.get("minimum_departure_atr", 1.0))
        self.tolerance_atr = float(neckline_rules.get("tolerance_atr", 0.5))
        self.min_tol_ticks = int(neckline_rules.get("minimum_tolerance_ticks", 2))

        breakout_rules = MAIN_RULES.get("breakout", {})
        self.breakout_buffer_atr = float(breakout_rules.get("close_buffer_previous_atr_multiple", 1.0))
        self.breakout_min_ticks = int(breakout_rules.get("minimum_buffer_ticks", 2))

        self.min_tests = int(config.pure_neckline_min_tests)
        self.min_duration_months = (
            12 if self.weekly else int(config.pure_neckline_min_duration_months)
        )
        self.min_touch_span_days = int(config.pure_neckline_min_touch_span_days)
        self.max_last_touch_age_days = int(config.pure_neckline_max_last_touch_age_days)
        self.max_history_position = float(config.pure_neckline_max_history_position)
        self.min_pre_drawdown = float(config.pure_neckline_min_pre_drawdown)
        self.pre_drawdown_years = int(config.pure_neckline_pre_drawdown_years)
        self.min_relative_height = float(config.pure_neckline_min_relative_height)
        self.max_relative_height = float(config.pure_neckline_max_relative_height)
        self.max_decline = float(config.pure_neckline_max_decline)
        self.max_rise = float(config.pure_neckline_max_rise)
        self.min_touch_span_months = (
            12
            if (self.weekly and int(config.pure_neckline_min_touch_span_months) > 0)
            else int(config.pure_neckline_min_touch_span_months)
        )
        self.enforce_overall_maturity = bool(config.pure_neckline_enforce_overall_maturity)
        self.interior_pos_min = (
            None
            if config.pure_neckline_interior_pos_min is None
            else float(config.pure_neckline_interior_pos_min)
        )
        self.interior_pos_max = (
            None
            if config.pure_neckline_interior_pos_max is None
            else float(config.pure_neckline_interior_pos_max)
        )
        self.dual_track_coverage = bool(config.pure_neckline_dual_track_coverage)
        self.max_wick_pierce_bars = int(config.pure_neckline_max_wick_pierce_bars)
        self.max_wick_pierce_atr = float(config.pure_neckline_max_wick_pierce_atr)
        self.enable_inlier_refit = bool(config.pure_neckline_enable_inlier_refit)
        self.refit_band_ratio = float(config.pure_neckline_refit_band_ratio)
        self.flat_snap_decline = float(config.pure_neckline_flat_snap_decline)
        self.reject_rising_slope = bool(config.pure_neckline_reject_rising_slope)
        self.refit_require_valid_pair = bool(config.pure_neckline_refit_require_valid_pair)
        self.refit_corridor_box = bool(config.pure_neckline_refit_corridor_box)
        self.refit_corridor_pad_atr_ratio = float(config.pure_neckline_refit_corridor_pad_atr_ratio)
        self.pair_mixed_anchors = bool(config.pure_neckline_pair_mixed_anchors)
        self.max_touch_mode = bool(config.pure_neckline_max_touch_mode)
        self.unlimited_wick_pierce_bars = bool(config.pure_neckline_unlimited_wick_pierce_bars)
        self.use_annualized_slope = bool(config.pure_neckline_use_annualized_slope)
        self.max_annual_decline = float(config.pure_neckline_max_annual_decline)
        self.max_annual_rise = float(config.pure_neckline_max_annual_rise)
        self.max_cumulative_decline = float(config.pure_neckline_max_cumulative_decline)
        self.max_cumulative_rise = float(config.pure_neckline_max_cumulative_rise)

        # Incremental causal prefix extremes
        self.prefix_min_low = np.inf
        self.prefix_max_high = -np.inf
        self.last_bar_index = -1

        # Incremental caches & lifecycle state
        self._pair_line_cache = {}
        self._dead_pairs = set()
        self._built_candidate_cache = {}
        self._dual_cov_cache = {}
        self._refit_line_cache = {}
        self._max_touch_solve_cache = {}
        self._body_top_len = -1
        self._body_top_arr = None
        self._date_ord_cache = {}
        self._plus_months_ord_cache = {}
        self._accel_cache = create_max_touch_cache() if self.max_touch_mode else None
        self.active_candidates = []
        self.consumed_phases = []
        self._consumed_revision = 0
        self._consumed_by_line = defaultdict(list)
        self._consumed_by_pivot = defaultdict(list)
        self.confirmed_patterns = []

    def __del__(self):
        cache = getattr(self, "_accel_cache", None)
        if cache:
            self._accel_cache = None
            free_max_touch_cache(cache)

    def on_bar(self, index: int, high: float, low: float):
        if np.isfinite(low) and low < self.prefix_min_low:
            self.prefix_min_low = float(low)
        if np.isfinite(high) and high > self.prefix_max_high:
            self.prefix_max_high = float(high)
        self.last_bar_index = int(index)

    @staticmethod
    def _line_bin(line: dict):
        return (int(math.floor(float(line["slope"]) * 1e6)),
                int(math.floor(float(line["intercept"]) * 1e4)))

    def _matching_consumed_phases(self, line: dict, pivot_indices, current_index: int):
        """Yield only consumed phases that could possibly match via exact line or >=2 shared pivots."""
        if not self.consumed_phases:
            return
        seen_ids = set()
        bs, bi = self._line_bin(line)
        for ds in (-1, 0, 1):
            for di in (-1, 0, 1):
                for phase in self._consumed_by_line.get((bs + ds, bi + di), ()):
                    pid = id(phase)
                    if pid in seen_ids:
                        continue
                    seen_ids.add(pid)
                    c_idx = phase.get("consumed_index")
                    if c_idx is not None and int(c_idx) >= current_index:
                        continue
                    yield phase
        counts = {}
        for idx in pivot_indices:
            for phase in self._consumed_by_pivot.get(int(idx), ()):
                pid = id(phase)
                if pid in seen_ids:
                    continue
                cnt = counts.get(pid, 0) + 1
                if cnt == 2:
                    seen_ids.add(pid)
                    c_idx = phase.get("consumed_index")
                    if c_idx is not None and int(c_idx) >= current_index:
                        continue
                    yield phase
                else:
                    counts[pid] = cnt

    def _is_consumed_light(self, line: dict, pivot_indices, tests: list, current_index: int) -> bool:
        if not self.consumed_phases:
            return False
        probe = {"line": line, "tests": tests}
        for phase in self._matching_consumed_phases(line, pivot_indices, current_index):
            if _same_neckline_boundary_phase(phase, probe, self.tick_size):
                return True
        return False

    def _is_consumed(self, candidate: dict, current_index: int) -> bool:
        if not self.consumed_phases:
            return False
        pivot_indices = candidate.get("_pivot_indices")
        if pivot_indices is None:
            pivot_indices = [int(t["pivot_index"]) for t in candidate["tests"]]
        for phase in self._matching_consumed_phases(candidate["line"], pivot_indices, current_index):
            if _same_neckline_boundary_phase(phase, candidate, self.tick_size):
                return True
        return False

    def _remember_consumed_light(self, line: dict, tests: list, consumed_index: int,
                                 atr_values, reason: str, candidate_id: str):
        pivot_indices = [int(t["pivot_index"]) for t in tests]
        if self._is_consumed_light(line, pivot_indices, tests, int(consumed_index) + 10**9):
            return
        known_atr = (
            float(atr_values[consumed_index])
            if 0 <= consumed_index < len(atr_values) and np.isfinite(atr_values[consumed_index])
            else 0.0
        )
        phase = {
            "line": dict(line),
            "tests": list(tests),
            "consumed_index": int(consumed_index),
            "phase_tolerance": max(self.min_tol_ticks * self.tick_size, self.tolerance_atr * known_atr),
            "candidate_id": candidate_id,
            "reason": reason,
        }
        self.consumed_phases.append(phase)
        self._consumed_revision += 1
        self._consumed_by_line[self._line_bin(line)].append(phase)
        for p_idx in set(pivot_indices):
            self._consumed_by_pivot[p_idx].append(phase)

    def _remember_consumed(self, candidate: dict, consumed_index: int, atr_values, reason: str):
        self._remember_consumed_light(
            candidate["line"], candidate["tests"], consumed_index, atr_values, reason,
            candidate["candidate_id"],
        )

    def _qualify_slope_prices(self, left_idx: int, left_price: float, right_idx: int, right_price: float):
        base = _line((left_idx, float(left_price)), (right_idx, float(right_price)))
        start_val = _at(base, left_idx)
        end_val = _at(base, right_idx)
        if start_val <= 0 or end_val <= 0:
            return None
        rel_change = (end_val - start_val) / start_val
        rise_limit = 0.0 if self.reject_rising_slope else self.max_rise
        if rel_change > rise_limit:
            return None
        if rel_change > 0:
            return {"slope": 0.0, "intercept": (start_val + end_val) / 2.0}
        if -rel_change > self.max_decline:
            return None
        return base

    def _slope_bounds_for_dates(self, start_date: str, end_date: str) -> tuple[float, float]:
        """Return allowed cumulative relative change (r_min, r_max) for the calendar span."""
        if not self.use_annualized_slope:
            rise_limit = 0.0 if self.reject_rising_slope else self.max_rise
            return (-self.max_decline, rise_limit)
        years = max(_days_between_str(start_date, end_date), 1) / 365.0
        r_min = max(-self.max_cumulative_decline, -self.max_annual_decline * years)
        r_max = min(self.max_cumulative_rise, self.max_annual_rise * years)
        return (r_min, r_max)

    def _qualify_slope(self, left: Pivot, right: Pivot):
        return self._qualify_slope_prices(int(left.index), float(left.price), int(right.index), float(right.price))

    def _date_ord(self, date_str: str) -> int:
        cached = self._date_ord_cache.get(date_str)
        if cached is None:
            cached = _date.fromisoformat(date_str[:10]).toordinal()
            self._date_ord_cache[date_str] = cached
        return cached

    def _plus_months_ord(self, date_str: str, months: int) -> int:
        key = (date_str, months)
        cached = self._plus_months_ord_cache.get(key)
        if cached is None:
            cached = _date.fromisoformat(_add_calendar_months_str(date_str, months)[:10]).toordinal()
            self._plus_months_ord_cache[key] = cached
        return cached

    def _get_body_top_arr(self, session, close_arr: np.ndarray) -> np.ndarray:
        n = len(close_arr)
        if self._body_top_arr is not None and self._body_top_len == n:
            return self._body_top_arr
        open_arr = session._cached_float_array("_open_arr_cache", session.open_values)
        body_top = np.where(np.isfinite(open_arr) & np.isfinite(close_arr), np.maximum(open_arr, close_arr), close_arr)
        self._body_top_arr = body_top
        self._body_top_len = n
        return body_top

    def _check_dual_track_coverage(
        self, body_top_arr: np.ndarray, high_arr: np.ndarray, atr_arr: np.ndarray,
        tolerances: np.ndarray, slope: float, intercept: float, start_idx: int, end_idx: int,
    ):
        ckey = (float(slope), float(intercept), int(start_idx), int(end_idx))
        cached = self._dual_cov_cache.get(ckey)
        if cached is not None:
            return cached
        if len(self._dual_cov_cache) > 50000:
            self._dual_cov_cache.clear()
        idx = np.arange(start_idx, end_idx + 1, dtype=float)
        line_vals = slope * idx + intercept
        tol_seg = tolerances[start_idx:end_idx + 1]
        body_seg = body_top_arr[start_idx:end_idx + 1]
        body_excess = body_seg - (line_vals + tol_seg)
        body_finite = np.isfinite(body_excess)
        max_body_excess = float(np.max(body_excess[body_finite])) if np.any(body_finite) else 0.0
        if max_body_excess > 1e-12:
            res = (False, max_body_excess, 0, 0.0)
            self._dual_cov_cache[ckey] = res
            return res

        high_seg = high_arr[start_idx:end_idx + 1]
        wick_excess = high_seg - (line_vals + tol_seg)
        pierce_mask = np.isfinite(wick_excess) & (wick_excess > 1e-12)
        pierce_count = int(np.count_nonzero(pierce_mask))
        if pierce_count == 0:
            res = (True, max_body_excess, 0, 0.0)
            self._dual_cov_cache[ckey] = res
            return res
        if not self.unlimited_wick_pierce_bars and pierce_count > self.max_wick_pierce_bars:
            res = (False, max_body_excess, pierce_count, math.inf)
            self._dual_cov_cache[ckey] = res
            return res

        max_atr_ratio = 0.0
        passed = True
        for rel_p in np.flatnonzero(pierce_mask):
            raw_over = float(high_seg[rel_p] - line_vals[rel_p])
            abs_idx = start_idx + int(rel_p)
            atr_val = float(atr_arr[abs_idx]) if abs_idx < len(atr_arr) else math.nan
            if math.isfinite(atr_val) and atr_val > 0:
                ratio = raw_over / atr_val
                if ratio > max_atr_ratio:
                    max_atr_ratio = ratio
                if ratio > self.max_wick_pierce_atr + 1e-12:
                    passed = False
                    break
            else:
                fallback_cap = max(float(tol_seg[rel_p]), 3.0 * self.tick_size)
                if raw_over > fallback_cap + 1e-12:
                    passed = False
                    break
        res = (passed, max_body_excess, pierce_count, float(max_atr_ratio))
        self._dual_cov_cache[ckey] = res
        return res

    def _group_independent_touches(
        self, pool, base_pos: int, match_offsets: np.ndarray,
        sub_prices: np.ndarray, sub_body: np.ndarray | None, sub_tol: np.ndarray,
        deviations: np.ndarray, use_body: np.ndarray | None,
        slope: float, intercept: float, pair_min_low: dict, atr_arr: np.ndarray,
    ):
        grouped = []
        for off in match_offsets:
            off_i = int(off)
            pivot = pool[base_pos + off_i]
            tol = float(sub_tol[off_i])
            dev = float(deviations[off_i])
            t_kind = "body" if (use_body is not None and bool(use_body[off_i])) else "high"
            m_level = float(sub_body[off_i]) if t_kind == "body" else float(sub_prices[off_i])
            if grouped:
                prev = grouped[-1][0]
                if pivot.index - prev.index < self.min_gap:
                    continue
                between_low = pair_min_low.get((prev.index, pivot.index), math.inf)
                if not math.isfinite(between_low):
                    continue
                departure = min(slope * prev.index + intercept, slope * pivot.index + intercept) - between_low
                prev_atr = atr_arr[prev.confirmed_at] if prev.confirmed_at < len(atr_arr) else math.nan
                cur_atr = atr_arr[pivot.confirmed_at] if pivot.confirmed_at < len(atr_arr) else math.nan
                ref_atr = max(
                    float(prev_atr) if math.isfinite(prev_atr) else 0.0,
                    float(cur_atr) if math.isfinite(cur_atr) else 0.0,
                )
                if ref_atr <= 0 or departure < self.min_departure_atr * ref_atr:
                    continue
            grouped.append((pivot, tol, dev, t_kind, m_level))
        return grouped

    def _register_candidate(
        self, grouped, line: dict, anchor_mode: str, fit_source: str,
        current_index: int, date_strings: list, high_arr: np.ndarray, close_arr: np.ndarray,
        atr_arr: np.ndarray, body_top_arr: np.ndarray | None, tolerances: np.ndarray,
        pair_min_low: dict, cov_cache, cross_cache, cand_by_sig: dict,
        min_frozen_index: int = -1, gain_check_against: dict | None = None,
    ) -> dict | None:
        if len(grouped) < self.min_tests:
            return None
        first_p = grouped[0][0]
        last_p = grouped[-1][0]
        first_date = date_strings[first_p.index]
        last_date = date_strings[last_p.index]
        touch_span_days = _days_between_str(first_date, last_date)
        if self.min_touch_span_months > 0:
            if last_date < _add_calendar_months_str(first_date, self.min_touch_span_months):
                return None
        elif touch_span_days < self.min_touch_span_days:
            return None
        if touch_span_days <= 0:
            return None

        if self.interior_pos_min is not None or self.interior_pos_max is not None:
            lo = 0.0 if self.interior_pos_min is None else self.interior_pos_min
            hi = 1.0 if self.interior_pos_max is None else self.interior_pos_max
            interior_positions = [
                _days_between_str(first_date, date_strings[entry[0].index]) / touch_span_days
                for entry in grouped[1:-1]
            ]
            if not interior_positions or not any(
                (lo - 1e-9 <= u <= hi + 1e-9)
                and (u < 1.0 - 1e-9 if hi >= 1.0 - 1e-9 else True)
                for u in interior_positions
            ):
                return None

        slope = float(line["slope"])
        intercept = float(line["intercept"])
        frozen_index = max(max(entry[0].confirmed_at for entry in grouped), int(min_frozen_index))
        residual = float(np.mean([dev / tol for _, tol, dev, _, _ in grouped]))

        if gain_check_against is not None:
            base_n = len(gain_check_against["tests"])
            if len(grouped) < base_n:
                return None
            if len(grouped) == base_n:
                new_right_level = slope * last_p.index + intercept
                base_line = gain_check_against["line"]
                base_right_level = (
                    float(base_line["slope"]) * gain_check_against["last_pivot"].index
                    + float(base_line["intercept"])
                )
                if not (
                    residual < float(gain_check_against["residual"]) * 0.85
                    and new_right_level <= base_right_level + 1e-9
                ):
                    return None

        if self.dual_track_coverage:
            cov_ok, max_excess, wick_pierce_count, max_wick_atr = self._check_dual_track_coverage(
                body_top_arr, high_arr, atr_arr, tolerances,
                slope, intercept, first_p.index, frozen_index,
            )
            if not cov_ok:
                return None
        else:
            coverage = _line_coverage_prefixes(
                high_arr, tolerances, slope, intercept, first_p.index, [frozen_index],
                cache=cov_cache,
            )
            max_excess, _ = coverage[frozen_index]
            if max_excess > 1e-12:
                return None
            wick_pierce_count = 0
            max_wick_atr = 0.0

        light_tests = [
            {
                "pivot_index": int(p.index),
                "known_index": int(p.confirmed_at),
            }
            for p, _, _, _, _ in grouped
        ]
        cand_id = "pure-neck-" + "-".join(str(p.index) for p, _, _, _, _ in grouped)

        if frozen_index < current_index - 1:
            boundary = FrozenBoundary("audit", slope, intercept)
            first_cross = first_buffered_crossing(
                close_arr, atr_arr, boundary, frozen_index + 1, current_index - 1,
                self.tick_size, cross_cache,
                buffer_multiple=self.breakout_buffer_atr,
                minimum_ticks=float(self.breakout_min_ticks),
            )
            if first_cross is not None:
                self._remember_consumed_light(
                    line, light_tests, first_cross, atr_arr,
                    "prior_buffered_crossing_consumed", cand_id,
                )
                return None

        pivot_idx_tuple = tuple(int(p.index) for p, _, _, _, _ in grouped)
        if self._is_consumed_light(line, pivot_idx_tuple, light_tests, current_index):
            return None
        if self.max_touch_mode:
            score = (
                -len(grouped),
                residual,
                -touch_span_days,
                -last_p.index,
                first_p.index,
            )
            cache_key = (
                tuple((int(p.index), float(p.price), int(p.confirmed_at), tk, ml) for p, _, _, tk, ml in grouped),
                frozen_index, slope, intercept, anchor_mode, fit_source,
                int(wick_pierce_count), round(float(max_wick_atr), 6),
            )
        elif self.dual_track_coverage:
            score = (
                -len(grouped),
                -touch_span_days,
                int(wick_pierce_count),
                residual,
                -last_p.index,
                first_p.index,
            )
            cache_key = (
                tuple((int(p.index), float(p.price), int(p.confirmed_at), tk, ml) for p, _, _, tk, ml in grouped),
                frozen_index, slope, intercept, anchor_mode, fit_source,
                int(wick_pierce_count), round(float(max_wick_atr), 6),
            )
        else:
            score = (
                -len(grouped),
                -touch_span_days,
                residual,
                -last_p.index,
                first_p.index,
            )
            cache_key = (
                tuple((int(p.index), float(p.price), int(p.confirmed_at)) for p, _, _, _, _ in grouped),
                frozen_index, slope, intercept,
            )
        candidate = self._built_candidate_cache.get(cache_key)
        if candidate is None:
            span_bars = last_p.index - first_p.index
            tests = []
            body_touch_count = 0
            for pos_t, (pivot, tol, dev, t_kind, m_level) in enumerate(grouped):
                if t_kind == "body":
                    body_touch_count += 1
                adj_dep = []
                for adj_idx in (pos_t - 1, pos_t):
                    if 0 <= adj_idx < len(grouped) - 1:
                        p0, p1 = grouped[adj_idx][0], grouped[adj_idx + 1][0]
                        b_low = pair_min_low.get((p0.index, p1.index), math.inf)
                        a0, a1 = atr_arr[p0.confirmed_at], atr_arr[p1.confirmed_at]
                        ref = max(float(a0) if math.isfinite(a0) else 0.0, float(a1) if math.isfinite(a1) else 0.0)
                        if math.isfinite(b_low) and ref > 0:
                            adj_dep.append((min(_at(line, p0.index), _at(line, p1.index)) - b_low) / ref)
                test_entry = {
                    "group_id": f"neck-touch-{pivot.index}",
                    "pair_id": cand_id,
                    "pivot_index": int(pivot.index),
                    "pivot_date": date_strings[pivot.index],
                    "known_index": int(pivot.confirmed_at),
                    "known_date": date_strings[pivot.confirmed_at],
                    "pivot_scale": pivot.scale,
                    "level": float(m_level if self.dual_track_coverage else pivot.price),
                    "departure_atr": float(min(adj_dep)) if adj_dep else 0.0,
                    "tolerance": float(tol),
                    "normalized_residual": float(dev / tol) if tol > 0 else 0.0,
                    "valid": True,
                    "source_pivot_indices": [int(pivot.index)],
                    "line": dict(line),
                    "independent_test_count": len(grouped),
                    "test_span_bars": int(span_bars),
                    "coverage_start_index": int(first_p.index),
                    "coverage_start_date": date_strings[first_p.index],
                    "coverage_end_index": int(frozen_index),
                    "coverage_end_date": date_strings[frozen_index],
                    "coverage_max_excess": float(max_excess),
                }
                if self.dual_track_coverage:
                    test_entry["touch_price_kind"] = t_kind
                tests.append(test_entry)
            candidate = {
                "candidate_id": cand_id,
                "line": dict(line),
                "tests": tests,
                "_pivot_indices": frozenset(pivot_idx_tuple),
                "first_pivot": first_p,
                "last_pivot": last_p,
                "first_date": date_strings[first_p.index],
                "last_date": date_strings[last_p.index],
                "maturity_date": _add_calendar_months_str(date_strings[first_p.index], self.min_duration_months),
                "frozen_index": int(frozen_index),
                "frozen_date": date_strings[frozen_index],
                "touch_span_days": int(touch_span_days),
                "residual": float(residual),
                "score": score,
                "anchor_mode": anchor_mode,
                "fit_source": fit_source,
                "wick_pierce_count": int(wick_pierce_count),
                "max_wick_pierce_atr": float(max_wick_atr),
                "body_touch_count": int(body_touch_count),
            }
            self._built_candidate_cache[cache_key] = candidate

        existing = cand_by_sig.get(pivot_idx_tuple)
        if existing is None or candidate["score"] < existing["score"]:
            cand_by_sig[pivot_idx_tuple] = candidate
        return candidate

    def refresh_candidates(self, session, current_index: int):
        """Rebuild eligible pure-neckline candidates when causal pressure highs update."""
        date_strings = session.date_strings
        if current_index < 2 or not session.pressure["pivots"]:
            return
        cutoff_str = _subtract_calendar_years_str(date_strings[current_index], self.window_years)
        search_start = bisect_left(date_strings, cutoff_str)

        by_location = {}
        for pivots in session.scale_pivots.values():
            for pivot in pivots:
                if pivot.kind != "high" or pivot.index < search_start:
                    continue
                cur = by_location.get(pivot.index)
                if cur is None or _pivot_scale_strength(pivot) > _pivot_scale_strength(cur):
                    by_location[pivot.index] = pivot

        unique_highs = {}
        for pivot in session.pressure["pivots"]:
            if pivot.kind != "high" or pivot.index < search_start or pivot.confirmed_at > current_index:
                continue
            main = by_location.get(pivot.index)
            price = float(main.price) if main is not None else float(pivot.price)
            merged = Pivot(
                pivot.index, pivot.date, price, "high",
                pivot.confirmed_at, pivot.confirmed_date, pivot.scale,
            )
            old = unique_highs.get(merged.index)
            if old is None or _pivot_scale_strength(merged) > _pivot_scale_strength(old):
                unique_highs[merged.index] = merged

        pool = [unique_highs[idx] for idx in sorted(unique_highs)]
        if len(pool) < self.min_tests:
            self.active_candidates = []
            return

        atr_arr = session._cached_float_array("_atr_arr_cache", session.atr_values)
        high_arr = session._cached_float_array("_high_arr_cache", session.high_values)
        close_arr = session._cached_float_array("_close_arr_cache", session.close_values)
        low_list = session.low_values

        tolerances = np.maximum(
            self.min_tol_ticks * self.tick_size,
            np.where(np.isfinite(atr_arr), self.tolerance_atr * atr_arr, 0.0),
        )
        pool_indices = np.asarray([p.index for p in pool], dtype=int)
        pool_prices = np.asarray([float(p.price) for p in pool], dtype=float)
        pool_tol = np.asarray([float(tolerances[p.confirmed_at]) for p in pool], dtype=float)
        pool_count = len(pool)
        if self.dual_track_coverage:
            body_top_arr = self._get_body_top_arr(session, close_arr)
            pool_body = np.asarray([
                min(float(pool_prices[k]), float(body_top_arr[int(pool_indices[k])]))
                if np.isfinite(body_top_arr[int(pool_indices[k])]) else float(pool_prices[k])
                for k in range(pool_count)
            ], dtype=float)
        else:
            body_top_arr = None
            pool_body = None

        cov_cache = session.neckline_coverage_cache
        cross_cache = session.boundary_crossing_cache
        cand_by_sig = {}
        if self.max_touch_mode and accel_available():
            low_arr = session._cached_float_array("_low_arr_cache", low_list)
            self._refresh_candidates_max_touch(
                pool, pool_indices, pool_prices, pool_body, pool_tol,
                current_index, date_strings, high_arr, close_arr, atr_arr,
                body_top_arr, tolerances, low_arr, cov_cache, cross_cache, cand_by_sig,
            )
            self.active_candidates = sorted(cand_by_sig.values(), key=lambda c: c["score"])
            return

        # Precompute consecutive gap minima in pure Python (O(N) once per update instead of O(P^2) numpy calls)
        adj_min = [math.inf] * max(0, pool_count - 1)
        for k in range(pool_count - 1):
            seg_lo = int(pool_indices[k]) + 1
            seg_hi = int(pool_indices[k + 1])
            if seg_hi > seg_lo:
                m = math.inf
                for val in low_list[seg_lo:seg_hi]:
                    if not math.isnan(val) and val < m:
                        m = val
                adj_min[k] = m

        pair_min_low = {}
        for a in range(pool_count - 1):
            cur_min = adj_min[a]
            idx_a = int(pool_indices[a])
            pair_min_low[(idx_a, int(pool_indices[a + 1]))] = cur_min
            for b in range(a + 2, pool_count):
                mid_val = low_list[int(pool_indices[b - 1])]
                if not math.isnan(mid_val) and mid_val < cur_min:
                    cur_min = mid_val
                gap_val = adj_min[b - 1]
                if gap_val < cur_min:
                    cur_min = gap_val
                pair_min_low[(idx_a, int(pool_indices[b]))] = cur_min

        if self.max_touch_mode:
            self._refresh_candidates_max_touch(
                pool, pool_indices, pool_prices, pool_body, pool_tol,
                current_index, date_strings, high_arr, close_arr, atr_arr,
                body_top_arr, tolerances, pair_min_low, cov_cache, cross_cache, cand_by_sig,
            )
            self.active_candidates = sorted(cand_by_sig.values(), key=lambda c: c["score"])
            return

        dead_pairs = self._dead_pairs
        pair_line_cache = self._pair_line_cache
        refit_line_cache = self._refit_line_cache
        wide_seen = set() if self.enable_inlier_refit else None
        refit_seen = set() if self.enable_inlier_refit else None
        eval_line_seen = set() if self.enable_inlier_refit else None
        min_span_months = self.min_touch_span_months
        min_span_days = self.min_touch_span_days

        for left_pos in range(pool_count):
            left = pool[left_pos]
            sub_indices = pool_indices[left_pos:]
            sub_prices = pool_prices[left_pos:]
            sub_body = pool_body[left_pos:] if pool_body is not None else None
            sub_tol = pool_tol[left_pos:]
            left_idx = int(left.index)
            left_price = float(left.price)
            left_body = float(pool_body[left_pos]) if pool_body is not None else left_price

            for right_pos in range(left_pos + 1, pool_count):
                right = pool[right_pos]
                right_idx = int(right.index)
                if right_idx - left_idx < self.min_gap:
                    continue
                right_price = float(right.price)
                if self.dual_track_coverage:
                    right_body = float(pool_body[right_pos])
                    if self.pair_mixed_anchors:
                        raw_variants = [
                            ("high", left_price, right_price),
                            ("body", left_body, right_body),
                            ("high_body", left_price, right_body),
                            ("body_high", left_body, right_price),
                        ]
                        ov_lo = max(left_body, right_body)
                        ov_hi = min(left_price, right_price)
                        if ov_lo <= ov_hi + 1e-12:
                            mid_flat = 0.5 * (ov_lo + ov_hi)
                            raw_variants.append(("corridor_flat", mid_flat, mid_flat))
                        anchor_variants = []
                        seen_anchor_vals = set()
                        for mode_name, lp_v, rp_v in raw_variants:
                            v_key = (round(lp_v, 6), round(rp_v, 6))
                            if v_key not in seen_anchor_vals:
                                seen_anchor_vals.add(v_key)
                                anchor_variants.append((mode_name, lp_v, rp_v))
                    else:
                        anchor_variants = [("high", left_price, right_price)]
                        if (abs(left_price - left_body) >= self.tick_size
                                or abs(right_price - right_body) >= self.tick_size):
                            anchor_variants.append(("body", left_body, right_body))
                else:
                    anchor_variants = [("high", left_price, right_price)]

                for anchor_mode, lp_val, rp_val in anchor_variants:
                    pair_key = (
                        (left_idx, right_idx, anchor_mode, lp_val, rp_val)
                        if self.dual_track_coverage
                        else (left_idx, right_idx, lp_val, rp_val)
                    )
                    if pair_key in dead_pairs:
                        continue
                    line = pair_line_cache.get(pair_key)
                    if line is None:
                        line = self._qualify_slope_prices(left_idx, lp_val, right_idx, rp_val)
                        if line is None:
                            dead_pairs.add(pair_key)
                            continue
                        if self.dual_track_coverage:
                            pre_ok, _, _, _ = self._check_dual_track_coverage(
                                body_top_arr, high_arr, atr_arr, tolerances,
                                line["slope"], line["intercept"], left_idx, int(right.confirmed_at),
                            )
                            if not pre_ok:
                                dead_pairs.add(pair_key)
                                continue
                        else:
                            # Once [left.index, right.confirmed_at] is pierced, it stays pierced forever.
                            pre_cov = _line_coverage_prefixes(
                                high_arr, tolerances, line["slope"], line["intercept"],
                                left_idx, [int(right.confirmed_at)], cache=cov_cache,
                            )
                            if pre_cov[int(right.confirmed_at)][0] > 1e-12:
                                dead_pairs.add(pair_key)
                                continue
                        pair_line_cache[pair_key] = line

                    slope = float(line["slope"])
                    intercept = float(line["intercept"])
                    line_sub = slope * sub_indices + intercept
                    if self.dual_track_coverage:
                        dev_h = np.abs(sub_prices - line_sub)
                        dev_b = np.abs(sub_body - line_sub)
                        use_body = dev_b < dev_h
                        deviations = np.where(use_body, dev_b, dev_h)
                    else:
                        use_body = None
                        deviations = np.abs(sub_prices - line_sub)
                    match_offsets = np.flatnonzero(deviations <= sub_tol)
                    pair_cand = None
                    if len(match_offsets) >= self.min_tests:
                        first_cand_date = date_strings[int(pool_indices[left_pos + int(match_offsets[0])])]
                        last_cand_date = date_strings[int(pool_indices[left_pos + int(match_offsets[-1])])]
                        span_possible = (
                            last_cand_date >= _add_calendar_months_str(first_cand_date, min_span_months)
                            if min_span_months > 0
                            else _days_between_str(first_cand_date, last_cand_date) >= min_span_days
                        )
                        if span_possible:
                            grouped = self._group_independent_touches(
                                pool, left_pos, match_offsets, sub_prices, sub_body, sub_tol,
                                deviations, use_body, slope, intercept, pair_min_low, atr_arr,
                            )
                            if (len(grouped) >= self.min_tests
                                    and grouped[0][0].index == left_idx
                                    and any(entry[0].index == right_idx for entry in grouped)):
                                pair_cand = self._register_candidate(
                                    grouped, line, anchor_mode, "pair_direct",
                                    current_index, date_strings, high_arr, close_arr, atr_arr,
                                    body_top_arr, tolerances, pair_min_low, cov_cache, cross_cache, cand_by_sig,
                                )

                    if self.enable_inlier_refit and (not self.refit_require_valid_pair or pair_cand is not None):
                        wide_offsets = np.flatnonzero(deviations <= self.refit_band_ratio * sub_tol)
                        if len(wide_offsets) >= self.min_tests:
                            w_first_d = date_strings[int(pool_indices[left_pos + int(wide_offsets[0])])]
                            w_last_d = date_strings[int(pool_indices[left_pos + int(wide_offsets[-1])])]
                            w_span_ok = (
                                w_last_d >= _add_calendar_months_str(w_first_d, min_span_months)
                                if min_span_months > 0
                                else _days_between_str(w_first_d, w_last_d) >= min_span_days
                            )
                            if not w_span_ok:
                                continue
                            if not self.refit_require_valid_pair:
                                w_off_key = (left_pos, anchor_mode, wide_offsets.tobytes())
                                if w_off_key in wide_seen:
                                    continue
                                wide_seen.add(w_off_key)
                            wide_grouped = self._group_independent_touches(
                                pool, left_pos, wide_offsets, sub_prices, sub_body, sub_tol,
                                deviations, use_body, slope, intercept, pair_min_low, atr_arr,
                            )
                            if len(wide_grouped) >= self.min_tests:
                                w_xs = tuple(int(entry[0].index) for entry in wide_grouped)
                                w_ys = tuple(float(entry[4]) for entry in wide_grouped)
                                if self.refit_corridor_box:
                                    p0 = wide_grouped[0][0]
                                    p1 = wide_grouped[-1][0]
                                    l_max = float(p0.price)
                                    l_min = (
                                        min(l_max, float(body_top_arr[p0.index]))
                                        if (body_top_arr is not None and np.isfinite(body_top_arr[p0.index]))
                                        else l_max
                                    )
                                    r_max = float(p1.price)
                                    r_min = (
                                        min(r_max, float(body_top_arr[p1.index]))
                                        if (body_top_arr is not None and np.isfinite(body_top_arr[p1.index]))
                                        else r_max
                                    )
                                    if self.refit_corridor_pad_atr_ratio > 0.0:
                                        pad_l = self.refit_corridor_pad_atr_ratio * float(wide_grouped[0][1])
                                        pad_r = self.refit_corridor_pad_atr_ratio * float(wide_grouped[-1][1])
                                        l_min = max(self.tick_size, l_min - pad_l)
                                        l_max = l_max + pad_l
                                        r_min = max(self.tick_size, r_min - pad_r)
                                        r_max = r_max + pad_r
                                    r_key = (
                                        w_xs, w_ys,
                                        round(l_min, 6), round(l_max, 6),
                                        round(r_min, 6), round(r_max, 6),
                                    )
                                else:
                                    r_key = (w_xs, w_ys)
                                if self.refit_require_valid_pair or r_key not in refit_seen:
                                    if not self.refit_require_valid_pair:
                                        refit_seen.add(r_key)
                                    refit_line = refit_line_cache.get(r_key)
                                    if refit_line is None and r_key not in refit_line_cache:
                                        w_tols = tuple(float(entry[1]) for entry in wide_grouped)
                                        if self.refit_corridor_box:
                                            refit_line = _solve_corridor_wls(
                                                w_xs, w_ys, w_tols,
                                                l_min, l_max, r_min, r_max,
                                                self.max_rise, self.max_decline,
                                                self.tick_size, reject_rising_slope=self.reject_rising_slope,
                                            )
                                        else:
                                            refit_line = _refit_inlier_line(
                                                w_xs, w_ys, w_tols,
                                                self.max_rise, self.max_decline, self.flat_snap_decline,
                                                self.tick_size, reject_rising_slope=self.reject_rising_slope,
                                            )
                                        refit_line_cache[r_key] = refit_line
                                    if refit_line is not None:
                                        r_slope = float(refit_line["slope"])
                                        r_int = float(refit_line["intercept"])
                                        if not self.refit_require_valid_pair:
                                            e_key = (left_pos, anchor_mode, round(r_slope, 8), round(r_int, 6))
                                            if e_key in eval_line_seen:
                                                continue
                                            eval_line_seen.add(e_key)
                                        r_line_sub = r_slope * sub_indices + r_int
                                        if self.dual_track_coverage:
                                            r_dh = np.abs(sub_prices - r_line_sub)
                                            r_db = np.abs(sub_body - r_line_sub)
                                            r_ub = r_db < r_dh
                                            r_dev = np.where(r_ub, r_db, r_dh)
                                        else:
                                            r_ub = None
                                            r_dev = np.abs(sub_prices - r_line_sub)
                                        r_offsets = np.flatnonzero(r_dev <= sub_tol)
                                        if len(r_offsets) >= self.min_tests:
                                            r_first_d = date_strings[int(pool_indices[left_pos + int(r_offsets[0])])]
                                            r_last_d = date_strings[int(pool_indices[left_pos + int(r_offsets[-1])])]
                                            r_span_ok = (
                                                r_last_d >= _add_calendar_months_str(r_first_d, min_span_months)
                                                if min_span_months > 0
                                                else _days_between_str(r_first_d, r_last_d) >= min_span_days
                                            )
                                            if r_span_ok:
                                                r_grouped = self._group_independent_touches(
                                                    pool, left_pos, r_offsets, sub_prices, sub_body, sub_tol,
                                                    r_dev, r_ub, r_slope, r_int, pair_min_low, atr_arr,
                                                )
                                                wide_frozen = max(entry[0].confirmed_at for entry in wide_grouped)
                                                self._register_candidate(
                                                    r_grouped, refit_line, anchor_mode, "inlier_refit",
                                                    current_index, date_strings, high_arr, close_arr, atr_arr,
                                                    body_top_arr, tolerances, pair_min_low, cov_cache, cross_cache, cand_by_sig,
                                                    min_frozen_index=wide_frozen,
                                                    gain_check_against=(pair_cand if self.refit_require_valid_pair else None),
                                                )

        self.active_candidates = sorted(cand_by_sig.values(), key=lambda c: c["score"])

    def _refresh_candidates_max_touch(
        self, pool, pool_indices: np.ndarray, pool_prices: np.ndarray,
        pool_body: np.ndarray | None, pool_tol: np.ndarray,
        current_index: int, date_strings: list, high_arr: np.ndarray, close_arr: np.ndarray,
        atr_arr: np.ndarray, body_top_arr: np.ndarray | None, tolerances: np.ndarray,
        pair_min_low: dict, cov_cache, cross_cache, cand_by_sig: dict,
    ):
        pool_count = len(pool)
        if pool_count < self.min_tests:
            return
        wick_caps = np.maximum(
            self.min_tol_ticks * self.tick_size,
            np.where(np.isfinite(atr_arr), self.max_wick_pierce_atr * atr_arr, 0.0),
        )
        b_top = body_top_arr if body_top_arr is not None else close_arr
        bar_floor = np.fmax(b_top - tolerances, high_arr - wick_caps)

        p_body = pool_body if pool_body is not None else pool_prices
        pool_wick_cap = wick_caps[pool_indices]
        pool_lo = np.maximum(p_body - pool_tol, pool_prices - pool_wick_cap)
        pool_hi = pool_prices + pool_tol
        pool_bc = np.maximum(p_body, pool_prices - pool_wick_cap)

        min_span_months = self.min_touch_span_months
        min_span_days = self.min_touch_span_days
        discovered_sets = {}

        if isinstance(pair_min_low, np.ndarray) and accel_available():
            low_arr = pair_min_low
            pool_ord = np.asarray([self._date_ord(date_strings[int(idx)]) for idx in pool_indices], dtype=np.int32)
            if min_span_months > 0:
                pool_pm_ord = np.asarray(
                    [self._plus_months_ord(date_strings[int(idx)], min_span_months) for idx in pool_indices],
                    dtype=np.int32,
                )
            else:
                pool_pm_ord = pool_ord
            pool_conf_at = np.asarray([int(p.confirmed_at) for p in pool], dtype=np.int32)
            pool_conf_atr = np.asarray([float(atr_arr[p.confirmed_at]) for p in pool], dtype=np.float64)
            accel_res = discover_and_solve_max_touch_candidates(
                pool_indices, pool_prices, p_body, pool_tol, pool_lo, pool_hi, pool_bc,
                pool_conf_at, pool_ord, pool_pm_ord, pool_conf_atr, low_arr,
                b_top, wick_caps, bar_floor,
                self.min_gap, self.min_tests, min_span_months, min_span_days,
                self.interior_pos_min, self.interior_pos_max,
                self.min_departure_atr, self.use_annualized_slope,
                self.max_annual_decline, self.max_annual_rise,
                self.max_cumulative_decline, self.max_cumulative_rise,
                self.max_decline, self.max_rise, self.tick_size,
                cache_ptr=self._accel_cache,
            )
            if accel_res is not None:
                solved_items, pair_min_mat = accel_res
                idx_to_pos = {int(pool_indices[k]): k for k in range(pool_count)}

                class _PairMinView:
                    def __init__(self, mat, mapping):
                        self._mat = mat
                        self._map = mapping

                    def get(self, key, default=math.inf):
                        a = self._map.get(key[0])
                        b = self._map.get(key[1])
                        if a is None or b is None:
                            return default
                        return float(self._mat[a, b])

                pair_view = _PairMinView(pair_min_mat, idx_to_pos)
                for sig, frozen_index, slope_val, intercept_val in solved_items:
                    solved_line = {"slope": slope_val, "intercept": intercept_val}
                    final_grouped = [
                        (
                            pool[idx_to_pos[idx]],
                            float(pool_tol[idx_to_pos[idx]]),
                            abs(float(pool_prices[idx_to_pos[idx]]) - float(_at(solved_line, idx))),
                            "corridor",
                            float(_at(solved_line, idx)),
                        )
                        for idx in sig
                    ]
                    self._register_candidate(
                        final_grouped, solved_line, "supply_corridor", "max_touch_high_tip",
                        current_index, date_strings, high_arr, close_arr, atr_arr,
                        body_top_arr, tolerances, pair_view, cov_cache, cross_cache, cand_by_sig,
                        min_frozen_index=frozen_index,
                    )
                return
            pair_min_low = {}

        if not discovered_sets and not isinstance(pair_min_low, np.ndarray) and not hasattr(pair_min_low, "_mat"):
            for left_pos in range(pool_count):
                left = pool[left_pos]
                left_idx = int(left.index)
                left_date = date_strings[left_idx]
                sub_indices = pool_indices[left_pos:]
                sub_prices = pool_prices[left_pos:]
                sub_body = p_body[left_pos:]
                sub_tol = pool_tol[left_pos:]
                sub_lo = pool_lo[left_pos:]
                sub_hi = pool_hi[left_pos:]

                l_hi_v = float(pool_hi[left_pos])
                l_p_v = float(pool_prices[left_pos])
                l_lo_v = float(pool_lo[left_pos])
                l_bc_v = float(pool_bc[left_pos])

                for right_pos in range(left_pos + 1, pool_count):
                    right = pool[right_pos]
                    right_idx = int(right.index)
                    span_x = right_idx - left_idx
                    if span_x < self.min_gap:
                        continue
                    r_min, r_max = self._slope_bounds_for_dates(left_date, date_strings[right_idx])
                    r_hi_v = float(pool_hi[right_pos])
                    r_p_v = float(pool_prices[right_pos])
                    r_lo_v = float(pool_lo[right_pos])
                    r_bc_v = float(pool_bc[right_pos])

                    raw_pairs = [
                        (l_p_v, r_p_v),
                        (l_lo_v, r_lo_v),
                        (l_hi_v, r_lo_v),
                        (l_lo_v, r_hi_v),
                        (l_bc_v, r_bc_v),
                    ]
                    if right_pos == pool_count - 1:
                        for lp_ray in (l_p_v, l_lo_v):
                            raw_pairs.append((lp_ray, lp_ray))
                            raw_pairs.append((lp_ray, lp_ray * (1.0 + r_min)))
                            raw_pairs.append((lp_ray, lp_ray * (1.0 + r_max)))

                    seen_vals = set()
                    for lp_v, rp_v in raw_pairs:
                        if lp_v <= 0.0 or rp_v <= 0.0:
                            continue
                        rel_chg = (rp_v - lp_v) / lp_v
                        if rel_chg < r_min - 1e-12 or rel_chg > r_max + 1e-12:
                            continue
                        v_key = (round(lp_v, 6), round(rp_v, 6))
                        if v_key in seen_vals:
                            continue
                        seen_vals.add(v_key)

                        slope = (rp_v - lp_v) / span_x
                        intercept = lp_v - slope * left_idx
                        line_sub = slope * sub_indices + intercept
                        match_offsets = np.flatnonzero((line_sub >= sub_lo - 1e-12) & (line_sub <= sub_hi + 1e-12))
                        if len(match_offsets) < self.min_tests:
                            continue
                        first_d = date_strings[int(pool_indices[left_pos + int(match_offsets[0])])]
                        last_d = date_strings[int(pool_indices[left_pos + int(match_offsets[-1])])]
                        span_ok = (
                            last_d >= _add_calendar_months_str(first_d, min_span_months)
                            if min_span_months > 0
                            else _days_between_str(first_d, last_d) >= min_span_days
                        )
                        if not span_ok:
                            continue
                        high_devs = np.abs(sub_prices - line_sub)
                        grouped = self._group_independent_touches(
                            pool, left_pos, match_offsets, sub_prices, sub_body, sub_tol,
                            high_devs, None, slope, intercept, pair_min_low, atr_arr,
                        )
                        if len(grouped) >= self.min_tests:
                            sig = tuple(int(e[0].index) for e in grouped)
                            if sig not in discovered_sets:
                                discovered_sets[sig] = grouped

        ordered_sigs = sorted(
            discovered_sets.keys(),
            key=lambda s: (-len(s), -(s[-1] - s[0]), -s[-1], s[0]),
        )
        feasible_supersets: list[frozenset[int]] = []
        for sig in ordered_sigs:
            sig_set = frozenset(sig)
            if any(sig_set < sup for sup in feasible_supersets):
                continue
            grouped = discovered_sets[sig]
            first_p = grouped[0][0]
            last_p = grouped[-1][0]
            first_d = date_strings[first_p.index]
            last_d = date_strings[last_p.index]
            touch_span_days = _days_between_str(first_d, last_d)
            if min_span_months > 0:
                if last_d < _add_calendar_months_str(first_d, min_span_months):
                    continue
            elif touch_span_days < min_span_days:
                continue
            if touch_span_days <= 0:
                continue

            frozen_index = max(e[0].confirmed_at for e in grouped)
            solve_key = (sig, frozen_index)
            if solve_key in self._max_touch_solve_cache:
                solved_line = self._max_touch_solve_cache[solve_key]
            else:
                xs = [int(e[0].index) for e in grouped]
                highs = [float(e[0].price) for e in grouped]
                tols = [float(e[1]) for e in grouped]
                lowers = [
                    max(
                        float(b_top[x]) - tol if np.isfinite(b_top[x]) else float(hi) - tol,
                        float(hi) - float(wick_caps[x]),
                    )
                    for x, hi, tol in zip(xs, highs, tols)
                ]
                uppers = [float(hi) + tol for hi, tol in zip(highs, tols)]
                r_min, r_max = self._slope_bounds_for_dates(first_d, last_d)
                alpha_min = max(1e-6, 1.0 + r_min)
                alpha_max = 1.0 + r_max

                x0 = xs[0]
                if accel_available():
                    solved_line = solve_high_tip_cutting_plane(
                        xs, highs, lowers, uppers, tols,
                        alpha_min, alpha_max, self.tick_size, bar_floor, frozen_index,
                    )
                else:
                    cuts: list[tuple[int, float]] = []
                    solved_line = None
                    for _ in range(6):
                        cand_line = _solve_high_tip_polygon_qp(
                            xs, highs, lowers, uppers, tols,
                            alpha_min, alpha_max, self.tick_size, extra_lower_bounds=cuts,
                        )
                        if cand_line is None:
                            solved_line = None
                            break
                        idx_arr = np.arange(x0, frozen_index + 1, dtype=float)
                        line_vals = cand_line["slope"] * idx_arr + cand_line["intercept"]
                        viol = bar_floor[x0:frozen_index + 1] - line_vals
                        finite_mask = np.isfinite(viol)
                        if not np.any(finite_mask):
                            solved_line = cand_line
                            break
                        worst_rel = int(np.argmax(np.where(finite_mask, viol, -np.inf)))
                        if viol[worst_rel] <= 1e-9:
                            solved_line = cand_line
                            break
                        xc = x0 + worst_rel
                        fc = float(bar_floor[xc])
                        if (xc, fc) in cuts:
                            solved_line = None
                            break
                        cuts.append((xc, fc))
                self._max_touch_solve_cache[solve_key] = solved_line

            if solved_line is None:
                continue

            final_grouped = [
                (
                    p,
                    tol,
                    abs(float(p.price) - float(_at(solved_line, p.index))),
                    "corridor",
                    float(_at(solved_line, p.index)),
                )
                for p, tol, _, _, _ in grouped
            ]
            cand = self._register_candidate(
                final_grouped, solved_line, "supply_corridor", "max_touch_high_tip",
                current_index, date_strings, high_arr, close_arr, atr_arr,
                body_top_arr, tolerances, pair_min_low, cov_cache, cross_cache, cand_by_sig,
                min_frozen_index=frozen_index,
            )
            if cand is not None:
                feasible_supersets.append(sig_set)

    def _advance_confirmed(self, session, current_index: int):
        close_val = float(session.close_values[current_index])
        high_val = float(session.high_values[current_index])
        date_str = session.date_strings[current_index]
        buf = invalidation_atr_buffer(session.atr_values, current_index)
        for pattern in self.confirmed_patterns:
            if pattern.state != "confirmed" or current_index <= int(pattern.confirmed_at or -1):
                continue
            line = pattern.neckline
            if line:
                line_val = float(_at(line, current_index))
                if close_val < line_val - buf:
                    pattern.state = "invalidated"
                    pattern.last_observed_date = date_str
                    inv_value = {
                        "date": date_str,
                        "index": int(current_index),
                        "level": line_val,
                        "threshold": line_val - buf,
                        "atr_buffer": buf,
                        "close": close_val,
                        "reason": "close_below_instance_frozen_boundary",
                    }
                    inv_ev = next((item for item in pattern.evidence if item.get("code") == "neckline_invalidation"), None)
                    if inv_ev is None:
                        pattern.evidence.append({"code": "neckline_invalidation", "value": inv_value})
                    else:
                        inv_ev["value"] = inv_value
                    for item in pattern.evidence:
                        if item.get("code") == "main_structure":
                            item["value"]["terminal_state"] = "invalidated"
                            item["value"]["structure_end_date"] = date_str
                            break
                    continue
            if pattern.targets and high_val >= float(pattern.targets[0]):
                pattern.state = "target_reached"
                pattern.last_observed_date = date_str
                for item in pattern.evidence:
                    if item.get("code") == "main_structure":
                        item["value"]["terminal_state"] = "target_reached"
                        item["value"]["structure_end_date"] = date_str
                        break

    def check_breakout(self, session, current_index: int):
        """Evaluate active pure-neckline boundaries for a causal buffered breakout at `current_index`."""
        self._advance_confirmed(session, current_index)
        if current_index < 2 or not self.active_candidates:
            return []

        date_strings = session.date_strings
        current_date = date_strings[current_index]
        close_arr = session.close_values
        high_arr = session.high_values
        low_arr = session.low_values
        atr_arr = session.atr_values

        prev_atr = atr_arr[current_index - 1]
        if not np.isfinite(prev_atr) or prev_atr <= 0:
            return []

        close_prev = float(close_arr[current_index - 1])
        close_curr = float(close_arr[current_index])

        emitted = []
        retained = []
        for candidate in self.active_candidates:
            last_touch_age = _days_between_str(candidate["last_date"], current_date)
            if last_touch_age > self.max_last_touch_age_days:
                continue
            retained.append(candidate)

            if candidate["frozen_index"] >= current_index:
                continue
            if candidate.get("_consumed_checked_rev") != self._consumed_revision:
                if self._is_consumed(candidate, current_index):
                    continue
                candidate["_consumed_checked_rev"] = self._consumed_revision

            line = candidate["line"]
            first_idx = candidate["first_pivot"].index
            start_level = float(_at(line, first_idx))
            level = float(_at(line, current_index))
            if start_level <= 0 or level <= 0:
                continue
            decline = (start_level - level) / start_level
            rel_chg = (level - start_level) / start_level
            r_min, r_max = self._slope_bounds_for_dates(candidate["first_date"], current_date)
            if rel_chg < r_min - 1e-12 or rel_chg > r_max + 1e-12:
                continue

            prev_level = float(_at(line, current_index - 1))
            attempt = candidate.get("_confirmation_attempt")
            newly_confirmed = False
            if attempt is None:
                from .structure_boundary import start_confirmation_attempt
                attempt, _ = start_confirmation_attempt(
                    candidate["candidate_id"], float(line["slope"]), float(line["intercept"]),
                    current_index, current_date, close_prev, prev_level, close_curr,
                    prev_atr, self.tick_size, self.breakout_buffer_atr,
                    float(self.breakout_min_ticks))
                if attempt is None:
                    continue
                candidate["_confirmation_attempt"] = attempt
                candidate["_confirmation_history"] = candidate.get("_confirmation_history", [])
                candidate["_confirmation_history"].append(attempt)
                newly_confirmed = attempt.state == "confirmed"
            else:
                from .structure_boundary import advance_confirmation_attempt
                advance_confirmation_attempt(attempt, current_index, current_date, close_curr)
                if attempt.state == "cancelled":
                    del candidate["_confirmation_attempt"]
                    continue
                newly_confirmed = attempt.state == "confirmed"
                if attempt.state != "confirmed":
                    continue

            if attempt.state != "confirmed":
                continue
            if newly_confirmed:
                self._remember_consumed(candidate, current_index, atr_arr, "buffered_breakout")
            required_close = attempt.required_close

            if self.enforce_overall_maturity and current_date < candidate["maturity_date"]:
                self._remember_consumed(
                    candidate, current_index, atr_arr,
                    "breakout_before_minimum_structure_duration",
                )
                continue

            range_low = min(self.prefix_min_low, float(self.prior_price_context.get("low", np.inf)))
            range_high = max(self.prefix_max_high, float(self.prior_price_context.get("high", -np.inf)))
            pos_ratio = (
                (level - range_low) / (range_high - range_low)
                if np.isfinite(range_low) and np.isfinite(range_high) and range_high > range_low
                else np.inf
            )
            position_pass = bool(0.0 <= pos_ratio <= self.max_history_position + 1e-12)

            first_date = candidate["first_date"]
            pre_cutoff = _subtract_calendar_years_str(first_date, self.pre_drawdown_years)
            lo_bound = bisect_left(date_strings, pre_cutoff)
            hi_bound = min(current_index, bisect_left(date_strings, first_date))
            local_pre_high = -np.inf
            if lo_bound < hi_bound:
                high_slice = np.asarray(high_arr[lo_bound:hi_bound], dtype=float)
                finite_h = high_slice[np.isfinite(high_slice)]
                if len(finite_h):
                    local_pre_high = float(np.max(finite_h))
            ctx_pre_high = float(self.prior_price_context.get("two_year_high", {}).get(first_date, -np.inf))
            pre_high = max(local_pre_high, ctx_pre_high)
            if not np.isfinite(pre_high) or pre_high <= 0:
                pre_high = None
                pre_drawdown = None
            else:
                pre_drawdown = (pre_high - level) / pre_high
            drawdown_pass = bool(pre_drawdown is not None and pre_drawdown >= self.min_pre_drawdown - 1e-12)
            if not (position_pass or drawdown_pass):
                continue

            low_seg = np.asarray(low_arr[first_idx:current_index + 1], dtype=float)
            valid_low_offsets = np.flatnonzero(np.isfinite(low_seg))
            if not len(valid_low_offsets):
                continue
            rel_min_off = int(valid_low_offsets[int(np.argmin(low_seg[valid_low_offsets]))])
            base_low_idx = first_idx + rel_min_off
            base_low = float(low_seg[rel_min_off])
            if not np.isfinite(base_low) or base_low <= 0:
                continue
            rel_height = (level - base_low) / base_low
            if not (self.min_relative_height - 1e-12 <= rel_height <= self.max_relative_height + 1e-12):
                continue

            emitted.append((candidate, {
                "level": level,
                "start_level": start_level,
                "decline": decline,
                "required_close": required_close,
                "prev_atr": float(attempt.atr_reference),
                "attempt": attempt,
                "attempt_history": candidate.get("_confirmation_history", []),
                "range_low": range_low,
                "range_high": range_high,
                "pos_ratio": float(pos_ratio) if np.isfinite(pos_ratio) else None,
                "position_pass": position_pass,
                "pre_high": pre_high,
                "pre_drawdown": float(pre_drawdown) if pre_drawdown is not None else None,
                "drawdown_pass": drawdown_pass,
                "base_low_idx": int(base_low_idx),
                "base_low_date": date_strings[base_low_idx],
                "base_low": base_low,
                "rel_height": float(rel_height),
                "last_touch_age_days": int(last_touch_age),
            }))

        self.active_candidates = retained
        if not emitted:
            return []

        best_candidate, info = min(emitted, key=lambda pair: pair[0]["score"])
        pattern = self._build_pattern(session, best_candidate, current_index, info)
        self.confirmed_patterns.append(pattern)
        return [pattern]

    def _build_pattern(self, session, candidate, current_index: int, info: dict) -> Pattern:
        date_strings = session.date_strings
        current_date = date_strings[current_index]
        tests = deepcopy(candidate["tests"])
        line = dict(candidate["line"])
        first_p = candidate["first_pivot"]
        last_p = candidate["last_pivot"]
        close_curr = float(session.close_values[current_index])

        height = max(0.0, info["level"] - info["base_low"])
        first_target = float(close_curr + height)
        second_target = float(close_curr + 2.0 * height)
        targets = [first_target, second_target] if first_target > 0 and second_target > 0 else []

        touch_dates = [t["pivot_date"] for t in tests]
        gaps = [max(0, _days_between_str(a, b)) for a, b in zip(touch_dates, touch_dates[1:])]
        touch_span_days = max(1, int(candidate["touch_span_days"]))
        total_duration_days = _days_between_str(candidate["first_date"], current_date)
        mid_date = _mid_date_str(candidate["first_date"], current_date)
        has_first_half = any(d <= mid_date for d in touch_dates)
        has_second_half = any(d > mid_date for d in touch_dates)
        interior_positions = [
            round(_days_between_str(candidate["first_date"], d) / touch_span_days, 4)
            for d in touch_dates[1:-1]
        ]
        right_half_touch_count = sum(
            1 for d in touch_dates
            if _days_between_str(candidate["first_date"], d) / touch_span_days >= 0.50 - 1e-9
        )

        trigger_source = (
            "both" if info["position_pass"] and info["drawdown_pass"]
            else ("position_only" if info["position_pass"] else "drawdown_only")
        )

        key_points = {}
        for idx_num, test in enumerate(tests, start=1):
            key_points[f"pivot_{idx_num}_index"] = int(test["pivot_index"])
            key_points[f"pivot_{idx_num}_date"] = test["pivot_date"]
            key_points[f"pivot_{idx_num}"] = float(test["level"])
            key_points[f"pivot_{idx_num}_kind"] = "high"
        key_points.update({
            "base_low_index": info["base_low_idx"],
            "base_low_date": info["base_low_date"],
            "base_low": info["base_low"],
            "first_trough_index": int(first_p.index),
            "latest_anchor_index": int(last_p.index),
            "pivot_scale": "pure_neckline",
        })

        frame = session._frame_for_current_prefix()
        v_ratio = volume_ratio(frame, current_index)
        vol_value = float(v_ratio) if np.isfinite(v_ratio) else None

        decline_check = {
            "passed": True,
            "relative_decline": float(info["decline"]),
            "maximum_decline": self.max_decline,
            "start_index": int(first_p.index),
            "end_index": int(current_index),
        }
        neckline_rel_height = {
            "reference_date": current_date,
            "base_price": info["base_low"],
            "base_kind": "interval_lowest_low",
            "minimum_ratio": self.min_relative_height,
            "maximum_ratio": self.max_relative_height,
            "neckline_price": info["level"],
            "relative_height": info["rel_height"],
            "passed": True,
        }
        low_position = {
            "passed": True,
            "scope": "neckline_price_at_breakout",
            "position_pass": info["position_pass"],
            "drawdown_pass": info["drawdown_pass"],
            "trigger_source": trigger_source,
            "history_end": current_date,
            "range_low": info["range_low"],
            "range_high": info["range_high"],
            "position_ratio": info["pos_ratio"],
            "prepattern_high": info["pre_high"],
            "prepattern_drawdown": info["pre_drawdown"],
        }
        touch_distribution = {
            "independent_test_count": len(tests),
            "first_touch_date": candidate["first_date"],
            "last_touch_date": candidate["last_date"],
            "touch_span_days": int(candidate["touch_span_days"]),
            "last_touch_age_days": info["last_touch_age_days"],
            "total_duration_days": int(total_duration_days),
            "max_touch_gap_ratio": round(max(gaps) / touch_span_days, 4) if gaps else 1.0,
            "half_split_covered": bool(has_first_half and has_second_half),
            "interior_touch_positions": interior_positions,
            "right_half_touch_count": int(right_half_touch_count),
            "min_touch_span_months": int(self.min_touch_span_months),
            "overall_maturity_enforced": bool(self.enforce_overall_maturity),
            "dual_track_coverage": bool(self.dual_track_coverage),
            "anchor_mode": str(candidate.get("anchor_mode", "high")),
            "fit_source": str(candidate.get("fit_source", "pair_direct")),
            "wick_pierce_count": int(candidate.get("wick_pierce_count", 0)),
            "max_wick_pierce_atr": round(float(candidate.get("max_wick_pierce_atr", 0.0)), 4),
            "body_touch_count": int(candidate.get("body_touch_count", 0)),
        }
        main_structure = {
            "role": "main",
            "family": "pure_neckline_bottom",
            "scale": "10y" if self.weekly else "5y",
            "pivot_scale": "pure_neckline",
            "first_trough_date": candidate["first_date"],
            "latest_anchor_date": candidate["last_date"],
            "structure_end_date": current_date,
            "support_lower": info["base_low"],
            "support_upper": info["level"],
            "neckline_effective_start": candidate["first_date"],
            "neckline_independent_test_count": len(tests),
            "neckline": dict(line),
            "signal_eligible": True,
            "eligibility_reason": "price_breakout_confirmed",
            "observed_date": current_date,
            "structure_known_at": candidate["frozen_date"],
            "frozen_at": candidate["frozen_date"],
            "frozen_at_index": candidate["frozen_index"],
        }
        neckline_selection = {
            "selected_candidate_id": candidate["candidate_id"],
            "selected_line": dict(line),
            "anchor_mode": str(candidate.get("anchor_mode", "high")),
            "fit_source": str(candidate.get("fit_source", "pair_direct")),
            "line_frozen_at": candidate["frozen_date"],
            "structure_known_at": candidate["frozen_date"],
            "freeze_date": candidate["frozen_date"],
            "effective_start_date": candidate["first_date"],
            "coverage": {
                "start_index": int(first_p.index),
                "end_index": int(candidate["frozen_index"]),
                "end_date": candidate["frozen_date"],
            },
            "independent_tests": tests,
            "decline_check": decline_check,
            "neckline_relative_height": neckline_rel_height,
        }
        neckline_breakout = {
            "date": current_date,
            "index": int(current_index),
            "close": close_curr,
            "frozen_neckline": info["attempt"].boundary_at_start,
            "neckline_at_confirmation": info["level"],
            "required_close": info["required_close"],
            "atr14_previous": info["prev_atr"],
            "tolerance": float(info["required_close"] - info["level"]),
            "attempt_started_at": info["attempt"].start_date,
            "attempt_started_index": info["attempt"].start_index,
            "attempt_boundary_at_start": info["attempt"].boundary_at_start,
        }

        pattern_id = f"{self.code}:pure_neckline_bottom:{first_p.index}-{last_p.index}:{current_index}"
        evidence = [
            {"code": "main_structure", "value": main_structure},
            {"code": "neckline_selection", "value": neckline_selection},
            {"code": "neckline_tests", "value": tests},
            {"code": "neckline_breakout", "value": neckline_breakout},
            {"code": "neckline_breakout_attempts", "value": [
                {"candidate_id": attempt.candidate_id,
                 "boundary_version": dict(line), "started_at": attempt.start_date,
                 "started_index": attempt.start_index,
                 "atr14_previous": attempt.atr_reference,
                 "required_close": attempt.required_close, "state": attempt.state,
                 "events": deepcopy(attempt.events)}
                for attempt in info.get("attempt_history", [])]},
            {"code": "low_position", "value": low_position},
            {"code": "touch_distribution", "value": touch_distribution},
            {"code": "targets", "value": {"prices": targets, "available": bool(targets)}},
            {"code": "recognition_context", "value": deepcopy(self.recognition_context)},
        ]
        if vol_value is not None:
            evidence.append({"code": "volume_confirmation", "value": {
                "date": current_date,
                "volume_ratio": vol_value,
                "required_ratio": float(MAIN_RULES.get("volume_support_ratio", 1.5)),
                "verified": bool(vol_value >= float(MAIN_RULES.get("volume_support_ratio", 1.5))),
            }})

        return Pattern(
            pattern_id=pattern_id,
            code=self.code,
            kind=self.kind,
            timeframe=self.timeframe,
            pattern_type="pure_neckline_bottom",
            direction="bullish",
            state="confirmed",
            formed_at=candidate["first_date"],
            confirmed_at=int(current_index),
            key_points=key_points,
            neckline=dict(line),
            invalidation=info["base_low"],
            targets=targets,
            evidence=evidence,
            volume_ratio=vol_value,
            volume_verified=bool(vol_value is not None and vol_value >= float(MAIN_RULES.get("volume_support_ratio", 1.5))),
            rule_version=self.recognition_context.get("engine_version", "caisen-joint-pattern-session-v10"),
            data_version=self.recognition_context.get("data_version", "unknown"),
            last_observed_date=current_date,
            confirmation_date=current_date,
            source_rule_version=SOURCE_RULE_VERSION,
        )

    def export_forming_patterns(self, session) -> list[Pattern]:
        """Export the highest-ranked active forming pure-neckline candidate at scan end for WATCH."""
        last_idx = len(session.bars) - 1
        if last_idx < 2 or not self.active_candidates:
            return []

        date_strings = session.date_strings
        current_date = date_strings[last_idx]
        close_arr = session.close_values
        high_arr = session.high_values
        low_arr = session.low_values
        close_last = float(close_arr[last_idx])
        if not np.isfinite(close_last):
            return []

        for candidate in self.active_candidates:
            last_touch_age = _days_between_str(candidate["last_date"], current_date)
            if last_touch_age > self.max_last_touch_age_days:
                continue
            if candidate["frozen_index"] > last_idx:
                continue
            if self._is_consumed(candidate, last_idx):
                continue

            line = candidate["line"]
            first_p = candidate["first_pivot"]
            last_p = candidate["last_pivot"]
            first_idx = int(first_p.index)
            start_level = float(_at(line, first_idx))
            level = float(_at(line, last_idx))
            if start_level <= 0 or level <= 0:
                continue
            decline = (start_level - level) / start_level
            rel_chg = (level - start_level) / start_level
            r_min, r_max = self._slope_bounds_for_dates(candidate["first_date"], current_date)
            if rel_chg < r_min - 1e-12 or rel_chg > r_max + 1e-12:
                continue
            if close_last >= level:
                continue

            range_low = min(self.prefix_min_low, float(self.prior_price_context.get("low", np.inf)))
            range_high = max(self.prefix_max_high, float(self.prior_price_context.get("high", -np.inf)))
            pos_ratio = (
                (level - range_low) / (range_high - range_low)
                if np.isfinite(range_low) and np.isfinite(range_high) and range_high > range_low
                else np.inf
            )
            position_pass = bool(0.0 <= pos_ratio <= self.max_history_position + 1e-12)

            first_date = candidate["first_date"]
            pre_cutoff = _subtract_calendar_years_str(first_date, self.pre_drawdown_years)
            lo_bound = bisect_left(date_strings, pre_cutoff)
            hi_bound = min(last_idx, bisect_left(date_strings, first_date))
            local_pre_high = -np.inf
            if lo_bound < hi_bound:
                high_slice = np.asarray(high_arr[lo_bound:hi_bound], dtype=float)
                finite_h = high_slice[np.isfinite(high_slice)]
                if len(finite_h):
                    local_pre_high = float(np.max(finite_h))
            ctx_pre_high = float(self.prior_price_context.get("two_year_high", {}).get(first_date, -np.inf))
            pre_high = max(local_pre_high, ctx_pre_high)
            if not np.isfinite(pre_high) or pre_high <= 0:
                pre_high = None
                pre_drawdown = None
            else:
                pre_drawdown = (pre_high - level) / pre_high
            drawdown_pass = bool(pre_drawdown is not None and pre_drawdown >= self.min_pre_drawdown - 1e-12)
            if not (position_pass or drawdown_pass):
                continue

            low_seg = np.asarray(low_arr[first_idx:last_idx + 1], dtype=float)
            valid_low_offsets = np.flatnonzero(np.isfinite(low_seg))
            if not len(valid_low_offsets):
                continue
            rel_min_off = int(valid_low_offsets[int(np.argmin(low_seg[valid_low_offsets]))])
            base_low_idx = first_idx + rel_min_off
            base_low = float(low_seg[rel_min_off])
            if not np.isfinite(base_low) or base_low <= 0:
                continue
            rel_height = (level - base_low) / base_low
            if not (self.min_relative_height - 1e-12 <= rel_height <= self.max_relative_height + 1e-12):
                continue

            tests = deepcopy(candidate["tests"])
            height = max(0.0, level - base_low)
            first_target = float(level + height)
            second_target = float(level + 2.0 * height)
            targets = [first_target, second_target] if first_target > 0 and second_target > 0 else []

            touch_dates = [t["pivot_date"] for t in tests]
            gaps = [max(0, _days_between_str(a, b)) for a, b in zip(touch_dates, touch_dates[1:])]
            touch_span_days = max(1, int(candidate["touch_span_days"]))
            total_duration_days = _days_between_str(first_date, current_date)
            mid_date = _mid_date_str(first_date, current_date)
            has_first_half = any(d <= mid_date for d in touch_dates)
            has_second_half = any(d > mid_date for d in touch_dates)
            interior_positions = [
                round(_days_between_str(first_date, d) / touch_span_days, 4)
                for d in touch_dates[1:-1]
            ]
            right_half_touch_count = sum(
                1 for d in touch_dates
                if _days_between_str(first_date, d) / touch_span_days >= 0.50 - 1e-9
            )
            trigger_source = (
                "both" if position_pass and drawdown_pass
                else ("position_only" if position_pass else "drawdown_only")
            )

            key_points = {}
            for idx_num, test in enumerate(tests, start=1):
                key_points[f"pivot_{idx_num}_index"] = int(test["pivot_index"])
                key_points[f"pivot_{idx_num}_date"] = test["pivot_date"]
                key_points[f"pivot_{idx_num}"] = float(test["level"])
                key_points[f"pivot_{idx_num}_kind"] = "high"
            key_points.update({
                "base_low_index": int(base_low_idx),
                "base_low_date": date_strings[base_low_idx],
                "base_low": base_low,
                "first_trough_index": int(first_p.index),
                "latest_anchor_index": int(last_p.index),
                "pivot_scale": "pure_neckline",
            })

            pattern_id = f"{self.code}:pure_neckline_bottom:{first_p.index}-{last_p.index}:forming"
            main_structure = {
                "role": "main",
                "family": "pure_neckline_bottom",
                "scale": "10y" if self.weekly else "5y",
                "pivot_scale": "pure_neckline",
                "first_trough_date": first_date,
                "latest_anchor_date": candidate["last_date"],
                "structure_end_date": current_date,
                "support_lower": base_low,
                "support_upper": level,
                "neckline_effective_start": first_date,
                "neckline_independent_test_count": len(tests),
                "neckline": dict(line),
                "signal_eligible": False,
                "eligibility_reason": "awaiting_fresh_neckline_breakout",
                "observed_date": current_date,
                "structure_known_at": candidate["frozen_date"],
                "frozen_at": candidate["frozen_date"],
                "frozen_at_index": candidate["frozen_index"],
            }
            neckline_selection = {
                "selected_candidate_id": candidate["candidate_id"],
                "selected_line": dict(line),
                "anchor_mode": str(candidate.get("anchor_mode", "high")),
                "fit_source": str(candidate.get("fit_source", "pair_direct")),
                "line_frozen_at": candidate["frozen_date"],
                "structure_known_at": candidate["frozen_date"],
                "freeze_date": candidate["frozen_date"],
                "effective_start_date": first_date,
                "coverage": {
                    "start_index": int(first_p.index),
                    "end_index": int(candidate["frozen_index"]),
                    "end_date": candidate["frozen_date"],
                },
                "independent_tests": tests,
                "decline_check": {
                    "passed": True,
                    "relative_decline": float(decline),
                    "maximum_decline": self.max_decline,
                    "start_index": first_idx,
                    "end_index": int(last_idx),
                },
                "neckline_relative_height": {
                    "reference_date": current_date,
                    "base_price": base_low,
                    "base_kind": "interval_lowest_low",
                    "minimum_ratio": self.min_relative_height,
                    "maximum_ratio": self.max_relative_height,
                    "neckline_price": level,
                    "relative_height": float(rel_height),
                    "passed": True,
                },
            }
            low_position = {
                "passed": True,
                "scope": "neckline_price_at_observed",
                "position_pass": position_pass,
                "drawdown_pass": drawdown_pass,
                "trigger_source": trigger_source,
                "history_end": current_date,
                "range_low": range_low,
                "range_high": range_high,
                "position_ratio": float(pos_ratio) if np.isfinite(pos_ratio) else None,
                "prepattern_high": pre_high,
                "prepattern_drawdown": float(pre_drawdown) if pre_drawdown is not None else None,
            }
            touch_distribution = {
                "independent_test_count": len(tests),
                "first_touch_date": first_date,
                "last_touch_date": candidate["last_date"],
                "touch_span_days": int(candidate["touch_span_days"]),
                "last_touch_age_days": int(last_touch_age),
                "total_duration_days": int(total_duration_days),
                "max_touch_gap_ratio": round(max(gaps) / touch_span_days, 4) if gaps else 1.0,
                "half_split_covered": bool(has_first_half and has_second_half),
                "interior_touch_positions": interior_positions,
                "right_half_touch_count": int(right_half_touch_count),
                "min_touch_span_months": int(self.min_touch_span_months),
                "overall_maturity_enforced": bool(self.enforce_overall_maturity),
                "dual_track_coverage": bool(self.dual_track_coverage),
                "anchor_mode": str(candidate.get("anchor_mode", "high")),
                "fit_source": str(candidate.get("fit_source", "pair_direct")),
                "wick_pierce_count": int(candidate.get("wick_pierce_count", 0)),
                "max_wick_pierce_atr": round(float(candidate.get("max_wick_pierce_atr", 0.0)), 4),
                "body_touch_count": int(candidate.get("body_touch_count", 0)),
            }
            evidence = [
                {"code": "main_structure", "value": main_structure},
                {"code": "main_selection", "value": {
                    "date": current_date,
                    "selected": True,
                    "primary_pattern_id": pattern_id,
                    "reason": "pure_neckline_active_forming_v1",
                }},
                {"code": "neckline_selection", "value": neckline_selection},
                {"code": "neckline_tests", "value": tests},
                {"code": "low_position", "value": low_position},
                {"code": "touch_distribution", "value": touch_distribution},
                {"code": "targets", "value": {"prices": targets, "available": bool(targets)}},
                {"code": "recognition_context", "value": deepcopy(self.recognition_context)},
            ]
            attempt = candidate.get("_confirmation_attempt")
            if attempt is not None and attempt.state == "waiting":
                evidence.append({"code": "neckline_breakout_attempt", "value": {
                    "candidate_id": attempt.candidate_id,
                    "boundary_version": dict(line), "started_at": attempt.start_date,
                    "started_index": attempt.start_index,
                    "boundary_at_start": attempt.boundary_at_start,
                    "atr14_previous": attempt.atr_reference,
                    "required_close": attempt.required_close, "state": attempt.state,
                    "events": deepcopy(attempt.events),
                }})
            return [Pattern(
                pattern_id=pattern_id,
                code=self.code,
                kind=self.kind,
                timeframe=self.timeframe,
                pattern_type="pure_neckline_bottom",
                direction="bullish",
                state="forming",
                formed_at=first_date,
                confirmed_at=None,
                key_points=key_points,
                neckline=dict(line),
                invalidation=base_low,
                targets=targets,
                evidence=evidence,
                volume_ratio=None,
                volume_verified=False,
                rule_version=self.recognition_context.get("engine_version", "caisen-joint-pattern-session-v10"),
                data_version=self.recognition_context.get("data_version", "unknown"),
                last_observed_date=current_date,
                confirmation_date=None,
                source_rule_version=SOURCE_RULE_VERSION,
            )]
        return []
