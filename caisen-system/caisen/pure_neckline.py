"""Causal detector for structure-free pure neckline bottoms."""

from __future__ import annotations

from bisect import bisect_left
import calendar
from collections import defaultdict
from copy import deepcopy
from datetime import date as _date
import math

import numpy as np

from .indicators import volume_ratio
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
        self._body_top_len = -1
        self._body_top_arr = None
        self.active_candidates = []
        self.consumed_phases = []
        self._consumed_by_line = defaultdict(list)
        self._consumed_by_pivot = defaultdict(list)
        self.confirmed_patterns = []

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

    def _qualify_slope(self, left: Pivot, right: Pivot):
        return self._qualify_slope_prices(int(left.index), float(left.price), int(right.index), float(right.price))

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
        ckey = (round(float(slope), 10), round(float(intercept), 8), int(start_idx), int(end_idx))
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
        if pierce_count > self.max_wick_pierce_bars:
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
        if self.dual_track_coverage:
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

        cov_cache = session.neckline_coverage_cache
        cross_cache = session.boundary_crossing_cache
        cand_by_sig = {}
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
                                r_key = (w_xs, w_ys)
                                if self.refit_require_valid_pair or r_key not in refit_seen:
                                    if not self.refit_require_valid_pair:
                                        refit_seen.add(r_key)
                                    refit_line = refit_line_cache.get(r_key)
                                    if refit_line is None and r_key not in refit_line_cache:
                                        w_tols = tuple(float(entry[1]) for entry in wide_grouped)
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

    def _advance_confirmed(self, session, current_index: int):
        close_val = float(session.close_values[current_index])
        high_val = float(session.high_values[current_index])
        date_str = session.date_strings[current_index]
        for pattern in self.confirmed_patterns:
            if pattern.state != "confirmed" or current_index <= int(pattern.confirmed_at or -1):
                continue
            line = pattern.neckline
            if line and close_val < _at(line, current_index):
                pattern.state = "invalidated"
                pattern.last_observed_date = date_str
                for item in pattern.evidence:
                    if item.get("code") == "main_structure":
                        item["value"]["terminal_state"] = "invalidated"
                        item["value"]["structure_end_date"] = date_str
                        break
            elif pattern.targets and high_val >= float(pattern.targets[0]):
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
        prev2_atr = atr_arr[current_index - 2]
        if (not np.isfinite(prev_atr) or prev_atr <= 0
                or not np.isfinite(prev2_atr) or prev2_atr <= 0):
            return []

        prev_buffer = max(self.breakout_min_ticks * self.tick_size, self.breakout_buffer_atr * float(prev2_atr))
        curr_buffer = max(self.breakout_min_ticks * self.tick_size, self.breakout_buffer_atr * float(prev_atr))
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
            if self._is_consumed(candidate, current_index):
                continue

            line = candidate["line"]
            first_idx = candidate["first_pivot"].index
            start_level = float(_at(line, first_idx))
            level = float(_at(line, current_index))
            if start_level <= 0 or level <= 0:
                continue
            decline = (start_level - level) / start_level
            if decline > self.max_decline + 1e-12:
                continue

            prev_level = float(_at(line, current_index - 1))
            if close_prev > prev_level + prev_buffer:
                continue
            required_close = level + curr_buffer
            if close_curr <= required_close:
                continue

            boundary = FrozenBoundary("pure_neck", float(line["slope"]), float(line["intercept"]))
            first_cross = first_buffered_crossing(
                close_arr, atr_arr, boundary, candidate["frozen_index"] + 1, current_index,
                self.tick_size, session.boundary_crossing_cache,
                buffer_multiple=self.breakout_buffer_atr,
                minimum_ticks=float(self.breakout_min_ticks),
            )
            if first_cross != current_index:
                if first_cross is not None:
                    self._remember_consumed(candidate, first_cross, atr_arr, "prior_buffered_crossing_consumed")
                continue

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
                "prev_atr": float(prev_atr),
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
        self._remember_consumed(best_candidate, current_index, atr_arr, "buffered_breakout")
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
            "frozen_neckline": info["level"],
            "required_close": info["required_close"],
            "atr14_previous": info["prev_atr"],
            "tolerance": float(info["required_close"] - info["level"]),
        }

        pattern_id = f"{self.code}:pure_neckline_bottom:{first_p.index}-{last_p.index}:{current_index}"
        evidence = [
            {"code": "main_structure", "value": main_structure},
            {"code": "neckline_selection", "value": neckline_selection},
            {"code": "neckline_tests", "value": tests},
            {"code": "neckline_breakout", "value": neckline_breakout},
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
            if decline > self.max_decline + 1e-12:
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
