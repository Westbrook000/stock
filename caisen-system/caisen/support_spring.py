"""Causal detector for independent horizontal Support Spring reversals."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from copy import deepcopy
from datetime import date as _date
import math

import numpy as np

from .main_bottoms import MAIN_RULES, _subtract_calendar_years_str
from .patterns import invalidation_atr_buffer
from .schemas import Pattern, Pivot

SOURCE_RULE_VERSION = str(MAIN_RULES.get("source_rule_version", "unknown"))


def _days_between_str(d1: str, d2: str) -> int:
    return (_date.fromisoformat(str(d2)[:10]) - _date.fromisoformat(str(d1)[:10])).days


class SupportSpringTracker:
    """Tracks causal horizontal Support Floors, bounded breakdowns, and zero-buffer reclaims."""

    def __init__(
        self,
        code,
        kind,
        timeframe,
        tick_size,
        config,
        recognition_context,
        prior_price_context=None,
    ):
        self.code = str(code)
        self.kind = str(kind)
        self.timeframe = str(timeframe)
        self.tick_size = max(float(tick_size), 1e-6)
        self.config = config
        self.recognition_context = deepcopy(recognition_context or {})
        self.prior_price_context = prior_price_context or {}

        self.weekly = self.timeframe in {"1w", "weekly", "week"}
        self.window_years = int(
            MAIN_RULES.get("timeframes", {})
            .get(self.timeframe, {})
            .get("structure_window_calendar_years", 10 if self.weekly else 5)
        )
        neckline_rules = MAIN_RULES.get("neckline_tests", {})
        self.min_gap = int(
            neckline_rules.get(
                "minimum_separation_weekly_bars"
                if self.weekly
                else "minimum_separation_daily_sessions",
                2 if self.weekly else 10,
            )
        )
        self.min_departure_atr = float(neckline_rules.get("minimum_departure_atr", 1.0))
        self.tolerance_atr = float(neckline_rules.get("tolerance_atr", 0.5))
        self.min_tol_ticks = int(neckline_rules.get("minimum_tolerance_ticks", 2))

        self.min_touches = int(config.support_spring_min_touches)
        self.min_breakdown_depth = float(getattr(config, "support_spring_min_breakdown_depth", 0.0))
        self.max_breakdown_depth = float(config.support_spring_max_breakdown_depth)
        self.reclaim_window_bars = int(
            config.support_spring_reclaim_window_weekly
            if self.weekly
            else config.support_spring_reclaim_window_daily
        )
        self.max_last_touch_age_days = int(config.support_spring_max_last_touch_age_days)
        self.min_base_duration_days = int(
            getattr(
                config,
                "support_spring_min_base_duration_weekly_days"
                if self.weekly
                else "support_spring_min_base_duration_days",
                0,
            )
        )
        self.max_base_duration_days = int(
            getattr(
                config,
                "support_spring_max_base_duration_weekly_days"
                if self.weekly
                else "support_spring_max_base_duration_days",
                0,
            )
        )
        self.enforce_low_position = bool(config.support_spring_enforce_low_position)
        self.max_history_position = float(config.support_spring_max_history_position)
        self.min_pre_drawdown = float(config.support_spring_min_pre_drawdown)
        self.pre_drawdown_years = int(config.support_spring_pre_drawdown_years)
        self.reclaim_buffer_atr = float(getattr(config, "support_spring_reclaim_buffer_atr", 0.0))
        self.allow_drawdown_only = bool(getattr(config, "support_spring_allow_drawdown_only", True))
        raw_gap = getattr(config, "support_spring_touch_gap_atr", None)
        self.touch_gap_atr = self.tolerance_atr if raw_gap is None else float(raw_gap)
        raw_body_tol = getattr(config, "support_spring_touch_body_tol_atr", None)
        self.touch_body_tol_atr = self.tolerance_atr if raw_body_tol is None else float(raw_body_tol)

        self.prefix_min_low = np.inf
        self.prefix_max_high = -np.inf
        self.last_bar_index = -1

        self.active_candidates: list[dict] = []
        self.consumed_phases: list[dict] = []
        self._consumed_by_floor: dict[int, list[dict]] = defaultdict(list)
        self.confirmed_patterns: list[Pattern] = []
        self.invalidated_patterns: list[Pattern] = []
        self._ceil_cap = 0
        self._ceil_tree: list[float] = []
        self._high_cap = 0
        self._high_tree: list[float] = []
        self._trees_built_through = -1
        self._fit_cache: dict[tuple[tuple[int, ...], int], dict | None] = {}

    def on_bar(self, index: int, high: float, low: float):
        if np.isfinite(low) and low < self.prefix_min_low:
            self.prefix_min_low = float(low)
        if np.isfinite(high) and high > self.prefix_max_high:
            self.prefix_max_high = float(high)
        self.last_bar_index = int(index)

    def _floor_bin(self, floor: float) -> int:
        return int(math.floor(float(floor) / max(self.tick_size, 1e-6)))

    def _is_consumed(self, floor: float, touch_indices: tuple[int, ...]) -> bool:
        b = self._floor_bin(floor)
        tset = set(touch_indices)
        tol = 0.5 * self.tick_size
        for db in (-1, 0, 1):
            for phase in self._consumed_by_floor.get(b + db, ()):
                if abs(float(phase["floor"]) - float(floor)) <= tol and (
                    len(tset & phase["touch_indices"]) >= 2
                    or tset == phase["touch_indices"]
                ):
                    return True
        return False

    def _remember_consumed(self, candidate: dict, bar_index: int, reason: str):
        phase = {
            "floor": float(candidate["floor"]),
            "touch_indices": set(candidate["touch_indices"]),
            "bar_index": int(bar_index),
            "reason": str(reason),
        }
        self.consumed_phases.append(phase)
        self._consumed_by_floor[self._floor_bin(phase["floor"])].append(phase)

    @staticmethod
    def _record_reclaim_event(candidate: dict, kind: str, index: int, date: str,
                              *, close=None, reason=None):
        events = candidate.setdefault("reclaim_attempt_events", [])
        event = {
            "kind": kind,
            "index": int(index),
            "date": str(date),
            "attempt_started_index": candidate.get("reclaim_start_index"),
            "attempt_started_at": candidate.get("reclaim_start_date"),
            "boundary": float(candidate["floor"]),
        }
        if close is not None:
            event["close"] = float(close)
        if reason is not None:
            event["reason"] = str(reason)
        if kind == "attempt_started":
            event["required_close"] = float(candidate["reclaim_required_close"])
            event["atr14_previous"] = float(candidate["reclaim_atr_previous"] or 0.0)
            event["buffer"] = float(candidate["reclaim_required_close"] - candidate["floor"])
        events.append(event)

    def _sync_trees(self, session, current_index: int, low_arr: np.ndarray,
                    body_bot_arr: np.ndarray, high_arr: np.ndarray, atr_arr: np.ndarray):
        if self._trees_built_through >= current_index:
            return
        needed = current_index + 1
        if needed > self._ceil_cap:
            new_cap = max(256, self._ceil_cap or 256)
            while new_cap < needed:
                new_cap *= 2
            new_ceil = [math.inf] * (2 * new_cap)
            new_high = [-math.inf] * (2 * new_cap)
            if self._ceil_cap > 0:
                old_c = self._ceil_cap
                for j in range(self._trees_built_through + 1):
                    new_ceil[new_cap + j] = self._ceil_tree[old_c + j]
                    new_high[new_cap + j] = self._high_tree[old_c + j]
                for k in range(new_cap - 1, 0, -1):
                    lc, rc = new_ceil[2 * k], new_ceil[2 * k + 1]
                    new_ceil[k] = lc if lc < rc else rc
                    lh, rh = new_high[2 * k], new_high[2 * k + 1]
                    new_high[k] = lh if lh > rh else rh
            self._ceil_tree = new_ceil
            self._high_tree = new_high
            self._ceil_cap = new_cap
            self._high_cap = new_cap

        cap = self._ceil_cap
        c_tree = self._ceil_tree
        h_tree = self._high_tree
        for j in range(self._trees_built_through + 1, current_index + 1):
            atr_j = float(atr_arr[j]) if j < len(atr_arr) and math.isfinite(atr_arr[j]) else 0.0
            body_tol = self._tol_from_atr(atr_j, self.touch_body_tol_atr)
            wick_tol = max(self.min_tol_ticks * self.tick_size, 1.0 * atr_j)
            bb_j = float(body_bot_arr[j])
            low_j = float(low_arr[j])
            high_j = float(high_arr[j])
            c_val = min(bb_j + body_tol, low_j + wick_tol) if (math.isfinite(bb_j) and math.isfinite(low_j)) else -math.inf
            h_val = high_j if math.isfinite(high_j) else -math.inf
            pos = cap + j
            c_tree[pos] = c_val
            h_tree[pos] = h_val
            pos >>= 1
            while pos:
                lc, rc = c_tree[2 * pos], c_tree[2 * pos + 1]
                c_tree[pos] = lc if lc < rc else rc
                lh, rh = h_tree[2 * pos], h_tree[2 * pos + 1]
                h_tree[pos] = lh if lh > rh else rh
                pos >>= 1
        self._trees_built_through = current_index

    def _query_min_ceil(self, left: int, right: int) -> float:
        l = left + self._ceil_cap
        r = right + self._ceil_cap + 1
        res = math.inf
        tree = self._ceil_tree
        while l < r:
            if l & 1:
                if tree[l] < res:
                    res = tree[l]
                l += 1
            if r & 1:
                r -= 1
                if tree[r] < res:
                    res = tree[r]
            l >>= 1
            r >>= 1
        return res

    def _query_max_high(self, left: int, right: int) -> float:
        l = left + self._high_cap
        r = right + self._high_cap + 1
        res = -math.inf
        tree = self._high_tree
        while l < r:
            if l & 1:
                if tree[l] > res:
                    res = tree[l]
                l += 1
            if r & 1:
                r -= 1
                if tree[r] > res:
                    res = tree[r]
            l >>= 1
            r >>= 1
        return res

    def _body_bottom_array(self, session) -> np.ndarray:
        open_arr = session._cached_float_array("_spring_open_arr", session.open_values)
        close_arr = session._cached_float_array("_spring_close_arr", session.close_values)
        return np.minimum(open_arr, close_arr)

    def _group_independent_touches(
        self,
        pivots: list[Pivot],
        floor: float,
        high_arr: np.ndarray,
        atr_arr: np.ndarray,
        tols: list[float],
    ) -> list[tuple[Pivot, float]]:
        grouped: list[tuple[Pivot, float]] = []
        for pivot, tol in zip(pivots, tols):
            if grouped:
                prev = grouped[-1][0]
                if pivot.index - prev.index < self.min_gap:
                    continue
                if pivot.index <= prev.index + 1:
                    continue
                between_high = self._query_max_high(prev.index + 1, pivot.index - 1)
                if not math.isfinite(between_high):
                    continue
                departure = between_high - float(floor)
                prev_atr = atr_arr[prev.confirmed_at] if prev.confirmed_at < len(atr_arr) else math.nan
                cur_atr = atr_arr[pivot.confirmed_at] if pivot.confirmed_at < len(atr_arr) else math.nan
                ref_atr = max(
                    float(prev_atr) if math.isfinite(prev_atr) else 0.0,
                    float(cur_atr) if math.isfinite(cur_atr) else 0.0,
                )
                if ref_atr <= 0.0 or departure < self.min_departure_atr * ref_atr:
                    continue
            grouped.append((pivot, float(tol)))
        return grouped

    def _min_breakdown_depth_price(self, floor: float, atr_at_low: float) -> float:
        """Minimum required breakdown price drop below `floor`."""
        return max(2.0 * self.tick_size, 0.5 * atr_at_low, self.min_breakdown_depth * floor)

    def _base_duration_status(self, cand: dict, ref_date: str) -> tuple[int, str]:
        """Return (calendar_days, status) from first touch to `ref_date`."""
        days = _days_between_str(cand["first_pivot"].date, ref_date)
        if self.max_base_duration_days > 0 and days > self.max_base_duration_days:
            return days, "too_long"
        if self.min_base_duration_days > 0 and days < self.min_base_duration_days:
            return days, "too_short"
        return days, "ok"

    def _tol_from_atr(self, atr_val: float, ratio: float) -> float:
        """Convert an ATR ratio to price tolerance, enforcing tick minimum when ratio > 0."""
        if ratio <= 0.0:
            return 0.0
        return max(self.min_tol_ticks * self.tick_size, float(ratio) * atr_val)

    def _touch_bounds(self, low_price: float, body_bot: float, atr_val: float) -> tuple[float, float, float]:
        """Return (lo_bound, hi_bound, weight_tol) for a support touch candle."""
        gap_tol = self._tol_from_atr(atr_val, self.touch_gap_atr)
        body_tol = self._tol_from_atr(atr_val, self.touch_body_tol_atr)
        weight_tol = max(body_tol, gap_tol, self.min_tol_ticks * self.tick_size)
        return float(low_price) - gap_tol, float(body_bot) + body_tol, float(weight_tol)

    def _compute_weighted_floor(
        self,
        pivots: list[Pivot],
        weight_tols: list[float],
        lo_bounds: list[float],
        hi_bounds: list[float],
    ) -> tuple[float, int, float] | None:
        first_idx = pivots[0].index
        frozen_idx = max(p.confirmed_at for p in pivots)
        y_lo = max(lo_bounds)
        y_hi = min(hi_bounds)
        cov_ceil = self._query_min_ceil(first_idx, frozen_idx)
        if not math.isfinite(cov_ceil):
            return None
        y_hi = min(y_hi, cov_ceil)
        if y_lo > y_hi + 1e-12:
            return None
        weights = [1.0 / max(tol, self.tick_size) ** 2 for tol in weight_tols]
        w_sum = sum(weights)
        if w_sum <= 0.0:
            return None
        y_raw = sum(w * float(p.price) for w, p in zip(weights, pivots)) / w_sum
        floor = min(max(y_raw, y_lo), y_hi)
        residual = sum(w * (float(p.price) - floor) ** 2 for w, p in zip(weights, pivots))
        return float(floor), int(frozen_idx), float(residual)

    def _fit_horizontal_floor(
        self,
        sub_pivots: list[Pivot],
        sub_tols: list[float],
        sub_lo_bounds: list[float],
        sub_hi_bounds: list[float],
        high_arr: np.ndarray,
        atr_arr: np.ndarray,
    ) -> dict | None:
        if len(sub_pivots) < self.min_touches:
            return None
        initial = self._compute_weighted_floor(
            sub_pivots, sub_tols, sub_lo_bounds, sub_hi_bounds
        )
        if initial is None:
            return None
        floor, _, _ = initial

        grouped = self._group_independent_touches(sub_pivots, floor, high_arr, atr_arr, sub_tols)
        if len(grouped) < self.min_touches:
            return None

        pos_by_id = {id(p): k for k, p in enumerate(sub_pivots)}
        ind_positions = [pos_by_id[id(p)] for p, _ in grouped]
        ind_pivots = [sub_pivots[k] for k in ind_positions]
        ind_tols = [sub_tols[k] for k in ind_positions]
        ind_lo_bounds = [sub_lo_bounds[k] for k in ind_positions]
        ind_hi_bounds = [sub_hi_bounds[k] for k in ind_positions]
        refit = self._compute_weighted_floor(
            ind_pivots, ind_tols, ind_lo_bounds, ind_hi_bounds
        )
        if refit is None:
            return None
        ind_floor, ind_frozen, residual = refit
        return {
            "floor": ind_floor,
            "touches": ind_pivots,
            "touch_tols": ind_tols,
            "touch_indices": tuple(p.index for p in ind_pivots),
            "first_pivot": ind_pivots[0],
            "last_pivot": ind_pivots[-1],
            "frozen_index": ind_frozen,
            "residual": residual,
        }

    def refresh_candidates(self, session, current_index: int):
        pivots = session.support["pivots"]
        if len(pivots) < self.min_touches:
            return
        date_strings = session.date_strings
        current_date = date_strings[current_index]
        window_cutoff = _subtract_calendar_years_str(current_date, self.window_years)
        pool = [p for p in pivots if p.date >= window_cutoff]
        if len(pool) < self.min_touches:
            return

        atr_arr = session._cached_float_array("_spring_atr_arr", session.atr_values)
        low_arr = session._cached_float_array("_spring_low_arr", session.low_values)
        high_arr = session._cached_float_array("_spring_high_arr", session.high_values)
        body_bot_arr = self._body_bottom_array(session)
        self._sync_trees(session, current_index, low_arr, body_bot_arr, high_arr, atr_arr)

        intervals = []
        endpoints = []
        for idx, pivot in enumerate(pool):
            if pivot.confirmed_at >= len(atr_arr):
                continue
            atr_val = float(atr_arr[pivot.confirmed_at])
            if not math.isfinite(atr_val) or atr_val <= 0.0:
                continue
            bb = float(body_bot_arr[pivot.index])
            lo_bound, hi_bound, tol = self._touch_bounds(float(pivot.price), bb, atr_val)
            if lo_bound > hi_bound:
                continue
            intervals.append((pivot, tol, lo_bound, hi_bound))
            endpoints.append((lo_bound, 0, idx))
            endpoints.append((hi_bound, 1, idx))

        if len(intervals) < self.min_touches:
            return

        endpoints.sort(key=lambda item: (item[0], item[1]))
        active_set: set[int] = set()
        maximal_sets: list[tuple[int, ...]] = []
        seen_sets: set[tuple[int, ...]] = set()
        prev_was_add = False
        for _, kind_flag, pos in endpoints:
            if kind_flag == 0:
                active_set.add(pos)
                prev_was_add = True
            else:
                if prev_was_add and len(active_set) >= self.min_touches:
                    sig = tuple(sorted(active_set))
                    if sig not in seen_sets:
                        seen_sets.add(sig)
                        maximal_sets.append(sig)
                active_set.discard(pos)
                prev_was_add = False

        # Preserve in-progress breakdown candidates when new pivots confirm
        existing_by_sig = {
            cand["touch_indices"]: cand for cand in self.active_candidates
        }
        cand_by_sig: dict[tuple[int, ...], dict] = {}
        for sig, cand in existing_by_sig.items():
            if cand["first_pivot"].date >= window_cutoff and not self._is_consumed(cand["floor"], sig):
                cand_by_sig[sig] = cand

        for pos_tuple in maximal_sets:
            sub_pivots = [intervals[p][0] for p in pos_tuple]
            sub_tols = [intervals[p][1] for p in pos_tuple]
            sub_los = [intervals[p][2] for p in pos_tuple]
            sub_his = [intervals[p][3] for p in pos_tuple]
            for start in range(0, len(sub_pivots) - self.min_touches + 1):
                slice_pivots = sub_pivots[start:]
                fit_key = (tuple(p.index for p in slice_pivots), max(p.confirmed_at for p in slice_pivots))
                if fit_key in self._fit_cache:
                    fitted = self._fit_cache[fit_key]
                else:
                    fitted = self._fit_horizontal_floor(
                        slice_pivots,
                        sub_tols[start:],
                        sub_los[start:],
                        sub_his[start:],
                        high_arr,
                        atr_arr,
                    )
                    self._fit_cache[fit_key] = fitted
                if fitted is None:
                    continue
                tsig = fitted["touch_indices"]
                if self._is_consumed(fitted["floor"], tsig):
                    continue
                if tsig not in cand_by_sig:
                    cand_by_sig[tsig] = {
                        **fitted,
                        "phase": "forming",
                        "breakdown_start_index": None,
                        "breakdown_start_date": None,
                        "breakdown_min_low": None,
                        "breakdown_min_low_index": None,
                    }
                break

        self.active_candidates = list(cand_by_sig.values())

    def _passes_low_position(self, session, floor: float, first_date: str, current_index: int) -> dict:
        range_low = min(self.prefix_min_low, float(self.prior_price_context.get("low", np.inf)))
        range_high = max(self.prefix_max_high, float(self.prior_price_context.get("high", -np.inf)))
        pos_ratio = (
            (floor - range_low) / (range_high - range_low)
            if np.isfinite(range_low) and np.isfinite(range_high) and range_high > range_low
            else np.inf
        )
        position_pass = bool(0.0 <= pos_ratio <= self.max_history_position + 1e-12)

        date_strings = session.date_strings
        high_arr = session.high_values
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
        if not np.isfinite(pre_high) or pre_high <= 0.0:
            pre_high = None
            pre_drawdown = None
        else:
            pre_drawdown = (pre_high - floor) / pre_high
        drawdown_pass = bool(
            pre_drawdown is not None and pre_drawdown >= self.min_pre_drawdown - 1e-12
        )
        if not self.enforce_low_position:
            passed = True
        elif self.allow_drawdown_only:
            passed = position_pass or drawdown_pass
        else:
            passed = position_pass
        return {
            "passed": passed,
            "position_pass": position_pass,
            "drawdown_pass": drawdown_pass,
            "pos_ratio": float(pos_ratio) if np.isfinite(pos_ratio) else None,
            "pre_high": pre_high,
            "pre_drawdown": float(pre_drawdown) if pre_drawdown is not None else None,
            "range_low": float(range_low) if np.isfinite(range_low) else None,
            "range_high": float(range_high) if np.isfinite(range_high) else None,
        }

    def step_bar(self, session, current_index: int) -> list[Pattern]:
        date_strings = session.date_strings
        current_date = date_strings[current_index]
        close_curr = float(session.close_values[current_index])
        low_curr = float(session.low_values[current_index])
        atr_arr = session.atr_values

        # Advance post-confirmation invalidation for confirmed patterns
        for pattern in self.confirmed_patterns:
            if pattern.state != "confirmed" or pattern.confirmed_at is None:
                continue
            if int(current_index) + int(session.coordinate_offset) <= int(pattern.confirmed_at):
                continue
            min_low_val = float(pattern.invalidation)
            buf = invalidation_atr_buffer(atr_arr, current_index)
            pattern.last_observed_date = current_date
            if close_curr < min_low_val - buf:
                pattern.state = "invalidated"
                pattern.evidence.append(
                    {
                        "code": "structure_invalidation",
                        "value": {
                            "date": current_date,
                            "index": int(current_index) + int(session.coordinate_offset),
                            "level": min_low_val,
                            "threshold": min_low_val - buf,
                            "atr_buffer": buf,
                            "close": close_curr,
                            "reason": "close_below_spring_low",
                        },
                    }
                )
                self.invalidated_patterns.append(pattern)

        if not self.active_candidates:
            return []

        window_cutoff = _subtract_calendar_years_str(current_date, self.window_years)
        retained: list[dict] = []
        emitted: list[tuple[dict, dict]] = []

        for cand in self.active_candidates:
            if cand["first_pivot"].date < window_cutoff:
                continue
            if self._is_consumed(cand["floor"], cand["touch_indices"]):
                continue
            if current_index <= cand["frozen_index"]:
                retained.append(cand)
                continue

            floor = float(cand["floor"])
            if cand["phase"] == "forming":
                if close_curr < floor:
                    _, dur_status = self._base_duration_status(cand, current_date)
                    if dur_status == "too_long":
                        self._remember_consumed(cand, current_index, "base_duration_exceeded")
                        continue
                    if dur_status == "too_short":
                        retained.append(cand)
                        continue
                    last_touch_age = _days_between_str(cand["last_pivot"].date, current_date)
                    if self.max_last_touch_age_days > 0 and last_touch_age > self.max_last_touch_age_days:
                        self._remember_consumed(cand, current_index, "last_touch_too_old")
                        continue
                    depth_ratio = (floor - low_curr) / floor if floor > 0 else 1.0
                    if depth_ratio > self.max_breakdown_depth + 1e-12:
                        self._remember_consumed(cand, current_index, "breakdown_depth_exceeded")
                        continue
                    cand["phase"] = "breakdown"
                    cand["breakdown_start_index"] = current_index
                    cand["breakdown_start_date"] = current_date
                    cand["breakdown_min_low"] = low_curr
                    cand["breakdown_min_low_index"] = current_index
                    cand["reclaim_start_index"] = None
                    cand["reclaim_start_date"] = None
                    cand["reclaim_atr_previous"] = None
                    cand["reclaim_required_close"] = None
                retained.append(cand)
                continue

            # Breakdown and a buffered reclaim may span several bars. Keep the
            # measured low current, but never move the confirmation price after
            # the first close back above the floor.
            if low_curr < float(cand["breakdown_min_low"]):
                cand["breakdown_min_low"] = low_curr
                cand["breakdown_min_low_index"] = current_index

            min_low = float(cand["breakdown_min_low"])
            min_low_idx = int(cand["breakdown_min_low_index"])
            depth_ratio = (floor - min_low) / floor if floor > 0 else 1.0
            if depth_ratio > self.max_breakdown_depth + 1e-12:
                if cand.get("phase") == "reclaim_pending":
                    self._record_reclaim_event(cand, "invalidated", current_index, current_date,
                                               close=close_curr, reason="breakdown_depth_exceeded")
                self._remember_consumed(cand, current_index, "breakdown_depth_exceeded")
                continue

            if current_index - int(cand["breakdown_start_index"]) > self.reclaim_window_bars:
                if cand.get("phase") == "reclaim_pending":
                    self._record_reclaim_event(cand, "attempt_expired", current_index, current_date,
                                               close=close_curr, reason="reclaim_window_exceeded")
                self._remember_consumed(cand, current_index, "reclaim_window_exceeded")
                continue

            if cand["phase"] == "reclaim_pending":
                # A close strictly back below support cancels only this attempt;
                # the still-live breakdown can make a fresh reclaim attempt.
                if close_curr < floor:
                    self._record_reclaim_event(cand, "attempt_cancelled", current_index, current_date,
                                               close=close_curr, reason="close_below_floor")
                    cand["phase"] = "breakdown"
                    cand["reclaim_start_index"] = None
                    cand["reclaim_start_date"] = None
                    cand["reclaim_atr_previous"] = None
                    cand["reclaim_required_close"] = None
                    retained.append(cand)
                    continue
                prev_atr = float(cand["reclaim_atr_previous"] or 0.0)
                reclaim_required_close = float(cand["reclaim_required_close"])
                if close_curr <= reclaim_required_close:
                    retained.append(cand)
                    continue
            else:
                # Only a completed close above the floor starts an attempt.
                if close_curr <= floor:
                    retained.append(cand)
                    continue
                atr_at_low = (
                    float(atr_arr[min_low_idx])
                    if min_low_idx < len(atr_arr) and math.isfinite(atr_arr[min_low_idx])
                    else 0.0
                )
                min_depth = self._min_breakdown_depth_price(floor, atr_at_low)
                if (floor - min_low) < min_depth - 1e-12:
                    # Shallow noise dip: reset back to forming without consuming floor
                    cand["phase"] = "forming"
                    cand["breakdown_start_index"] = None
                    cand["breakdown_start_date"] = None
                    cand["breakdown_min_low"] = None
                    cand["breakdown_min_low_index"] = None
                    retained.append(cand)
                    continue

                prev_atr = (
                    float(atr_arr[current_index - 1])
                    if current_index > 0
                    and (current_index - 1) < len(atr_arr)
                    and math.isfinite(atr_arr[current_index - 1])
                    else 0.0
                )
                reclaim_buf = max(2.0 * self.tick_size, self.reclaim_buffer_atr * prev_atr)
                reclaim_required_close = float(floor + reclaim_buf)
                cand["phase"] = "reclaim_pending"
                cand["reclaim_start_index"] = int(current_index)
                cand["reclaim_start_date"] = current_date
                cand["reclaim_atr_previous"] = float(prev_atr)
                cand["reclaim_required_close"] = reclaim_required_close
                self._record_reclaim_event(cand, "attempt_started", current_index, current_date,
                                           close=close_curr)
                if close_curr <= reclaim_required_close:
                    retained.append(cand)
                    continue

            last_touch_age = _days_between_str(
                cand["last_pivot"].date, cand["breakdown_start_date"]
            )
            if self.max_last_touch_age_days > 0 and last_touch_age > self.max_last_touch_age_days:
                self._remember_consumed(cand, current_index, "last_touch_too_old")
                continue
            base_duration, dur_status = self._base_duration_status(
                cand, cand["breakdown_start_date"]
            )
            if dur_status == "too_long":
                self._remember_consumed(cand, current_index, "base_duration_exceeded")
                continue
            if dur_status == "too_short":
                retained.append(cand)
                continue

            low_pos_info = self._passes_low_position(
                session, floor, cand["first_pivot"].date, current_index
            )
            if not low_pos_info["passed"]:
                self._remember_consumed(cand, current_index, "low_position_failed")
                continue

            emitted.append(
                (
                    cand,
                    {
                        "floor": floor,
                        "min_low": min_low,
                        "min_low_idx": min_low_idx,
                        "min_low_date": date_strings[min_low_idx],
                        "depth_ratio": float(depth_ratio),
                        "last_touch_age_days": int(last_touch_age),
                        "base_duration_days": int(base_duration),
                        "low_position": low_pos_info,
                        "reclaim_buffer_atr": float(self.reclaim_buffer_atr),
                        "reclaim_atr_previous": float(prev_atr),
                        "reclaim_required_close": reclaim_required_close,
                        "reclaim_attempt_date": cand["reclaim_start_date"],
                        "attempt_events": [
                            *cand.get("reclaim_attempt_events", []),
                            {"kind": "confirmed", "index": int(current_index),
                             "date": current_date,
                             "attempt_started_index": cand.get("reclaim_start_index"),
                             "attempt_started_at": cand.get("reclaim_start_date"),
                             "boundary": float(floor), "required_close": float(reclaim_required_close),
                             "close": float(close_curr)},
                        ],
                    },
                )
            )
            continue

        if not emitted:
            self.active_candidates = retained
            return []

        best_cand, info = min(
            emitted,
            key=lambda pair: (
                -len(pair[0]["touches"]),
                pair[0]["residual"],
                -(pair[0]["last_pivot"].index - pair[0]["first_pivot"].index),
                pair[0]["first_pivot"].index,
            ),
        )
        self._remember_consumed(best_cand, current_index, "support_spring_reclaim")
        # Drop any retained candidates that share the consumed boundary phase
        self.active_candidates = [
            c for c in retained if not self._is_consumed(c["floor"], c["touch_indices"])
        ]
        pattern = self._build_pattern(session, best_cand, current_index, info)
        self.confirmed_patterns.append(pattern)
        return [pattern]

    def _build_key_points_and_floor(
        self, cand: dict, floor: float, offset: int
    ) -> tuple[str, dict, dict]:
        touches: list[Pivot] = cand["touches"]
        first_p = cand["first_pivot"]
        last_p = cand["last_pivot"]
        anchor_key = "-".join(f"{p.index + offset}:low" for p in touches)
        tf_prefix = "support_spring" if self.timeframe == "1d" else f"support_spring:{self.timeframe}"
        base_id = f"{self.code}:{tf_prefix}:{anchor_key}"

        key_points = {
            "first_trough_index": first_p.index + offset,
            "first_trough_date": first_p.date,
            "latest_anchor_index": last_p.index + offset,
            "latest_anchor_date": last_p.date,
            "pivot_scale": "support_spring_2ATR",
            "floor": floor,
        }
        for idx_num, p in enumerate(touches, 1):
            key_points[f"pivot_{idx_num}_index"] = p.index + offset
            key_points[f"pivot_{idx_num}_date"] = p.date
            key_points[f"pivot_{idx_num}"] = float(p.price)
            key_points[f"pivot_{idx_num}_kind"] = "low"

        support_floor_ev = {
            "code": "support_floor",
            "value": {
                "floor": floor,
                "touch_count": len(touches),
                "touches": [
                    {
                        "index": p.index + offset,
                        "date": p.date,
                        "low": float(p.price),
                        "confirmed_at": p.confirmed_at + offset,
                    }
                    for p in touches
                ],
            },
        }
        return base_id, key_points, support_floor_ev

    def export_forming_patterns(self, session) -> list[Pattern]:
        """Export at most one active breakdown-phase Support Spring candidate for WATCH synthesis."""
        if not session.date_strings or not self.active_candidates:
            return []
        date_strings = session.date_strings
        current_index = len(date_strings) - 1
        current_date = date_strings[current_index]
        close_curr = float(session.close_values[current_index])
        atr_arr = session.atr_values
        window_cutoff = _subtract_calendar_years_str(current_date, self.window_years)
        offset = int(session.coordinate_offset)

        eligible: list[tuple[dict, dict]] = []
        for cand in self.active_candidates:
            if cand.get("phase") not in {"breakdown", "reclaim_pending"}:
                continue
            if cand["first_pivot"].date < window_cutoff:
                continue
            if self._is_consumed(cand["floor"], cand["touch_indices"]):
                continue
            if current_index <= int(cand["frozen_index"]):
                continue
            floor = float(cand["floor"])
            if close_curr <= floor + 1e-12:
                continue
            min_low = float(cand["breakdown_min_low"])
            min_low_idx = int(cand["breakdown_min_low_index"])
            depth_ratio = (floor - min_low) / floor if floor > 0 else 1.0
            if depth_ratio > self.max_breakdown_depth + 1e-12:
                continue
            bars_since = current_index - int(cand["breakdown_start_index"])
            if bars_since < 0 or bars_since > self.reclaim_window_bars:
                continue
            atr_at_low = (
                float(atr_arr[min_low_idx])
                if min_low_idx < len(atr_arr) and math.isfinite(atr_arr[min_low_idx])
                else 0.0
            )
            min_depth = self._min_breakdown_depth_price(floor, atr_at_low)
            if (floor - min_low) < min_depth - 1e-12:
                continue
            last_touch_age = _days_between_str(
                cand["last_pivot"].date, cand["breakdown_start_date"]
            )
            if self.max_last_touch_age_days > 0 and last_touch_age > self.max_last_touch_age_days:
                continue
            base_duration, dur_status = self._base_duration_status(
                cand, cand["breakdown_start_date"]
            )
            if dur_status != "ok":
                continue
            low_pos_info = self._passes_low_position(
                session, floor, cand["first_pivot"].date, current_index
            )
            if not low_pos_info["passed"]:
                continue
            eligible.append(
                (
                    cand,
                    {
                        "floor": floor,
                        "min_low": min_low,
                        "min_low_idx": min_low_idx,
                        "min_low_date": date_strings[min_low_idx],
                        "depth_ratio": float(depth_ratio),
                        "bars_since_breakdown": int(bars_since),
                        "last_touch_age_days": int(last_touch_age),
                        "base_duration_days": int(base_duration),
                        "low_position": low_pos_info,
                    },
                )
            )

        if not eligible:
            return []

        best_cand, info = min(
            eligible,
            key=lambda pair: (
                -len(pair[0]["touches"]),
                pair[0]["residual"],
                -(pair[0]["last_pivot"].index - pair[0]["first_pivot"].index),
                pair[0]["first_pivot"].index,
            ),
        )
        floor = float(info["floor"])
        if best_cand.get("phase") == "reclaim_pending":
            prev_atr = float(best_cand["reclaim_atr_previous"] or 0.0)
            reclaim_required_close = float(best_cand["reclaim_required_close"])
        else:
            prev_atr = (
                float(atr_arr[current_index - 1])
                if current_index > 0
                and (current_index - 1) < len(atr_arr)
                and math.isfinite(atr_arr[current_index - 1])
                else 0.0
            )
            reclaim_buf = max(2.0 * self.tick_size, self.reclaim_buffer_atr * prev_atr)
            reclaim_required_close = float(floor + reclaim_buf)
        base_id, key_points, support_floor_ev = self._build_key_points_and_floor(
            best_cand, floor, offset
        )
        evidence = [
            support_floor_ev,
            {
                "code": "spring_breakdown",
                "value": {
                    "in_breakdown": True,
                    "known_at": best_cand["breakdown_start_date"],
                    "breakdown_start_date": best_cand["breakdown_start_date"],
                    "breakdown_start_index": int(best_cand["breakdown_start_index"]) + offset,
                    "breakdown_min_low": float(info["min_low"]),
                    "breakdown_min_low_date": info["min_low_date"],
                    "breakdown_depth_ratio": float(info["depth_ratio"]),
                    "min_breakdown_depth_ratio": float(self.min_breakdown_depth),
                    "bars_since_breakdown": info["bars_since_breakdown"],
                    "reclaim_window_bars": int(self.reclaim_window_bars),
                    "last_touch_age_days": info["last_touch_age_days"],
                    "base_duration_days": int(info.get("base_duration_days", 0)),
                    "reclaim_buffer_atr": float(self.reclaim_buffer_atr),
                    "reclaim_atr_previous": float(prev_atr),
                    "reclaim_required_close": reclaim_required_close,
                    "reclaim_attempt_date": best_cand.get("reclaim_start_date"),
                    "attempt_events": deepcopy(best_cand.get("reclaim_attempt_events", [])),
                },
            },
            {"code": "low_position", "value": info["low_position"]},
            {
                "code": "targets",
                "value": {
                    "prices": [],
                    "available": False,
                    "method": "fixed_20pct_entry_target",
                    "target_fraction": 0.20,
                },
            },
            {
                "code": "recognition_context",
                "value": deepcopy(
                    session.provenance.get("recognition_context")
                    or {"recognition_experiment": None}
                ),
            },
        ]
        return [
            Pattern(
                pattern_id=f"{base_id}:forming",
                code=self.code,
                kind=self.kind,
                timeframe=self.timeframe,
                pattern_type="support_spring",
                direction="bullish",
                state="forming",
                formed_at=best_cand["first_pivot"].date,
                confirmed_at=None,
                key_points=key_points,
                neckline={"slope": 0.0, "intercept": floor},
                invalidation=float(best_cand["breakdown_min_low"]),
                targets=[],
                evidence=evidence,
                data_version=session.provenance.get("data_version", "unknown"),
                last_observed_date=current_date,
                rule_version=SOURCE_RULE_VERSION,
                confirmation_date=None,
            )
        ]

    def _build_pattern(self, session, cand: dict, current_index: int, info: dict) -> Pattern:
        date_strings = session.date_strings
        current_date = date_strings[current_index]
        offset = int(session.coordinate_offset)
        floor = float(info["floor"])
        first_p = cand["first_pivot"]
        pattern_id, key_points, support_floor_ev = self._build_key_points_and_floor(
            cand, floor, offset
        )

        evidence = [
            support_floor_ev,
            {
                "code": "spring_reclaim",
                "value": {
                    "breakdown_start_date": cand["breakdown_start_date"],
                    "breakdown_min_low": float(info["min_low"]),
                    "breakdown_min_low_date": info["min_low_date"],
                    "breakdown_depth_ratio": float(info["depth_ratio"]),
                    "min_breakdown_depth_ratio": float(self.min_breakdown_depth),
                    "reclaim_attempt_date": info.get("reclaim_attempt_date"),
                    "reclaim_date": current_date,
                    "reclaim_close": float(session.close_values[current_index]),
                    "last_touch_age_days": info["last_touch_age_days"],
                    "base_duration_days": int(info.get("base_duration_days", 0)),
                    "reclaim_buffer_atr": float(info.get("reclaim_buffer_atr", 0.0)),
                    "reclaim_atr_previous": float(info.get("reclaim_atr_previous", 0.0)),
                    "reclaim_required_close": float(info.get("reclaim_required_close", floor)),
                    "attempt_events": deepcopy(info.get("attempt_events", [])),
                },
            },
            {"code": "low_position", "value": info["low_position"]},
            {
                "code": "targets",
                "value": {
                    "prices": [],
                    "available": False,
                    "method": "fixed_20pct_entry_target",
                    "target_fraction": 0.20,
                },
            },
            {
                "code": "recognition_context",
                "value": deepcopy(
                    session.provenance.get("recognition_context")
                    or {"recognition_experiment": None}
                ),
            },
        ]

        return Pattern(
            pattern_id=pattern_id,
            code=self.code,
            kind=self.kind,
            timeframe=self.timeframe,
            pattern_type="support_spring",
            direction="bullish",
            state="confirmed",
            formed_at=first_p.date,
            confirmed_at=current_index + offset,
            key_points=key_points,
            neckline={"slope": 0.0, "intercept": floor},
            invalidation=float(info["min_low"]),
            targets=[],
            evidence=evidence,
            data_version=session.provenance.get("data_version", "unknown"),
            last_observed_date=current_date,
            rule_version=SOURCE_RULE_VERSION,
            confirmation_date=current_date,
        )
