"""Stateless ComputeKernelAdapter isolating C99 acceleration behind a narrow seam.

All pattern recognizers call C99 acceleration kernels exclusively through this
adapter (ADR 0010). Future replacements (Numba, Cython, Rust/PyO3) only need
to swap or extend this adapter without touching pattern rules or callers.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import math
from typing import Any, Optional, Protocol, Sequence

import numpy as np
from numpy.typing import NDArray

from caisen import _accel
from caisen.pattern_engine.primitives import solve_high_tip_polygon_qp


class ComputeKernel(Protocol):
    """Protocol for stateless numerical compute kernels used by pattern_engine."""

    def accel_available(self) -> bool: ...

    def create_max_touch_cache(self) -> Any: ...

    def free_max_touch_cache(self, ptr: Any) -> None: ...

    def discover_max_touch_sets(
        self,
        pool_indices: NDArray[np.int32],
        pool_prices: NDArray[np.float64],
        pool_body: NDArray[np.float64],
        pool_tol: NDArray[np.float64],
        pool_lo: NDArray[np.float64],
        pool_hi: NDArray[np.float64],
        pool_bc: NDArray[np.float64],
        pool_ord: NDArray[np.int32],
        pool_plus_months_ord: NDArray[np.int32],
        pool_conf_atr: NDArray[np.float64],
        low_arr: NDArray[np.float64],
        min_gap: int,
        min_tests: int,
        min_span_months: int,
        min_span_days: int,
        min_departure_atr: float,
        use_annualized_slope: bool,
        max_annual_decline: float,
        max_annual_rise: float,
        max_cumulative_decline: float,
        max_cumulative_rise: float,
        max_decline: float,
        max_rise: float,
        min_gap_span_ratio: float = 0.0,
    ) -> Optional[tuple[list[tuple[int, ...]], NDArray[np.float64]]]: ...

    def discover_and_solve_max_touch_candidates(
        self,
        pool_indices: NDArray[np.int32],
        pool_prices: NDArray[np.float64],
        pool_body: NDArray[np.float64],
        pool_tol: NDArray[np.float64],
        pool_lo: NDArray[np.float64],
        pool_hi: NDArray[np.float64],
        pool_bc: NDArray[np.float64],
        pool_conf_at: NDArray[np.int32],
        pool_ord: NDArray[np.int32],
        pool_plus_months_ord: NDArray[np.int32],
        pool_conf_atr: NDArray[np.float64],
        low_arr: NDArray[np.float64],
        b_top: NDArray[np.float64],
        wick_caps: NDArray[np.float64],
        bar_floor: NDArray[np.float64],
        min_gap: int,
        min_tests: int,
        min_span_months: int,
        min_span_days: int,
        interior_pos_min: Optional[float],
        interior_pos_max: Optional[float],
        min_departure_atr: float,
        use_annualized_slope: bool,
        max_annual_decline: float,
        max_annual_rise: float,
        max_cumulative_decline: float,
        max_cumulative_rise: float,
        max_decline: float,
        max_rise: float,
        tick_size: float,
        cache_ptr: Any = None,
        min_gap_span_ratio: float = 0.0,
    ) -> Optional[tuple[list[tuple[tuple[int, ...], int, float, float]], NDArray[np.float64]]]: ...

    def solve_high_tip_cutting_plane(
        self,
        xs: Sequence[int],
        highs: Sequence[float],
        lowers: Sequence[float],
        uppers: Sequence[float],
        tols: Sequence[float],
        alpha_min: float,
        alpha_max: float,
        tick_size: float,
        bar_floor: NDArray[np.float64],
        frozen_index: int,
    ) -> Optional[dict[str, float]]: ...

    def triangle_find_candidates(
        self,
        low_indices: NDArray[np.int32],
        low_prices: NDArray[np.float64],
        low_tols: NDArray[np.float64],
        high_indices: NDArray[np.int32],
        high_prices: NDArray[np.float64],
        high_tols: NDArray[np.float64],
    ) -> Optional[list[tuple[int, int, int, int, int]]]: ...


class PurePythonComputeKernel:
    """Pure Python IEEE-754 double reference kernel for parity testing and fallback."""

    def accel_available(self) -> bool:
        return False

    def create_max_touch_cache(self) -> Any:
        return None

    def free_max_touch_cache(self, ptr: Any) -> None:
        return None

    def discover_max_touch_sets(
        self,
        pool_indices: NDArray[np.int32],
        pool_prices: NDArray[np.float64],
        pool_body: NDArray[np.float64],
        pool_tol: NDArray[np.float64],
        pool_lo: NDArray[np.float64],
        pool_hi: NDArray[np.float64],
        pool_bc: NDArray[np.float64],
        pool_ord: NDArray[np.int32],
        pool_plus_months_ord: NDArray[np.int32],
        pool_conf_atr: NDArray[np.float64],
        low_arr: NDArray[np.float64],
        min_gap: int,
        min_tests: int,
        min_span_months: int,
        min_span_days: int,
        min_departure_atr: float,
        use_annualized_slope: bool,
        max_annual_decline: float,
        max_annual_rise: float,
        max_cumulative_decline: float,
        max_cumulative_rise: float,
        max_decline: float,
        max_rise: float,
        min_gap_span_ratio: float = 0.0,
    ) -> Optional[tuple[list[tuple[int, ...]], NDArray[np.float64]]]:
        return None

    def discover_and_solve_max_touch_candidates(
        self,
        pool_indices: NDArray[np.int32],
        pool_prices: NDArray[np.float64],
        pool_body: NDArray[np.float64],
        pool_tol: NDArray[np.float64],
        pool_lo: NDArray[np.float64],
        pool_hi: NDArray[np.float64],
        pool_bc: NDArray[np.float64],
        pool_conf_at: NDArray[np.int32],
        pool_ord: NDArray[np.int32],
        pool_plus_months_ord: NDArray[np.int32],
        pool_conf_atr: NDArray[np.float64],
        low_arr: NDArray[np.float64],
        b_top: NDArray[np.float64],
        wick_caps: NDArray[np.float64],
        bar_floor: NDArray[np.float64],
        min_gap: int,
        min_tests: int,
        min_span_months: int,
        min_span_days: int,
        interior_pos_min: Optional[float],
        interior_pos_max: Optional[float],
        min_departure_atr: float,
        use_annualized_slope: bool,
        max_annual_decline: float,
        max_annual_rise: float,
        max_cumulative_decline: float,
        max_cumulative_rise: float,
        max_decline: float,
        max_rise: float,
        tick_size: float,
        max_touch_gap_ratio: float = 1.0,
        cache_ptr: Any = None,
        min_gap_span_ratio: float = 0.0,
    ) -> Optional[tuple[list[tuple[tuple[int, ...], int, float, float]], NDArray[np.float64]]]:
        return None

    def solve_high_tip_cutting_plane(
        self,
        xs: Sequence[int],
        highs: Sequence[float],
        lowers: Sequence[float],
        uppers: Sequence[float],
        tols: Sequence[float],
        alpha_min: float,
        alpha_max: float,
        tick_size: float,
        bar_floor: NDArray[np.float64],
        frozen_index: int,
    ) -> Optional[dict[str, float]]:
        if len(xs) < 2:
            return None
        x0 = int(xs[0])
        cuts: list[tuple[int, float]] = []
        solved_line: Optional[dict[str, float]] = None
        for _ in range(6):
            cand_line = solve_high_tip_polygon_qp(
                xs,
                highs,
                lowers,
                uppers,
                tols,
                alpha_min,
                alpha_max,
                tick_size,
                extra_lower_bounds=cuts,
            )
            if cand_line is None:
                return None
            idx_arr = np.arange(x0, frozen_index + 1, dtype=float)
            line_vals = cand_line["slope"] * idx_arr + cand_line["intercept"]
            viol = bar_floor[x0 : frozen_index + 1] - line_vals
            finite_mask = np.isfinite(viol)
            if not np.any(finite_mask):
                solved_line = cand_line
                break
            worst_rel = int(np.argmax(np.where(finite_mask, viol, -math.inf)))
            if float(viol[worst_rel]) <= 1e-9:
                solved_line = cand_line
                break
            xc = x0 + worst_rel
            fc = float(bar_floor[xc])
            if (xc, fc) in cuts:
                return None
            cuts.append((xc, fc))
        return solved_line

    def triangle_find_candidates(
        self,
        low_indices: NDArray[np.int32],
        low_prices: NDArray[np.float64],
        low_tols: NDArray[np.float64],
        high_indices: NDArray[np.int32],
        high_prices: NDArray[np.float64],
        high_tols: NDArray[np.float64],
    ) -> Optional[list[tuple[int, int, int, int, int]]]:
        n_lows = int(len(low_indices))
        n_highs = int(len(high_indices))
        if n_lows < 3 or n_highs < 2:
            return []

        li = [int(v) for v in low_indices]
        lp = [float(v) for v in low_prices]
        lt = [float(v) for v in low_tols]
        hi = [int(v) for v in high_indices]
        hp = [float(v) for v in high_prices]
        ht = [float(v) for v in high_tols]

        pair_max: dict[tuple[int, int], int] = {}
        for a in range(n_lows):
            idx_a = li[a]
            price_a = lp[a]
            start_h = bisect_right(hi, idx_a)
            for b in range(a + 1, n_lows):
                if lp[b] <= price_a:
                    continue
                end_h = bisect_left(hi, li[b], lo=start_h)
                if end_h <= start_h:
                    continue
                best_k = start_h
                best_p = hp[start_h]
                for k in range(start_h + 1, end_h):
                    if hp[k] > best_p:
                        best_p = hp[k]
                        best_k = k
                pair_max[(a, b)] = best_k

        results: list[tuple[int, int, int, int, int]] = []
        for a in range(n_lows):
            first_idx = li[a]
            first_price = lp[a]
            high_start = bisect_left(hi, first_idx)
            best_key: Optional[tuple[int, float, int]] = None
            best_tuple: Optional[tuple[int, int, int, int, int]] = None

            for b in range(a + 1, n_lows):
                if lp[b] <= first_price:
                    continue
                h1 = pair_max.get((a, b))
                if h1 is None:
                    continue
                h1_price = hp[h1]
                h1_idx = hi[h1]

                for c in range(b + 1, n_lows):
                    if lp[c] <= lp[b]:
                        continue
                    h2 = pair_max.get((b, c))
                    if h2 is None or h1_price <= hp[h2]:
                        continue
                    third_idx = li[c]
                    third_price = lp[c]
                    h2_idx = hi[h2]
                    h2_price = hp[h2]

                    u_slope = (h2_price - h1_price) / float(h2_idx - h1_idx) if h2_idx != h1_idx else 0.0
                    u_intercept = h1_price - u_slope * float(h1_idx)
                    l_slope = (third_price - first_price) / float(third_idx - first_idx) if third_idx != first_idx else 0.0
                    l_intercept = first_price - l_slope * float(first_idx)
                    if u_slope >= l_slope:
                        continue
                    denom = l_slope - u_slope
                    if denom <= 0.0:
                        continue
                    apex = (u_intercept - l_intercept) / denom
                    if apex <= float(third_idx):
                        continue

                    high_end = bisect_right(hi, third_idx, lo=high_start)
                    intact = True
                    for k in range(high_start, high_end):
                        p_idx = hi[k]
                        if hp[k] > u_slope * float(p_idx) + u_intercept + ht[k]:
                            intact = False
                            break
                    if not intact:
                        continue

                    low_end = bisect_right(li, third_idx, lo=a)
                    for k in range(a, low_end):
                        p_idx = li[k]
                        if lp[k] < l_slope * float(p_idx) + l_intercept - lt[k]:
                            intact = False
                            break
                    if not intact:
                        continue

                    width = h1_price - first_price
                    cand_key = (-(third_idx - first_idx), -width, li[b])
                    if best_key is None or cand_key < best_key:
                        best_key = cand_key
                        best_tuple = (a, h1, b, h2, c)

            if best_tuple is not None:
                results.append(best_tuple)
        return results


class ComputeKernelAdapter:
    """Stateless adapter wrapping C99 native acceleration with pure Python fallback."""

    def __init__(self, use_native: bool = True) -> None:
        self._use_native = bool(use_native)
        self._python_kernel = PurePythonComputeKernel()

    @property
    def use_native(self) -> bool:
        return self._use_native

    def accel_available(self) -> bool:
        return self._use_native and bool(_accel.accel_available())

    def create_max_touch_cache(self) -> Any:
        if not self.accel_available():
            return None
        return _accel.create_max_touch_cache()

    def free_max_touch_cache(self, ptr: Any) -> None:
        if ptr:
            _accel.free_max_touch_cache(ptr)

    def discover_max_touch_sets(
        self,
        pool_indices: NDArray[np.int32],
        pool_prices: NDArray[np.float64],
        pool_body: NDArray[np.float64],
        pool_tol: NDArray[np.float64],
        pool_lo: NDArray[np.float64],
        pool_hi: NDArray[np.float64],
        pool_bc: NDArray[np.float64],
        pool_ord: NDArray[np.int32],
        pool_plus_months_ord: NDArray[np.int32],
        pool_conf_atr: NDArray[np.float64],
        low_arr: NDArray[np.float64],
        min_gap: int,
        min_tests: int,
        min_span_months: int,
        min_span_days: int,
        min_departure_atr: float,
        use_annualized_slope: bool,
        max_annual_decline: float,
        max_annual_rise: float,
        max_cumulative_decline: float,
        max_cumulative_rise: float,
        max_decline: float,
        max_rise: float,
        min_gap_span_ratio: float = 0.0,
    ) -> Optional[tuple[list[tuple[int, ...]], NDArray[np.float64]]]:
        if self.accel_available():
            return _accel.discover_max_touch_sets(
                pool_indices,
                pool_prices,
                pool_body,
                pool_tol,
                pool_lo,
                pool_hi,
                pool_bc,
                pool_ord,
                pool_plus_months_ord,
                pool_conf_atr,
                low_arr,
                min_gap,
                min_tests,
                min_span_months,
                min_span_days,
                min_departure_atr,
                use_annualized_slope,
                max_annual_decline,
                max_annual_rise,
                max_cumulative_decline,
                max_cumulative_rise,
                max_decline,
                max_rise,
                min_gap_span_ratio=min_gap_span_ratio,
            )
        return self._python_kernel.discover_max_touch_sets(
            pool_indices,
            pool_prices,
            pool_body,
            pool_tol,
            pool_lo,
            pool_hi,
            pool_bc,
            pool_ord,
            pool_plus_months_ord,
            pool_conf_atr,
            low_arr,
            min_gap,
            min_tests,
            min_span_months,
            min_span_days,
            min_departure_atr,
            use_annualized_slope,
            max_annual_decline,
            max_annual_rise,
            max_cumulative_decline,
            max_cumulative_rise,
            max_decline,
            max_rise,
            min_gap_span_ratio=min_gap_span_ratio,
        )

    def discover_and_solve_max_touch_candidates(
        self,
        pool_indices: NDArray[np.int32],
        pool_prices: NDArray[np.float64],
        pool_body: NDArray[np.float64],
        pool_tol: NDArray[np.float64],
        pool_lo: NDArray[np.float64],
        pool_hi: NDArray[np.float64],
        pool_bc: NDArray[np.float64],
        pool_conf_at: NDArray[np.int32],
        pool_ord: NDArray[np.int32],
        pool_plus_months_ord: NDArray[np.int32],
        pool_conf_atr: NDArray[np.float64],
        low_arr: NDArray[np.float64],
        b_top: NDArray[np.float64],
        wick_caps: NDArray[np.float64],
        bar_floor: NDArray[np.float64],
        min_gap: int,
        min_tests: int,
        min_span_months: int,
        min_span_days: int,
        interior_pos_min: Optional[float],
        interior_pos_max: Optional[float],
        min_departure_atr: float,
        use_annualized_slope: bool,
        max_annual_decline: float,
        max_annual_rise: float,
        max_cumulative_decline: float,
        max_cumulative_rise: float,
        max_decline: float,
        max_rise: float,
        tick_size: float,
        max_touch_gap_ratio: float = 1.0,
        cache_ptr: Any = None,
        min_gap_span_ratio: float = 0.0,
    ) -> Optional[tuple[list[tuple[tuple[int, ...], int, float, float]], NDArray[np.float64]]]:
        if self.accel_available():
            return _accel.discover_and_solve_max_touch_candidates(
                pool_indices,
                pool_prices,
                pool_body,
                pool_tol,
                pool_lo,
                pool_hi,
                pool_bc,
                pool_conf_at,
                pool_ord,
                pool_plus_months_ord,
                pool_conf_atr,
                low_arr,
                b_top,
                wick_caps,
                bar_floor,
                min_gap,
                min_tests,
                min_span_months,
                min_span_days,
                interior_pos_min,
                interior_pos_max,
                min_departure_atr,
                use_annualized_slope,
                max_annual_decline,
                max_annual_rise,
                max_cumulative_decline,
                max_cumulative_rise,
                max_decline,
                max_rise,
                tick_size,
                max_touch_gap_ratio=max_touch_gap_ratio,
                cache_ptr=cache_ptr,
                min_gap_span_ratio=min_gap_span_ratio,
            )
        return self._python_kernel.discover_and_solve_max_touch_candidates(
            pool_indices,
            pool_prices,
            pool_body,
            pool_tol,
            pool_lo,
            pool_hi,
            pool_bc,
            pool_conf_at,
            pool_ord,
            pool_plus_months_ord,
            pool_conf_atr,
            low_arr,
            b_top,
            wick_caps,
            bar_floor,
            min_gap,
            min_tests,
            min_span_months,
            min_span_days,
            interior_pos_min,
            interior_pos_max,
            min_departure_atr,
            use_annualized_slope,
            max_annual_decline,
            max_annual_rise,
            max_cumulative_decline,
            max_cumulative_rise,
            max_decline,
            max_rise,
            tick_size,
            max_touch_gap_ratio=max_touch_gap_ratio,
            cache_ptr=cache_ptr,
            min_gap_span_ratio=min_gap_span_ratio,
        )

    def solve_high_tip_cutting_plane(
        self,
        xs: Sequence[int],
        highs: Sequence[float],
        lowers: Sequence[float],
        uppers: Sequence[float],
        tols: Sequence[float],
        alpha_min: float,
        alpha_max: float,
        tick_size: float,
        bar_floor: NDArray[np.float64],
        frozen_index: int,
    ) -> Optional[dict[str, float]]:
        if self.accel_available():
            res = _accel.solve_high_tip_cutting_plane(
                xs,
                highs,
                lowers,
                uppers,
                tols,
                alpha_min,
                alpha_max,
                tick_size,
                bar_floor,
                frozen_index,
            )
            if res is not None:
                return res
        return self._python_kernel.solve_high_tip_cutting_plane(
            xs,
            highs,
            lowers,
            uppers,
            tols,
            alpha_min,
            alpha_max,
            tick_size,
            bar_floor,
            frozen_index,
        )

    def triangle_find_candidates(
        self,
        low_indices: NDArray[np.int32],
        low_prices: NDArray[np.float64],
        low_tols: NDArray[np.float64],
        high_indices: NDArray[np.int32],
        high_prices: NDArray[np.float64],
        high_tols: NDArray[np.float64],
    ) -> Optional[list[tuple[int, int, int, int, int]]]:
        if self.accel_available():
            res = _accel.triangle_find_candidates(
                low_indices,
                low_prices,
                low_tols,
                high_indices,
                high_prices,
                high_tols,
            )
            if res is not None:
                return [(int(t[0]), int(t[1]), int(t[2]), int(t[3]), int(t[4])) for t in res]
        return self._python_kernel.triangle_find_candidates(
            low_indices,
            low_prices,
            low_tols,
            high_indices,
            high_prices,
            high_tols,
        )


default_compute_kernel = ComputeKernelAdapter(use_native=True)
