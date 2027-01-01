"""Optional native C99 acceleration bridge via ctypes."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

_DIR = Path(__file__).resolve().parent
_C_PATH = _DIR / "_accel.c"
_SO_PATH = _DIR / "_accel_native.so"

_LIB = None
_LOAD_ATTEMPTED = False


def _compile_so() -> bool:
    cc = shutil.which("clang") or shutil.which("gcc")
    if not cc or not _C_PATH.exists():
        return False
    fd, tmp_name = tempfile.mkstemp(prefix="_accel_", suffix=".so", dir=str(_DIR))
    os.close(fd)
    try:
        res = subprocess.run(
            [cc, "-O3", "-march=native", "-fno-fast-math", "-std=c99", "-shared", "-fPIC",
             str(_C_PATH), "-lm", "-o", tmp_name],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            return False
        os.replace(tmp_name, _SO_PATH)
        return True
    except OSError:
        return False
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _load_lib():
    global _LIB, _LOAD_ATTEMPTED
    if os.environ.get("CAISEN_DISABLE_ACCEL") == "1":
        return None
    if _LOAD_ATTEMPTED:
        return _LIB
    _LOAD_ATTEMPTED = True
    if not _C_PATH.exists():
        return None
    if not _SO_PATH.exists() or _SO_PATH.stat().st_mtime < _C_PATH.stat().st_mtime:
        if not _compile_so():
            return None
    try:
        lib = ctypes.CDLL(str(_SO_PATH))
    except OSError:
        return None

    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_f64_p = ctypes.POINTER(ctypes.c_double)

    lib.discover_max_touch_sets.argtypes = [
        ctypes.c_int32,   # M
        c_i32_p,          # pool_indices
        c_f64_p,          # pool_prices
        c_f64_p,          # pool_body
        c_f64_p,          # pool_tol
        c_f64_p,          # pool_lo
        c_f64_p,          # pool_hi
        c_f64_p,          # pool_bc
        c_i32_p,          # pool_ord
        c_i32_p,          # pool_plus_months_ord
        c_f64_p,          # pool_conf_atr
        c_f64_p,          # low_arr
        ctypes.c_int32,   # N_bars
        ctypes.c_int32,   # min_gap
        ctypes.c_int32,   # min_tests
        ctypes.c_int32,   # min_span_months
        ctypes.c_int32,   # min_span_days
        ctypes.c_double,  # min_departure_atr
        ctypes.c_double,  # min_gap_span_ratio
        ctypes.c_int,     # use_annualized_slope
        ctypes.c_double,  # max_annual_decline
        ctypes.c_double,  # max_annual_rise
        ctypes.c_double,  # max_cumulative_decline
        ctypes.c_double,  # max_cumulative_rise
        ctypes.c_double,  # max_decline
        ctypes.c_double,  # max_rise
        c_f64_p,          # out_pair_min_low
        c_i32_p,          # out_offsets
        c_i32_p,          # out_indices
        ctypes.c_int32,   # max_sets
        ctypes.c_int32,   # max_total_indices
    ]
    lib.discover_max_touch_sets.restype = ctypes.c_int

    lib.solve_high_tip_cutting_plane.argtypes = [
        ctypes.c_int32,   # n
        c_i32_p,          # xs
        c_f64_p,          # highs
        c_f64_p,          # lowers
        c_f64_p,          # uppers
        c_f64_p,          # tols
        ctypes.c_double,  # alpha_min
        ctypes.c_double,  # alpha_max
        ctypes.c_double,  # tick_size
        c_f64_p,          # bar_floor
        ctypes.c_int32,   # frozen_index
        c_f64_p,          # out_slope
        c_f64_p,          # out_intercept
    ]
    lib.solve_high_tip_cutting_plane.restype = ctypes.c_int

    lib.triangle_find_candidates.argtypes = [
        ctypes.c_int32,  # n_lows
        c_i32_p,         # low_indices
        c_f64_p,         # low_prices
        c_f64_p,         # low_tols
        ctypes.c_int32,  # n_highs
        c_i32_p,         # high_indices
        c_f64_p,         # high_prices
        c_f64_p,         # high_tols
        c_i32_p,         # out_tuples5
    ]
    lib.triangle_find_candidates.restype = ctypes.c_int

    lib.solve_max_touch_candidates.argtypes = [
        ctypes.c_int32,   # M
        c_i32_p,          # pool_indices
        c_f64_p,          # pool_prices
        c_f64_p,          # pool_tol
        c_i32_p,          # pool_conf_at
        c_i32_p,          # pool_ord
        c_i32_p,          # pool_plus_months_ord
        c_f64_p,          # b_top
        c_f64_p,          # wick_caps
        c_f64_p,          # bar_floor
        ctypes.c_int32,   # min_span_months
        ctypes.c_int32,   # min_span_days
        ctypes.c_int,     # has_interior_bounds
        ctypes.c_double,  # interior_pos_min
        ctypes.c_double,  # interior_pos_max
        ctypes.c_int,     # use_annualized_slope
        ctypes.c_double,  # max_annual_decline
        ctypes.c_double,  # max_annual_rise
        ctypes.c_double,  # max_cumulative_decline
        ctypes.c_double,  # max_cumulative_rise
        ctypes.c_double,  # max_decline
        ctypes.c_double,  # max_rise
        ctypes.c_double,  # tick_size
        ctypes.c_int32,   # n_sets
        c_i32_p,          # in_offsets
        c_i32_p,          # in_indices
        ctypes.c_int32,   # max_out
        c_i32_p,          # out_set_offsets
        c_i32_p,          # out_frozen_indices
        c_f64_p,          # out_slopes
        c_f64_p,          # out_intercepts
    ]
    lib.solve_max_touch_candidates.restype = ctypes.c_int

    lib.create_max_touch_cache.argtypes = []
    lib.create_max_touch_cache.restype = ctypes.c_void_p

    lib.free_max_touch_cache.argtypes = [ctypes.c_void_p]
    lib.free_max_touch_cache.restype = None

    lib.discover_and_solve_cached.argtypes = [
        ctypes.c_void_p,  # cache_ptr
        ctypes.c_int32,   # M
        c_i32_p,          # pool_indices
        c_f64_p,          # pool_prices
        c_f64_p,          # pool_body
        c_f64_p,          # pool_tol
        c_f64_p,          # pool_lo
        c_f64_p,          # pool_hi
        c_f64_p,          # pool_bc
        c_i32_p,          # pool_conf_at
        c_i32_p,          # pool_ord
        c_i32_p,          # pool_plus_months_ord
        c_f64_p,          # pool_conf_atr
        c_f64_p,          # low_arr
        ctypes.c_int32,   # N_bars
        c_f64_p,          # b_top
        c_f64_p,          # wick_caps
        c_f64_p,          # bar_floor
        ctypes.c_int32,   # min_gap
        ctypes.c_int32,   # min_tests
        ctypes.c_int32,   # min_span_months
        ctypes.c_int32,   # min_span_days
        ctypes.c_int,     # has_interior_bounds
        ctypes.c_double,  # interior_pos_min
        ctypes.c_double,  # interior_pos_max
        ctypes.c_double,  # min_departure_atr
        ctypes.c_double,  # min_gap_span_ratio
        ctypes.c_int,     # use_annualized_slope
        ctypes.c_double,  # max_annual_decline
        ctypes.c_double,  # max_annual_rise
        ctypes.c_double,  # max_cumulative_decline
        ctypes.c_double,  # max_cumulative_rise
        ctypes.c_double,  # max_decline
        ctypes.c_double,  # max_rise
        ctypes.c_double,  # tick_size
        ctypes.c_double,  # max_touch_gap_ratio
        c_f64_p,          # out_pair_min_low
        c_i32_p,          # out_set_offsets
        c_i32_p,          # out_set_indices
        ctypes.c_int32,   # max_sets
        ctypes.c_int32,   # max_total_indices
        ctypes.c_int32,   # max_out
        c_i32_p,          # out_cand_offsets
        c_i32_p,          # out_cand_lengths
        c_i32_p,          # out_frozen_indices
        c_f64_p,          # out_slopes
        c_f64_p,          # out_intercepts
        c_i32_p,          # out_n_sets
    ]
    lib.discover_and_solve_cached.restype = ctypes.c_int

    _LIB = lib
    return _LIB


def accel_available() -> bool:
    return _load_lib() is not None


def create_max_touch_cache():
    lib = _load_lib()
    if lib is None:
        return None
    return lib.create_max_touch_cache()


def free_max_touch_cache(ptr):
    if not ptr:
        return
    lib = _load_lib()
    if lib is not None:
        lib.free_max_touch_cache(ptr)


def discover_max_touch_sets(
    pool_indices: np.ndarray,
    pool_prices: np.ndarray,
    pool_body: np.ndarray,
    pool_tol: np.ndarray,
    pool_lo: np.ndarray,
    pool_hi: np.ndarray,
    pool_bc: np.ndarray,
    pool_ord: np.ndarray,
    pool_plus_months_ord: np.ndarray,
    pool_conf_atr: np.ndarray,
    low_arr: np.ndarray,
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
):
    lib = _load_lib()
    if lib is None:
        return None
    m = int(len(pool_indices))
    n_bars = int(len(low_arr))
    p_idx = np.ascontiguousarray(pool_indices, dtype=np.int32)
    p_prc = np.ascontiguousarray(pool_prices, dtype=np.float64)
    p_bdy = np.ascontiguousarray(pool_body, dtype=np.float64)
    p_tol = np.ascontiguousarray(pool_tol, dtype=np.float64)
    p_lo = np.ascontiguousarray(pool_lo, dtype=np.float64)
    p_hi = np.ascontiguousarray(pool_hi, dtype=np.float64)
    p_bc = np.ascontiguousarray(pool_bc, dtype=np.float64)
    p_ord = np.ascontiguousarray(pool_ord, dtype=np.int32)
    p_pm = np.ascontiguousarray(pool_plus_months_ord, dtype=np.int32)
    p_atr = np.ascontiguousarray(pool_conf_atr, dtype=np.float64)
    low_c = np.ascontiguousarray(low_arr, dtype=np.float64)
    pair_min_mat = np.empty((m, m), dtype=np.float64)

    max_sets = max(256, min(32768, m * m * 2))
    max_total = max(1024, max_sets * 8)
    for _ in range(3):
        out_offsets = np.empty(max_sets + 1, dtype=np.int32)
        out_indices = np.empty(max_total, dtype=np.int32)
        rc = lib.discover_max_touch_sets(
            m,
            p_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            p_prc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p_bdy.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p_tol.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p_lo.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p_hi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p_bc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p_ord.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            p_pm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            p_atr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            low_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_bars,
            int(min_gap),
            int(min_tests),
            int(min_span_months),
            int(min_span_days),
            float(min_departure_atr),
            float(min_gap_span_ratio),
            1 if use_annualized_slope else 0,
            float(max_annual_decline),
            float(max_annual_rise),
            float(max_cumulative_decline),
            float(max_cumulative_rise),
            float(max_decline),
            float(max_rise),
            pair_min_mat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            max_sets,
            max_total,
        )
        if rc == -2:
            max_sets *= 4
            max_total *= 4
            continue
        if rc < 0:
            return None
        sets = [
            tuple(int(x) for x in out_indices[out_offsets[k] : out_offsets[k + 1]])
            for k in range(rc)
        ]
        return sets, pair_min_mat
    return None


def discover_and_solve_max_touch_candidates(
    pool_indices: np.ndarray,
    pool_prices: np.ndarray,
    pool_body: np.ndarray,
    pool_tol: np.ndarray,
    pool_lo: np.ndarray,
    pool_hi: np.ndarray,
    pool_bc: np.ndarray,
    pool_conf_at: np.ndarray,
    pool_ord: np.ndarray,
    pool_plus_months_ord: np.ndarray,
    pool_conf_atr: np.ndarray,
    low_arr: np.ndarray,
    b_top: np.ndarray,
    wick_caps: np.ndarray,
    bar_floor: np.ndarray,
    min_gap: int,
    min_tests: int,
    min_span_months: int,
    min_span_days: int,
    interior_pos_min,
    interior_pos_max,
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
    cache_ptr=None,
    min_gap_span_ratio: float = 0.0,
):
    lib = _load_lib()
    if lib is None:
        return None
    m = int(len(pool_indices))
    n_bars = int(len(low_arr))
    p_idx = np.ascontiguousarray(pool_indices, dtype=np.int32)
    p_prc = np.ascontiguousarray(pool_prices, dtype=np.float64)
    p_bdy = np.ascontiguousarray(pool_body, dtype=np.float64)
    p_tol = np.ascontiguousarray(pool_tol, dtype=np.float64)
    p_lo = np.ascontiguousarray(pool_lo, dtype=np.float64)
    p_hi = np.ascontiguousarray(pool_hi, dtype=np.float64)
    p_bc = np.ascontiguousarray(pool_bc, dtype=np.float64)
    p_cat = np.ascontiguousarray(pool_conf_at, dtype=np.int32)
    p_ord = np.ascontiguousarray(pool_ord, dtype=np.int32)
    p_pm = np.ascontiguousarray(pool_plus_months_ord, dtype=np.int32)
    p_atr = np.ascontiguousarray(pool_conf_atr, dtype=np.float64)
    low_c = np.ascontiguousarray(low_arr, dtype=np.float64)
    bt_c = np.ascontiguousarray(b_top, dtype=np.float64)
    wc_c = np.ascontiguousarray(wick_caps, dtype=np.float64)
    bf_c = np.ascontiguousarray(bar_floor, dtype=np.float64)
    pair_min_mat = np.empty((m, m), dtype=np.float64)

    has_int = 1 if (interior_pos_min is not None or interior_pos_max is not None) else 0
    int_lo = 0.0 if interior_pos_min is None else float(interior_pos_min)
    int_hi = 1.0 if interior_pos_max is None else float(interior_pos_max)

    max_sets = max(256, min(32768, m * m * 2))
    max_total = max(1024, max_sets * 8)
    max_out = min(max_sets, 4096)
    for _ in range(3):
        out_offsets = np.empty(max_sets + 1, dtype=np.int32)
        out_indices = np.empty(max_total, dtype=np.int32)
        out_cand_offs = np.empty(max_out, dtype=np.int32)
        out_cand_lens = np.empty(max_out, dtype=np.int32)
        out_frozen = np.empty(max_out, dtype=np.int32)
        out_slopes = np.empty(max_out, dtype=np.float64)
        out_intercepts = np.empty(max_out, dtype=np.float64)
        out_n_sets = ctypes.c_int32(0)
        n_out = lib.discover_and_solve_cached(
            cache_ptr,
            m,
            p_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            p_prc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p_bdy.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p_tol.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p_lo.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p_hi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p_bc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p_cat.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            p_ord.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            p_pm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            p_atr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            low_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_bars,
            bt_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            wc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            bf_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(min_gap),
            int(min_tests),
            int(min_span_months),
            int(min_span_days),
            has_int,
            int_lo,
            int_hi,
            float(min_departure_atr),
            float(min_gap_span_ratio),
            1 if use_annualized_slope else 0,
            float(max_annual_decline),
            float(max_annual_rise),
            float(max_cumulative_decline),
            float(max_cumulative_rise),
            float(max_decline),
            float(max_rise),
            float(tick_size),
            float(max_touch_gap_ratio),
            pair_min_mat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            max_sets,
            max_total,
            max_out,
            out_cand_offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_cand_lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_frozen.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_slopes.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_intercepts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(out_n_sets),
        )
        if n_out == -2:
            max_sets *= 4
            max_total *= 4
            max_out = min(max_sets, 16384)
            continue
        if n_out < 0:
            return None
        n_sets = int(out_n_sets.value)
        if n_out == 0 or n_sets <= 0:
            return [], pair_min_mat
        results = []
        for k in range(n_out):
            s_off = int(out_cand_offs[k])
            e_off = s_off + int(out_cand_lens[k])
            sig = tuple(int(x) for x in out_indices[s_off:e_off])
            results.append((sig, int(out_frozen[k]), float(out_slopes[k]), float(out_intercepts[k])))
        return results, pair_min_mat
    return None


def solve_high_tip_cutting_plane(
    xs,
    highs,
    lowers,
    uppers,
    tols,
    alpha_min: float,
    alpha_max: float,
    tick_size: float,
    bar_floor: np.ndarray,
    frozen_index: int,
):
    lib = _load_lib()
    if lib is None:
        return None
    xs_arr = np.ascontiguousarray(xs, dtype=np.int32)
    hi_arr = np.ascontiguousarray(highs, dtype=np.float64)
    lo_arr = np.ascontiguousarray(lowers, dtype=np.float64)
    up_arr = np.ascontiguousarray(uppers, dtype=np.float64)
    tl_arr = np.ascontiguousarray(tols, dtype=np.float64)
    bf_arr = np.ascontiguousarray(bar_floor, dtype=np.float64)
    out_sl = ctypes.c_double()
    out_ic = ctypes.c_double()
    ok = lib.solve_high_tip_cutting_plane(
        int(len(xs_arr)),
        xs_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        hi_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        lo_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        up_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tl_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        float(alpha_min),
        float(alpha_max),
        float(tick_size),
        bf_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(frozen_index),
        ctypes.byref(out_sl),
        ctypes.byref(out_ic),
    )
    if not ok:
        return None
    return {"slope": float(out_sl.value), "intercept": float(out_ic.value)}


def triangle_find_candidates(
    low_indices: np.ndarray,
    low_prices: np.ndarray,
    low_tols: np.ndarray,
    high_indices: np.ndarray,
    high_prices: np.ndarray,
    high_tols: np.ndarray,
):
    lib = _load_lib()
    if lib is None:
        return None
    n_lows = int(len(low_indices))
    n_highs = int(len(high_indices))
    if n_lows < 3 or n_highs < 2:
        return []
    li = np.ascontiguousarray(low_indices, dtype=np.int32)
    lp = np.ascontiguousarray(low_prices, dtype=np.float64)
    lt = np.ascontiguousarray(low_tols, dtype=np.float64)
    hi = np.ascontiguousarray(high_indices, dtype=np.int32)
    hp = np.ascontiguousarray(high_prices, dtype=np.float64)
    ht = np.ascontiguousarray(high_tols, dtype=np.float64)
    out = np.empty((n_lows, 5), dtype=np.int32)
    n_found = lib.triangle_find_candidates(
        n_lows,
        li.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        lp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        lt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n_highs,
        hi.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        hp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ht.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if n_found < 0:
        return None
    return [tuple(int(v) for v in out[k]) for k in range(n_found)]
