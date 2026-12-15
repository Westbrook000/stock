"""IEEE-754 double parity and contract tests for ComputeKernelAdapter & primitives."""

from __future__ import annotations

import math

import numpy as np

from caisen.pattern_engine.compute_adapter import ComputeKernelAdapter
from caisen.pattern_engine.primitives import (
    add_calendar_months_str,
    build_range_minimum_index,
    days_between_str,
    line_coverage_prefixes,
    line_from_points,
    line_value_at,
    range_minimum,
    solve_high_tip_polygon_qp,
    solve_low_tip_polygon_qp,
    subtract_calendar_years_str,
)


def test_compute_kernel_adapter_high_tip_cutting_plane_ieee754_parity() -> None:
    native = ComputeKernelAdapter(use_native=True)
    python_ref = ComputeKernelAdapter(use_native=False)

    xs = [10, 45, 90]
    highs = [10.42, 10.35, 10.28]
    tols = [0.22, 0.20, 0.24]
    lowers = [10.05, 10.00, 9.95]
    uppers = [h + t for h, t in zip(highs, tols)]
    bar_floor = np.full(120, 9.5, dtype=np.float64)
    bar_floor[30] = 10.18  # triggers a cutting-plane constraint
    bar_floor[68] = 10.12

    res_py = python_ref.solve_high_tip_cutting_plane(
        xs=xs,
        highs=highs,
        lowers=lowers,
        uppers=uppers,
        tols=tols,
        alpha_min=0.75,
        alpha_max=1.05,
        tick_size=0.01,
        bar_floor=bar_floor,
        frozen_index=95,
    )
    assert res_py is not None
    if native.accel_available():
        res_c = native.solve_high_tip_cutting_plane(
            xs=xs,
            highs=highs,
            lowers=lowers,
            uppers=uppers,
            tols=tols,
            alpha_min=0.75,
            alpha_max=1.05,
            tick_size=0.01,
            bar_floor=bar_floor,
            frozen_index=95,
        )
        assert res_c is not None
        assert math.isclose(res_c["slope"], res_py["slope"], rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(res_c["intercept"], res_py["intercept"], rel_tol=1e-12, abs_tol=1e-12)


def test_compute_kernel_adapter_triangle_candidates_ieee754_parity() -> None:
    native = ComputeKernelAdapter(use_native=True)
    python_ref = ComputeKernelAdapter(use_native=False)

    low_indices = np.array([5, 25, 45, 70, 95], dtype=np.int32)
    low_prices = np.array([9.0, 9.4, 9.8, 9.2, 10.1], dtype=np.float64)
    low_tols = np.array([0.15, 0.15, 0.15, 0.15, 0.15], dtype=np.float64)
    high_indices = np.array([15, 35, 58, 82], dtype=np.int32)
    high_prices = np.array([12.0, 11.4, 10.9, 11.2], dtype=np.float64)
    high_tols = np.array([0.15, 0.15, 0.15, 0.15], dtype=np.float64)

    res_py = python_ref.triangle_find_candidates(
        low_indices, low_prices, low_tols, high_indices, high_prices, high_tols
    )
    assert res_py is not None
    if native.accel_available():
        res_c = native.triangle_find_candidates(
            low_indices, low_prices, low_tols, high_indices, high_prices, high_tols
        )
        assert res_c == res_py


def test_shared_primitives_geometry_and_dates() -> None:
    line = line_from_points((10, 10.0), (20, 12.0))
    assert math.isclose(line_value_at(line, 15), 11.0, rel_tol=0.0, abs_tol=1e-12)
    assert add_calendar_months_str("2024-01-31", 1) == "2024-02-29"
    assert subtract_calendar_years_str("2024-02-29", 1) == "2023-02-28"
    assert days_between_str("2024-01-01", "2024-01-11") == 10

    rmq = build_range_minimum_index([5.0, 3.0, 7.0, 2.0, 6.0])
    assert range_minimum(rmq, 0, 3) == 3.0
    assert range_minimum(rmq, 1, 5) == 2.0

    cov = line_coverage_prefixes([10.0, 10.1, 10.5], [0.2, 0.2, 0.2], 0.0, 10.0, 0, [1, 2])
    assert cov[1][0] == 0.0
    assert math.isclose(cov[2][0], 0.3, rel_tol=0.0, abs_tol=1e-12)
    assert cov[2][1] == 2

    hi_line = solve_high_tip_polygon_qp([0, 10], [10.2, 10.1], [9.9, 9.8], [10.4, 10.3], [0.2, 0.2], 0.8, 1.1, 0.01)
    lo_line = solve_low_tip_polygon_qp([0, 10], [9.8, 9.9], [9.6, 9.7], [10.1, 10.2], [0.2, 0.2], 0.8, 1.2, 0.01)
    assert hi_line is not None and lo_line is not None
