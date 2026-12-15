"""Backward-compatible re-export shim for caisen.pattern_engine.pole_patterns."""

from caisen.pattern_engine.pole_patterns import *  # noqa: F403
from caisen.pattern_engine.pole_patterns import (  # noqa: F401
    _best_independent_touch_sequence,
    _confirmed_pole_swings,
    _confirmed_rail_pivots,
    _enumerate_rail_touch_candidates,
    _parallel_flag_rank_on_window,
    _parallel_lower_touch_candidates,
    _pole_crosses_interruption,
    _rail_touch_error,
    _rail_touch_errors_by_index,
    _rail_touches_have_departure,
    _score_fixed_rail_touches,
    _solve_rail_with_cutting_planes,
    _triangle_rank_on_window,
)
from caisen.pattern_engine.primitives import (  # noqa: F401
    clip_convex_polygon_halfplane as _clip_convex_polygon_halfplane,
    solve_high_tip_polygon_qp as _solve_high_tip_polygon_qp,
    solve_low_tip_polygon_qp as _solve_low_tip_polygon_qp,
)
