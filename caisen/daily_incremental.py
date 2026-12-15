"""Backward-compatible re-export shim for caisen.pattern_engine.session."""

from caisen.pattern_engine.session import *  # noqa: F403
from caisen.pattern_engine.session import (  # noqa: F401
    _daily_history_replay,
)
from caisen.pattern_engine.main_bottoms import (  # noqa: F401
    _PotentialNecklinePairCache,
    _make_main_pattern,
    _minimum_neckline_test_count,
    _neckline_candidate_reversal_atr_multiple,
    _neckline_candidate_scale,
    _neckline_decline_check,
    _neckline_formation_coverage,
    _neckline_test_tolerance_at,
    _qualify_neckline_slope,
    _same_neckline_boundary_phase,
    _structure_candidates,
)
from caisen.pattern_engine.patterns import PATTERN_LABELS  # noqa: F401
from caisen.pattern_engine.primitives import (  # noqa: F401
    flag_structure_exit_buffer,
    invalidation_atr_buffer,
    line_from_points as _line,
    line_value_at as _at,
    subtract_calendar_years_str as _subtract_calendar_years_str,
)
