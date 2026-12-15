"""Backward-compatible re-export shim for caisen.pattern_engine.patterns."""

from caisen.pattern_engine.patterns import *  # noqa: F403
from caisen.pattern_engine.patterns import (  # noqa: F401
    _active_rule_ids,
    _add,
    _add_reclaim_event,
    _detect_box_reclaims,
    _detect_flags,
    _duration_balance_ratio,
    _duration_quality,
    _engineering_parameters,
    _low_position_quality,
    _passes_duration_balance,
    _passes_shoulder_tolerance,
    _passes_trough_tolerance,
    _prepare_position_history,
    _rule_set_version,
    _valid_projection_geometry,
)
from caisen.pattern_engine.primitives import (  # noqa: F401
    INVALIDATION_ATR_MULTIPLE,
    flag_structure_exit_buffer,
    invalidation_atr_buffer,
    line_from_points as _line,
    line_value_at as _at,
)
