"""Cohesive pattern_engine deep-module package for Caisen volume-price recognition."""

from __future__ import annotations

from caisen.pattern_engine.compute_adapter import (
    ComputeKernel,
    ComputeKernelAdapter,
    PurePythonComputeKernel,
    default_compute_kernel,
)
from caisen.pattern_engine.contracts import (
    BatchRecognizer,
    IncrementalTracker,
    Pattern,
    Pivot,
    RecognitionSession,
)
from caisen.pattern_engine.main_bottoms import (
    MAIN_RULES,
    PIVOT_SCALES,
    detect_main_bottoms,
    detect_multiscale_pivots,
    link_main_bottom_children,
)
from caisen.pattern_engine.patterns import (
    BOOK_PATTERNS,
    PATTERN_LABELS,
    current_pattern_snapshot,
    detect_patterns,
)
from caisen.pattern_engine.pole_patterns import (
    ConvergingTriangleTop,
    FlagChannel,
    PolePatternTracker,
    PriorThrust,
)
from caisen.pattern_engine.primitives import (
    flag_structure_exit_buffer,
    invalidation_atr_buffer,
    line_from_points,
    line_value_at,
)
from caisen.pattern_engine.pure_neckline import PureNecklineTracker
from caisen.pattern_engine.session import (
    BOUNDARY_FIRST_ENGINE_VERSION,
    ENGINE_VERSION,
    DailyRecognitionSession,
    generate_daily_signals,
    generate_daily_signals_boundary_first,
    recognize_daily_history,
    recognize_weekly_history,
)
from caisen.pattern_engine.structure_boundary import (
    JOINT_LIFECYCLE_SCHEMA_VERSION,
    TERMINAL_PATTERN_STATES,
    FrozenBoundary,
    FrozenConfirmationAttempt,
    JointPatternInstance,
    PatternEvent,
    PressureTouch,
    advance_confirmation_attempt,
    attach_joint_lifecycle,
    confirmation_snapshot,
    derive_lifecycle_state,
    first_buffered_crossing,
    select_boundary,
    start_confirmation_attempt,
    sync_lifecycle_state,
)
from caisen.pattern_engine.support_spring import SupportSpringTracker

__all__ = [
    "BOOK_PATTERNS",
    "BOUNDARY_FIRST_ENGINE_VERSION",
    "ComputeKernel",
    "ComputeKernelAdapter",
    "ConvergingTriangleTop",
    "DailyRecognitionSession",
    "ENGINE_VERSION",
    "FlagChannel",
    "FrozenBoundary",
    "FrozenConfirmationAttempt",
    "IncrementalTracker",
    "JOINT_LIFECYCLE_SCHEMA_VERSION",
    "JointPatternInstance",
    "MAIN_RULES",
    "PATTERN_LABELS",
    "PIVOT_SCALES",
    "Pattern",
    "PatternEvent",
    "Pivot",
    "PolePatternTracker",
    "PressureTouch",
    "PriorThrust",
    "PureNecklineTracker",
    "PurePythonComputeKernel",
    "RecognitionSession",
    "SupportSpringTracker",
    "TERMINAL_PATTERN_STATES",
    "BatchRecognizer",
    "advance_confirmation_attempt",
    "attach_joint_lifecycle",
    "confirmation_snapshot",
    "current_pattern_snapshot",
    "default_compute_kernel",
    "derive_lifecycle_state",
    "detect_main_bottoms",
    "detect_multiscale_pivots",
    "detect_patterns",
    "first_buffered_crossing",
    "flag_structure_exit_buffer",
    "generate_daily_signals",
    "generate_daily_signals_boundary_first",
    "invalidation_atr_buffer",
    "line_from_points",
    "line_value_at",
    "link_main_bottom_children",
    "recognize_daily_history",
    "recognize_weekly_history",
    "select_boundary",
    "start_confirmation_attempt",
    "sync_lifecycle_state",
]
