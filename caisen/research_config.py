"""Process-local settings for explicitly opt-in recognition experiments.

The production recognition rules remain the default. Research runners install
one immutable configuration around a fresh causal replay, then the recognizer
can read that configuration while creating candidates and events.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
import math
from typing import FrozenSet, Optional


_BASE_DURATION_FIELDS = (
    ("support_spring_min_base_duration_days", "support_spring_max_base_duration_days", "min_base_duration_days", "max_base_duration_days"),
    ("support_spring_min_base_duration_weekly_days", "support_spring_max_base_duration_weekly_days", "min_base_duration_weekly_days", "max_base_duration_weekly_days"),
)


@dataclass(frozen=True)
class RecognitionExperimentConfig:
    experiment_id: str
    minimum_neckline_tests: Optional[int] = None
    admission_types: Optional[FrozenSet[str]] = None
    neckline_selection_order: str = "test_count_first"
    require_internal_rebound_coverage: bool = False
    require_minimum_anchor_span: bool = False
    pure_neckline_mode: bool = False
    pure_neckline_min_tests: int = 3
    pure_neckline_min_duration_months: int = 6
    pure_neckline_min_touch_span_days: int = 90
    pure_neckline_max_last_touch_age_days: int = 180
    pure_neckline_max_history_position: float = 0.35
    pure_neckline_min_pre_drawdown: float = 0.40
    pure_neckline_pre_drawdown_years: int = 2
    pure_neckline_min_relative_height: float = 0.15
    pure_neckline_max_relative_height: float = 0.60
    pure_neckline_max_decline: float = 0.20
    pure_neckline_max_rise: float = 0.05
    pure_neckline_min_touch_span_months: int = 0
    pure_neckline_enforce_overall_maturity: bool = True
    pure_neckline_interior_pos_min: Optional[float] = None
    pure_neckline_interior_pos_max: Optional[float] = None
    pure_neckline_dual_track_coverage: bool = False
    pure_neckline_max_wick_pierce_bars: int = 0
    pure_neckline_max_wick_pierce_atr: float = 0.0
    pure_neckline_enable_inlier_refit: bool = False
    pure_neckline_refit_band_ratio: float = 1.5
    pure_neckline_flat_snap_decline: float = 0.02
    pure_neckline_reject_rising_slope: bool = False
    pure_neckline_refit_require_valid_pair: bool = False
    pure_neckline_refit_corridor_box: bool = False
    pure_neckline_refit_corridor_pad_atr_ratio: float = 0.0
    pure_neckline_pair_mixed_anchors: bool = False
    pure_neckline_max_touch_mode: bool = False
    pure_neckline_unlimited_wick_pierce_bars: bool = False
    pure_neckline_use_annualized_slope: bool = False
    pure_neckline_max_annual_decline: float = 0.25
    pure_neckline_max_annual_rise: float = 0.05
    pure_neckline_max_cumulative_decline: float = 0.35
    pure_neckline_max_cumulative_rise: float = 0.08
    pure_neckline_max_touch_gap_ratio: float = 1.0
    pure_neckline_min_departure_atr: Optional[float] = None
    pure_neckline_min_gap_span_ratio: float = 0.0
    bull_flag_min_impulse_ratio: float = 0.0
    support_spring_mode: bool = False
    support_spring_min_touches: int = 2
    support_spring_max_breakdown_depth: float = 0.12
    support_spring_reclaim_window_daily: int = 25
    support_spring_reclaim_window_weekly: int = 5
    support_spring_max_last_touch_age_days: int = 180
    support_spring_enforce_low_position: bool = True
    support_spring_max_history_position: float = 0.35
    support_spring_min_pre_drawdown: float = 0.40
    support_spring_pre_drawdown_years: int = 2
    support_spring_reclaim_buffer_atr: float = 0.0
    support_spring_allow_drawdown_only: bool = True
    support_spring_touch_gap_atr: Optional[float] = None
    support_spring_touch_body_tol_atr: Optional[float] = None
    support_spring_min_breakdown_depth: float = 0.0
    support_spring_min_base_duration_days: int = 0
    support_spring_max_base_duration_days: int = 0
    support_spring_min_base_duration_weekly_days: int = 0
    support_spring_max_base_duration_weekly_days: int = 0
    unified_bull_flag: bool = False
    complete_flag_pole: bool = False
    dynamic_flag_exit: bool = False
    flag_stop_reentry: bool = False
    bull_flag_v2_mode: bool = False
    bull_flag_v2_pole_min_bars: int = 4
    bull_flag_v2_pole_max_bars: int = 25
    bull_flag_v2_pole_min_er: float = 0.45
    bull_flag_v2_pole_min_gain_pct: float = 0.08
    bull_flag_v2_pole_min_gain_atr: float = 4.0
    bull_flag_v2_flag_min_bars: int = 5
    bull_flag_v2_flag_max_bars: int = 20
    bull_flag_v2_min_retrace: float = 0.12
    bull_flag_v2_max_retrace: float = 0.50
    bull_flag_v2_max_channel_width_ratio: float = 0.35
    bull_flag_v2_max_wick_pierce_atr: float = 0.50
    bull_flag_max_touch_fit: bool = False
    bull_flag_refit_before_attempt: bool = False
    bull_flag_lower_touch_gap_bars: int = 4
    triangle_top_mode: bool = False
    triangle_top_rally_min_bars: int = 10
    triangle_top_rally_max_bars: int = 60
    triangle_top_rally_min_er: float = 0.35
    triangle_top_rally_min_gain_pct: float = 0.12
    triangle_top_rally_min_gain_atr: float = 4.5
    triangle_top_min_bars: int = 10
    triangle_top_max_bars: int = 60
    triangle_top_min_touches: int = 2
    triangle_top_touch_gap_bars: int = 4
    triangle_top_min_departure_ratio: float = 0.35
    triangle_top_max_upper_decline: float = 0.20
    triangle_top_min_convergence: float = 0.50
    triangle_top_max_convergence: float = 0.825
    triangle_top_max_second_half_amp_ratio: float = 0.65
    triangle_top_max_wick_pierce_atr: float = 0.50
    triangle_top_max_touch_fit: bool = False

    def __post_init__(self):
        if not self.experiment_id:
            raise ValueError("experiment_id is required")
        if self.unified_bull_flag and self.triangle_top_mode:
            raise ValueError("unified_bull_flag replaces triangle_top")
        if self.minimum_neckline_tests is not None and self.minimum_neckline_tests < 1:
            raise ValueError("minimum_neckline_tests must be positive")
        if self.admission_types is not None:
            object.__setattr__(self, "admission_types", frozenset(self.admission_types))
        if self.neckline_selection_order not in {"test_count_first", "span_first"}:
            raise ValueError("unsupported neckline_selection_order")
        if not isinstance(self.require_internal_rebound_coverage, bool):
            raise TypeError("require_internal_rebound_coverage must be bool")
        if not isinstance(self.require_minimum_anchor_span, bool):
            raise TypeError("require_minimum_anchor_span must be bool")
        if not isinstance(self.pure_neckline_mode, bool):
            raise TypeError("pure_neckline_mode must be bool")
        if self.pure_neckline_min_tests < 2:
            raise ValueError("pure_neckline_min_tests must be >= 2")
        if self.pure_neckline_min_duration_months < 1:
            raise ValueError("pure_neckline_min_duration_months must be positive")
        if self.pure_neckline_min_touch_span_days < 0:
            raise ValueError("pure_neckline_min_touch_span_days must be >= 0")
        if self.pure_neckline_max_last_touch_age_days < 0:
            raise ValueError("pure_neckline_max_last_touch_age_days must be >= 0")
        if not 0.0 < float(self.pure_neckline_max_history_position) <= 1.0:
            raise ValueError("pure_neckline_max_history_position must be in (0, 1]")
        if not 0.0 <= float(self.pure_neckline_min_pre_drawdown) <= 1.0:
            raise ValueError("pure_neckline_min_pre_drawdown must be in [0, 1]")
        if self.pure_neckline_pre_drawdown_years < 1:
            raise ValueError("pure_neckline_pre_drawdown_years must be positive")
        if not 0.0 <= float(self.pure_neckline_min_relative_height) <= float(self.pure_neckline_max_relative_height):
            raise ValueError("pure_neckline relative height bounds are invalid")
        if self.pure_neckline_min_departure_atr is not None:
            dep_atr = float(self.pure_neckline_min_departure_atr)
            if not (math.isfinite(dep_atr) and dep_atr > 0.0):
                raise ValueError("pure_neckline_min_departure_atr must be a finite number > 0")
        if not (0.0 <= float(self.pure_neckline_min_gap_span_ratio) < 1.0):
            raise ValueError("pure_neckline_min_gap_span_ratio must be in [0, 1)")
        if self.pure_neckline_min_touch_span_months < 0:
            raise ValueError("pure_neckline_min_touch_span_months must be >= 0")
        if not isinstance(self.pure_neckline_enforce_overall_maturity, bool):
            raise TypeError("pure_neckline_enforce_overall_maturity must be bool")
        if self.pure_neckline_interior_pos_min is not None or self.pure_neckline_interior_pos_max is not None:
            lo = 0.0 if self.pure_neckline_interior_pos_min is None else float(self.pure_neckline_interior_pos_min)
            hi = 1.0 if self.pure_neckline_interior_pos_max is None else float(self.pure_neckline_interior_pos_max)
            if not (0.0 <= lo <= hi <= 1.0):
                raise ValueError("pure_neckline interior position bounds must satisfy 0 <= min <= max <= 1")
        if not isinstance(self.pure_neckline_dual_track_coverage, bool):
            raise TypeError("pure_neckline_dual_track_coverage must be bool")
        if self.pure_neckline_max_wick_pierce_bars < 0:
            raise ValueError("pure_neckline_max_wick_pierce_bars must be >= 0")
        if float(self.pure_neckline_max_wick_pierce_atr) < 0.0:
            raise ValueError("pure_neckline_max_wick_pierce_atr must be >= 0")
        if not isinstance(self.pure_neckline_enable_inlier_refit, bool):
            raise TypeError("pure_neckline_enable_inlier_refit must be bool")
        if float(self.pure_neckline_refit_band_ratio) < 1.0:
            raise ValueError("pure_neckline_refit_band_ratio must be >= 1.0")
        if not 0.0 <= float(self.pure_neckline_flat_snap_decline) <= float(self.pure_neckline_max_decline):
            raise ValueError("pure_neckline_flat_snap_decline must be in [0, max_decline]")
        if not isinstance(self.pure_neckline_reject_rising_slope, bool):
            raise TypeError("pure_neckline_reject_rising_slope must be bool")
        if not isinstance(self.pure_neckline_refit_require_valid_pair, bool):
            raise TypeError("pure_neckline_refit_require_valid_pair must be bool")
        if not isinstance(self.pure_neckline_refit_corridor_box, bool):
            raise TypeError("pure_neckline_refit_corridor_box must be bool")
        if float(self.pure_neckline_refit_corridor_pad_atr_ratio) < 0.0:
            raise ValueError("pure_neckline_refit_corridor_pad_atr_ratio must be >= 0.0")
        if not isinstance(self.pure_neckline_pair_mixed_anchors, bool):
            raise TypeError("pure_neckline_pair_mixed_anchors must be bool")
        if not isinstance(self.pure_neckline_max_touch_mode, bool):
            raise TypeError("pure_neckline_max_touch_mode must be bool")
        if not isinstance(self.pure_neckline_unlimited_wick_pierce_bars, bool):
            raise TypeError("pure_neckline_unlimited_wick_pierce_bars must be bool")
        if not isinstance(self.pure_neckline_use_annualized_slope, bool):
            raise TypeError("pure_neckline_use_annualized_slope must be bool")
        if float(self.pure_neckline_max_annual_decline) < 0.0:
            raise ValueError("pure_neckline_max_annual_decline must be >= 0.0")
        if float(self.pure_neckline_max_annual_rise) < 0.0:
            raise ValueError("pure_neckline_max_annual_rise must be >= 0.0")
        if not 0.0 <= float(self.pure_neckline_max_cumulative_decline) < 1.0:
            raise ValueError("pure_neckline_max_cumulative_decline must be in [0, 1)")
        if float(self.pure_neckline_max_cumulative_rise) < 0.0:
            raise ValueError("pure_neckline_max_cumulative_rise must be >= 0.0")
        if isinstance(self.pure_neckline_max_touch_gap_ratio, bool):
            raise TypeError("pure_neckline_max_touch_gap_ratio must be float")
        if not 0.0 < float(self.pure_neckline_max_touch_gap_ratio) <= 1.0:
            raise ValueError("pure_neckline_max_touch_gap_ratio must be in (0, 1]")
        if float(self.bull_flag_min_impulse_ratio) < 0.0:
            raise ValueError("bull_flag_min_impulse_ratio must be >= 0.0")
        if not isinstance(self.bull_flag_max_touch_fit, bool):
            raise TypeError("bull_flag_max_touch_fit must be bool")
        if not isinstance(self.bull_flag_refit_before_attempt, bool):
            raise TypeError("bull_flag_refit_before_attempt must be bool")
        if self.bull_flag_refit_before_attempt and not self.bull_flag_max_touch_fit:
            raise ValueError("bull_flag_refit_before_attempt requires bull_flag_max_touch_fit")
        gap = self.bull_flag_lower_touch_gap_bars
        if type(gap) is not int or gap < 2:
            raise ValueError("bull_flag_lower_touch_gap_bars must be an integer >= 2")
        if gap != 4 and not self.bull_flag_max_touch_fit:
            raise ValueError("a custom bull_flag_lower_touch_gap_bars requires bull_flag_max_touch_fit")
        if not isinstance(self.triangle_top_max_touch_fit, bool):
            raise TypeError("triangle_top_max_touch_fit must be bool")
        if not isinstance(self.support_spring_mode, bool):
            raise TypeError("support_spring_mode must be bool")
        if self.support_spring_min_touches < 2:
            raise ValueError("support_spring_min_touches must be >= 2")
        if not 0.0 < float(self.support_spring_max_breakdown_depth) < 1.0:
            raise ValueError("support_spring_max_breakdown_depth must be in (0, 1)")
        if self.support_spring_reclaim_window_daily < 1:
            raise ValueError("support_spring_reclaim_window_daily must be positive")
        if self.support_spring_reclaim_window_weekly < 1:
            raise ValueError("support_spring_reclaim_window_weekly must be positive")
        if self.support_spring_max_last_touch_age_days < 0:
            raise ValueError("support_spring_max_last_touch_age_days must be >= 0")
        if not isinstance(self.support_spring_enforce_low_position, bool):
            raise TypeError("support_spring_enforce_low_position must be bool")
        if not 0.0 < float(self.support_spring_max_history_position) <= 1.0:
            raise ValueError("support_spring_max_history_position must be in (0, 1]")
        if not 0.0 <= float(self.support_spring_min_pre_drawdown) <= 1.0:
            raise ValueError("support_spring_min_pre_drawdown must be in [0, 1]")
        if self.support_spring_pre_drawdown_years < 1:
            raise ValueError("support_spring_pre_drawdown_years must be positive")
        if float(self.support_spring_reclaim_buffer_atr) < 0.0:
            raise ValueError("support_spring_reclaim_buffer_atr must be >= 0.0")
        if not isinstance(self.support_spring_allow_drawdown_only, bool):
            raise TypeError("support_spring_allow_drawdown_only must be bool")
        if self.support_spring_touch_gap_atr is not None and float(self.support_spring_touch_gap_atr) < 0.0:
            raise ValueError("support_spring_touch_gap_atr must be >= 0.0")
        if self.support_spring_touch_body_tol_atr is not None and float(self.support_spring_touch_body_tol_atr) < 0.0:
            raise ValueError("support_spring_touch_body_tol_atr must be >= 0.0")
        if not 0.0 <= float(self.support_spring_min_breakdown_depth) <= float(self.support_spring_max_breakdown_depth):
            raise ValueError("support_spring_min_breakdown_depth must be in [0, support_spring_max_breakdown_depth]")
        for min_field, max_field, _, _ in _BASE_DURATION_FIELDS:
            min_val = int(getattr(self, min_field))
            max_val = int(getattr(self, max_field))
            if min_val < 0:
                raise ValueError(f"{min_field} must be >= 0")
            if max_val < 0:
                raise ValueError(f"{max_field} must be >= 0")
            if min_val > 0 and max_val > 0 and min_val > max_val:
                raise ValueError(f"{min_field} must be <= {max_field}")
        if not isinstance(self.bull_flag_v2_mode, bool):
            raise TypeError("bull_flag_v2_mode must be bool")
        if self.bull_flag_v2_pole_min_bars < 1 or self.bull_flag_v2_pole_max_bars < self.bull_flag_v2_pole_min_bars:
            raise ValueError("bull_flag_v2 pole bar bounds are invalid")
        if not 0.0 <= float(self.bull_flag_v2_pole_min_er) <= 1.0:
            raise ValueError("bull_flag_v2_pole_min_er must be in [0, 1]")
        if float(self.bull_flag_v2_pole_min_gain_pct) < 0.0:
            raise ValueError("bull_flag_v2_pole_min_gain_pct must be >= 0.0")
        if float(self.bull_flag_v2_pole_min_gain_atr) < 0.0:
            raise ValueError("bull_flag_v2_pole_min_gain_atr must be >= 0.0")
        if self.bull_flag_v2_flag_min_bars < 2 or self.bull_flag_v2_flag_max_bars < self.bull_flag_v2_flag_min_bars:
            raise ValueError("bull_flag_v2 flag bar bounds are invalid")
        if not 0.0 <= float(self.bull_flag_v2_min_retrace) <= float(self.bull_flag_v2_max_retrace) <= 1.0:
            raise ValueError("bull_flag_v2 retrace bounds are invalid")
        if not 0.0 < float(self.bull_flag_v2_max_channel_width_ratio) <= 1.0:
            raise ValueError("bull_flag_v2_max_channel_width_ratio must be in (0, 1]")
        if float(self.bull_flag_v2_max_wick_pierce_atr) < 0.0:
            raise ValueError("bull_flag_v2_max_wick_pierce_atr must be >= 0.0")
        if not isinstance(self.triangle_top_mode, bool):
            raise TypeError("triangle_top_mode must be bool")
        if self.triangle_top_rally_min_bars < 1 or self.triangle_top_rally_max_bars < self.triangle_top_rally_min_bars:
            raise ValueError("triangle_top rally bar bounds are invalid")
        if not 0.0 <= float(self.triangle_top_rally_min_er) <= 1.0:
            raise ValueError("triangle_top_rally_min_er must be in [0, 1]")
        if float(self.triangle_top_rally_min_gain_pct) < 0.0:
            raise ValueError("triangle_top_rally_min_gain_pct must be >= 0.0")
        if float(self.triangle_top_rally_min_gain_atr) < 0.0:
            raise ValueError("triangle_top_rally_min_gain_atr must be >= 0.0")
        if self.triangle_top_min_bars < 4 or self.triangle_top_max_bars < self.triangle_top_min_bars:
            raise ValueError("triangle_top wedge bar bounds are invalid")
        if self.triangle_top_min_touches < 2:
            raise ValueError("triangle_top_min_touches must be >= 2")
        if self.triangle_top_touch_gap_bars < 1:
            raise ValueError("triangle_top_touch_gap_bars must be >= 1")
        if not 0.0 <= float(self.triangle_top_min_departure_ratio) <= 1.0:
            raise ValueError("triangle_top_min_departure_ratio must be in [0, 1]")
        if not 0.0 <= float(self.triangle_top_max_upper_decline) < 1.0:
            raise ValueError("triangle_top_max_upper_decline must be in [0, 1)")
        if not 0.0 <= float(self.triangle_top_min_convergence) <= float(self.triangle_top_max_convergence) < 1.0:
            raise ValueError("triangle_top convergence bounds are invalid")
        if not 0.0 < float(self.triangle_top_max_second_half_amp_ratio) <= 1.5:
            raise ValueError("triangle_top_max_second_half_amp_ratio must be in (0, 1.5]")
        if float(self.triangle_top_max_wick_pierce_atr) < 0.0:
            raise ValueError("triangle_top_max_wick_pierce_atr must be >= 0.0")

    def _triangle_top_cache_tuple(self):
        result = (
            "triangle_top_mode",
            int(self.triangle_top_rally_min_bars),
            int(self.triangle_top_rally_max_bars),
            float(self.triangle_top_rally_min_er),
            float(self.triangle_top_rally_min_gain_pct),
            float(self.triangle_top_rally_min_gain_atr),
            int(self.triangle_top_min_bars),
            int(self.triangle_top_max_bars),
            int(self.triangle_top_min_touches),
            int(self.triangle_top_touch_gap_bars),
            float(self.triangle_top_min_departure_ratio),
            float(self.triangle_top_max_upper_decline),
            float(self.triangle_top_min_convergence),
            float(self.triangle_top_max_convergence),
            float(self.triangle_top_max_second_half_amp_ratio),
            float(self.triangle_top_max_wick_pierce_atr),
        )
        if self.triangle_top_max_touch_fit:
            result += ("max_touch_rails_v1",)
        return result

    def _bull_flag_v2_cache_tuple(self):
        result = (
            "bull_flag_v2_mode",
            "strict_prior_high_confirmation_v1",
            int(self.bull_flag_v2_pole_min_bars),
            int(self.bull_flag_v2_pole_max_bars),
            float(self.bull_flag_v2_pole_min_er),
            float(self.bull_flag_v2_pole_min_gain_pct),
            float(self.bull_flag_v2_pole_min_gain_atr),
            int(self.bull_flag_v2_flag_min_bars),
            int(self.bull_flag_v2_flag_max_bars),
            float(self.bull_flag_v2_min_retrace),
            float(self.bull_flag_v2_max_retrace),
            float(self.bull_flag_v2_max_channel_width_ratio),
            float(self.bull_flag_v2_max_wick_pierce_atr),
        )
        if self.bull_flag_max_touch_fit or self.bull_flag_refit_before_attempt:
            result += (
                "max_touch_rails_v1",
                bool(self.bull_flag_max_touch_fit),
                bool(self.bull_flag_refit_before_attempt),
            )
            if self.bull_flag_lower_touch_gap_bars != 4:
                result += ("lower_touch_gap_bars", self.bull_flag_lower_touch_gap_bars)
        return result

    def cache_key(self):
        base = (
            self.experiment_id, self.minimum_neckline_tests, self.neckline_selection_order,
            tuple(sorted(self.admission_types)) if self.admission_types is not None else None,
            self.require_internal_rebound_coverage, self.require_minimum_anchor_span,
        )
        if self.unified_bull_flag:
            base += ("unified_bull_flag_v2",)
        if self.complete_flag_pole:
            base += ("complete_flag_pole_v1",)
        if self.dynamic_flag_exit:
            base += ("dynamic_flag_exit_v1",)
        if self.flag_stop_reentry:
            base += ("flag_stop_reentry_v1",)
        if not self.pure_neckline_mode:
            key = base
            if self.bull_flag_v2_mode:
                key = key + self._bull_flag_v2_cache_tuple()
            if self.triangle_top_mode:
                key = key + self._triangle_top_cache_tuple()
            return key
        key = base + (
            "pure_neckline_mode",
            int(self.pure_neckline_min_tests),
            int(self.pure_neckline_min_duration_months),
            int(self.pure_neckline_min_touch_span_days),
            int(self.pure_neckline_max_last_touch_age_days),
            float(self.pure_neckline_max_history_position),
            float(self.pure_neckline_min_pre_drawdown),
            int(self.pure_neckline_pre_drawdown_years),
            float(self.pure_neckline_min_relative_height),
            float(self.pure_neckline_max_relative_height),
            float(self.pure_neckline_max_decline),
            float(self.pure_neckline_max_rise),
        )
        if (
            int(self.pure_neckline_min_touch_span_months) != 0
            or self.pure_neckline_enforce_overall_maturity is not True
            or self.pure_neckline_interior_pos_min is not None
            or self.pure_neckline_interior_pos_max is not None
        ):
            key = key + (
                "pure_neckline_v2_dist",
                int(self.pure_neckline_min_touch_span_months),
                bool(self.pure_neckline_enforce_overall_maturity),
                None if self.pure_neckline_interior_pos_min is None else float(self.pure_neckline_interior_pos_min),
                None if self.pure_neckline_interior_pos_max is None else float(self.pure_neckline_interior_pos_max),
            )
        if (
            self.pure_neckline_dual_track_coverage
            or int(self.pure_neckline_max_wick_pierce_bars) != 0
            or float(self.pure_neckline_max_wick_pierce_atr) != 0.0
        ):
            key = key + (
                "pure_neckline_v3_dual_track",
                bool(self.pure_neckline_dual_track_coverage),
                int(self.pure_neckline_max_wick_pierce_bars),
                float(self.pure_neckline_max_wick_pierce_atr),
            )
        if self.pure_neckline_enable_inlier_refit:
            key = key + (
                "pure_neckline_v4_refit",
                bool(self.pure_neckline_enable_inlier_refit),
                float(self.pure_neckline_refit_band_ratio),
                float(self.pure_neckline_flat_snap_decline),
            )
        if self.pure_neckline_reject_rising_slope or self.pure_neckline_refit_require_valid_pair:
            key = key + (
                "pure_neckline_v4_refined",
                bool(self.pure_neckline_reject_rising_slope),
                bool(self.pure_neckline_refit_require_valid_pair),
            )
        if (
            self.pure_neckline_refit_corridor_box
            or self.pure_neckline_pair_mixed_anchors
            or float(self.pure_neckline_refit_corridor_pad_atr_ratio) != 0.0
        ):
            key = key + (
                "pure_neckline_v5_corridor",
                bool(self.pure_neckline_refit_corridor_box),
                float(self.pure_neckline_refit_corridor_pad_atr_ratio),
                bool(self.pure_neckline_pair_mixed_anchors),
            )
        if (
            self.pure_neckline_max_touch_mode
            or self.pure_neckline_unlimited_wick_pierce_bars
            or self.pure_neckline_use_annualized_slope
        ):
            key = key + (
                "pure_neckline_v6_max_touch",
                bool(self.pure_neckline_max_touch_mode),
                bool(self.pure_neckline_unlimited_wick_pierce_bars),
                bool(self.pure_neckline_use_annualized_slope),
                float(self.pure_neckline_max_annual_decline),
                float(self.pure_neckline_max_annual_rise),
                float(self.pure_neckline_max_cumulative_decline),
                float(self.pure_neckline_max_cumulative_rise),
            )
            if float(self.pure_neckline_max_touch_gap_ratio) < 1.0:
                key = key + (
                    "pure_neckline_max_touch_gap_ratio",
                    float(self.pure_neckline_max_touch_gap_ratio),
                )
        if self.pure_neckline_min_departure_atr is not None:
            key = key + (
                "pure_neckline_min_departure_atr",
                float(self.pure_neckline_min_departure_atr),
            )
        if float(self.pure_neckline_min_gap_span_ratio) > 0.0:
            key = key + (
                "pure_neckline_min_gap_span_ratio",
                float(self.pure_neckline_min_gap_span_ratio),
            )
        if float(self.bull_flag_min_impulse_ratio) > 0.0:
            key = key + (
                "bull_flag_min_impulse_ratio",
                float(self.bull_flag_min_impulse_ratio),
            )
        if self.support_spring_mode:
            key = key + (
                "support_spring_mode",
                int(self.support_spring_min_touches),
                float(self.support_spring_max_breakdown_depth),
                int(self.support_spring_reclaim_window_daily),
                int(self.support_spring_reclaim_window_weekly),
                int(self.support_spring_max_last_touch_age_days),
                bool(self.support_spring_enforce_low_position),
                float(self.support_spring_max_history_position),
                float(self.support_spring_min_pre_drawdown),
                int(self.support_spring_pre_drawdown_years),
            )
            if float(self.support_spring_reclaim_buffer_atr) > 0.0:
                key = key + (
                    "support_spring_reclaim_buffer_atr",
                    float(self.support_spring_reclaim_buffer_atr),
                )
            if not self.support_spring_allow_drawdown_only:
                key = key + (
                    "support_spring_allow_drawdown_only",
                    False,
                )
            if self.support_spring_touch_gap_atr is not None:
                key = key + (
                    "support_spring_touch_gap_atr",
                    float(self.support_spring_touch_gap_atr),
                )
            if self.support_spring_touch_body_tol_atr is not None:
                key = key + (
                    "support_spring_touch_body_tol_atr",
                    float(self.support_spring_touch_body_tol_atr),
                )
            if float(self.support_spring_min_breakdown_depth) > 0.0:
                key = key + (
                    "support_spring_min_breakdown_depth",
                    float(self.support_spring_min_breakdown_depth),
                )
            for min_field, max_field, _, _ in _BASE_DURATION_FIELDS:
                for dur_name in (min_field, max_field):
                    dur_val = int(getattr(self, dur_name))
                    if dur_val > 0:
                        key = key + (dur_name, dur_val)
        if self.bull_flag_v2_mode:
            key = key + self._bull_flag_v2_cache_tuple()
        if self.triangle_top_mode:
            key = key + self._triangle_top_cache_tuple()
        return key


_CURRENT_EXPERIMENT = ContextVar("caisen_recognition_experiment", default=None)


def pure_neckline_bottom_experiment() -> RecognitionExperimentConfig:
    """Standard causal pure-neckline-bottom experiment replacing W and IHS structures."""
    return RecognitionExperimentConfig(
        experiment_id="pure_neckline_bottom_v1",
        pure_neckline_mode=True,
    )


def pure_neckline_bottom_v2_experiment() -> RecognitionExperimentConfig:
    """Pure-neckline bottom v2: >=6m first-to-last touch span + right-half interior touch [0.50, 1.0)."""
    return RecognitionExperimentConfig(
        experiment_id="pure_neckline_bottom_v2",
        pure_neckline_mode=True,
        pure_neckline_min_touch_span_months=6,
        pure_neckline_enforce_overall_maturity=False,
        pure_neckline_interior_pos_min=0.50,
        pure_neckline_interior_pos_max=1.0,
    )


def pure_neckline_bottom_v3_dual_track_experiment() -> RecognitionExperimentConfig:
    """Pure-neckline bottom v3: v2 + dual-track high/body_top anchor/touch & body-strict/wick-tolerant coverage."""
    return RecognitionExperimentConfig(
        experiment_id="pure_neckline_bottom_v3_dual_track",
        pure_neckline_mode=True,
        pure_neckline_min_touch_span_months=6,
        pure_neckline_enforce_overall_maturity=False,
        pure_neckline_interior_pos_min=0.50,
        pure_neckline_interior_pos_max=1.0,
        pure_neckline_dual_track_coverage=True,
        pure_neckline_max_wick_pierce_bars=2,
        pure_neckline_max_wick_pierce_atr=1.5,
    )


def pure_neckline_bottom_v4_refit_experiment() -> RecognitionExperimentConfig:
    """Pure-neckline bottom v4: v3 dual-track + gated WLS inlier refit without forced flattening."""
    return RecognitionExperimentConfig(
        experiment_id="pure_neckline_bottom_v4_refit",
        pure_neckline_mode=True,
        pure_neckline_min_touch_span_months=6,
        pure_neckline_enforce_overall_maturity=False,
        pure_neckline_interior_pos_min=0.50,
        pure_neckline_interior_pos_max=1.0,
        pure_neckline_dual_track_coverage=True,
        pure_neckline_max_wick_pierce_bars=2,
        pure_neckline_max_wick_pierce_atr=1.5,
        pure_neckline_enable_inlier_refit=True,
        pure_neckline_refit_band_ratio=1.5,
        pure_neckline_flat_snap_decline=0.0,
        pure_neckline_reject_rising_slope=True,
        pure_neckline_refit_require_valid_pair=True,
    )


def pure_neckline_bottom_v4_refit_kde_experiment() -> RecognitionExperimentConfig:
    """Backward-compatible alias for pure_neckline_bottom_v4_refit_experiment."""
    return pure_neckline_bottom_v4_refit_experiment()


def pure_neckline_bottom_v5_corridor_experiment() -> RecognitionExperimentConfig:
    """Pure-neckline bottom v5 (Option A): v4_refit + pure hard wick-corridor box-constrained WLS."""
    return RecognitionExperimentConfig(
        experiment_id="pure_neckline_bottom_v5_corridor",
        pure_neckline_mode=True,
        pure_neckline_min_touch_span_months=6,
        pure_neckline_enforce_overall_maturity=False,
        pure_neckline_interior_pos_min=0.50,
        pure_neckline_interior_pos_max=1.0,
        pure_neckline_dual_track_coverage=True,
        pure_neckline_max_wick_pierce_bars=2,
        pure_neckline_max_wick_pierce_atr=1.5,
        pure_neckline_enable_inlier_refit=True,
        pure_neckline_refit_band_ratio=1.5,
        pure_neckline_flat_snap_decline=0.0,
        pure_neckline_reject_rising_slope=True,
        pure_neckline_refit_require_valid_pair=True,
        pure_neckline_refit_corridor_box=True,
        pure_neckline_refit_corridor_pad_atr_ratio=0.0,
        pure_neckline_pair_mixed_anchors=False,
    )


def pure_neckline_bottom_v5_corridor_mixed_experiment() -> RecognitionExperimentConfig:
    """Pure-neckline bottom v5 (Option B): v5 corridor WLS + mixed pair anchors (HB/BH/corridor_flat)."""
    return RecognitionExperimentConfig(
        experiment_id="pure_neckline_bottom_v5_corridor_mixed",
        pure_neckline_mode=True,
        pure_neckline_min_touch_span_months=6,
        pure_neckline_enforce_overall_maturity=False,
        pure_neckline_interior_pos_min=0.50,
        pure_neckline_interior_pos_max=1.0,
        pure_neckline_dual_track_coverage=True,
        pure_neckline_max_wick_pierce_bars=2,
        pure_neckline_max_wick_pierce_atr=1.5,
        pure_neckline_enable_inlier_refit=True,
        pure_neckline_refit_band_ratio=1.5,
        pure_neckline_flat_snap_decline=0.0,
        pure_neckline_reject_rising_slope=True,
        pure_neckline_refit_require_valid_pair=True,
        pure_neckline_refit_corridor_box=True,
        pure_neckline_refit_corridor_pad_atr_ratio=0.0,
        pure_neckline_pair_mixed_anchors=True,
    )


def pure_neckline_bottom_v6_max_touch_experiment() -> RecognitionExperimentConfig:
    """Pure-neckline bottom v6: global max-touch corridor search + high-tip fit + 1.0 ATR wick cap + annualized slope."""
    return RecognitionExperimentConfig(
        experiment_id="pure_neckline_bottom_v6_max_touch",
        pure_neckline_mode=True,
        pure_neckline_min_touch_span_months=6,
        pure_neckline_enforce_overall_maturity=False,
        pure_neckline_interior_pos_min=0.50,
        pure_neckline_interior_pos_max=1.0,
        pure_neckline_dual_track_coverage=True,
        pure_neckline_max_wick_pierce_bars=0,
        pure_neckline_max_wick_pierce_atr=1.0,
        pure_neckline_unlimited_wick_pierce_bars=True,
        pure_neckline_use_annualized_slope=True,
        pure_neckline_max_annual_decline=0.15,
        pure_neckline_max_annual_rise=0.05,
        pure_neckline_max_cumulative_decline=0.35,
        pure_neckline_max_cumulative_rise=0.08,
        pure_neckline_max_touch_gap_ratio=0.80,
        pure_neckline_max_touch_mode=True,
        pure_neckline_reject_rising_slope=False,
        pure_neckline_flat_snap_decline=0.0,
    )


def pure_neckline_bottom_v6_flag_a1_experiment() -> RecognitionExperimentConfig:
    """Pure-neckline bottom v6 + bull_flag minimum 15% flagpole impulse ratio (A1)."""
    return replace(
        pure_neckline_bottom_v6_max_touch_experiment(),
        experiment_id="pure_neckline_bottom_v6_flag_a1",
        bull_flag_min_impulse_ratio=0.15,
    )


def pure_neckline_bottom_v6_support_spring_experiment() -> RecognitionExperimentConfig:
    """Pure-neckline bottom v6 + independent horizontal Support Spring experiment."""
    return replace(
        pure_neckline_bottom_v6_max_touch_experiment(),
        experiment_id="pure_neckline_bottom_v6_support_spring",
        support_spring_mode=True,
        support_spring_enforce_low_position=True,
        support_spring_max_last_touch_age_days=180,
    )


def pure_neckline_bottom_v6_support_spring_reclaim_05atr_experiment() -> RecognitionExperimentConfig:
    """Support Spring with 0.5x prev_ATR reclaim close buffer."""
    return replace(
        pure_neckline_bottom_v6_support_spring_experiment(),
        experiment_id="pure_neckline_bottom_v6_support_spring_reclaim_05atr",
        support_spring_reclaim_buffer_atr=0.5,
    )


def pure_neckline_bottom_v6_support_spring_reclaim_075atr_experiment() -> RecognitionExperimentConfig:
    """Support Spring with 0.75x prev_ATR reclaim close buffer."""
    return replace(
        pure_neckline_bottom_v6_support_spring_experiment(),
        experiment_id="pure_neckline_bottom_v6_support_spring_reclaim_075atr",
        support_spring_reclaim_buffer_atr=0.75,
    )


def pure_neckline_bottom_v6_support_spring_reclaim_10atr_experiment() -> RecognitionExperimentConfig:
    """Support Spring with 1.0x prev_ATR reclaim close buffer."""
    return replace(
        pure_neckline_bottom_v6_support_spring_experiment(),
        experiment_id="pure_neckline_bottom_v6_support_spring_reclaim_10atr",
        support_spring_reclaim_buffer_atr=1.0,
    )


def pure_neckline_bottom_v6_support_spring_reclaim_075atr_pos_only_experiment() -> RecognitionExperimentConfig:
    """Support Spring with 0.75x prev_ATR reclaim buffer and strict pos_ratio <= 35% (no dd_only)."""
    return replace(
        pure_neckline_bottom_v6_support_spring_reclaim_075atr_experiment(),
        experiment_id="pure_neckline_bottom_v6_support_spring_reclaim_075atr_pos_only",
        support_spring_allow_drawdown_only=False,
    )


def pure_neckline_bottom_v7_support_spring_experiment() -> RecognitionExperimentConfig:
    """V7 production strategy: V6 pure-neckline bottom + horizontal Support Spring (0.75x prev_ATR reclaim, pos_ratio <= 35%, strict 0.50*ATR corridor, >=3% depth, [30,365]d / [60,730]w base duration)."""
    return replace(
        pure_neckline_bottom_v6_max_touch_experiment(),
        experiment_id="pure_neckline_bottom_v7_support_spring",
        support_spring_mode=True,
        support_spring_enforce_low_position=True,
        support_spring_max_last_touch_age_days=180,
        support_spring_reclaim_buffer_atr=0.75,
        support_spring_allow_drawdown_only=False,
        support_spring_touch_gap_atr=0.0,
        support_spring_touch_body_tol_atr=0.50,
        support_spring_min_breakdown_depth=0.03,
        support_spring_min_base_duration_days=30,
        support_spring_max_base_duration_days=365,
        support_spring_min_base_duration_weekly_days=60,
        support_spring_max_base_duration_weekly_days=730,
    )


def v7_spring_only_experiment() -> RecognitionExperimentConfig:
    """Pre-strict-corridor Support Spring baseline isolated from neckline/flag engines for ablation."""
    return replace(
        pure_neckline_bottom_v7_support_spring_experiment(),
        experiment_id="v7_spring_only",
        pure_neckline_mode=False,
        admission_types=frozenset({"support_spring"}),
        support_spring_touch_gap_atr=None,
        support_spring_touch_body_tol_atr=None,
        support_spring_min_breakdown_depth=0.0,
        support_spring_min_base_duration_days=0,
        support_spring_max_base_duration_days=0,
        support_spring_min_base_duration_weekly_days=0,
        support_spring_max_base_duration_weekly_days=0,
    )


def v7_spring_only_corridor_050_experiment() -> RecognitionExperimentConfig:
    """Support Spring with strict on-candle touch corridor [low, body_bottom + 0.50*ATR]."""
    return replace(
        v7_spring_only_experiment(),
        experiment_id="v7_spring_only_corridor_050",
        support_spring_touch_gap_atr=0.0,
        support_spring_touch_body_tol_atr=0.50,
    )


def v7_spring_only_corridor_025_experiment() -> RecognitionExperimentConfig:
    """Support Spring with strict on-candle touch corridor [low, body_bottom + 0.25*ATR]."""
    return replace(
        v7_spring_only_experiment(),
        experiment_id="v7_spring_only_corridor_025",
        support_spring_touch_gap_atr=0.0,
        support_spring_touch_body_tol_atr=0.25,
    )


def v7_spring_only_p0_depth2_experiment() -> RecognitionExperimentConfig:
    """Support Spring P0 ablation: strict 0.50*ATR corridor + >=2% breakdown depth + [30,365]d daily / [60,730]d weekly base duration."""
    return replace(
        v7_spring_only_corridor_050_experiment(),
        experiment_id="v7_spring_only_p0_depth2",
        support_spring_min_breakdown_depth=0.02,
        support_spring_min_base_duration_days=30,
        support_spring_max_base_duration_days=365,
        support_spring_min_base_duration_weekly_days=60,
        support_spring_max_base_duration_weekly_days=730,
    )


def v7_spring_only_p0_depth3_experiment() -> RecognitionExperimentConfig:
    """Support Spring P0 ablation: strict 0.50*ATR corridor + >=3% breakdown depth + [30,365]d daily / [60,730]d weekly base duration."""
    return replace(
        v7_spring_only_corridor_050_experiment(),
        experiment_id="v7_spring_only_p0_depth3",
        support_spring_min_breakdown_depth=0.03,
        support_spring_min_base_duration_days=30,
        support_spring_max_base_duration_days=365,
        support_spring_min_base_duration_weekly_days=60,
        support_spring_max_base_duration_weekly_days=730,
    )


def v8_bull_flag_v2_only_experiment() -> RecognitionExperimentConfig:
    """Standalone V8 Bull Flag V2 (Flagpole + Parallel Flag Channel) ablation profile."""
    return RecognitionExperimentConfig(
        experiment_id="v8_bull_flag_v2_only",
        admission_types=frozenset({"bull_flag"}),
        bull_flag_v2_mode=True,
    )


def v8_triangle_top_only_experiment() -> RecognitionExperimentConfig:
    """Standalone V8 Converging Triangle Top (Prior Rally + Dual QP) ablation profile."""
    return RecognitionExperimentConfig(
        experiment_id="v8_triangle_top_only",
        admission_types=frozenset({"triangle_top"}),
        triangle_top_mode=True,
    )


def v8_pole_patterns_only_experiment() -> RecognitionExperimentConfig:
    """Standalone V8 Bull Flag V2 + Converging Triangle Top fast-path ablation profile."""
    return RecognitionExperimentConfig(
        experiment_id="v8_pole_patterns_only",
        admission_types=frozenset({"bull_flag", "triangle_top"}),
        bull_flag_v2_mode=True,
        triangle_top_mode=True,
    )


def pure_neckline_bottom_v8_pole_patterns_experiment() -> RecognitionExperimentConfig:
    """Full V8 candidate: V7 pure-neckline bottom + Support Spring + Bull Flag V2 + Converging Triangle Top."""
    return replace(
        pure_neckline_bottom_v7_support_spring_experiment(),
        experiment_id="pure_neckline_bottom_v8_pole_patterns",
        bull_flag_v2_mode=True,
        triangle_top_mode=True,
    )


def production_default_recognition_config() -> RecognitionExperimentConfig:
    """Historical full V8 reference retained for named ablations."""
    return pure_neckline_bottom_v8_pole_patterns_experiment()


def pole_rails_main_experiment() -> RecognitionExperimentConfig:
    """Full main portfolio with the existing flag and triangle rail rules."""
    return replace(production_default_recognition_config(), experiment_id="pole_rails_main")


def pole_rails_flag_fit_experiment() -> RecognitionExperimentConfig:
    """Full portfolio with max-touch flag fitting and first-fit locking."""
    return replace(
        pole_rails_main_experiment(),
        experiment_id="pole_rails_flag_fit",
        bull_flag_max_touch_fit=True,
    )


def pole_rails_triangle_fit_experiment() -> RecognitionExperimentConfig:
    """Full portfolio with anchored max-touch triangle fitting and main refitting."""
    return replace(
        pole_rails_main_experiment(),
        experiment_id="pole_rails_triangle_fit",
        triangle_top_max_touch_fit=True,
    )


def pole_rails_flag_refit_experiment() -> RecognitionExperimentConfig:
    """Full portfolio with max-touch flag fitting and pre-attempt refitting."""
    return replace(
        pole_rails_flag_fit_experiment(),
        experiment_id="pole_rails_flag_refit",
        bull_flag_refit_before_attempt=True,
    )


def pole_rails_both_experiment() -> RecognitionExperimentConfig:
    """Full portfolio with max-touch fitting for both shapes and flag refitting."""
    return replace(
        pole_rails_flag_refit_experiment(),
        experiment_id="pole_rails_both",
        triangle_top_max_touch_fit=True,
    )


def pole_pattern_experiment_for_shape(
    config: RecognitionExperimentConfig,
    pattern_type: str,
) -> RecognitionExperimentConfig:
    """Return the same research rules with only one pole pattern enabled."""
    if not isinstance(config, RecognitionExperimentConfig):
        raise TypeError("config must be RecognitionExperimentConfig")
    if pattern_type not in {"bull_flag", "triangle_top"}:
        raise ValueError(f"unsupported pole pattern: {pattern_type}")
    feature_enabled = (
        config.bull_flag_v2_mode if pattern_type == "bull_flag" else config.triangle_top_mode
    )
    if not feature_enabled:
        raise ValueError(f"experiment {config.experiment_id} does not enable {pattern_type}")
    return replace(
        config,
        experiment_id=f"{config.experiment_id}_{pattern_type}_only",
        admission_types=frozenset({pattern_type}),
        bull_flag_v2_mode=pattern_type == "bull_flag",
        triangle_top_mode=pattern_type == "triangle_top",
    )


PRODUCTION_SCAN_PATTERN_TYPES = (
    "pure_neckline_bottom", "support_spring", "bull_flag", "triangle_bottom", "triangle_top",
)


MARKET_RECOGNITION_EXPERIMENT = "unified_bull_flag_market"


UNIFIED_BULL_FLAG_EXPERIMENTS = frozenset({
    MARKET_RECOGNITION_EXPERIMENT,
    "unified_bull_flag",
    "unified_bull_flag_complete_pole",
    "unified_bull_flag_dynamic_exit",
    "unified_bull_flag_pole_gain_2atr",
    "unified_bull_flag_stop_reentry",
})


def resolve_named_experiment(name: Optional[str]) -> Optional[RecognitionExperimentConfig]:
    """Resolve a named CLI/research recognition experiment profile."""
    if name is None or str(name).strip() == "":
        return None
    normalized = str(name).strip().lower()
    if normalized in UNIFIED_BULL_FLAG_EXPERIMENTS:
        return replace(
            production_default_recognition_config(),
            experiment_id=normalized,
            unified_bull_flag=True,
            triangle_top_mode=False,
            complete_flag_pole=normalized != "unified_bull_flag",
            dynamic_flag_exit=normalized in {"unified_bull_flag_dynamic_exit", "unified_bull_flag_stop_reentry", MARKET_RECOGNITION_EXPERIMENT},
            flag_stop_reentry=normalized in {"unified_bull_flag_stop_reentry", MARKET_RECOGNITION_EXPERIMENT},
            bull_flag_v2_pole_min_gain_atr=2.0 if normalized in {"unified_bull_flag_pole_gain_2atr", MARKET_RECOGNITION_EXPERIMENT} else 4.0,
            bull_flag_v2_pole_max_bars=60,
            bull_flag_v2_flag_max_bars=60,
            pure_neckline_min_departure_atr=1.5 if normalized == MARKET_RECOGNITION_EXPERIMENT else None,
            pure_neckline_min_gap_span_ratio=0.10 if normalized == MARKET_RECOGNITION_EXPERIMENT else 0.0,
        )
    if normalized == "baseline":
        return None
    if normalized == "pure_neckline_bottom_v1":
        return pure_neckline_bottom_experiment()
    if normalized == "pure_neckline_bottom_v2":
        return pure_neckline_bottom_v2_experiment()
    if normalized == "pure_neckline_bottom_v3_dual_track":
        return pure_neckline_bottom_v3_dual_track_experiment()
    if normalized in {"pure_neckline_bottom_v4_refit", "pure_neckline_bottom_v4", "pure_neckline_bottom_v4_refit_kde"}:
        return pure_neckline_bottom_v4_refit_experiment()
    if normalized == "pure_neckline_bottom_v5_corridor":
        return pure_neckline_bottom_v5_corridor_experiment()
    if normalized in {"pure_neckline_bottom_v5_corridor_mixed", "pure_neckline_bottom_v5"}:
        return pure_neckline_bottom_v5_corridor_mixed_experiment()
    if normalized in {"pure_neckline_bottom_v6_max_touch", "pure_neckline_bottom_v6"}:
        return pure_neckline_bottom_v6_max_touch_experiment()
    if normalized in {"pure_neckline_bottom_v6_flag_a1", "flag_a1"}:
        return pure_neckline_bottom_v6_flag_a1_experiment()
    if normalized in {"pure_neckline_bottom_v6_support_spring", "support_spring"}:
        return pure_neckline_bottom_v6_support_spring_experiment()
    if normalized in {"pure_neckline_bottom_v6_support_spring_reclaim_05atr", "spring_reclaim_05atr"}:
        return pure_neckline_bottom_v6_support_spring_reclaim_05atr_experiment()
    if normalized in {"pure_neckline_bottom_v6_support_spring_reclaim_075atr", "spring_reclaim_075atr"}:
        return pure_neckline_bottom_v6_support_spring_reclaim_075atr_experiment()
    if normalized in {"pure_neckline_bottom_v6_support_spring_reclaim_10atr", "spring_reclaim_10atr"}:
        return pure_neckline_bottom_v6_support_spring_reclaim_10atr_experiment()
    if normalized in {"pure_neckline_bottom_v6_support_spring_reclaim_075atr_pos_only", "spring_reclaim_075atr_pos_only"}:
        return pure_neckline_bottom_v6_support_spring_reclaim_075atr_pos_only_experiment()
    if normalized in {"pure_neckline_bottom_v7_support_spring", "pure_neckline_bottom_v7", "v7"}:
        return pure_neckline_bottom_v7_support_spring_experiment()
    if normalized == "v7_spring_only":
        return v7_spring_only_experiment()
    if normalized in {"v7_spring_only_corridor_050", "spring_corridor_050"}:
        return v7_spring_only_corridor_050_experiment()
    if normalized in {"v7_spring_only_corridor_025", "spring_corridor_025"}:
        return v7_spring_only_corridor_025_experiment()
    if normalized in {"v7_spring_only_p0_depth2", "spring_p0_depth2"}:
        return v7_spring_only_p0_depth2_experiment()
    if normalized in {"v7_spring_only_p0_depth3", "spring_p0_depth3"}:
        return v7_spring_only_p0_depth3_experiment()
    if normalized in {"v8_bull_flag_v2_only", "bull_flag_v2_only", "bull_flag_v2"}:
        return v8_bull_flag_v2_only_experiment()
    if normalized in {"v8_triangle_top_only", "triangle_top_only"}:
        return v8_triangle_top_only_experiment()
    if normalized in {"v8_pole_patterns_only", "pole_patterns_only"}:
        return v8_pole_patterns_only_experiment()
    if normalized in {"pure_neckline_bottom_v8_pole_patterns", "v8"}:
        return pure_neckline_bottom_v8_pole_patterns_experiment()
    if normalized == "pole_rails_main":
        return pole_rails_main_experiment()
    if normalized == "pole_rails_flag_fit":
        return pole_rails_flag_fit_experiment()
    if normalized in {"pole_rails_flag_fit_lower_gap3", "pole_rails_flag_fit_lower_gap2"}:
        return replace(
            pole_rails_flag_fit_experiment(),
            experiment_id=normalized,
            bull_flag_lower_touch_gap_bars=int(normalized[-1]),
        )
    if normalized == "pole_rails_triangle_fit":
        return pole_rails_triangle_fit_experiment()
    if normalized == "pole_rails_flag_refit":
        return pole_rails_flag_refit_experiment()
    if normalized == "pole_rails_both":
        return pole_rails_both_experiment()
    raise ValueError(f"unknown recognition experiment: {name}")


def current_recognition_experiment():
    """Return the immutable experiment config active in this execution context."""
    return _CURRENT_EXPERIMENT.get()


def recognition_context_snapshot():
    """Return a stable JSON-safe description of the active recognition config."""
    config = current_recognition_experiment()
    if config is None:
        return {"recognition_experiment": None}
    payload = {
        "experiment_id": config.experiment_id,
        "minimum_neckline_tests": config.minimum_neckline_tests,
        "admission_types": sorted(config.admission_types) if config.admission_types is not None else None,
        "neckline_selection_order": config.neckline_selection_order,
        "require_internal_rebound_coverage": config.require_internal_rebound_coverage,
        "require_minimum_anchor_span": config.require_minimum_anchor_span,
        "cache_key": list(config.cache_key()),
    }
    if config.unified_bull_flag:
        payload["unified_bull_flag"] = True
    if config.complete_flag_pole:
        payload["complete_flag_pole"] = True
    if config.dynamic_flag_exit:
        payload["dynamic_flag_exit"] = True
    if config.flag_stop_reentry:
        payload["flag_stop_reentry"] = True
    if config.pure_neckline_mode:
        payload["pure_neckline_mode"] = True
        payload["pure_neckline_params"] = {
            "min_tests": int(config.pure_neckline_min_tests),
            "min_duration_months": int(config.pure_neckline_min_duration_months),
            "min_touch_span_days": int(config.pure_neckline_min_touch_span_days),
            "max_last_touch_age_days": int(config.pure_neckline_max_last_touch_age_days),
            "max_history_position": float(config.pure_neckline_max_history_position),
            "min_pre_drawdown": float(config.pure_neckline_min_pre_drawdown),
            "pre_drawdown_years": int(config.pure_neckline_pre_drawdown_years),
            "min_relative_height": float(config.pure_neckline_min_relative_height),
            "max_relative_height": float(config.pure_neckline_max_relative_height),
            "max_decline": float(config.pure_neckline_max_decline),
            "max_rise": float(config.pure_neckline_max_rise),
            "min_touch_span_months": int(config.pure_neckline_min_touch_span_months),
            "enforce_overall_maturity": bool(config.pure_neckline_enforce_overall_maturity),
            "interior_pos_min": config.pure_neckline_interior_pos_min,
            "interior_pos_max": config.pure_neckline_interior_pos_max,
            "dual_track_coverage": bool(config.pure_neckline_dual_track_coverage),
            "max_wick_pierce_bars": int(config.pure_neckline_max_wick_pierce_bars),
            "max_wick_pierce_atr": float(config.pure_neckline_max_wick_pierce_atr),
            "enable_inlier_refit": bool(config.pure_neckline_enable_inlier_refit),
            "refit_band_ratio": float(config.pure_neckline_refit_band_ratio),
            "flat_snap_decline": float(config.pure_neckline_flat_snap_decline),
            "reject_rising_slope": bool(config.pure_neckline_reject_rising_slope),
            "refit_require_valid_pair": bool(config.pure_neckline_refit_require_valid_pair),
            "refit_corridor_box": bool(config.pure_neckline_refit_corridor_box),
            "refit_corridor_pad_atr_ratio": float(config.pure_neckline_refit_corridor_pad_atr_ratio),
            "pair_mixed_anchors": bool(config.pure_neckline_pair_mixed_anchors),
            "max_touch_mode": bool(config.pure_neckline_max_touch_mode),
            "unlimited_wick_pierce_bars": bool(config.pure_neckline_unlimited_wick_pierce_bars),
            "use_annualized_slope": bool(config.pure_neckline_use_annualized_slope),
            "max_annual_decline": float(config.pure_neckline_max_annual_decline),
            "max_annual_rise": float(config.pure_neckline_max_annual_rise),
            "max_cumulative_decline": float(config.pure_neckline_max_cumulative_decline),
            "max_cumulative_rise": float(config.pure_neckline_max_cumulative_rise),
            "max_touch_gap_ratio": float(config.pure_neckline_max_touch_gap_ratio),
        }
        if config.pure_neckline_min_departure_atr is not None:
            payload["pure_neckline_params"]["min_departure_atr"] = float(config.pure_neckline_min_departure_atr)
        if float(config.pure_neckline_min_gap_span_ratio) > 0.0:
            payload["pure_neckline_params"]["min_gap_span_ratio"] = float(config.pure_neckline_min_gap_span_ratio)
    if float(config.bull_flag_min_impulse_ratio) > 0.0:
        payload["bull_flag_min_impulse_ratio"] = float(config.bull_flag_min_impulse_ratio)
    if config.support_spring_mode:
        payload["support_spring_mode"] = True
        payload["support_spring_params"] = {
            "min_touches": int(config.support_spring_min_touches),
            "max_breakdown_depth": float(config.support_spring_max_breakdown_depth),
            "reclaim_window_daily": int(config.support_spring_reclaim_window_daily),
            "reclaim_window_weekly": int(config.support_spring_reclaim_window_weekly),
            "max_last_touch_age_days": int(config.support_spring_max_last_touch_age_days),
            "enforce_low_position": bool(config.support_spring_enforce_low_position),
            "max_history_position": float(config.support_spring_max_history_position),
            "min_pre_drawdown": float(config.support_spring_min_pre_drawdown),
            "pre_drawdown_years": int(config.support_spring_pre_drawdown_years),
        }
        if float(config.support_spring_reclaim_buffer_atr) > 0.0:
            payload["support_spring_params"]["reclaim_buffer_atr"] = float(
                config.support_spring_reclaim_buffer_atr
            )
        if not config.support_spring_allow_drawdown_only:
            payload["support_spring_params"]["allow_drawdown_only"] = False
        if config.support_spring_touch_gap_atr is not None:
            payload["support_spring_params"]["touch_gap_atr"] = float(config.support_spring_touch_gap_atr)
        if config.support_spring_touch_body_tol_atr is not None:
            payload["support_spring_params"]["touch_body_tol_atr"] = float(config.support_spring_touch_body_tol_atr)
        if float(config.support_spring_min_breakdown_depth) > 0.0:
            payload["support_spring_params"]["min_breakdown_depth"] = float(config.support_spring_min_breakdown_depth)
        for min_field, max_field, min_key, max_key in _BASE_DURATION_FIELDS:
            for field_name, payload_key in ((min_field, min_key), (max_field, max_key)):
                dur_val = int(getattr(config, field_name))
                if dur_val > 0:
                    payload["support_spring_params"][payload_key] = dur_val
    if config.bull_flag_v2_mode:
        payload["bull_flag_v2_mode"] = True
        payload["bull_flag_v2_params"] = {
            "pole_min_bars": int(config.bull_flag_v2_pole_min_bars),
            "pole_max_bars": int(config.bull_flag_v2_pole_max_bars),
            "pole_min_er": float(config.bull_flag_v2_pole_min_er),
            "pole_min_gain_pct": float(config.bull_flag_v2_pole_min_gain_pct),
            "pole_min_gain_atr": float(config.bull_flag_v2_pole_min_gain_atr),
            "flag_min_bars": int(config.bull_flag_v2_flag_min_bars),
            "flag_max_bars": int(config.bull_flag_v2_flag_max_bars),
            "min_retrace": float(config.bull_flag_v2_min_retrace),
            "max_retrace": float(config.bull_flag_v2_max_retrace),
            "max_channel_width_ratio": float(config.bull_flag_v2_max_channel_width_ratio),
            "max_wick_pierce_atr": float(config.bull_flag_v2_max_wick_pierce_atr),
        }
        if config.bull_flag_max_touch_fit or config.bull_flag_refit_before_attempt:
            payload["bull_flag_v2_params"]["max_touch_fit"] = bool(config.bull_flag_max_touch_fit)
            if config.bull_flag_lower_touch_gap_bars != 4:
                payload["bull_flag_v2_params"]["lower_touch_gap_bars"] = config.bull_flag_lower_touch_gap_bars
            payload["bull_flag_v2_params"]["refit_before_attempt"] = bool(
                config.bull_flag_refit_before_attempt
            )
    if config.triangle_top_mode:
        payload["triangle_top_mode"] = True
        payload["triangle_top_params"] = {
            "rally_min_bars": int(config.triangle_top_rally_min_bars),
            "rally_max_bars": int(config.triangle_top_rally_max_bars),
            "rally_min_er": float(config.triangle_top_rally_min_er),
            "rally_min_gain_pct": float(config.triangle_top_rally_min_gain_pct),
            "rally_min_gain_atr": float(config.triangle_top_rally_min_gain_atr),
            "min_bars": int(config.triangle_top_min_bars),
            "max_bars": int(config.triangle_top_max_bars),
            "min_touches": int(config.triangle_top_min_touches),
            "touch_gap_bars": int(config.triangle_top_touch_gap_bars),
            "min_departure_ratio": float(config.triangle_top_min_departure_ratio),
            "max_upper_decline": float(config.triangle_top_max_upper_decline),
            "min_convergence": float(config.triangle_top_min_convergence),
            "max_convergence": float(config.triangle_top_max_convergence),
            "max_second_half_amp_ratio": float(config.triangle_top_max_second_half_amp_ratio),
            "max_wick_pierce_atr": float(config.triangle_top_max_wick_pierce_atr),
        }
        if config.triangle_top_max_touch_fit:
            payload["triangle_top_params"]["max_touch_fit"] = True
    return {"recognition_experiment": payload}


@contextmanager
def recognition_experiment(config):
    """Temporarily install a research config; always restore the prior value."""
    if config is not None and not isinstance(config, RecognitionExperimentConfig):
        raise TypeError("config must be RecognitionExperimentConfig or None")
    token = _CURRENT_EXPERIMENT.set(config)
    try:
        yield config
    finally:
        _CURRENT_EXPERIMENT.reset(token)
