from __future__ import annotations

import pytest

from caisen.research_config import pole_pattern_experiment_for_shape, resolve_named_experiment


@pytest.mark.parametrize(
    ("experiment_id", "flag_fit", "flag_refit", "triangle_fit"),
    [
        ("pole_rails_main", False, False, False),
        ("pole_rails_flag_fit", True, False, False),
        ("pole_rails_triangle_fit", False, False, True),
        ("pole_rails_flag_refit", True, True, False),
        ("pole_rails_both", True, True, True),
    ],
)
def test_named_pole_rail_experiments_keep_each_rule_set_isolated(
    experiment_id: str,
    flag_fit: bool,
    flag_refit: bool,
    triangle_fit: bool,
):
    config = resolve_named_experiment(experiment_id)

    assert config.experiment_id == experiment_id
    assert config.bull_flag_v2_mode is True
    assert config.triangle_top_mode is True
    assert config.bull_flag_max_touch_fit is flag_fit
    assert config.bull_flag_refit_before_attempt is flag_refit
    assert config.triangle_top_max_touch_fit is triangle_fit


def test_pole_rail_experiment_cache_keys_encode_only_enabled_fit_rules():
    baseline = resolve_named_experiment("pole_rails_main")
    flag_fit = resolve_named_experiment("pole_rails_flag_fit")
    flag_refit = resolve_named_experiment("pole_rails_flag_refit")
    triangle_fit = resolve_named_experiment("pole_rails_triangle_fit")

    assert baseline.cache_key() != flag_fit.cache_key()
    assert flag_fit.cache_key() != flag_refit.cache_key()
    assert baseline.cache_key() != triangle_fit.cache_key()


def test_independent_touch_selection_uses_mse_to_break_equal_count_ties():
    import numpy as np

    from caisen.pattern_engine.pole_patterns import _best_independent_touch_sequence

    high = np.full(20, 100.0)
    low = np.full(20, 80.0)
    touches = (0, 5, 6, 10, 15)
    errors = {0: 0.0, 5: 1.0, 6: 0.0, 10: 0.0, 15: 0.0}

    selected = _best_independent_touch_sequence(
        touches,
        upper_slope=0.0,
        upper_intercept=100.0,
        lower_slope=0.0,
        lower_intercept=90.0,
        high_arr=high,
        low_arr=low,
        is_upper=True,
        min_departure_ratio=0.35,
        touch_gap_bars=4,
        required_first=0,
        per_touch_errors=errors,
    )

    assert selected == (0, 6, 10, 15)


def test_pole_rail_profiles_can_run_each_shape_standalone_without_cross_shape_signals():
    combined = resolve_named_experiment("pole_rails_both")

    flag_only = pole_pattern_experiment_for_shape(combined, "bull_flag")
    triangle_only = pole_pattern_experiment_for_shape(combined, "triangle_top")

    assert flag_only.admission_types == frozenset({"bull_flag"})
    assert flag_only.bull_flag_v2_mode is True
    assert flag_only.triangle_top_mode is False
    assert flag_only.bull_flag_max_touch_fit is True
    assert flag_only.triangle_top_max_touch_fit is True
    assert triangle_only.admission_types == frozenset({"triangle_top"})
    assert triangle_only.bull_flag_v2_mode is False
    assert triangle_only.triangle_top_mode is True
    assert triangle_only.bull_flag_max_touch_fit is True
    assert triangle_only.triangle_top_max_touch_fit is True
    assert flag_only.experiment_id != triangle_only.experiment_id
    assert flag_only.cache_key() != triangle_only.cache_key()


def test_triangle_top_uses_anchored_max_touch_rails_through_daily_recognition():
    from caisen.pattern_engine.session import recognize_daily_history
    from caisen.indicators import atr
    from caisen.research_config import recognition_experiment
    from tests.test_triangle_top import _make_triangle_top_bars

    bars = _make_triangle_top_bars(breakout_mode="none", total_days=70).iloc[:47].copy()
    from dataclasses import replace

    # A deliberately wider wick coverage cap must not widen the fixed 0.5 ATR
    # touch corridor used to count pressure contacts.
    config = replace(
        resolve_named_experiment("pole_rails_triangle_fit"),
        triangle_top_max_wick_pierce_atr=1.0,
    )
    with recognition_experiment(config):
        result = recognize_daily_history(bars, "000001", "stock")

    patterns = [
        pattern for pattern in result["patterns"]
        if pattern.pattern_type == "triangle_top" and pattern.state == "forming"
    ]
    assert len(patterns) == 1
    geometry = {item["code"]: item["value"] for item in patterns[0].evidence}["triangle_geometry"]
    assert geometry["version"] == "max_touch_v1"
    assert geometry["rail_search"]["candidate_signature_limit_per_rail"] == 32
    assert geometry["rail_search"]["coverage_cut_round_limit"] == 6
    assert geometry["rail_search"]["global_optimum_guaranteed"] is False
    assert geometry["upper_touches"][0] == geometry["rally_hi0_index"]
    anchor_index = geometry["rally_hi0_index"]
    anchor_high = float(bars.iloc[anchor_index]["high"])
    assert anchor_high == bars["high"].iloc[geometry["rally_lo0_index"]:anchor_index + 1].max()
    anchor_upper = geometry["upper_rail"]["slope"] * anchor_index + geometry["upper_rail"]["intercept"]
    assert anchor_upper <= anchor_high + 1e-12
    atr_values = atr(bars)
    for index in geometry["upper_touches"]:
        row = bars.iloc[index]
        tolerance = max(0.02, 0.5 * float(atr_values.iloc[index]))
        body_top = max(float(row["open"]), float(row["close"]))
        line = geometry["upper_rail"]["slope"] * index + geometry["upper_rail"]["intercept"]
        assert max(body_top, float(row["high"]) - tolerance) - 1e-12 <= line <= float(row["high"]) + 1e-12
    for index in geometry["lower_touches"]:
        row = bars.iloc[index]
        tolerance = max(0.02, 0.5 * float(atr_values.iloc[index]))
        body_bottom = min(float(row["open"]), float(row["close"]))
        line = geometry["lower_rail"]["slope"] * index + geometry["lower_rail"]["intercept"]
        assert float(row["low"]) - 1e-12 <= line <= min(body_bottom, float(row["low"]) + tolerance) + 1e-12
