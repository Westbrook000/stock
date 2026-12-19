import pytest

from caisen.pattern_engine.session import recognize_daily_history
from caisen.backtest import simulate_fixed_trades
from caisen.plans import build_trade_plan
from caisen.research_config import recognition_experiment, resolve_named_experiment
from caisen.pattern_engine.structure_boundary import confirmation_snapshot
from tests.flag_bars import _make_bull_flag_v2_bars


def _recognize(bars):
    with recognition_experiment(resolve_named_experiment("unified_bull_flag")):
        return recognize_daily_history(bars, "000001", "stock", scan_pattern_types={"bull_flag"})


def _breakout(pattern):
    return next(item["value"] for item in pattern["evidence"] if item["code"] == "flag_breakout")


def test_unified_flag_enters_with_locked_target_and_updates_original_instance():
    bars = _make_bull_flag_v2_bars(osc_scale=2.3)
    # A deeper low before the unlock contributes to the target. The unlock-day
    # low and an unlock-day touch of the target must not be used.
    bars.loc[38, "low"] = 11.2
    bars.loc[39, ["low", "high"]] = [11.1, 14.0]
    prefix = _recognize(bars.iloc[:37])
    full = _recognize(bars)
    assert len(prefix["signals"]) == len(full["signals"]) == 1
    first = prefix["signals"][0]
    signal = full["signals"][0]
    assert first["pattern"] == signal["pattern"]
    assert signal["signal_date"] == "2025-02-21"
    assert signal["entry_date"] == "2025-02-24"
    assert signal["pattern_types"] == ["bull_flag"]
    assert _breakout(signal["pattern"])["measured_target_locked"]
    plan = build_trade_plan(first["pattern"], 11.9, bars=bars.iloc[:37])
    assert plan["decision"] == "CONSIDER_BUY"
    assert plan["measured_target_status"] == "pending_prior_high"
    assert "structure_exit_price" not in plan
    dynamic_exit = plan["dynamic_structure_exit"]
    assert dynamic_exit["structure_exit_floor"] == pytest.approx(11.9 * 0.85)
    assert dynamic_exit["next_session_dynamic_price"] == pytest.approx(11.29048412863)
    assert dynamic_exit["next_session_price"] == pytest.approx(11.29048412863)
    assert dynamic_exit["next_session_threshold_basis"] == "dynamic"
    trade, = simulate_fixed_trades(bars, [signal])["trades"]
    assert trade["exit_reason"] == "take_profit"
    assert trade["measured_target_unlocked_date"] == "2025-02-26"
    assert trade["target_price"] == pytest.approx(13.2)
    assert trade["exit_date"] > trade["measured_target_unlocked_date"]
    pattern, = [p for p in full["patterns"] if p.pattern_id == signal["primary_pattern_id"]]
    assert pattern.targets == pytest.approx([13.2])
    historical = confirmation_snapshot(pattern).to_dict()
    assert _breakout(historical)["measured_target_locked"]
    assert historical["targets"] == []


def test_unified_flag_structure_exit_executes_at_following_open():
    bars = _make_bull_flag_v2_bars(osc_scale=2.3, clear_hi0_offset=None)
    bars.loc[38, ["open", "high", "low", "close"]] = [11.7, 11.75, 11.0, 11.1]
    bars.loc[39, ["open", "high", "low", "close"]] = [11.3, 11.9, 11.25, 11.9]
    result = _recognize(bars)
    signal = result["signals"][0]
    trade = simulate_fixed_trades(bars, [signal])["trades"][0]
    assert trade["exit_reason"] == "structure_exit"
    assert trade["exit_date"] == "2025-02-26"
    assert trade["exit_price"] == pytest.approx(11.3)
    pattern, = [p for p in result["patterns"] if p.pattern_id == signal["primary_pattern_id"]]
    assert pattern.state == "invalidated"


@pytest.mark.parametrize(("upper_slope", "lower_slope", "width", "expected"), [
    (-0.035, -0.035, 0.40, "parallel"),
    (-0.045, -0.020, 0.60, "converging"),
    (0.0, 0.025, 0.65, "rising_floor"),
    (0.0, 0.0, 0.60, None),
    (-0.020, -0.055, 0.40, None),
])
def test_only_nonexpanding_flag_rail_geometries_can_confirm(upper_slope, lower_slope, width, expected):
    bars = _make_bull_flag_v2_bars()
    for step in range(1, 9):
        upper = 12 + step * upper_slope
        lower = 12 - width + step * lower_slope
        close = lower + 0.02 if step % 2 else upper - 0.02
        bars.loc[27 + step, ["open", "high", "low", "close"]] = [close, close + 0.02, close - 0.02, close]
    result = _recognize(bars)
    if expected is None:
        assert not result["signals"]
        return
    signal, = result["signals"]
    pattern = signal["pattern"]
    geometry = next(item["value"] for item in pattern["evidence"] if item["code"] == "flag_geometry")
    assert signal["pattern_types"] == ["bull_flag"]
    upper = pattern["neckline"]["slope"]
    lower = geometry["lower_rail"]["slope"]
    if expected == "parallel":
        assert lower == pytest.approx(upper)
        assert upper < 0
    elif expected == "rising_floor":
        assert upper == pytest.approx(0)
        assert lower > 0
    else:
        assert upper < lower < 0


def test_already_live_target_is_processed_before_close_exit_of_same_bar():
    bars = _make_bull_flag_v2_bars(osc_scale=2.3)
    bars.loc[38, "low"] = 11.2
    bars.loc[39, ["low", "high"]] = [11.1, 14.0]
    bars.loc[40, ["open", "high", "low", "close"]] = [12.0, 14.0, 11.3, 11.4]
    result = _recognize(bars)
    signal = result["signals"][0]
    trade, = simulate_fixed_trades(bars, [signal])["trades"]
    pattern, = [p for p in result["patterns"] if p.pattern_id == signal["primary_pattern_id"]]
    assert trade["exit_reason"] == "take_profit"
    assert trade["exit_date"] == "2025-02-27"
    assert pattern.state == "target_reached"
    assert pattern.last_observed_date == trade["exit_date"]


def test_refit_starts_confirmation_on_next_bar_and_preserves_earlier_snapshot():
    import pandas as pd

    # Small replay excerpt from the frozen 600602 account. The 2006-01-13
    # candle supplies the right-hand evidence for a newly fitted upper rail.
    bars = pd.DataFrame([
        (2.17, 2.20, 2.15, 2.20), (2.19, 2.19, 2.07, 2.15),
        (2.14, 2.19, 2.11, 2.12), (2.11, 2.12, 2.03, 2.03),
        (2.03, 2.06, 2.01, 2.04), (2.04, 2.07, 1.86, 1.94),
        (1.94, 2.01, 1.92, 1.98), (1.98, 2.04, 1.92, 2.02),
        (2.03, 2.15, 2.03, 2.11), (2.11, 2.14, 2.05, 2.07),
        (2.07, 2.11, 2.05, 2.10), (2.19, 2.22, 2.11, 2.17),
        (2.15, 2.19, 2.12, 2.17), (2.15, 2.24, 2.15, 2.23),
        (2.24, 2.31, 2.20, 2.28), (2.28, 2.33, 2.26, 2.31),
        (2.31, 2.33, 2.28, 2.29), (2.29, 2.30, 2.20, 2.30),
        (2.28, 2.32, 2.27, 2.31), (2.28, 2.33, 2.28, 2.32),
        (2.30, 2.33, 2.25, 2.33), (3.07, 3.12, 2.86, 2.87),
        (2.42, 2.43, 2.40, 2.42), (2.58, 2.65, 2.57, 2.59),
    ], columns=["open", "high", "low", "close"])
    bars["date"] = pd.bdate_range(end="2006-01-17", periods=len(bars))
    bars["volume"] = 1000
    before = _recognize(bars.iloc[:22])
    assert not before["signals"]
    forming, = before["patterns"]
    assert forming.state == "forming"

    signal, = _recognize(bars)["signals"]
    assert signal["signal_date"] == "2006-01-16"
    assert signal["entry_date"] == "2006-01-17"
    events = next(item["value"]["events"] for item in signal["pattern"]["evidence"]
                  if item["code"] == "flag_lifecycle")
    observed, attempt, confirmation, unlock = events
    assert observed["kind"] == "refit_above_rail"
    assert observed["date"] == "2006-01-13"
    assert observed["candidate_id"] == attempt["candidate_id"]
    assert attempt["crossing_basis"] == "close_above_refitted_rail"
    assert attempt["date"] == confirmation["date"] == unlock["date"] == signal["signal_date"]
    assert attempt["required_close"] == pytest.approx(2.3940568113791025)
    assert confirmation["close"] == pytest.approx(2.42)


def test_structure_exit_after_entry_day_cancels_the_just_submitted_protection():
    bars = _make_bull_flag_v2_bars(osc_scale=2.3, clear_hi0_offset=None)
    bars.loc[37, ["open", "high", "low", "close"]] = [11.91, 11.95, 11.0, 11.0]
    bars.loc[38, ["open", "high", "low", "close"]] = [11.35, 11.9, 10.6, 11.7]
    signal = _recognize(bars)["signals"][0]
    replay = simulate_fixed_trades(bars, [signal])
    assert replay["accounting_checks"]["realized_pnl_matches_ending_equity"]
    exits = [event for event in replay["order_events"]
             if event["status"] == "completed" and event["role"] != "entry"]
    exit_order, = exits
    assert exit_order["role"] == "structure_exit"
    assert exit_order["date"] == "2025-02-25"
    assert exit_order["price"] == pytest.approx(11.35)


@pytest.mark.parametrize(("retest", "expected"), [(12.5, 1), (11.0, 4), (12.0, 1)])
def test_complete_pole_keeps_the_early_origin_through_at_most_half_retracement(retest, expected):
    from itertools import accumulate

    from caisen.pattern_engine.pole_patterns import find_best_prior_thrust

    lows = [11.1, 10, 11.2, 12.6, retest, retest + 0.05, 13.2, 14.2, 14.8, 15.3]
    closes = [11.5, 10.4, 11.7, 13.3, retest + 0.3, retest + 0.42, 13.8, 14.6, 15.3, 15.8]
    highs = [12, 10.9, 12.2, 14, retest + 0.6, retest + 0.7, 14.2, 15, 15.6, 16]
    dates = [str(i) for i in range(len(lows))]
    movement = [0, *accumulate(abs(b - a) for a, b in zip(closes, closes[1:]))]
    args = (9, closes, highs, lows, [0.3] * 10, dates, movement,
            list(accumulate(lows, min)), list(accumulate(highs, max)))

    baseline = find_best_prior_thrust(*args, max_bars=60)
    selected = find_best_prior_thrust(*args, max_bars=60, prefer_complete_pole=True)

    assert baseline.lo0_idx == 4
    assert selected.lo0_idx == expected
    assert selected.pole_height == pytest.approx(5.0 if expected == 4 else 6.0)


def test_complete_pole_drives_rail_proportions_and_trade_target():
    bars = _make_bull_flag_v2_bars(osc_scale=2.3, breakout_above_hi0=True)
    bars.loc[12, "low"] = 9.7
    baseline, = _recognize(bars)["signals"]
    with recognition_experiment(resolve_named_experiment("unified_bull_flag_complete_pole")):
        result = recognize_daily_history(bars, "000001", "stock", scan_pattern_types={"bull_flag"})
    signal, = result["signals"]
    geometry = next(item["value"] for item in signal["pattern"]["evidence"]
                    if item["code"] == "flag_geometry")

    assert signal["signal_date"] == baseline["signal_date"]
    assert _breakout(baseline["pattern"])["target"] == pytest.approx(13.3)
    assert geometry["pole_lo0_index"] == 12
    assert geometry["impulse"] == pytest.approx(2.3)
    assert geometry["correction_ratio"] == pytest.approx(0.3043478261)
    assert geometry["channel_width_ratio"] == pytest.approx(0.1441217391)
    assert _breakout(signal["pattern"])["target"] == pytest.approx(13.6)
    trade, = simulate_fixed_trades(bars, [signal])["trades"]
    assert trade["target_price"] == pytest.approx(13.6)
