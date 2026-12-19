import pandas as pd
import pytest

from caisen.backtest import simulate_fixed_trades


@pytest.mark.parametrize(
    ("next_open", "exit_reason"),
    [(98.0, "structure_exit"), (92.0, "stop_loss"), (90.0, "stop_loss")],
)
def test_frozen_dynamic_rail_uses_previous_atr_and_preserves_gap_priority(next_open, exit_reason):
    frame = pd.DataFrame([
        ("2024-01-01", 100, 101, 99, 100),
        ("2024-01-02", 100, 100, 94, 96),
        ("2024-01-03", 96, 96, 93, 94.78571428571429),
        ("2024-01-04", 94.78571428571429, 95, 93, 93),
        ("2024-01-05", next_open, next_open, 90, 90),
        ("2024-01-08", 90, 91, 89, 90),
    ], columns=pd.Index(["date", "open", "high", "low", "close"])).assign(volume=1000)
    pattern = {
        "pattern_id": "flag",
        "pattern_type": "bull_flag",
        "key_points": {"pivot_1": 70, "pivot_2": 115, "pivot_5": 89},
        "evidence": [{"code": "flag_breakout", "value": {
            "prior_high": 115,
            "measured_target_locked": True,
            "structure_exit_price": 100,
            "dynamic_structure_exit": {
                "upper_rail": {"slope": -1.0, "intercept": 200},
                "confirmation_index": 100,
                "confirmation_atr14": 3,
                "confirmation_close": 100,
                "tick_size": 0.01,
            },
        }}],
    }
    signal = {"signal_date": "2024-01-01", "entry_date": "2024-01-02",
              "pattern_ids": ["flag"], "pattern_types": ["bull_flag"], "pattern": pattern}
    result = simulate_fixed_trades(frame, [signal])
    [trade] = result["trades"]
    assert trade["structure_exit_signal_date"] == "2024-01-04"
    assert trade["structure_exit_signal_price"] == pytest.approx(93.80102040816327)
    assert trade["structure_exit_signal_close"] == 93
    assert trade["exit_date"] == "2024-01-05"
    assert trade["exit_price"] == next_open
    assert trade["exit_reason"] == exit_reason
    assert [event["role"] for event in result["order_events"] if event["status"] == "completed"] == [
        "entry", exit_reason,
    ]
    assert result["daily_equity"][-1]["shares"] == 0


def test_scan_and_replay_share_the_confirmed_rail_and_dynamic_exit_close():
    from caisen.pattern_engine.session import recognize_daily_history
    from caisen.plans import build_trade_plan
    from caisen.research_config import recognition_experiment, resolve_named_experiment
    from tests.flag_bars import _make_bull_flag_v2_bars

    frame = _make_bull_flag_v2_bars(osc_scale=2.3, clear_hi0_offset=None)
    frame.loc[38, ["open", "high", "low", "close"]] = [11.7, 11.75, 11.35, 11.4]
    frame.loc[39, ["open", "high", "low", "close"]] = [11.35, 11.9, 11.05, 11.1]
    frame.loc[40, ["open", "high", "low", "close"]] = [11.2, 11.9, 11.2, 11.8]

    profile = resolve_named_experiment("unified_bull_flag_dynamic_exit")
    with recognition_experiment(profile):
        prefix = recognize_daily_history(frame.iloc[:37], "000001", "stock",
                                         scan_pattern_types={"bull_flag"})
        full = recognize_daily_history(frame, "000001", "stock", scan_pattern_types={"bull_flag"})
    [signal] = full["signals"]
    assert signal["pattern"] == prefix["signals"][0]["pattern"]
    snapshot = {item["code"]: item["value"] for item in signal["pattern"]["evidence"]}
    assert snapshot["flag_breakout"]["dynamic_structure_exit"]["upper_rail"] == signal["pattern"]["neckline"]
    plan = build_trade_plan(signal["pattern"], 11.9, bars=frame.iloc[:37])
    # The next upper projection is 11.5322 and confirmation ATR is 0.24171587137.
    assert plan["dynamic_structure_exit"]["next_session_price"] == pytest.approx(11.29048412863)
    assert "structure_exit_price" not in plan
    [trade] = simulate_fixed_trades(frame, [signal])["trades"]
    assert trade["exit_reason"] == "structure_exit"
    assert trade["structure_exit_signal_date"] == "2025-02-26"
    assert trade["exit_date"] == "2025-02-27"
    assert trade["exit_price"] == pytest.approx(11.2)
    [pattern] = [p for p in full["patterns"] if p.pattern_id == signal["primary_pattern_id"]]
    lifecycle = next(item["value"] for item in pattern.evidence if item["code"] == "flag_lifecycle")
    event = lifecycle["events"][-1]
    assert event["reason"] == "close_below_dynamic_structure_exit"
    assert event["date"] == trade["structure_exit_signal_date"]
    assert event["threshold"] == pytest.approx(trade["structure_exit_signal_price"])
    assert event["dynamic_structure_exit_price"] == pytest.approx(
        trade["structure_exit_signal_dynamic_price"]
    )
    assert event["structure_exit_floor"] == pytest.approx(11.9 * 0.85)
    assert trade["structure_exit_signal_floor"] == pytest.approx(trade["entry_price"] * 0.92)
    assert event["threshold_basis"] == trade["structure_exit_signal_threshold_basis"] == "dynamic"
    assert event["threshold"] == pytest.approx(
        max(event["dynamic_structure_exit_price"], event["structure_exit_floor"])
    )
    assert trade["structure_exit_signal_price"] == pytest.approx(
        max(trade["structure_exit_signal_dynamic_price"], trade["structure_exit_signal_floor"])
    )


def test_entry_day_target_touch_precedes_target_order_activation():
    from caisen.pattern_engine.session import recognize_daily_history
    from caisen.research_config import recognition_experiment, resolve_named_experiment
    from tests.flag_bars import _make_bull_flag_v2_bars

    frame = _make_bull_flag_v2_bars(osc_scale=2.3, clear_hi0_offset=None)
    frame.loc[36, ["high", "close"]] = [12.2, 12.1]
    frame.loc[37, ["open", "high", "low", "close"]] = [11.9, 14.0, 11.1, 11.1]
    frame.loc[38, ["open", "high", "low", "close"]] = [11.3, 11.4, 11.1, 11.3]
    with recognition_experiment(resolve_named_experiment("unified_bull_flag_dynamic_exit")):
        result = recognize_daily_history(frame, "000001", "stock", scan_pattern_types={"bull_flag"})
    [signal] = result["signals"]
    [trade] = simulate_fixed_trades(frame, [signal])["trades"]
    assert trade["exit_reason"] == "structure_exit"
    [pattern] = [p for p in result["patterns"] if p.pattern_id == signal["primary_pattern_id"]]
    lifecycle = next(item["value"] for item in pattern.evidence if item["code"] == "flag_lifecycle")
    assert lifecycle["events"][-1]["reason"] == "close_below_dynamic_structure_exit"
    assert lifecycle["events"][-1]["date"] == trade["entry_date"] == "2025-02-24"
    assert trade["exit_date"] == "2025-02-25"


@pytest.mark.parametrize(("high", "low", "expected_exit"), [
    (14.0, 11.05, "take_profit"),
    (11.8, 10.9, "stop_loss"),
])
def test_live_intraday_orders_take_priority_over_dynamic_close(high, low, expected_exit):
    from caisen.pattern_engine.session import recognize_daily_history
    from caisen.research_config import recognition_experiment, resolve_named_experiment
    from tests.flag_bars import _make_bull_flag_v2_bars

    frame = _make_bull_flag_v2_bars(osc_scale=2.3, clear_hi0_offset=None)
    frame.loc[36, ["high", "close"]] = [12.2, 12.1]
    frame.loc[37, ["open", "high", "low", "close"]] = [11.9, 11.9, 11.5, 11.7]
    frame.loc[38, ["open", "high", "low", "close"]] = [11.7, high, low, 11.1]
    with recognition_experiment(resolve_named_experiment("unified_bull_flag_dynamic_exit")):
        result = recognize_daily_history(frame, "000001", "stock", scan_pattern_types={"bull_flag"})
    [signal] = result["signals"]
    replay = simulate_fixed_trades(frame, [signal])
    [trade] = replay["trades"]
    assert trade["exit_reason"] == expected_exit
    assert trade["exit_date"] == "2025-02-25"
    assert "structure_exit_signal_date" not in trade
    assert replay["daily_equity"][-1]["shares"] == 0
