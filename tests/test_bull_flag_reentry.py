from copy import deepcopy

import pandas as pd
import pytest

from caisen.backtest import simulate_fixed_trades
from test_fixed_backtest import _signal_with_pattern


@pytest.mark.parametrize(("first_exit_high", "fill_count", "blocked_reason"), [
    (10.0, 3, "flag_reentry_limit"),
    (20.0, 1, "flag_reentry_prior_exit_not_stop"),
])
def test_same_pole_reentry_requires_a_stop_fill_and_caps_completed_entries(
        first_exit_high, fill_count, blocked_reason):
    dates = pd.bdate_range("2025-01-01", periods=17).strftime("%Y-%m-%d").tolist()
    frame = pd.DataFrame({
        "date": dates, "open": 10.0, "high": 10.0, "low": 9.8,
        "close": 10.0, "volume": 1000,
    })
    frame.loc[[2, 6, 10, 14], "low"] = 9.0
    if first_exit_high == 20.0:
        frame.loc[2, "low"] = 9.8
    frame.loc[2, "high"] = first_exit_high
    pattern = {
        "pattern_type": "bull_flag", "direction": "bullish",
        "key_points": {"pivot_1": 7.0, "pullback_low": 10.0},
        "evidence": [
            {"code": "flag_breakout", "value": {"target": 15.0, "prior_high": 12.0}},
            {"code": "flag_geometry", "value": {"version": "unified_v1"}},
        ],
    }
    signals = []
    for known, confirm in [(0, 0), (1, 2), (2, 3), (6, 7), (10, 11)]:
        snapshot = deepcopy(pattern)
        snapshot.update(pattern_id=f"attempt-{confirm}", confirmed_at=confirm)
        snapshot["evidence"].append({"code": "flag_reentry", "value": {
            "pole_id": "same-pole", "rail_known_at": dates[known],
            "boundary_version_id": f"rail-{known}", "attempt_id": f"attempt-{confirm}",
        }})
        signals.append(_signal_with_pattern(snapshot, dates[confirm], dates[confirm + 1]))

    replay = simulate_fixed_trades(frame, signals)
    assert len(replay["trades"]) == fill_count
    assert [trade.get("flag_reentry_number") for trade in replay["trades"]] == list(range(fill_count))
    assert blocked_reason in {item["reason"] for item in replay["rejections"]}
    if fill_count == 3:
        assert [trade["entry_date"] for trade in replay["trades"]] == [dates[i] for i in (1, 4, 8)]
        assert "flag_reentry_rail_predates_exit" in {item["reason"] for item in replay["rejections"]}


def test_losing_000926_position_rearms_at_its_actual_exit_close():
    from pathlib import Path

    from caisen.pattern_engine.session import recognize_daily_history
    from caisen.backtest import simulate_flag_reentry_history
    from caisen.paired_replay import compact_pattern_history
    from caisen.research_config import recognition_experiment, resolve_named_experiment

    fixture = Path(__file__).parent / "fixtures" / "bull_flag_reentry_000926.json"
    frame = pd.read_json(fixture, orient="split")
    config = resolve_named_experiment("unified_bull_flag_stop_reentry")
    with recognition_experiment(config):
        scan = recognize_daily_history(frame, "000926", "stock", scan_pattern_types={"bull_flag"})
    replay = simulate_flag_reentry_history(frame, "000926", "stock", recognition_config=config,
                                           include_pattern_history=True)
    prefix = simulate_flag_reentry_history(frame[frame.date <= "2025-09-12"], "000926", "stock",
                                           recognition_config=config, include_pattern_history=True)

    first, second = replay["trades"]
    assert prefix["signals"][0]["pattern"] == replay["signals"][0]["pattern"]
    assert prefix["signals"][1]["pattern"] == replay["signals"][1]["pattern"]
    assert scan["signals"][0]["pattern"] == replay["signals"][0]["pattern"]
    assert first["entry_date"] == "2025-08-25"
    assert first["exit_reason"] == "stop_loss"
    assert first["exit_date"] == "2025-08-28"
    assert first["exit_price"] == pytest.approx(2.8336)
    assert second["entry_date"] == "2025-09-09"
    assert second["entry_price"] == pytest.approx(3.16)
    assert second["stop_price"] == pytest.approx(2.9072)
    assert second["flag_reentry_number"] == 1
    assert first["flag_pole_id"] == second["flag_pole_id"]
    assert first["flag_boundary_version_id"] != second["flag_boundary_version_id"]

    history = {pattern.confirmation_date: pattern for pattern in replay["patterns"]}
    first_events, second_events = (
        next(item["value"]["events"] for item in history[day].evidence if item["code"] == "flag_lifecycle")
        for day in ("2025-08-22", "2025-09-08")
    )
    assert ("2025-08-28", "rail_refitted") in {(event["date"], event["kind"]) for event in second_events}
    assert not any(event["date"] < first["exit_date"] for event in second_events)
    assert sum(event["kind"] == "confirmed" for event in first_events) == 1
    waiting = next(event for event in second_events if event["kind"] == "attempt_started")
    cancelled = next(event for event in second_events if event["kind"] == "attempt_cancelled")
    confirmed = next(event for event in second_events if event["kind"] == "confirmed")
    assert waiting["date"] == "2025-08-29"
    assert cancelled["date"] == "2025-09-01"
    assert confirmed["date"] == "2025-09-08"
    assert waiting["attempt_id"] == cancelled["attempt_id"]
    assert confirmed["attempt_id"] == second["flag_attempt_id"]
    assert confirmed["attempt_id"] != cancelled["attempt_id"]
    assert not any(
        event["kind"] == "pole_terminated"
        and event["reason"] in {
            "flag_max_duration", "flag_max_retracement",
            "flag_lower_rail_breakdown", "flag_rails_intersected",
        }
        for event in second_events
    )
    for trade, events in ((first, first_events), (second, second_events)):
        observed_fills = [event for event in events if event["kind"].startswith("broker_")]
        archived = compact_pattern_history(history[trade["signal_date"]])
        assert [event for event in archived["evidence"][0]["value"]["events"]
                if event["kind"].startswith("broker_")] == observed_fills
        entry_fill, exit_fill = observed_fills
        assert (entry_fill["kind"], entry_fill["date"], entry_fill["price"]) == (
            "broker_entry_filled", trade["entry_date"], trade["entry_price"])
        assert (exit_fill["kind"], exit_fill["date"], exit_fill["price"], exit_fill["reason"]) == (
            "broker_exit_filled", trade["exit_date"], trade["exit_price"], trade["exit_reason"])
        assert all(event["attempt_id"] == trade["flag_attempt_id"] for event in observed_fills)
        assert all(event["pole_id"] == trade["flag_pole_id"] for event in observed_fills)
        assert history[trade["signal_date"]].last_observed_date >= trade["exit_date"]
        lifecycle = next(item["value"] for item in history[trade["signal_date"]].evidence
                         if item["code"] == "flag_lifecycle")
        assert lifecycle["position_state"] == "closed"
    final_trade = prefix["trades"][-1]
    final_pattern = next(pattern for pattern in prefix["patterns"]
                         if pattern.confirmation_date == final_trade["signal_date"])
    final_events = next(item["value"]["events"] for item in final_pattern.evidence
                        if item["code"] == "flag_lifecycle")
    final_fill = final_events[-1]
    assert (final_fill["kind"], final_fill["date"], final_fill["reason"], final_fill["price"]) == (
        "broker_exit_filled", "2025-09-12", "end_of_period", final_trade["exit_price"])


def test_unfilled_flag_signal_does_not_spend_the_initial_trade():
    dates = pd.bdate_range("2025-01-01", periods=7).strftime("%Y-%m-%d").tolist()
    frame = pd.DataFrame({
        "date": dates, "open": 10.0, "high": 10.2, "low": 9.8,
        "close": 10.0, "volume": 1000,
    })
    frame.loc[5, "low"] = 9.0
    pattern = {
        "pattern_type": "bull_flag", "direction": "bullish",
        "key_points": {"pivot_1": 7.0, "pullback_low": 10.0},
        "evidence": [{"code": "flag_breakout", "value": {"prior_high": 12.0}}],
    }
    signals = []
    for index in (1, 3):
        snapshot = deepcopy(pattern)
        snapshot.update(pattern_id=f"attempt-{index}", confirmed_at=index)
        snapshot["evidence"].append({"code": "flag_reentry", "value": {
            "pole_id": "same-pole", "rail_known_at": dates[index - 1],
            "boundary_version_id": f"rail-{index}", "attempt_id": f"attempt-{index}",
        }})
        signals.append(_signal_with_pattern(snapshot, dates[index], dates[index + 1]))
    signals[0]["lot_size"] = 100000
    replay = simulate_fixed_trades(frame, signals)
    trade, = replay["trades"]
    assert trade["entry_date"] == dates[4]
    assert trade["flag_reentry_number"] == 0
    assert replay["rejections"][0]["reason"] == "insufficient_cash"
