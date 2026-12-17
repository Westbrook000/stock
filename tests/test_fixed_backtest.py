import json

import pandas as pd
from types import SimpleNamespace
from caisen.pattern_engine import patterns as patterns_module
from caisen import backtest as fixed_backtest_module

from caisen.backtest import (
    STRATEGY_VERSION_V1,
    STRATEGY_VERSION,
    calculate_metrics,
    simulate_fixed_trades,
)


def bars(rows):
    return pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])


def _signal_with_pattern(pattern, signal_date="2024-01-01", entry_date="2024-01-02"):
    return {"signal_date": signal_date, "entry_date": entry_date,
            "pattern_ids": [pattern["pattern_id"]],
            "pattern_types": [pattern["pattern_type"]],
            "pattern_tags": [{"pattern_id": pattern["pattern_id"],
                              "pattern_type": pattern["pattern_type"]}],
            "pattern": pattern, "patterns": [pattern]}


def _signal_with_target(pattern_id="p1", target=12.2, signal_date="2024-01-01", entry_date="2024-01-02"):
    pattern = {"pattern_id": pattern_id, "pattern_type": "triangle_bottom", "direction": "bullish",
               "confirmed_at": 0,
               "evidence": [{"code": "targets", "value": {"prices": [target], "available": True}}]}
    return _signal_with_pattern(pattern, signal_date, entry_date)


def test_measured_target_uses_the_exact_signal_pattern_geometry():
    frame = bars([
        ("2024-01-01", 10, 10, 10, 10, 1000),
        ("2024-01-02", 10, 10.2, 9.9, 10, 1000),
        ("2024-01-03", 13.5, 14, 13, 13.8, 1000),
    ])
    pattern = {"pattern_id": "p1", "pattern_type": "triangle_bottom", "direction": "bullish",
               "confirmed_at": 0, "key_points": {},
               "evidence": [{"code": "targets", "value": {"prices": [13.5], "available": True}}]}
    result = simulate_fixed_trades(frame, [_signal_with_pattern(pattern)])
    trade = result["trades"][0]
    assert trade["exit_reason"] == "take_profit"
    assert trade["target_price"] == 13.5
    assert trade["target_fraction"] is None
    assert trade["measured_target_source_pattern_id"] == "p1"


def test_locked_flag_target_unlocks_only_after_first_wave_high_close():
    frame = bars([
        ("2024-01-01", 14, 14.5, 13.8, 14, 1000),
        ("2024-01-02", 14, 14.2, 13.7, 14, 1000),
        ("2024-01-03", 14, 16.2, 13.9, 16, 1000),
        ("2024-01-04", 16, 17.2, 15.8, 17, 1000),
    ])
    pattern = {"pattern_id": "flag-1", "pattern_type": "bull_flag", "direction": "bullish",
               "confirmed_at": 0,
               "key_points": {"pivot_1": 10, "pivot_2": 15, "pivot_5": 12,
                              "pivot_1_kind": "low", "pivot_2_kind": "high",
                              "pivot_5_kind": "low"},
               "evidence": [{"code": "flag_breakout", "value": {
                   "date": "2024-01-01", "prior_high": 15, "impulse_size": 5,
                   "measured_target_locked": True, "target": None}}]}
    result = simulate_fixed_trades(frame, [_signal_with_pattern(pattern)])
    trade = result["trades"][0]
    assert trade["measured_target_status"] == "active"
    assert trade["measured_target_price"] == 17
    assert trade["measured_target_unlocked_date"] == "2024-01-03"
    assert trade["exit_date"] == "2024-01-04"
    assert trade["exit_reason"] == "take_profit"


def test_future_bars_do_not_unlock_a_flag_at_the_signal_close():
    frame = bars([
        ("2024-01-01", 14, 14.5, 13.8, 14, 1000),
        ("2024-01-02", 14, 16.2, 13.7, 16, 1000),
    ])
    pattern = {"pattern_id": "flag-1", "pattern_type": "bull_flag", "direction": "bullish",
               "confirmed_at": 0,
               "key_points": {"pivot_1": 10, "pivot_2": 15, "pivot_5": 12,
                              "pivot_1_kind": "low", "pivot_2_kind": "high",
                              "pivot_5_kind": "low"},
               "evidence": [{"code": "flag_breakout", "value": {
                   "date": "2024-01-01", "prior_high": 15, "impulse_size": 5,
                   "measured_target_locked": True, "target": None}}]}
    signal = _signal_with_pattern(pattern)
    selection = fixed_backtest_module._select_measured_target(
        signal, 14, frame, {"2024-01-01": 0, "2024-01-02": 1})
    assert selection["status"] == "pending_prior_high"


def test_overshot_flag_target_exits_at_next_open_but_keeps_gap_stop_priority():
    pattern = {"pattern_id": "flag-1", "pattern_type": "bull_flag", "direction": "bullish",
               "confirmed_at": 0,
               "key_points": {"pivot_1": 10, "pivot_2": 15, "pivot_5": 12,
                              "pivot_1_kind": "low", "pivot_2_kind": "high",
                              "pivot_5_kind": "low"},
               "evidence": [{"code": "flag_breakout", "value": {
                   "date": "2024-01-01", "prior_high": 15, "impulse_size": 5,
                   "measured_target_locked": True, "target": None}}]}
    signal = _signal_with_pattern(pattern)
    prefix = [
        ("2024-01-01", 14, 14.5, 13.8, 14, 1000),
        ("2024-01-02", 14, 14.2, 13.7, 14, 1000),
        ("2024-01-03", 16, 18.2, 15.8, 18, 1000),
    ]
    for opening, expected_reason, expected_price in (
            (16.5, "measured_target_already_passed", 16.5),
            (12, "stop_loss", 12)):
        frame = bars(prefix + [("2024-01-04", opening, 17, 11.5, opening, 1000)])
        result = simulate_fixed_trades(frame, [signal])
        trade = result["trades"][0]
        assert trade["measured_target_unlocked_date"] == "2024-01-03"
        assert trade["exit_reason"] == expected_reason
        assert trade["exit_price"] == expected_price


def test_signal_without_a_recoverable_measured_target_is_rejected():
    frame = bars([
        ("2024-01-01", 10, 10, 10, 10, 1000),
        ("2024-01-02", 10, 10.2, 9.9, 10, 1000),
        ("2024-01-03", 10, 10.2, 9.9, 10, 1000),
    ])
    pattern = {"pattern_id": "p1", "pattern_type": "triangle_bottom", "direction": "bullish",
               "confirmed_at": 0, "key_points": {}, "evidence": []}
    result = simulate_fixed_trades(frame, [_signal_with_pattern(pattern)])
    assert result["trades"] == []
    assert result["rejections"][0]["reason"] == "missing_measured_target"


def test_primary_signal_target_is_not_borrowed_from_a_sibling_shape():
    frame = bars([
        ("2024-01-01", 10, 10, 10, 10, 1000),
        ("2024-01-02", 10, 10.2, 9.9, 10, 1000),
        ("2024-01-03", 10, 10.2, 9.9, 10, 1000),
    ])
    primary = {"pattern_id": "primary", "pattern_type": "triangle_bottom", "direction": "bullish",
               "confirmed_at": 0, "key_points": {}, "evidence": []}
    sibling = {"pattern_id": "sibling", "pattern_type": "pure_neckline_bottom",
               "direction": "bullish", "confirmed_at": 0,
               "evidence": [{"code": "targets", "value": {"prices": [15], "available": True}}]}
    signal = {**_signal_with_pattern(primary), "pattern_ids": ["primary", "sibling"],
              "patterns": [primary, sibling]}
    result = simulate_fixed_trades(frame, [signal])
    assert [trade["pattern_ids"] for trade in result["trades"]] == [["sibling"]]
    assert result["trades"][0]["target_price"] == 15
    assert result["rejections"][0]["pattern_ids"] == ["primary"]
    assert result["rejections"][0]["reason"] == "missing_measured_target"


def test_main_target_reconstruction_is_identical_for_full_and_sliced_bars():
    frame = bars([
        ("2024-01-01", 12, 12.5, 11.5, 12, 1000),
        ("2024-01-02", 12, 13, 12, 12.5, 1000),
        ("2024-01-03", 14, 14.5, 13.5, 14, 1000),
        ("2024-01-04", 14, 14.5, 13.8, 14, 1000),
        ("2024-01-05", 16, 16.7, 15.8, 16.5, 1000),
    ])
    pattern = {"pattern_id": "w-main", "pattern_type": "pure_neckline_bottom", "direction": "bullish",
               "confirmed_at": 2, "key_points": {
                   "pivot_1": 10, "pivot_1_kind": "low", "pivot_1_index": 0,
                   "pivot_2": 11, "pivot_2_kind": "low", "pivot_2_index": 2,
                   "base_low": 10.5,
               }, "neckline": {"slope": 0, "intercept": 13},
               "evidence": [{"code": "neckline_breakout", "value": {
                   "date": "2024-01-03", "index": 2, "close": 14,
                   "frozen_neckline": 13}},
                   {"code": "targets", "value": {"prices": [], "available": False}}]}
    signal = _signal_with_pattern(pattern, "2024-01-03", "2024-01-04")
    full = simulate_fixed_trades(frame, [signal])
    sliced = simulate_fixed_trades(frame.iloc[1:].reset_index(drop=True), [signal])
    assert full["trades"][0]["measured_target_price"] == 16.5
    assert sliced["trades"][0]["measured_target_price"] == 16.5
    assert full["trades"][0]["exit_reason"] == sliced["trades"][0]["exit_reason"] == "take_profit"


def test_fixed_stop_precedes_same_day_target_and_gap_stop_uses_open():
    frame = bars([
        ("2024-01-01", 10, 10, 10, 10, 1000),
        ("2024-01-02", 10, 10.1, 9.9, 10, 1000),
        ("2024-01-03", 8.8, 12.2, 8.7, 11, 1000),
    ])
    result = simulate_fixed_trades(frame, [_signal_with_target()])
    trade = result["trades"][0]
    assert trade["entry_price"] == 10
    assert trade["exit_date"] == "2024-01-03"
    assert trade["exit_price"] == 8.8
    assert trade["exit_reason"] == "stop_loss"
    assert result["engine"] == "backtrader_broker"
    assert [event["role"] for event in result["order_events"][:2]] == ["entry", "stop_loss"]
    assert result["order_events"][2]["role"] == "take_profit"
    assert result["order_events"][2]["status"] == "canceled"
    assert all(event.get("commission", 0) == 0 for event in result["order_events"])
    metrics = calculate_metrics(result["trades"], 100000, 88000, result["daily_equity"])
    assert metrics["exit_reason_counts"] == {"stop_loss": 1}
    assert metrics["average_holding_sessions"] == 1


def test_last_position_is_closed_by_backtrader_at_final_close():
    frame = bars([
        ("2024-01-01", 10, 10, 10, 10, 1000),
        ("2024-01-02", 10, 10.1, 9.9, 10, 1000),
        ("2024-01-03", 11, 11.5, 10, 11.25, 1000),
    ])
    result = simulate_fixed_trades(frame, [_signal_with_target()])
    assert result["trades"][0]["exit_reason"] == "end_of_period"
    assert result["trades"][0]["exit_price"] == 11.25
    assert result["order_events"][-1]["role"] == "end_of_period"
    assert result["ending_equity"] == 112500


def test_same_day_stop_and_target_touch_fills_stop_first_at_stop_price():
    frame = bars([
        ("2024-01-01", 10, 10, 10, 10, 1000),
        ("2024-01-02", 10, 10.1, 9.9, 10, 1000),
        ("2024-01-03", 10, 12.2, 8.7, 11, 1000),
    ])
    result = simulate_fixed_trades(frame, [_signal_with_target(target=12.2)])
    trade = result["trades"][0]
    assert trade["exit_reason"] == "stop_loss"
    assert abs(trade["exit_price"] - 9.2) < 1e-9
    assert next(event for event in result["order_events"] if event["status"] == "completed" and
                event["role"] != "entry")["role"] == "stop_loss"


def test_exit_children_do_not_trigger_on_entry_day():
    frame = bars([
        ("2024-01-01", 10, 10, 10, 10, 1000),
        ("2024-01-02", 10, 12.2, 8.7, 10, 1000),
        ("2024-01-03", 10, 11, 9.5, 10.5, 1000),
        ("2024-01-04", 10.5, 10.7, 10.2, 10.5, 1000),
    ])
    result = simulate_fixed_trades(frame, [_signal_with_target(target=12.2)])
    assert result["trades"][0]["entry_date"] == "2024-01-02"
    assert result["trades"][0]["exit_date"] == "2024-01-04"
    assert result["trades"][0]["exit_reason"] == "end_of_period"
    assert [event["date"] for event in result["order_events"] if event["status"] == "completed"] == [
        "2024-01-02", "2024-01-04"]


def test_entry_on_last_bar_is_rejected_to_preserve_t_plus_one_exit_rule():
    frame = bars([
        ("2024-01-01", 10, 10, 10, 10, 1000),
        ("2024-01-02", 10, 10.1, 9.9, 10, 1000),
    ])
    result = simulate_fixed_trades(frame, [_signal_with_target()])
    assert result["trades"] == []
    assert result["rejections"][0]["reason"] == "no_next_t1_session"


def test_no_trade_and_no_loss_metrics_are_valid_nulls():
    empty = calculate_metrics([], 100000, 100000, [])
    assert empty["trade_count"] == 0
    assert empty["win_rate"] is None
    assert empty["profit_factor"] is None
    assert empty["average_pnl"] is None

    profit_only = calculate_metrics([{"pnl": 100, "holding_days": 2,
                                      "entry_date": "2024-01-01", "exit_date": "2024-01-03"}],
                                    100000, 100100, [])
    assert profit_only["profit_factor"] is None


def test_strategy_version_is_explicit():
    assert STRATEGY_VERSION == "daily_four_patterns_measured_target_v2"
    assert fixed_backtest_module.SUPPORTED_STRATEGY_VERSIONS == {STRATEGY_VERSION}


def test_eligible_main_patterns_require_signal_eligibility_and_same_day_breakout():
    def event(pattern_id, *, selected=True, eligible=True,
              confirmation_date="2024-02-01", breakout_date="2024-02-01"):
        return SimpleNamespace(
            pattern_id=pattern_id,
            pattern_type="triangle_bottom",
            direction="bullish",
            state="confirmed",
            confirmation_date=confirmation_date,
            evidence=[
                {"code": "main_structure", "value": {
                    "role": "main",
                    "signal_eligible": eligible,
                    "family": "triangle_bottom",
                }},
                {"code": "main_selection", "value": {
                    "selected": selected,
                    "primary_pattern_id": "main-1",
                }},
                {"code": "neckline_breakout", "value": {"date": breakout_date}},
            ],
        )

    selected_parent = event("main-1")
    co_confirmed = event("main-2", selected=False)
    weak_crossing = event("weak-1", eligible=False, confirmation_date=None, breakout_date=None)
    stale_breakout = event("stale-1", breakout_date="2024-01-31")

    result = fixed_backtest_module._eligible_main_patterns(
        [selected_parent, co_confirmed, weak_crossing, stale_breakout], "2024-02-01")

    assert [pattern.pattern_id for pattern in result] == ["main-1", "main-2"]


def test_new_strategy_never_calls_legacy_detector_for_bull_flag_fallback(monkeypatch):
    from caisen.pattern_engine import session as daily_incremental
    frame = bars([("2024-01-01",10,10,10,10,1000)])
    monkeypatch.setattr(patterns_module,"detect_patterns",lambda *a,**k: (_ for _ in ()).throw(AssertionError("legacy")))
    monkeypatch.setattr(daily_incremental,"generate_daily_signals",lambda *a,**k: [])
    assert fixed_backtest_module._prefix_signals(frame,"1d","AAA","stock") == []


def test_retired_v1_cannot_be_replayed():
    import pytest
    with pytest.raises(ValueError,match="unsupported"):
        fixed_backtest_module._prefix_signals(pd.DataFrame(),"1d","AAA","stock",strategy_version=STRATEGY_VERSION_V1)


def test_v1_159136_archived_reports_remain_readable_after_retirement():
    from pathlib import Path

    fixtures = Path(__file__).resolve().parent / "fixtures" / "fixed_backtest_archives"
    archive_paths = [
        fixtures / "fixed-backtest-20261029T050519Z-a1f404.json",
        fixtures / "fixed-backtest-20261029T054651Z-b46fad.json",
    ]
    archives = [json.loads(path.read_text(encoding="utf-8")) for path in archive_paths]
    archived = [next(row for row in report["results"]
                     if row["code"] == "159136" and row["timeframe"] == "1d")
                for report in archives]
    fields = ("signals", "orders", "trades", "ending_equity")
    def normalized_order_events(events):
        # Backtrader assigns process-global refs; execution fields are stable,
        # but the numeric ref depends on what else ran in this Python process.
        return [{key: value for key, value in event.items() if key != "order_ref"}
                for event in events]

    for field in fields:
        source_key = "order_events" if field == "orders" else field
        if field == "orders":
            assert normalized_order_events(archived[0][source_key]) == normalized_order_events(archived[1][source_key])
        else:
            assert archived[0][source_key] == archived[1][source_key]



def test_residual_execution_suppression_does_not_block_independent_trade():
    frame = bars([
        ("2024-01-01", 10, 10, 10, 10, 1000),
        ("2024-01-02", 10, 10.2, 9.9, 10, 1000),
        ("2024-01-03", 13.5, 14, 13, 13.8, 1000),
    ])
    pattern = {"pattern_id": "child", "pattern_type": "pure_neckline_bottom", "direction": "bullish",
               "confirmed_at": 0,
               "evidence": [
                   {"code": "targets", "value": {"prices": [13.5], "available": True}},
                   {"code": "execution_suppression", "value": {
                       "suppressed": True, "reason": "nested_in_main_bottom", "parent_id": "main-1"}},
               ]}
    result = simulate_fixed_trades(frame, [_signal_with_pattern(pattern)])
    assert result["trades"][0]["pattern_ids"] == ["child"]
    assert result["trades"][0]["exit_reason"] == "take_profit"


def test_incremental_signal_reaches_backtrader_only_at_next_open(monkeypatch):
    from caisen.pattern_engine import session as daily_incremental
    frame=bars([("2024-02-05",10,10,10,10,1000),
                ("2024-02-06",10.2,10.3,10.1,10.2,1000),
                ("2024-02-07",10.3,10.4,10.2,10.3,1000)])
    source=[{**_signal_with_target("main", target=12.0, signal_date="2024-02-05", entry_date="2024-02-06"),
             "pattern_tags":[dict(pattern_id="main",neckline_selection=dict(selected_candidate_id="neck-1"))]}]
    monkeypatch.setattr(daily_incremental,"generate_daily_signals",lambda *a,**k: source)
    signals=fixed_backtest_module._prefix_signals(frame,"1d","AAA","stock")
    result=simulate_fixed_trades(frame,signals)
    assert signals[0]["pattern_tags"][0]["neckline_selection"]["selected_candidate_id"]=="neck-1"
    assert result["trades"][0]["signal_date"]=="2024-02-05"
    assert result["trades"][0]["entry_date"]=="2024-02-06"
    assert result["trades"][0]["entry_price"]==10.2


def test_weekly_backtest_is_rejected_before_recognition():
    import pytest
    with pytest.raises(ValueError,match="daily"):
        fixed_backtest_module._prefix_signals(pd.DataFrame(),"1w","AAA","stock")


def test_trade_start_restricts_evaluation_curve_but_retains_full_data_start():
    dates = pd.date_range("2024-01-01", periods=50, freq="D")
    frame = pd.DataFrame({"date": dates, "open": 10.0, "high": 10.2,
                          "low": 9.8, "close": 10.0, "volume": 1000})
    start = dates[30]
    result = __import__("caisen.backtest", fromlist=["run_fixed_backtest"]).run_fixed_backtest(
        frame, "AAA", "stock", "1d", trade_start=start)
    assert result["data_start"] == "2024-01-01"
    assert result["trade_start"] == "2024-01-31"
    assert result["evaluation_start"] == "2024-01-31"
    assert result["daily_equity"][0]["date"] == "2024-01-31"
    assert result["metrics"]["annualization_period_years"] < 20 / 365.25


def _flag_688282_pattern():
    return {
        "pattern_id": "688282:bull_flag:test",
        "pattern_type": "bull_flag",
        "direction": "bullish",
        "confirmed_at": 0,
        "key_points": {
            "pivot_1": 40.16, "pivot_1_kind": "low",
            "pivot_2": 51.46, "pivot_2_kind": "high",
            "pivot_5": 45.96, "pivot_5_kind": "low",
        },
        "evidence": [{
            "code": "flag_breakout",
            "value": {
                "date": "2023-04-20",
                "prior_high": 51.46,
                "impulse_size": 11.30,
                "measured_target_locked": True,
                "target": None,
            },
        }],
    }


def test_overshot_flag_target_on_entry_day_cancels_stop_and_never_shorts_later():
    frame = bars([
        ("2023-04-20", 49.00, 51.00, 48.50, 50.59, 1000),
        ("2023-04-21", 50.84, 58.20, 50.50, 58.00, 1000),
        ("2023-04-24", 57.42, 57.80, 56.50, 57.00, 1000),
        ("2023-07-20", 46.00, 46.50, 44.00, 45.00, 1000),
        ("2026-11-27", 39.65, 40.00, 39.20, 39.65, 1000),
    ])
    signal = _signal_with_pattern(_flag_688282_pattern(), signal_date="2023-04-20", entry_date="2023-04-21")
    result = simulate_fixed_trades(frame, [signal])

    assert len(result["trades"]) == 1
    assert result["trades"][0]["exit_reason"] == "measured_target_already_passed"
    assert result["trades"][0]["exit_date"] == "2023-04-24"
    assert result["accounting_checks"]["realized_pnl_matches_ending_equity"] is True
    assert result["accounting_checks"]["cash_plus_position_equals_equity"] is True
    completed_roles = [e["role"] for e in result["order_events"] if e.get("status") == "completed"]
    assert completed_roles == ["entry", "measured_target_already_passed"]
    assert all(point["shares"] == 0 for point in result["daily_equity"][2:])


def test_overshot_flag_target_on_later_bar_also_cancels_stop_cleanly():
    frame = bars([
        ("2023-04-20", 49.00, 51.00, 48.50, 50.59, 1000),
        ("2023-04-21", 50.84, 51.30, 50.10, 51.00, 1000),
        ("2023-04-24", 51.10, 58.20, 51.00, 58.00, 1000),
        ("2023-04-25", 57.50, 58.00, 56.80, 57.20, 1000),
        ("2023-07-20", 46.00, 46.50, 44.00, 45.00, 1000),
        ("2026-11-27", 39.65, 40.00, 39.20, 39.65, 1000),
    ])
    signal = _signal_with_pattern(_flag_688282_pattern(), signal_date="2023-04-20", entry_date="2023-04-21")
    result = simulate_fixed_trades(frame, [signal])

    assert len(result["trades"]) == 1
    assert result["trades"][0]["exit_reason"] == "measured_target_already_passed"
    assert result["trades"][0]["exit_date"] == "2023-04-25"
    assert result["accounting_checks"]["realized_pnl_matches_ending_equity"] is True
    assert result["accounting_checks"]["cash_plus_position_equals_equity"] is True
    completed_roles = [e["role"] for e in result["order_events"] if e.get("status") == "completed"]
    assert completed_roles == ["entry", "measured_target_already_passed"]
    assert all(point["shares"] == 0 for point in result["daily_equity"][3:])
