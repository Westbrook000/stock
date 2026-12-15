"""Ticket 06 parity spike: BacktraderExecutionAdapter vs BacktestingPyExecutionAdapter."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest

from caisen.backtest import (
    BacktestingPyExecutionAdapter,
    BacktraderExecutionAdapter,
    simulate_flag_reentry,
    simulate_independent_trades,
)
from caisen.research_config import (
    MARKET_RECOGNITION_EXPERIMENT,
    recognition_experiment,
    resolve_named_experiment,
)


def _bars(rows):
    return pd.DataFrame(rows, columns=pd.Index(["date", "open", "high", "low", "close", "volume"]))


def _signal_with_pattern(pattern, signal_date="2024-01-01", entry_date="2024-01-02"):
    return {
        "signal_date": signal_date,
        "entry_date": entry_date,
        "pattern_ids": [pattern["pattern_id"]],
        "pattern_types": [pattern["pattern_type"]],
        "pattern_tags": [{"pattern_id": pattern["pattern_id"], "pattern_type": pattern["pattern_type"]}],
        "pattern": pattern,
        "patterns": [pattern],
    }


def _trade_summary(trade):
    return {
        "entry_date": trade["entry_date"],
        "exit_date": trade["exit_date"],
        "entry_price": round(float(trade["entry_price"]), 6),
        "exit_price": round(float(trade["exit_price"]), 6),
        "shares": int(trade["shares"]),
        "exit_reason": trade["exit_reason"],
        "holding_sessions": int(trade["holding_sessions"]),
        "same_bar_stop_target_touched": bool(trade["same_bar_stop_target_touched"]),
        "pnl": round(float(trade["pnl"]), 6),
    }


def test_parity_t1_open_no_gap_lot_rounding_and_t2_stop_activation():
    """When T+1 open == T close, both adapters match on T+1 lot rounding and T+2 stop activation."""
    # T+1 (2024-01-02) has low=9.0 (< 8% stop 9.2), which MUST NOT trigger on entry bar!
    # T+2 (2024-01-03) has low=9.0, which triggers 8% stop at 9.2.
    frame = _bars([
        ("2024-01-01", 10.0, 10.2, 9.8, 10.0, 1000),
        ("2024-01-02", 10.0, 10.3, 9.0, 10.1, 1000),
        ("2024-01-03", 10.1, 10.2, 9.0, 9.5, 1000),
    ])
    pattern = {
        "pattern_id": "p-t2",
        "pattern_type": "w_bottom",
        "direction": "bullish",
        "confirmed_at": 0,
        "evidence": [{"code": "targets", "value": {"prices": [13.0], "available": True}}],
    }
    sig = _signal_with_pattern(pattern)
    bt_res = simulate_independent_trades(frame, [sig], adapter=BacktraderExecutionAdapter())
    bpy_res = simulate_independent_trades(frame, [sig], adapter=BacktestingPyExecutionAdapter())

    assert _trade_summary(bt_res["trades"][0]) == _trade_summary(bpy_res["trades"][0])
    assert bt_res["trades"][0]["exit_date"] == "2024-01-03"
    assert bt_res["trades"][0]["exit_reason"] == "stop_loss"
    assert bt_res["trades"][0]["exit_price"] == pytest.approx(9.2)
    assert bt_res["trades"][0]["holding_sessions"] == 1
    assert bt_res["daily_equity"] == bpy_res["daily_equity"]


def test_divergence_t1_gap_open_lot_rounding_without_lookahead():
    """Irreconcilable causal gap: backtesting.py cannot size shares at T+1 open without lookahead."""
    # Signal bar T close = 10.0 (10,000 shares @ 10.0); T+1 open gaps up to 10.5 (9,500 shares @ 10.5).
    frame = _bars([
        ("2024-01-01", 10.0, 10.1, 9.9, 10.0, 1000),
        ("2024-01-02", 10.5, 10.8, 10.4, 10.6, 1000),
        ("2024-01-03", 10.6, 13.0, 10.5, 12.8, 1000),
    ])
    pattern = {
        "pattern_id": "p-gap-lot",
        "pattern_type": "w_bottom",
        "direction": "bullish",
        "confirmed_at": 0,
        "evidence": [{"code": "targets", "value": {"prices": [12.5], "available": True}}],
    }
    sig = _signal_with_pattern(pattern)
    bt_res = simulate_independent_trades(frame, [sig], adapter=BacktraderExecutionAdapter())
    bpy_res = simulate_independent_trades(frame, [sig], adapter=BacktestingPyExecutionAdapter())

    assert bt_res["trades"][0]["shares"] == 9500
    # backtesting.py sized at T close (10.0) -> 10,000 shares * 10.5 = 105,000 > 100,000 cash -> broker cancels!
    assert bpy_res["trades"] == []


def test_parity_gap_down_open_through_stop_price():
    """Both adapters fill gap-down through stop at next open price."""
    frame = _bars([
        ("2024-01-01", 10.0, 10.1, 9.9, 10.0, 1000),
        ("2024-01-02", 10.0, 10.2, 9.9, 10.1, 1000),
        ("2024-01-03", 8.5, 8.9, 8.4, 8.8, 1000),
    ])
    pattern = {
        "pattern_id": "p-gap-stop",
        "pattern_type": "w_bottom",
        "direction": "bullish",
        "confirmed_at": 0,
        "evidence": [{"code": "targets", "value": {"prices": [13.0], "available": True}}],
    }
    sig = _signal_with_pattern(pattern)
    bt_res = simulate_independent_trades(frame, [sig], adapter=BacktraderExecutionAdapter())
    bpy_res = simulate_independent_trades(frame, [sig], adapter=BacktestingPyExecutionAdapter())

    assert _trade_summary(bt_res["trades"][0]) == _trade_summary(bpy_res["trades"][0])
    assert bt_res["trades"][0]["exit_price"] == 8.5
    assert bt_res["trades"][0]["exit_reason"] == "stop_loss"


def test_parity_same_bar_stop_and_target_touched_prefers_stop():
    """When low <= stop and high >= target on the same bar, stop precedes target in both."""
    frame = _bars([
        ("2024-01-01", 10.0, 10.1, 9.9, 10.0, 1000),
        ("2024-01-02", 10.0, 10.1, 9.9, 10.0, 1000),
        ("2024-01-03", 10.0, 12.5, 9.0, 10.0, 1000),
    ])
    pattern = {
        "pattern_id": "p-both",
        "pattern_type": "w_bottom",
        "direction": "bullish",
        "confirmed_at": 0,
        "evidence": [{"code": "targets", "value": {"prices": [12.0], "available": True}}],
    }
    sig = _signal_with_pattern(pattern)
    bt_res = simulate_independent_trades(frame, [sig], adapter=BacktraderExecutionAdapter())
    bpy_res = simulate_independent_trades(frame, [sig], adapter=BacktestingPyExecutionAdapter())

    assert _trade_summary(bt_res["trades"][0]) == _trade_summary(bpy_res["trades"][0])
    assert bt_res["trades"][0]["exit_reason"] == "stop_loss"
    assert bt_res["trades"][0]["same_bar_stop_target_touched"] is True


def test_parity_pending_prior_high_unlock_and_overshot():
    """Both adapters match on pending_prior_high unlock and non-conflicting target_overshot."""
    pattern = {
        "pattern_id": "flag-1",
        "pattern_type": "bull_flag",
        "direction": "bullish",
        "confirmed_at": 0,
        "key_points": {"pivot_1": 10.0, "pivot_2": 15.0, "pivot_5": 12.0},
        "evidence": [{
            "code": "flag_breakout",
            "value": {"date": "2024-01-01", "prior_high": 15.0, "impulse_size": 5.0, "measured_target_locked": True},
        }],
    }
    sig = _signal_with_pattern(pattern)

    # Case 1: Normal unlock on 2024-01-03 (close=16 > 15), TP hit on 2024-01-04 at 17.
    frame_unlock = _bars([
        ("2024-01-01", 14.0, 14.5, 13.8, 14.0, 1000),
        ("2024-01-02", 14.0, 14.2, 13.7, 14.0, 1000),
        ("2024-01-03", 14.0, 16.2, 13.9, 16.0, 1000),
        ("2024-01-04", 16.0, 17.2, 15.8, 17.0, 1000),
    ])
    bt_u = simulate_independent_trades(frame_unlock, [sig], adapter=BacktraderExecutionAdapter())
    bpy_u = simulate_independent_trades(frame_unlock, [sig], adapter=BacktestingPyExecutionAdapter())
    assert _trade_summary(bt_u["trades"][0]) == _trade_summary(bpy_u["trades"][0])
    assert bt_u["trades"][0]["exit_reason"] == "take_profit"

    # Case 2: Overshot on 2024-01-03 (close=18 >= target 17), exits at 2024-01-04 open=16.5.
    frame_over = _bars([
        ("2024-01-01", 14.0, 14.5, 13.8, 14.0, 1000),
        ("2024-01-02", 14.0, 14.2, 13.7, 14.0, 1000),
        ("2024-01-03", 16.0, 18.2, 15.8, 18.0, 1000),
        ("2024-01-04", 16.5, 17.0, 16.2, 16.5, 1000),
    ])
    bt_o = simulate_independent_trades(frame_over, [sig], adapter=BacktraderExecutionAdapter())
    bpy_o = simulate_independent_trades(frame_over, [sig], adapter=BacktestingPyExecutionAdapter())
    assert _trade_summary(bt_o["trades"][0]) == _trade_summary(bpy_o["trades"][0])
    assert bt_o["trades"][0]["exit_reason"] == "measured_target_already_passed"


def test_parity_structure_exit_pending_vs_intraday_stop():
    """Both adapters exit at open=9.5 (structure_exit) when open > stop_price despite intraday low <= stop."""
    # On 2024-01-03 close=9.4 < structure_exit_price=9.5 -> structure_exit_pending=True.
    # On 2024-01-04 open=9.5 (> stop 9.2), intraday low=9.1 (<= stop 9.2).
    frame = _bars([
        ("2024-01-01", 10.0, 10.1, 9.9, 10.0, 1000),
        ("2024-01-02", 10.0, 10.1, 9.9, 10.0, 1000),
        ("2024-01-03", 10.0, 10.1, 9.3, 9.4, 1000),
        ("2024-01-04", 9.5, 9.6, 9.1, 9.3, 1000),
    ])
    pattern = {
        "pattern_id": "flag-struct",
        "pattern_type": "bull_flag",
        "direction": "bullish",
        "confirmed_at": 0,
        "key_points": {"pivot_1": 8.0, "pivot_2": 11.0, "pivot_5": 9.5},
        "evidence": [{
            "code": "flag_breakout",
            "value": {
                "date": "2024-01-01",
                "prior_high": 11.0,
                "impulse_size": 3.0,
                "measured_target_locked": True,
                "structure_exit_price": 9.5,
            },
        }],
    }
    sig = _signal_with_pattern(pattern)
    bt_res = simulate_independent_trades(frame, [sig], adapter=BacktraderExecutionAdapter())
    bpy_res = simulate_independent_trades(frame, [sig], adapter=BacktestingPyExecutionAdapter())

    assert _trade_summary(bt_res["trades"][0]) == _trade_summary(bpy_res["trades"][0])
    assert bt_res["trades"][0]["exit_reason"] == "structure_exit"
    assert bt_res["trades"][0]["exit_price"] == pytest.approx(9.5)


def test_parity_end_of_period_close_liquidation():
    """With sentinel bar shim, both adapters liquidate end_of_period at last_date close."""
    frame = _bars([
        ("2024-01-01", 10.0, 10.1, 9.9, 10.0, 1000),
        ("2024-01-02", 10.0, 10.2, 9.9, 10.1, 1000),
        ("2024-01-03", 10.1, 10.5, 10.0, 10.4, 1000),
    ])
    pattern = {
        "pattern_id": "p-eop",
        "pattern_type": "w_bottom",
        "direction": "bullish",
        "confirmed_at": 0,
        "evidence": [{"code": "targets", "value": {"prices": [13.0], "available": True}}],
    }
    sig = _signal_with_pattern(pattern)
    bt_res = simulate_independent_trades(frame, [sig], adapter=BacktraderExecutionAdapter())
    bpy_res = simulate_independent_trades(frame, [sig], adapter=BacktestingPyExecutionAdapter())

    assert _trade_summary(bt_res["trades"][0]) == _trade_summary(bpy_res["trades"][0])
    assert bt_res["trades"][0]["exit_reason"] == "end_of_period"
    assert bt_res["trades"][0]["exit_price"] == pytest.approx(10.4)
    assert bt_res["daily_equity"][-1]["shares"] == 0
    assert bpy_res["daily_equity"][-1]["shares"] == 0


def test_parity_independent_pattern_trade_expansion_and_flag_reentry():
    """Multi-pattern signal expansion and pole re-entry limits match when no T+1 open gap occurs."""
    dates = pd.bdate_range("2025-01-01", periods=17).strftime("%Y-%m-%d").tolist()
    frame = pd.DataFrame({
        "date": dates,
        "open": 10.0,
        "high": 10.0,
        "low": 9.8,
        "close": 10.0,
        "volume": 1000,
    })
    frame.loc[[2, 6, 10, 14], "low"] = 9.0
    base_pattern = {
        "pattern_type": "bull_flag",
        "direction": "bullish",
        "key_points": {"pivot_1": 7.0, "pullback_low": 10.0},
        "evidence": [
            {"code": "flag_breakout", "value": {"target": 15.0, "prior_high": 12.0}},
            {"code": "flag_geometry", "value": {"version": "unified_v1"}},
        ],
    }
    signals = []
    for known, confirm in [(0, 0), (1, 2), (2, 3), (6, 7), (10, 11)]:
        snap = deepcopy(base_pattern)
        snap.update(pattern_id=f"attempt-{confirm}", confirmed_at=confirm)
        snap["evidence"].append({
            "code": "flag_reentry",
            "value": {
                "pole_id": "same-pole",
                "rail_known_at": dates[known],
                "boundary_version_id": f"rail-{known}",
                "attempt_id": f"attempt-{confirm}",
            },
        })
        signals.append(_signal_with_pattern(snap, dates[confirm], dates[confirm + 1]))

    bt_res = simulate_independent_trades(frame, signals, adapter=BacktraderExecutionAdapter())
    bpy_res = simulate_independent_trades(frame, signals, adapter=BacktestingPyExecutionAdapter())

    assert [_trade_summary(t) for t in bt_res["trades"]] == [_trade_summary(t) for t in bpy_res["trades"]]
    assert len(bt_res["trades"]) == 3


def test_spike_real_fixtures_000514_and_000926_comparison():
    """Compare both adapters on real 000514 (T+1 gap open) and 000926 (flag_reentry) fixtures."""
    fixtures_dir = Path(__file__).resolve().parent / "fixtures"
    bars_000514 = pd.read_csv(fixtures_dir / "bull_flag_pole_gain_000514.csv")
    # Append 2024-03-13 so 2024-03-12 (open=3.41) is not final_date and can execute T+1 entry.
    last_close = float(bars_000514["close"].iloc[-1])
    bars_000514 = pd.concat(
        [bars_000514, _bars([("2024-03-13", last_close, last_close * 1.01, last_close * 0.90, last_close * 0.91, 100000)])],
        ignore_index=True,
    )
    cfg_scan = resolve_named_experiment(MARKET_RECOGNITION_EXPERIMENT)
    with recognition_experiment(cfg_scan):
        bt_514 = simulate_flag_reentry(
            bars_000514, "000514", "stock", adapter=BacktraderExecutionAdapter(), recognition_config=cfg_scan
        )
        bpy_514 = simulate_flag_reentry(
            bars_000514, "000514", "stock", adapter=BacktestingPyExecutionAdapter(), recognition_config=cfg_scan
        )
    # 000514 signal on 2024-03-11 (close=3.26) gaps up on 2024-03-12 (open=3.27).
    # Backtrader sizes 30,500 shares at T+1 open (3.27) and fills; backtesting.py sizes 30,600 at T close (3.26)
    # and its broker cancels the order at T+1 open for insufficient margin (30,600 * 3.27 = 100,062 > 100,000).
    assert len(bt_514["trades"]) == 1
    assert bt_514["trades"][0]["shares"] == 30500
    assert bt_514["trades"][0]["entry_price"] == pytest.approx(3.27)
    assert bpy_514["trades"] == []

    bars_000926 = pd.read_json(fixtures_dir / "bull_flag_reentry_000926.json", orient="split")
    cfg_reentry = resolve_named_experiment("unified_bull_flag_stop_reentry")
    with recognition_experiment(cfg_reentry):
        bt_926 = simulate_flag_reentry(
            bars_000926, "000926", "stock", adapter=BacktraderExecutionAdapter(), recognition_config=cfg_reentry
        )
        bpy_926 = simulate_flag_reentry(
            bars_000926, "000926", "stock", adapter=BacktestingPyExecutionAdapter(), recognition_config=cfg_reentry
        )
    assert len(bt_926["trades"]) == 2
    # First 000926 trade (2025-08-25) also gaps up at T+1 open vs T close -> canceled by backtesting.py;
    # only the second trade (2025-09-09) executes in backtesting.py.
    assert len(bpy_926["trades"]) == 1
    assert bt_926["trades"][1]["entry_date"] == bpy_926["trades"][0]["entry_date"] == "2025-09-09"
    assert bt_926["trades"][1]["exit_date"] == bpy_926["trades"][0]["exit_date"]
    assert bt_926["trades"][1]["exit_reason"] == bpy_926["trades"][0]["exit_reason"]
