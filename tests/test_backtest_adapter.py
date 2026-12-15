"""Tests for the ExecutionAdapter seam and BacktraderExecutionAdapter invariants."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import pytest

from caisen.backtest import (
    LOT_SIZE,
    STARTING_CASH,
    BacktraderExecutionAdapter,
    ExecutionAdapter,
    ExecutionResult,
    run_fixed_backtest,
    simulate_fixed_trades,
    simulate_flag_reentry,
    simulate_independent_trades,
)
from caisen.research_config import (
    MARKET_RECOGNITION_EXPERIMENT,
    recognition_experiment,
    resolve_named_experiment,
)


def _bars(rows: Sequence[tuple[str, float, float, float, float, int]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=pd.Index(["date", "open", "high", "low", "close", "volume"]))


def _signal_with_pattern(
    pattern: dict[str, Any],
    signal_date: str = "2024-01-01",
    entry_date: str = "2024-01-02",
) -> dict[str, Any]:
    return {
        "signal_date": signal_date,
        "entry_date": entry_date,
        "pattern_ids": [pattern["pattern_id"]],
        "pattern_types": [pattern["pattern_type"]],
        "pattern_tags": [{"pattern_id": pattern["pattern_id"], "pattern_type": pattern["pattern_type"]}],
        "pattern": pattern,
        "patterns": [pattern],
    }


class _RecordingAdapter:
    """Minimal fake ExecutionAdapter verifying domain orchestration stays framework-agnostic."""

    engine_name = "recording_fake"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def prepare_market_data(self, bars: pd.DataFrame) -> dict[str, Any]:
        dates = [str(d)[:10] for d in bars["date"]]
        return {"eval_dates": dates, "date_to_index": {d: i for i, d in enumerate(dates)}}

    def simulate_single_sleeve(
        self,
        bars: pd.DataFrame,
        signals: Sequence[Mapping[str, Any]],
        *,
        cash: float = STARTING_CASH,
        lot_size: int = LOT_SIZE,
        sleeve: str | None = None,
        flag_replay: Any = None,
        flag_accounts: dict[str, Any] | None = None,
        flag_broker_events: list[Any] | None = None,
        split_date: str | None = None,
        stop_on_exit: bool = False,
        fixed_notional: float | None = None,
        feed_start_index: int = 0,
        prepared: Any = None,
    ) -> ExecutionResult:
        del sleeve, flag_replay, flag_accounts, flag_broker_events, split_date, stop_on_exit, fixed_notional
        del feed_start_index, prepared
        self.calls.append({"signal_count": len(signals), "cash": cash, "lot_size": lot_size})
        dates = [str(d)[:10] for d in bars["date"]]
        sig = signals[0] if signals else None
        trades: list[dict[str, Any]] = []
        pnl = 0.0
        if sig is not None:
            trades.append(
                {
                    "signal_date": sig["signal_date"],
                    "entry_date": sig["entry_date"],
                    "exit_date": dates[-1],
                    "entry_price": 10.0,
                    "exit_price": 11.0,
                    "shares": 1000,
                    "pnl": 1000.0,
                    "return_pct": 1000.0 / float(cash),
                    "exit_reason": "end_of_period",
                    "holding_sessions": 1,
                    "holding_days": 1,
                    "same_bar_stop_target_touched": False,
                    "pattern_ids": list(sig.get("pattern_ids", [])),
                    "pattern_types": list(sig.get("pattern_types", [])),
                    "pattern_tags": list(sig.get("pattern_tags", [])),
                }
            )
            pnl = 1000.0
        curve = [
            {
                "date": d,
                "cash": float(cash) + (pnl if i == len(dates) - 1 else 0.0),
                "invested_value": 0.0,
                "equity": float(cash) + (pnl if i == len(dates) - 1 else 0.0),
                "shares": 0,
            }
            for i, d in enumerate(dates)
        ]
        return {
            "trades": trades,
            "rejections": [],
            "order_events": [],
            "daily_equity": curve,
            "ending_equity": float(cash) + pnl,
            "engine": self.engine_name,
            "accounting_checks": {
                "cash_plus_position_equals_equity": True,
                "realized_pnl_matches_ending_equity": True,
            },
        }


def test_execution_adapter_seam_accepts_custom_adapter():
    """Domain orchestration expands multi-pattern signals and delegates to any ExecutionAdapter."""
    frame = _bars([
        ("2024-01-01", 10.0, 10.2, 9.8, 10.0, 1000),
        ("2024-01-02", 10.0, 10.3, 9.9, 10.1, 1000),
        ("2024-01-03", 10.1, 10.5, 10.0, 10.4, 1000),
    ])
    p1 = {
        "pattern_id": "p-1",
        "pattern_type": "w_bottom",
        "direction": "bullish",
        "confirmed_at": 0,
        "evidence": [{"code": "targets", "value": {"prices": [13.0], "available": True}}],
    }
    p2 = {
        "pattern_id": "p-2",
        "pattern_type": "inverse_head_shoulders",
        "direction": "bullish",
        "confirmed_at": 0,
        "evidence": [{"code": "targets", "value": {"prices": [14.0], "available": True}}],
    }
    multi_signal = {
        "signal_date": "2024-01-01",
        "entry_date": "2024-01-02",
        "pattern_ids": ["p-1", "p-2"],
        "pattern_types": ["w_bottom", "inverse_head_shoulders"],
        "pattern_tags": [
            {"pattern_id": "p-1", "pattern_type": "w_bottom"},
            {"pattern_id": "p-2", "pattern_type": "inverse_head_shoulders"},
        ],
        "pattern": p1,
        "patterns": [p1, p2],
    }
    fake: ExecutionAdapter = _RecordingAdapter()
    assert isinstance(BacktraderExecutionAdapter(), object)
    res = simulate_fixed_trades(frame, [multi_signal], adapter=fake)

    assert len(res["trades"]) == 2
    assert res["engine"] == "recording_fake"
    assert res["ending_equity"] == pytest.approx(STARTING_CASH + 2000.0)
    assert res["accounting_checks"]["cash_plus_position_equals_equity"] is True
    assert res["accounting_checks"]["realized_pnl_matches_ending_equity"] is True

    empty_res = run_fixed_backtest(frame.iloc[0:0], "000001", "stock", adapter=fake)
    assert empty_res["engine"] == "recording_fake"
    assert empty_res["trades"] == []


def test_t1_open_no_gap_lot_rounding_and_t2_stop_activation():
    """T+1 entry bar must not trigger 8% stop; T+2 activates stop at 9.2."""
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
    res = simulate_independent_trades(frame, [sig], adapter=BacktraderExecutionAdapter())

    assert len(res["trades"]) == 1
    trade = res["trades"][0]
    assert trade["shares"] == 10000
    assert trade["exit_date"] == "2024-01-03"
    assert trade["exit_reason"] == "stop_loss"
    assert trade["exit_price"] == pytest.approx(9.2)
    assert trade["holding_sessions"] == 1


def test_t1_gap_open_lot_rounding_uses_actual_t1_open():
    """BacktraderExecutionAdapter sizes 100-share lots against actual T+1 open price."""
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
    res = simulate_independent_trades(frame, [sig], adapter=BacktraderExecutionAdapter())

    assert len(res["trades"]) == 1
    assert res["trades"][0]["shares"] == 9500
    assert res["trades"][0]["entry_price"] == pytest.approx(10.5)


def test_gap_down_open_through_stop_price():
    """Gap-down open through stop price fills at the next open price."""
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
    res = simulate_independent_trades(frame, [sig], adapter=BacktraderExecutionAdapter())

    assert res["trades"][0]["exit_price"] == pytest.approx(8.5)
    assert res["trades"][0]["exit_reason"] == "stop_loss"


def test_same_bar_stop_and_target_touched_prefers_stop():
    """When low <= stop and high >= target on the same bar, stop precedes target."""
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
    res = simulate_independent_trades(frame, [sig], adapter=BacktraderExecutionAdapter())

    assert res["trades"][0]["exit_reason"] == "stop_loss"
    assert res["trades"][0]["same_bar_stop_target_touched"] is True


def test_pending_prior_high_unlock_and_overshot():
    """Verify pending_prior_high unlock and non-conflicting target_overshot exit."""
    pattern = {
        "pattern_id": "flag-1",
        "pattern_type": "bull_flag",
        "direction": "bullish",
        "confirmed_at": 0,
        "key_points": {"pivot_1": 10.0, "pivot_2": 15.0, "pivot_5": 12.0},
        "evidence": [
            {
                "code": "flag_breakout",
                "value": {"date": "2024-01-01", "prior_high": 15.0, "impulse_size": 5.0, "measured_target_locked": True},
            }
        ],
    }
    sig = _signal_with_pattern(pattern)

    frame_unlock = _bars([
        ("2024-01-01", 14.0, 14.5, 13.8, 14.0, 1000),
        ("2024-01-02", 14.0, 14.2, 13.7, 14.0, 1000),
        ("2024-01-03", 14.0, 16.2, 13.9, 16.0, 1000),
        ("2024-01-04", 16.0, 17.2, 15.8, 17.0, 1000),
    ])
    res_u = simulate_independent_trades(frame_unlock, [sig], adapter=BacktraderExecutionAdapter())
    assert res_u["trades"][0]["exit_reason"] == "take_profit"
    assert res_u["trades"][0]["exit_price"] == pytest.approx(17.0)

    frame_over = _bars([
        ("2024-01-01", 14.0, 14.5, 13.8, 14.0, 1000),
        ("2024-01-02", 14.0, 14.2, 13.7, 14.0, 1000),
        ("2024-01-03", 16.0, 18.2, 15.8, 18.0, 1000),
        ("2024-01-04", 16.5, 17.0, 16.2, 16.5, 1000),
    ])
    res_o = simulate_independent_trades(frame_over, [sig], adapter=BacktraderExecutionAdapter())
    assert res_o["trades"][0]["exit_reason"] == "measured_target_already_passed"
    assert res_o["trades"][0]["exit_price"] == pytest.approx(16.5)


def test_structure_exit_pending_vs_intraday_stop():
    """Exit at open=9.5 (structure_exit) when open > stop_price despite intraday low <= stop."""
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
        "evidence": [
            {
                "code": "flag_breakout",
                "value": {
                    "date": "2024-01-01",
                    "prior_high": 11.0,
                    "impulse_size": 3.0,
                    "measured_target_locked": True,
                    "structure_exit_price": 9.5,
                },
            }
        ],
    }
    sig = _signal_with_pattern(pattern)
    res = simulate_independent_trades(frame, [sig], adapter=BacktraderExecutionAdapter())

    assert res["trades"][0]["exit_reason"] == "structure_exit"
    assert res["trades"][0]["exit_price"] == pytest.approx(9.5)


def test_end_of_period_close_liquidation():
    """End-of-period positions liquidate at last_date close."""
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
    res = simulate_independent_trades(frame, [sig], adapter=BacktraderExecutionAdapter())

    assert res["trades"][0]["exit_reason"] == "end_of_period"
    assert res["trades"][0]["exit_price"] == pytest.approx(10.4)
    assert res["daily_equity"][-1]["shares"] == 0


def test_independent_pattern_trade_expansion_and_flag_reentry():
    """Enforce pole re-entry limits (max 3 fills per pole, no overlapping rail before exit)."""
    dates = pd.bdate_range("2025-01-01", periods=17).strftime("%Y-%m-%d").tolist()
    frame = pd.DataFrame(
        {
            "date": dates,
            "open": 10.0,
            "high": 10.0,
            "low": 9.8,
            "close": 10.0,
            "volume": 1000,
        }
    )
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
        snap["evidence"].append(
            {
                "code": "flag_reentry",
                "value": {
                    "pole_id": "same-pole",
                    "rail_known_at": dates[known],
                    "boundary_version_id": f"rail-{known}",
                    "attempt_id": f"attempt-{confirm}",
                },
            }
        )
        signals.append(_signal_with_pattern(snap, dates[confirm], dates[confirm + 1]))

    res = simulate_independent_trades(frame, signals, adapter=BacktraderExecutionAdapter())
    assert len(res["trades"]) == 3
    reasons = [r["reason"] for r in res["rejections"]]
    assert "flag_reentry_rail_predates_exit" in reasons
    assert "flag_reentry_limit" in reasons


def test_real_fixtures_000514_and_000926_invariants():
    """Verify BacktraderExecutionAdapter on real 000514 (T+1 gap open) and 000926 (flag_reentry) fixtures."""
    fixtures_dir = Path(__file__).resolve().parent / "fixtures"
    bars_000514 = pd.read_csv(fixtures_dir / "bull_flag_pole_gain_000514.csv")
    last_close = float(bars_000514["close"].iloc[-1])
    bars_000514 = pd.concat(
        [
            bars_000514,
            _bars([("2024-03-13", last_close, last_close * 1.01, last_close * 0.90, last_close * 0.91, 100000)]),
        ],
        ignore_index=True,
    )
    cfg_scan = resolve_named_experiment(MARKET_RECOGNITION_EXPERIMENT)
    with recognition_experiment(cfg_scan):
        bt_514 = simulate_flag_reentry(
            bars_000514, "000514", "stock", adapter=BacktraderExecutionAdapter(), recognition_config=cfg_scan
        )
    assert len(bt_514["trades"]) == 1
    assert bt_514["trades"][0]["shares"] == 30500
    assert bt_514["trades"][0]["entry_price"] == pytest.approx(3.27)

    bars_000926 = pd.read_json(fixtures_dir / "bull_flag_reentry_000926.json", orient="split")
    cfg_reentry = resolve_named_experiment("unified_bull_flag_stop_reentry")
    with recognition_experiment(cfg_reentry):
        bt_926 = simulate_flag_reentry(
            bars_000926, "000926", "stock", adapter=BacktraderExecutionAdapter(), recognition_config=cfg_reentry
        )
    assert len(bt_926["trades"]) == 2
    assert bt_926["trades"][0]["entry_date"] == "2025-08-25"
    assert bt_926["trades"][0]["exit_reason"] == "stop_loss"
    assert bt_926["trades"][1]["entry_date"] == "2025-09-09"
