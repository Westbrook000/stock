"""Tests for Ticket 03: per-pattern fixed +20% target policy for support_spring."""

from __future__ import annotations

import pandas as pd
import pytest

from caisen.fixed_backtest import simulate_fixed_trades
from caisen.plans import build_trade_plan


def _make_bars(rows: list[tuple[str, float, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "date": d,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": 1_000_000.0,
            }
            for d, o, h, l, c in rows
        ]
    )


def _spring_pattern(pattern_id: str = "000001:support_spring:10:25", confirmation_date: str = "2025-01-02") -> dict:
    return {
        "pattern_id": pattern_id,
        "code": "000001",
        "kind": "stock",
        "timeframe": "1d",
        "pattern_type": "support_spring",
        "direction": "bullish",
        "state": "confirmed",
        "formed_at": "2024-12-01",
        "confirmed_at": 0,
        "confirmation_date": confirmation_date,
        "key_points": {"pivot_1_index": 0, "pivot_1_date": "2024-12-01", "pivot_1": 10.0},
        "neckline": {"slope": 0.0, "intercept": 10.0},
        "invalidation": 10.0,
        "targets": [],
        "evidence": [
            {"code": "targets", "value": {"prices": [], "available": False, "method": "fixed_20pct_entry_target"}},
        ],
        "data_version": "test",
        "last_observed_date": confirmation_date,
        "rule_version": "test",
    }


def _spring_signal(pattern: dict, signal_date: str = "2025-01-02", entry_date: str = "2025-01-03") -> dict:
    return {
        "code": "000001",
        "kind": "stock",
        "signal_date": signal_date,
        "entry_date": entry_date,
        "pattern_id": pattern["pattern_id"],
        "primary_pattern_id": pattern["pattern_id"],
        "pattern_ids": [pattern["pattern_id"]],
        "pattern_types": ["support_spring"],
        "pattern": pattern,
        "patterns": [pattern],
    }


def test_support_spring_executes_with_fixed_20pct_take_profit_and_8pct_stop():
    bars = _make_bars(
        [
            ("2025-01-02", 9.95, 10.15, 9.90, 10.10),  # signal day
            ("2025-01-03", 10.00, 10.20, 9.95, 10.15),  # entry open = 10.00
            ("2025-01-06", 10.20, 12.10, 10.10, 12.05),  # hits +20% limit = 12.00
            ("2025-01-07", 12.05, 12.20, 11.90, 12.10),
        ]
    )
    pattern = _spring_pattern()
    result = simulate_fixed_trades(bars, [_spring_signal(pattern)])

    assert result["rejections"] == []
    assert len(result["trades"]) == 1
    trade = result["trades"][0]
    assert trade["entry_price"] == pytest.approx(10.00)
    assert trade["stop_price"] == pytest.approx(9.20)
    assert trade["target_price"] == pytest.approx(12.00)
    assert trade["target_fraction"] == pytest.approx(0.20)
    assert trade["target_method"] == "fixed_20pct_entry_target"
    assert trade["exit_reason"] == "take_profit"
    assert trade["exit_price"] == pytest.approx(12.00)


def test_support_spring_gap_up_entry_recomputes_20pct_target_and_8pct_stop_from_fill():
    bars = _make_bars(
        [
            ("2025-01-02", 9.95, 10.15, 9.90, 10.10),  # signal day
            ("2025-01-03", 11.00, 11.20, 10.90, 11.10),  # gap-up entry open = 11.00
            ("2025-01-06", 11.05, 11.15, 10.05, 10.10),  # hits -8% stop = 10.12
            ("2025-01-07", 10.10, 10.20, 10.00, 10.05),
        ]
    )
    pattern = _spring_pattern()
    result = simulate_fixed_trades(bars, [_spring_signal(pattern)])

    assert len(result["trades"]) == 1
    trade = result["trades"][0]
    assert trade["entry_price"] == pytest.approx(11.00)
    assert trade["stop_price"] == pytest.approx(11.00 * 0.92)
    assert trade["target_price"] == pytest.approx(11.00 * 1.20)
    assert trade["exit_reason"] == "stop_loss"
    assert trade["exit_price"] == pytest.approx(11.00 * 0.92)


def test_build_trade_plan_accepts_support_spring_with_fixed_20pct_target():
    bars = _make_bars(
        [
            ("2025-01-02", 9.95, 10.15, 9.90, 10.10),
        ]
    )
    pattern = _spring_pattern(confirmation_date="2025-01-02")
    plan = build_trade_plan(pattern, 10.10, bars=bars)

    assert plan["decision"] == "CONSIDER_BUY"
    assert plan["reason_codes"] == []
    assert plan["stop"] == pytest.approx(10.10 * 0.92)
    assert plan["targets"] == [pytest.approx(10.10 * 1.20)]
    assert plan["measured_target_status"] == "active"
    assert plan["measured_target_method"] == "fixed_20pct_entry_target"


def test_pure_neckline_without_targets_is_still_rejected_as_missing_measured_target():
    bars = _make_bars(
        [
            ("2025-01-02", 9.95, 10.15, 9.90, 10.10),
            ("2025-01-03", 10.10, 10.30, 10.00, 10.20),
            ("2025-01-06", 10.20, 10.30, 10.10, 10.25),
        ]
    )
    pattern = {
        "pattern_id": "000001:pure_neckline_bottom:1:2",
        "code": "000001",
        "kind": "stock",
        "timeframe": "1d",
        "pattern_type": "pure_neckline_bottom",
        "direction": "bullish",
        "state": "confirmed",
        "confirmation_date": "2025-01-02",
        "targets": [],
        "evidence": [],
    }
    signal = {
        "code": "000001",
        "kind": "stock",
        "signal_date": "2025-01-02",
        "entry_date": "2025-01-03",
        "pattern_id": pattern["pattern_id"],
        "primary_pattern_id": pattern["pattern_id"],
        "pattern_ids": [pattern["pattern_id"]],
        "pattern_types": ["pure_neckline_bottom"],
        "pattern": pattern,
        "patterns": [pattern],
    }
    result = simulate_fixed_trades(bars, [signal])
    assert len(result["rejections"]) == 1
    assert result["rejections"][0]["reason"] == "missing_measured_target"


def _main_signal(pattern_id: str, signal_date: str, entry_date: str, target_price: float = 12.0) -> dict:
    pattern = {
        "pattern_id": pattern_id,
        "code": "000001",
        "kind": "stock",
        "timeframe": "1d",
        "pattern_type": "pure_neckline_bottom",
        "direction": "bullish",
        "state": "confirmed",
        "confirmation_date": signal_date,
        "targets": [target_price],
        "evidence": [{"code": "targets", "value": {"prices": [target_price], "available": True}}],
    }
    return {
        "code": "000001",
        "kind": "stock",
        "signal_date": signal_date,
        "entry_date": entry_date,
        "pattern_id": pattern_id,
        "primary_pattern_id": pattern_id,
        "pattern_ids": [pattern_id],
        "pattern_types": ["pure_neckline_bottom"],
        "pattern": pattern,
        "patterns": [pattern],
    }


def test_support_spring_sleeve_does_not_crowd_out_main_patterns_and_vice_versa():
    import math

    bars = _make_bars(
        [
            ("2025-01-02", 9.95, 10.15, 9.90, 10.00),
            ("2025-01-03", 10.00, 10.20, 9.95, 10.10),
            ("2025-01-06", 10.10, 10.30, 10.05, 10.20),
            ("2025-01-07", 10.20, 10.40, 10.10, 10.30),
            ("2025-01-08", 10.30, 12.60, 10.20, 12.50),  # hits both 12.00 (+20%) and 12.24
            ("2025-01-09", 12.40, 12.60, 12.30, 12.50),
        ]
    )

    # Case 1: support_spring enters first (2025-01-03), pure_neckline_bottom triggers while spring is open (2025-01-07)
    spring_first = _spring_signal(_spring_pattern("sp1", confirmation_date="2025-01-02"), entry_date="2025-01-03")
    main_second = _main_signal("pnb1", signal_date="2025-01-06", entry_date="2025-01-07", target_price=12.0)
    res1 = simulate_fixed_trades(bars, [spring_first, main_second])
    assert len(res1["trades"]) == 2
    assert not [r for r in res1["rejections"] if r["reason"] == "position_already_open"]
    assert {t["sleeve"] for t in res1["trades"]} == {"support_spring", "main"}
    assert res1["accounting_checks"]["cash_plus_position_equals_equity"] is True
    assert res1["accounting_checks"]["realized_pnl_matches_ending_equity"] is True
    assert math.isclose(res1["ending_equity"], 100000.0 + sum(t["pnl"] for t in res1["trades"]), rel_tol=1e-9)

    # Case 2: pure_neckline_bottom enters first (2025-01-03), support_spring triggers while main is open (2025-01-07)
    main_first = _main_signal("pnb2", signal_date="2025-01-02", entry_date="2025-01-03", target_price=12.0)
    spring_second = _spring_signal(_spring_pattern("sp2", confirmation_date="2025-01-06"), entry_date="2025-01-07")
    res2 = simulate_fixed_trades(bars, [main_first, spring_second])
    assert len(res2["trades"]) == 2
    assert not [r for r in res2["rejections"] if r["reason"] == "position_already_open"]
    assert {t["sleeve"] for t in res2["trades"]} == {"support_spring", "main"}
    assert res2["accounting_checks"]["cash_plus_position_equals_equity"] is True
    assert res2["accounting_checks"]["realized_pnl_matches_ending_equity"] is True


def test_calculate_metrics_returns_none_annualized_when_ending_equity_non_positive():
    from caisen.fixed_backtest import calculate_metrics

    metrics = calculate_metrics(
        trades=[{"pnl": -110000.0, "entry_date": "2024-01-02", "exit_date": "2025-01-02", "exit_reason": "stop_loss"}],
        starting_cash=100000.0,
        ending_equity=-10000.0,
        daily_equity=[
            {"date": "2024-01-02", "equity": 100000.0, "invested_value": 0.0},
            {"date": "2025-01-02", "equity": -10000.0, "invested_value": 0.0},
        ],
    )
    assert metrics["annualized_return"] is None
    assert not isinstance(metrics["annualized_return"], complex)
