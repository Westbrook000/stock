"""Fixed-notional evaluation metrics and grouped trade quality aggregation."""
# pyright: reportMissingTypeStubs=false

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

import pandas as pd

STARTING_CASH = 100000.0
STOP_FRACTION = 0.08


def calculate_trade_quality_metrics(trades: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return normalized pattern-quality metrics (avg return, R-multiple, exit rates)."""
    trade_list = list(trades)
    if not trade_list:
        return {
            "avg_return_pct": None,
            "avg_r_multiple": None,
            "take_profit_rate": None,
            "stop_loss_rate": None,
        }
    returns = [
        float(t["return_pct"]) if t.get("return_pct") is not None else float(t.get("pnl", 0.0)) / STARTING_CASH
        for t in trade_list
    ]
    count = len(trade_list)
    avg_ret = sum(returns) / count
    return {
        "avg_return_pct": avg_ret,
        "avg_r_multiple": (avg_ret / STOP_FRACTION) if STOP_FRACTION > 0 else None,
        "take_profit_rate": sum(1 for t in trade_list if t.get("exit_reason") == "take_profit") / count,
        "stop_loss_rate": sum(1 for t in trade_list if t.get("exit_reason") == "stop_loss") / count,
    }


def calculate_metrics(
    trades: Sequence[Mapping[str, Any]],
    starting_cash: float,
    ending_equity: float,
    daily_equity: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Return metrics with undefined trade ratios represented as JSON nulls."""
    trade_list = list(trades)
    pnls = [float(trade["pnl"]) for trade in trade_list]
    wins = [value for value in pnls if value > 0]
    losses = [value for value in pnls if value < 0]
    exit_reasons: dict[str, int] = defaultdict(int)
    for trade in trade_list:
        exit_reasons[str(trade.get("exit_reason", "unknown"))] += 1
    gross_loss = -sum(losses)
    peak = float(starting_cash)
    max_drawdown = 0.0
    invested: list[float] = []
    equity_values: list[float] = []
    for point in daily_equity:
        equity = float(point["equity"])
        peak = max(peak, equity)
        if peak > 0:
            max_drawdown = max(max_drawdown, (peak - equity) / peak)
        invested.append(float(point.get("invested_value", 0.0)))
        equity_values.append(equity)
    if trade_list:
        first = (
            pd.Timestamp(daily_equity[0]["date"])
            if daily_equity
            else min(pd.Timestamp(trade["entry_date"]) for trade in trade_list)
        )
        last = (
            pd.Timestamp(daily_equity[-1]["date"])
            if daily_equity
            else max(pd.Timestamp(trade["exit_date"]) for trade in trade_list)
        )
        years = max((last - first).days / 365.25, 1 / 365.25)
        annualized: float | None = (
            (float(ending_equity) / float(starting_cash)) ** (1 / years) - 1
            if float(starting_cash) > 0 and float(ending_equity) > 0
            else None
        )
    else:
        annualized = 0.0
    observed_period_years = (
        max((pd.Timestamp(daily_equity[-1]["date"]) - pd.Timestamp(daily_equity[0]["date"])).days, 0) / 365.25
        if daily_equity
        else None
    )
    return {
        "trade_count": len(trade_list),
        "win_rate": (len(wins) / len(trade_list)) if trade_list else None,
        "cumulative_return": (float(ending_equity) / float(starting_cash) - 1.0) if float(starting_cash) > 0 else None,
        "annualized_return": annualized,
        "annualization_period_years": observed_period_years,
        "maximum_drawdown": max_drawdown,
        "profit_factor": (sum(wins) / gross_loss) if gross_loss > 0 else None,
        "average_pnl": (sum(pnls) / len(pnls)) if trade_list else None,
        "expectancy": (sum(pnls) / len(pnls)) if trade_list else None,
        "average_holding_days": (sum(int(t.get("holding_days", 0)) for t in trade_list) / len(trade_list))
        if trade_list
        else None,
        "average_holding_sessions": (
            sum(int(t.get("holding_sessions", t.get("holding_days", 0))) for t in trade_list) / len(trade_list)
        )
        if trade_list
        else None,
        "exit_reason_counts": dict(sorted(exit_reasons.items())),
        "capital_utilization": (sum(invested) / sum(equity_values)) if sum(equity_values) > 0 else 0.0,
        **calculate_trade_quality_metrics(trade_list),
    }


def group_trade_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute grouped trade count, win rate, net PnL, profit factor, and quality metrics."""
    row_list = list(rows)
    pnls = [float(row.get("pnl", 0)) for row in row_list]
    wins = [pnl for pnl in pnls if pnl > 0]
    losses = -sum(pnl for pnl in pnls if pnl < 0)
    return {
        "trade_count": len(row_list),
        "net_pnl": sum(pnls),
        "win_rate": len(wins) / len(pnls) if pnls else None,
        "profit_factor": sum(wins) / losses if losses else None,
        **calculate_trade_quality_metrics(row_list),
    }
