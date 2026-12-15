"""Modular daily backtest package with pluggable ExecutionAdapter seam."""
# pyright: reportUnknownVariableType=false

from __future__ import annotations

from typing import Any

from .adapter import (
    LOT_SIZE,
    MAIN_BOTTOM_TYPES,
    PATTERN_TYPES,
    STARTING_CASH,
    STOP_FRACTION,
    SUPPORT_SPRING_TARGET_FRACTION,
    SUPPORT_SPRING_TARGET_METHOD,
    TARGET_METHOD,
    ExecutionAdapter,
    ExecutionResult,
    calculate_metrics,
    calculate_trade_quality_metrics,
    check_flag_reentry_eligibility,
    expand_signal_patterns,
    select_measured_target,
    simulate_flag_reentry,
    simulate_independent_trades,
)
from .backtesting_py_adapter import BacktestingPyExecutionAdapter
from .backtrader_adapter import BacktraderExecutionAdapter


def run_backtest(
    bars: Any,
    code: str,
    kind: str,
    timeframe: str = "1d",
    cash: float = STARTING_CASH,
    start: Any = None,
    calendar: Any = None,
) -> dict[str, Any]:
    """Compatibility entry point for the sole daily fixed-risk strategy."""
    from ..fixed_backtest import run_fixed_backtest

    return run_fixed_backtest(
        bars,
        code,
        kind,
        timeframe=timeframe,
        cash=cash,
        trade_start=start,
        calendar=calendar,
    )


__all__ = [
    "BacktestingPyExecutionAdapter",
    "BacktraderExecutionAdapter",
    "ExecutionAdapter",
    "ExecutionResult",
    "LOT_SIZE",
    "MAIN_BOTTOM_TYPES",
    "PATTERN_TYPES",
    "STARTING_CASH",
    "STOP_FRACTION",
    "SUPPORT_SPRING_TARGET_FRACTION",
    "SUPPORT_SPRING_TARGET_METHOD",
    "TARGET_METHOD",
    "calculate_metrics",
    "calculate_trade_quality_metrics",
    "check_flag_reentry_eligibility",
    "expand_signal_patterns",
    "run_backtest",
    "select_measured_target",
    "simulate_flag_reentry",
    "simulate_independent_trades",
]
