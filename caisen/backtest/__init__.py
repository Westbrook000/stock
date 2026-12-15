"""Modular daily backtest deep module with isolated Backtrader ExecutionAdapter."""
# pyright: reportUnknownVariableType=false

from __future__ import annotations

from typing import Any

from .adapter import (
    LOT_SIZE,
    MAIN_BOTTOM_TYPES,
    PATTERN_TYPES,
    SUPPORT_SPRING_TARGET_FRACTION,
    SUPPORT_SPRING_TARGET_METHOD,
    TARGET_METHOD,
    ExecutionAdapter,
    ExecutionResult,
    check_flag_reentry_eligibility,
    expand_signal_patterns,
    select_measured_target,
    simulate_flag_reentry,
    simulate_independent_trades,
)
from .backtrader_adapter import BacktraderExecutionAdapter
from .fixed_runner import (
    STRATEGY_VERSION,
    run_fixed_backtest,
    run_strategy_experiment,
    run_strategy_experiment_suite,
    simulate_fixed_trades,
    simulate_flag_reentry_history,
)
from .metrics import (
    STARTING_CASH,
    STOP_FRACTION,
    calculate_metrics,
    calculate_trade_quality_metrics,
    group_trade_metrics,
)
from .research_runner import (
    resolve_daily_research_config,
    run_daily_research,
)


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
    "BacktraderExecutionAdapter",
    "ExecutionAdapter",
    "ExecutionResult",
    "LOT_SIZE",
    "MAIN_BOTTOM_TYPES",
    "PATTERN_TYPES",
    "STARTING_CASH",
    "STOP_FRACTION",
    "STRATEGY_VERSION",
    "SUPPORT_SPRING_TARGET_FRACTION",
    "SUPPORT_SPRING_TARGET_METHOD",
    "TARGET_METHOD",
    "calculate_metrics",
    "calculate_trade_quality_metrics",
    "check_flag_reentry_eligibility",
    "expand_signal_patterns",
    "group_trade_metrics",
    "resolve_daily_research_config",
    "run_backtest",
    "run_daily_research",
    "run_fixed_backtest",
    "run_strategy_experiment",
    "run_strategy_experiment_suite",
    "select_measured_target",
    "simulate_fixed_trades",
    "simulate_flag_reentry",
    "simulate_flag_reentry_history",
    "simulate_independent_trades",
]
