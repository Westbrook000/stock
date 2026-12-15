# Backtest Execution Adapter and Framework Parity Gate

We are introducing an `ExecutionAdapter` seam in the backtest module and requiring a controlled parity spike on the critical suite and frozen 1,000-instrument research snapshot before replacing `backtrader` with `backtesting.py`. This respects the requirement to use an established backtest framework while protecting **Independent Pattern Trade** and **Fixed-Notional Evaluation** semantics against subtle broker fill drift.

## Considered Options

- **Custom pure Python/NumPy execution loop**: Rejected because the user prefers an established backtest framework for order/trade/metrics orchestration rather than maintaining custom broker mechanics.
- **Blindly swap `backtrader` for `backtesting.py` without parity gating**: Rejected because `backtesting.py` differs in how T+1 open lot rounding, post-fill T+2 stop/target activation, `pending_prior_high` delayed take-profit unlocking, `dynamic_structure_exit`, and end-of-period close liquidation behave.
- **NautilusTrader**: Rejected as overly heavy (built for order-book/multi-exchange live execution) for a daily single-user research workbench.

## Consequences

- Backtest orchestration, signal expansion, and metric aggregation become framework-agnostic behind `ExecutionAdapter`.
- If the `backtesting.py` parity spike reproduces exact fill dates, prices, and exit reasons on the critical and 10-instrument parity suites, `backtrader` is retired; if irreconcilable broker-semantic gaps emerge, `backtrader` remains isolated solely behind `ExecutionAdapter` rather than leaking into domain logic.
