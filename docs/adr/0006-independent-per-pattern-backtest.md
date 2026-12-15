# Independent Per-Pattern Backtest Execution

We replaced the single-position-per-symbol `100,000` compounding account backtest (`position_already_open` rejection and same-day `multi_tag` merging) with **Independent Pattern Trade** execution under **Fixed-Notional Evaluation**. Every confirmed pattern instance (`pattern_id`) now opens an independent trade with a fixed `100,000` notional, its own `8%` stop and pattern-specific target, and zero cash contention, so backtest statistics directly measure intrinsic pattern quality rather than path-dependent position blocking or tag priority.

## Considered Options

- **Parallel dual-mode backtest (retained single-position account + separate signal-level mode)**: Rejected to avoid maintaining two divergent replay semantics and report schemas when the primary goal of the backtest is pattern-quality evaluation.
- **Shared capital pool with fractional sizing**: Rejected because concurrent signals still suffer cash starvation and size shrinkage when earlier trades lock up capital, re-introducing path-dependent bias.
- **Per-signal-bar merged execution**: Rejected because same-day multi-pattern confirmations would still shadow each other under a single target price.

## Consequences

- **Recognition layer unchanged**: `DailyRecognitionSession` continues to emit `patterns` inside each signal for market scanning and UI display; the backtest layer expands `signal["patterns"]` 1:1 by `pattern_id`.
- **Boundary and re-entry invariants preserved**: **Consumed Boundary Phase** deduplication remains active, and `bull_flag` `flag_pole_accounts` re-entry still requires a prior `stop_loss` or `structure_exit` (max 3 fills per pole) rather than overlapping on the same flagpole.
- **Metrics and constraints updated**: Per-pattern quality metrics (`avg_return_pct`, `avg_r_multiple` with `8%` stop as `1R`, `take_profit_rate`, `stop_loss_rate`) become primary, while single-symbol concurrent trades are no longer summed as a `100,000` leveraged equity curve. `CONSTRAINTS.md` and `position_already_open` / `multi_tag` regression tests must be updated to reflect this model.
