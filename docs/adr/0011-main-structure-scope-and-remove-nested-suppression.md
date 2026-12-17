# Narrow Main Structure Scope and Remove Nested Pattern Suppression

We narrowed **Main Structure** exclusively to `pure_neckline_bottom` and `triangle_bottom` (removing `w_bottom` and `inverse_head_shoulders` from active code, UI filters, and obsolete tests), removed nested child-structure suppression (`parent_id`, `execution_suppressed`, and enclosed-pattern signal blocking) across the entire pipeline, and lifted the same-day `main_selection` hard rejection in market decisions and trade plans. Every recognized pattern now remains visible in the UI, competes on equal footing in market decisions, and executes 1:1 in **Independent Pattern Trade** backtests.

## Considered Options

- **Display-only un-suppression (show enclosed patterns in UI while keeping signal/trade blocking)**: Rejected because it splits UI visibility from decision and backtest semantics, leaving traders looking at active patterns that are silently blocked from execution.
- **Keep `w_bottom` and `inverse_head_shoulders` dormant in active modules and tests**: Rejected because production `pure_neckline_mode` already bypasses both families, and keeping them in constants, UI filters, and tests adds maintenance and cognitive overhead.
- **Retain the same-day `main_selection` hard rejection in market decisions**: Rejected because the **Independent Pattern Trade** backtest already executes co-confirmed main structures independently, and decision synthesis already ranks multiple passing `CONSIDER_BUY` plans by reward-risk and planned risk.

## Consequences

- **Backtest metrics will shift**: Lifting nested suppression allows previously enclosed `bull_flag`, finer-scale `triangle_bottom`, and `pure_neckline_bottom` instances to emit signals and open **Independent Pattern Trade** positions; a full 1,000-symbol frozen research backtest comparison is required before release.
- **Cross-day multi-scale `triangle_bottom` fires independently**: Finer-scale `triangle_bottom` structures confirming on a different day from a larger structure are no longer suppressed, while identical-pivot cross-scale deduplication, same-day same-type collapse, **Consumed Boundary Phase** deduplication, and `bull_flag` flagpole re-entry limits remain intact.
- **Contract and UI simplification**: `parent_id` and `execution_suppressed` are removed from engine outputs, API schemas, and detail-page grouping (with readers ignoring residual fields in historical stored scan rows).
- **Shared infrastructure and frozen archive preserved**: Shared pivot/corridor/coverage utilities and the frozen `v16_baseline` archive remain untouched.
