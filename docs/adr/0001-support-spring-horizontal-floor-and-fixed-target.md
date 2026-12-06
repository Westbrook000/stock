# Model Support Spring as an Independent Horizontal Floor with a Fixed 20% Target

We introduce **Support Spring** (`support_spring`) as an independent single-scale (`2 ATR`) horizontal **Support Floor** structure rather than reviving `w_bottom_spring` or migrating the book's 4-touch box `spring`, and we assign it a per-pattern fixed `+20%` take-profit (with the global `-8%` stop-loss) inside the `measured_target_v2` execution engine. Because production runs `pure_neckline_bottom` V6 without generating `w_bottom` candidates and **Support Spring** has no natural overhead neckline height in the source rulebook, decoupling its recognition from `w_bottom` and giving it an explicit fixed `+20%` target avoids resurrecting retired structures or inventing an arbitrary measured-move projection.

## Considered Options

- **Revive `w_bottom_spring` (from session `06078858`)**: Rejected because production `pure_neckline_mode=True` disables `w_bottom` candidates, and single-prior-low breakdowns without low-position or horizontal-floor filters tripled portfolio drawdown (`7.93% -> 25.32%` on the 100-stock cohort).
- **Causal 4-touch consolidation box `spring`**: Rejected because enforcing a full horizontal box upper rail over-constrains real bottoming structures that already have a clear horizontal floor.
- **Embed inside `pure_neckline_bottom`**: Rejected because a valid low-position horizontal floor often completes and springs before an overhead 3-touch pure neckline has formed.
- **Measured-move target (`reclaim_close + (H_range - floor)`)**: Deferred to avoid coupling initial **Support Spring** validation to an unproven range-height estimator; fixed `+20%` matches the source book's lack of a spring target formula while keeping `-8%` risk control uniform.

## Consequences

- `fixed_backtest.py` and `plans.py` must allow an explicit per-pattern target policy (`fixed_20pct_entry_target` for `support_spring`, `signal_pattern_first_measured_target` for all other buy patterns) rather than rejecting `targets=[]`.
- **Support Spring** is not nested-suppressed by `pure_neckline_bottom` or `triangle_bottom`, so an early spring entry may legitimately occupy the single-symbol Backtrader account and block a later neckline breakout.
- Rollout is gated by a two-stage experiment workflow: **Support Spring** must clear standalone and portfolio 1,000-symbol acceptance thresholds (including a `<= 3.5%` MaxDD cap) before switching production defaults or workbench/weekly integration.
