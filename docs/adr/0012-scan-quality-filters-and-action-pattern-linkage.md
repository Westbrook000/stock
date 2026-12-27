# Enforce Atomic Action-Pattern Linkage and Result-Only Quality Filters in Market Scans

We project per-pattern quality metrics (`quality`) into market-scan summaries and filter/sort them strictly at result-query time without altering recognition gates, trade decisions, or historical backtests, while enforcing atomic single-pattern matching (**Action-Shape Linkage**) whenever an action filter (`CONSIDER_BUY` / `WATCH`) is combined with `pattern_types` or quality thresholds. We also hide **Small-Sample Scan Run**s (`total <= 10` or explicit `limit`) by default from the scan history list and support deleting obsolete runs, without backfilling legacy scan records.

## Considered Options

- **Keep row-level `action` separate from `patterns` `EXISTS`**: Rejected because symbols with a `CONSIDER_BUY` triggered by another pattern (e.g. `bull_flag`) falsely appeared under `CONSIDER_BUY` + `pure_neckline_bottom` while their neckline bottom was still unconfirmed (`002675`).
- **Tighten recognition thresholds instead of filtering results**: Rejected because the goal is exploratory screening of completed scans without shifting production signals or 1,000-symbol backtest behavior.
- **Opaque composite quality score (S/A/B grade)**: Rejected in favor of explicit **Pattern Quality Filter** controls plus a transparent **Curated Quality Preset** so traders can see and adjust exact thresholds (e.g. 1-year **Formation Span**, **Annualized Neckline Slope** rather than cumulative decline, low **Support Spring** position without a forced duration minimum, and `<25%` **Bull Flag** retracement).
- **Backfill legacy scan records with quality metrics**: Rejected because old runs can be cleanly superseded by fresh scans and avoiding synthetic fallbacks keeps query semantics exact.

## Consequences

- `pure_neckline_bottom` and `triangle_bottom` share the same bottom-structure quality metrics and use **Annualized Neckline Slope** so 1-year+ bases are not penalized by cumulative drop; `support_spring` filters low position solely via `position_ratio` with no preset duration requirement.
- **Pattern Quality Filter** criteria apply only to the pattern types where each metric is defined, preventing cross-pattern rejection when multiple shapes are selected together; `volume_ratio` and `prior_high_cleared` stay out of hard preset gates to preserve the system's volume-independent signal baseline.
- `postgres.py` and `memory.py` must enforce identical atomic single-pattern filtering, sorting, small-sample hiding (`include_small=False` by default), and cascade deletion (`409` on active runs).
