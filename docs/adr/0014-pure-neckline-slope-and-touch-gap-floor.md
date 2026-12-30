# Tighten Pure Neckline Annualized Slope Floor and Add Touch Gap Ratio Cap

We tighten the `pure_neckline_bottom` **Annualized Neckline Slope** decline cap from `25%/year` (ADR 0001) to `15%/year` while keeping the `35%` cumulative guardrail, and add a hard **Touch Gap Ratio** cap of `0.80` for both daily (`1d`) and weekly (`1w`) recognition across Python and C99 engines. Among feasible lines with equal **Independent Touch** count, we rank by `2.0 * abs(min(0.0, annualized_slope)) + max_touch_gap_ratio` ahead of raw high-tip residual while keeping Max-Touch superset pruning unchanged; we also project `max_touch_gap_ratio` into **Pattern Quality Filter** and **Curated Quality Preset** (`<= 0.72`) instead of creating an opaque S/A/B grade.

## Considered Options

- **Keep `-25%/year` and `gap <= 1.00` (ADR 0001)**: Rejected because 1,000-symbol empirical attribution (`N = 11,132`) showed `[-25%, -15%)` accounts for `40.6%` of trades with `AvgR +0.133 / PF 1.19` (vs `+0.364 / PF 1.54` for `[-15%, +5%]` and `gap <= 0.80`), and steep/clustered lines front-ran cleaner horizontal candidates in `35.0%` of all 5-year breakouts (`940 / 2,686`, verified on `002668`).
- **Tighten the hard core floor to `-10%/year` and `gap <= 0.72`**: Rejected as a recognition floor because recent 5-year (`2021–2026`) attribution showed the `[-15%, -10%)` band (`AvgR +0.160 / PF 1.22`) outperformed strictly horizontal `[-10%, +5%]` (`AvgR -0.033 / PF 0.96`); the tighter `-10% / 0.72` thresholds belong in the editable **Curated Quality Preset**.
- **Scan-only A/B/C tiering without a recognition floor**: Rejected because it conflicts with ADR 0012 (`_Avoid_: quality score, S/A/B grade`) and cannot prevent steep lines from front-running horizontal candidates in `check_breakout()`.

## Consequences

- Backtests, market scans, and `export_forming_patterns()` share one core admission rule (`-15%/year`, `gap <= 0.80`) with zero split口径, while `triangle_bottom` remains untouched.
- C99 `caisen/_accel.c`, Python `caisen/pattern_engine/pure_neckline.py`, `caisen/pattern_engine/compute_adapter.py`, and `caisen/research_config.py` cache keys must remain bit-for-bit aligned (`tests/critical/test_accel_parity.py`).
- Scan `quality` projection, API schemas, PostgreSQL/memory storage filtering, frontend `ScanQualityFilterBar`, and `neckline_alerts` expose `max_touch_gap_ratio` transparently.
