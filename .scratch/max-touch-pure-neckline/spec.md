Status: ready-for-agent

# Max-Touch Supply-Corridor Pure Neckline Recognition

## Problem Statement

When drawing a bottom neckline manually, a trader looks for a straight line that passes through as many independent resistance touches as possible while hugging the intraday highs (`high`) and naturally discarding excess upper-shadow spikes — as Caisen teaches in 《多空转折一手抓》 ("点多为主，上下影线自然舍去").

The current pure-neckline recognizer instead enumerates discrete two-point pairs (`high-high` or `body-body`) and applies a gated weighted least-squares (WLS) refit. That design has four concrete mismatches with the user's intent:

1. **Touch-count maximization is secondary**: If no two-point seed happens to pass strict coverage, a valid 4-touch or 5-touch neckline passing through **Supply Corridors** is never discovered; and WLS minimizes squared residual rather than explicitly preserving maximum touch count.
2. **Artificial 2-bar wick count cap**: Formation-period coverage currently rejects any neckline pierced by more than 2 upper shadows, even when all candle bodies stay strictly below the neckline and each spike is modest.
3. **Rigid cumulative decline cap**: Slope qualification rejects any slightly rising neckline (`> 0%`) and caps total decline at `20%` regardless of whether the base formed over 6 months or 4 years.
4. **Discrete endpoint hits miss corridor intersections**: A line that cleanly slices through the **Supply Corridor** `[body_top - tol, high + tol]` of 4 or 5 **Pressure Pivots** is ignored unless it hits the exact `high` or `body_top` endpoints.

## Solution

Replace two-point seed + WLS refit with a global **Max-Touch High-Tip Fit** engine under a dedicated experiment profile:

1. **Supply Corridor Touch Matching**: Every **Pressure Pivot** defines a **Supply Corridor** `[body_top, high]`. Any line intersecting `[body_top - tol, high + tol]` counts as a **Pressure Touch**, while closer proximity to `high` is strictly preferred.
2. **Body-Strict Coverage + 1.0 ATR Wick Piercing Cap**: During formation (first **Independent Touch** through the **Frozen Neckline** bar), every bar must keep `body_top <= line + tol` (**Body-Strict Coverage**), upper-shadow piercing count is **unlimited**, and no single bar's `high` may exceed `line + max(2 ticks, 1.0 ATR14)` (**Wick Piercing Cap**).
3. **Annualized Neckline Slope**: Replace the `<= 0%` / `20%` cumulative cap with an **Annualized Neckline Slope** in `[-25%/year, +5%/year]` (computed per 365 calendar days from the first **Independent Touch**) plus a multi-year cumulative guardrail of `[-35%, +8%]`, with zero forced flattening.
4. **Global Max-Touch Search + High-Tip Constrained Fit**: Search feasible stabbing lines across **Supply Corridors** and extreme slopes to discover the maximum **Independent Touch** sets directly; then, inside each set's 2D convex feasible polygon (touch corridors + slope bounds + non-touch bar cutting planes), solve in closed form for the unique line minimizing weighted distance to each touch's `high`.
5. **4-Tier Deterministic Ranking**: Rank surviving candidates by `(1) Independent Touch count descending -> (2) proximity to high ascending -> (3) first-to-last touch span descending -> (4) latest touch recency descending`.

## User Stories

1. As a trader, I want a neckline intersecting a candle's **Supply Corridor** `[body_top - tol, high + tol]` to count as a **Pressure Touch**, so that long-wick rejection bars are not missed just because the line passes below the tip.
2. As a trader, I want candidate lines that hug the intraday `high` of touches to beat lines that sit lower inside the upper shadows when touch counts are tied, so that breakouts do not trigger prematurely below real supply tips.
3. As a trader, I want unlimited upper-shadow spikes to be naturally discarded during formation as long as candle bodies stay covered (`body_top <= line + tol`), so that normal shakeout wicks do not disqualify multi-month bases.
4. As a trader, I want any single bar piercing above the neckline by more than `max(2 ticks, 1.0 ATR14)` to disqualify that line during formation, so that genuine structural breakouts or runaway spikes are never misclassified as harmless wicks.
5. As a trader, I want **Body-Strict Coverage** (`body_top <= line + tol`) enforced on every bar from the first **Independent Touch** through the **Frozen Neckline** date, so that the neckline never cuts through real candle bodies.
6. As a trader, I want neckline slope bounded by **Annualized Neckline Slope** `[-25%/year, +5%/year]` with a cumulative guardrail of `[-35%, +8%]`, so that multi-year bases are not unfairly rejected by a flat 20% cap while slightly upward-tilted bases are also permitted.
7. As a trader, I want slightly rising necklines (`<= +5%/year`) to project along their true slope without forced midpoint flattening, so that **Buffered Breakout** requires clearing the actual rising resistance.
8. As a trader, I want the recognizer to globally search for lines maximizing **Independent Touch** count rather than requiring a valid two-point seed first, so that 4-touch and 5-touch lines missed by discrete pair enumeration are reliably found.
9. As a trader, I want the final line for a given touch set to be positioned inside its feasible polygon by minimizing weighted distance to `high` rather than pulling toward `body_top`, so that no touch is dropped and the line stays as close to the peaks as coverage permits.
10. As a trader, I want non-touch formation bars that violate **Body-Strict Coverage** or the **Wick Piercing Cap** to act as cutting-plane constraints inside the 2D polygon solver, so that a slight tilt adjustment rescues an otherwise valid multi-touch line without leaking future bars.
11. As a trader, I want candidate necklines ranked deterministically by touch count, `high`-tip proximity, touch span, and recency, so that "点多为主" always dominates while ties break cleanly toward peak-hugging, mature structures.
12. As a trader, I want candidate necklines to freeze causally at the latest supporting touch's confirmation bar (`frozen_index`) and consume equivalent **Consumed Boundary Phases** on their first **Buffered Breakout**, so that historical signals are 100% prefix-causal and never duplicate.
13. As a trader, I want all existing structural prerequisites preserved (`>= 3` **Independent Touches**, `>= 6` calendar months daily / `12` months weekly touch span, `>= 1` interior touch in `[50%, 100%)`, last touch age `<= 180` days, low-position `<= 35%` or 2-year pre-drawdown `>= 40%`, `15%–60%` relative height, and `1.0 ATR` **Buffered Breakout**), so that improvements are isolated to the neckline-drawing engine.
14. As a market-scan user, I want active un-broken `forming` candidates from the new recognizer exported at scan end for `WATCH` alerts within `3 ATR`, so that near-breakout setups appear in the workbench seamlessly.
15. As a researcher, I want the new recognizer isolated behind its own named experiment profile and distinct cache key while keeping prior experiments (`v1`–`v5`) and the production default (`v4_refit`) untouched, so that a 1,000-symbol backtest can compare `baseline v17` vs `v4_refit` vs `v6_max_touch` apples-to-apples.

## Implementation Decisions

- **Configuration and Experiment Isolation**: Extend the recognition experiment configuration with explicit flags for global max-touch corridor search, single-bar wick piercing cap (`1.0 ATR`), unlimited wick piercing count, annualized slope bounds (`[-25%/year, +5%/year]`) with cumulative guardrails (`[-35%, +8%]`), and high-tip objective fitting. Register a named experiment profile (`pure_neckline_bottom_v6_max_touch`) with a distinct cache key tuple, leaving all prior experiment cache keys (`baseline`, `v1`, `v2`, `v3_dual_track`, `v4_refit`, `v5_corridor`, `v5_corridor_mixed`) and the production default unchanged.
- **Candidate Pool and Independence Rules**: Retain the existing `2 ATR` causally confirmed high-pivot pool and existing **Independent Touch** separation rules (`>= 10` daily sessions / `>= 2` weekly bars, `>= 1.0 ATR` intervening retreat). Compute each pivot's effective feasible touch interval as the intersection of its **Supply Corridor** `[body_top - tol, high + tol]` and its `1.0 ATR` **Wick Piercing Cap** floor `[high - wick_cap, high + tol]`.
- **Global Stabbing-Line Discovery**: Instead of enumerating only `high-high` / `body-body` pairs, generate candidate stabbing lines from corridor endpoint pairs (`upper`, `lower`, and midpoint combinations across pivot pairs) plus extreme-slope rays (`alpha_min`, `alpha_max`) anchored at each pivot's corridor endpoints. Group **Independent Touches** per stabbing line, deduplicate discovered touch-index sets `S`, and retain maximal touch sets (discarding strict subsets unless needed for tie-breaking or coverage feasibility).
- **2D Convex Polygon High-Tip Fit with Causal Cutting Planes**: Parameterize any line over the first-to-last touch span `[x_L, x_R]` by endpoint heights `(y_L, y_R)`:
  - Linear constraints comprise: (a) each touch `i in S` remaining inside its effective feasible touch interval, (b) **Annualized Neckline Slope** bounds converted to `[alpha_min, alpha_max]` for that calendar span and clamped to cumulative `[-35%, +8%]`, and (c) non-touch bar constraints `body_top_k - tol_k <= line(x_k)` and `high_k - wick_cap_k <= line(x_k)`.
  - Objective minimizes `sum_{i in S} w_i * (line(x_i) - high_i)^2` where `w_i = 1 / max(tol_i, tick_size)^2`.
  - Solve analytically via 2D convex QP over the active constraint polygon; if any non-touch bar in `[x_L, frozen_index]` violates **Body-Strict Coverage** or **Wick Piercing Cap**, add the worst violating bar as a half-plane constraint and re-solve (bounded cutting-plane loop). Only bars `<= frozen_index` may participate.
- **4-Tier Ranking and Evidence**: Update candidate scoring to `(-len(grouped), high_tip_residual, -touch_span_days, -last_p.index, first_p.index)` where `high_tip_residual = mean(|high_i - line(x_i)| / tol_i)`. Record `fit_source = "max_touch_high_tip"` and slope/wick diagnostics in pattern evidence (`touch_distribution` and `neckline_selection`).
- **Breakout & Watch Continuity**: Keep `check_breakout`, `_build_pattern`, `export_forming_patterns`, and **Consumed Boundary Phase** retirement semantics intact, ensuring cumulative decline/rise guardrails are checked cleanly at breakout/export time as well.

## Testing Decisions

- **Primary Testing Seam**: Drive the daily/weekly history recognition entrypoint (`recognize_daily_history` / `recognize_weekly_history`) inside the `pure_neckline_bottom_v6_max_touch` experiment context using synthetic OHLCV bar DataFrames, asserting solely on externally observable outputs (`signals`, `patterns`, `neckline`, `evidence`, `targets`, and `state`).
- **Secondary Integration Seams**:
  - Backtrader replay seam (`simulate_fixed_trades`) and market-scan/decision seam (`_analyze_scan_instrument` / `synthesize_decision`) to verify end-to-end `CONSIDER_BUY` and `WATCH` (`forming`) behavior without altering existing backtest/scan contracts.
  - Direct closed-form solver seam only for mathematical optimality/infeasibility invariants (e.g., matching brute-force grid optimum within `1e-6` and verifying cutting-plane convergence).
- **What Makes a Good Test**: Every behavioral test constructs an observable price structure (corridor touch without exact endpoint hit, >2 harmless shadow spikes under `1.0 ATR`, >`1.0 ATR` single-bar rejection, multi-year `-25%/year` vs `+4%/year` slope acceptance without flattening, 4-touch vs 3-touch ranking, `high`-tip tie-break, prefix truncation causality, and distinct cache keys) and verifies the emitted signal/pattern state rather than internal caches or private loops.
- **Prior Art**: Follow the synthetic scenario builder pattern established in the existing pure-neckline and main-bottom test suites.

## Out of Scope

- Altering the `2 ATR` pressure pivot detector or **Independent Touch** separation/retreat thresholds (`10` sessions / `1.0 ATR`).
- Changing any of the five structural prerequisites (minimum `3` touches, `>= 6m` span, `[50%, 100%)` interior touch, `<= 180d` freshness, low-position / pre-drawdown, `15%–60%` relative height) or breakout/stop/target execution rules.
- Switching the production default away from `v4_refit` before completing and reviewing the 1,000-symbol historical backtest comparison.
- Modifying `v1`–`v5` experiment definitions or committing/deploying code as part of spec creation.

## Further Notes

- Grounded directly in Caisen's 《多空转折一手抓》 guidance: *"点多为主，越多点所连起来的一直线，精准度越高，结构也越完整……如此一些上下影线便自然舍去"*。
- Progression context: `v3_dual_track` established dual-track body/high protection; `v4_refit` removed forced flattening and gated WLS (achieving full-portfolio PF `1.258`, net `¥8,199,180`); `v5_corridor_mixed` revealed that `high_body` helps (`PF 1.337`) while rigid endpoint clamping hurts `inlier_refit` (`PF 1.206`). `v6_max_touch` synthesizes these lessons into a unified touch-maximizing, peak-hugging solver.
