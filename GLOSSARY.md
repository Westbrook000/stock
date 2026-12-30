# Caisen Volume-Price Recognition

Canonical domain language for causal pure-neckline bottom recognition, **Support Spring** recognition, corridor touch matching, formation coverage invariants, and boundary confirmation in the Caisen volume-price system.

## Language

**Pressure Pivot**:
A causally confirmed swing high produced by the reversal detector (`2 ATR` pressure pool) that serves as a candidate touch location.
_Avoid_: swing top, raw bar high

**Supply Corridor**:
The vertical price interval `[body_top, high]` of a **Pressure Pivot** candle, representing the supply absorption zone between candle body top (`max(open, close)`) and intraday high.
_Avoid_: wick box, shadow range

**Pressure Touch**:
A **Pressure Pivot** whose **Supply Corridor** expanded by contemporaneous tolerance (`max(2 ticks, 0.5 ATR14)`) is intersected by a candidate neckline, with closer proximity to `high` strictly preferred.
_Avoid_: anchor hit, line contact

**Independent Touch**:
A **Pressure Touch** separated from the preceding **Independent Touch** by at least 10 daily sessions (or 2 weekly bars) with an intervening price retreat of at least `1 ATR` below the neckline.
_Avoid_: test group, rebound count

**Body-Strict Coverage**:
The formation-period invariant requiring every bar from the first **Independent Touch** through the **Frozen Neckline** date to keep its candle body top at or below the neckline plus tolerance (`body_top <= line + tol`).
_Avoid_: high coverage, envelope guard

**Wick Piercing Cap**:
The per-bar upper-shadow ceiling during formation allowing unlimited upper-shadow piercings while rejecting any single bar whose high exceeds the neckline by more than `max(2 ticks, 1.0 ATR14)`.
_Avoid_: pierce count limit, wick tolerance

**Annualized Neckline Slope**:
The relative rate of neckline price change per 365 calendar days from the first **Independent Touch**, bounded within `[-15%/year, +5%/year]` alongside a cumulative guardrail of `[-35%, +8%]`, with zero forced flattening.
_Avoid_: cumulative decline, flat snap

**Touch Gap Ratio**:
The largest calendar-day gap between consecutive **Independent Touch**es divided by the first-to-last touch calendar span, capped at `0.80` for both daily and weekly `pure_neckline_bottom` necklines to reject clustered-touch lines.
_Avoid_: gap percentage, spacing variance, right-cluster ratio

**Max-Touch High-Tip Fit**:
The global line-selection paradigm that first maximizes **Independent Touch** count across feasible stabbing lines, then uniquely positions the line inside the feasible polygon to minimize weighted distance to each touch's `high` without losing any touch or violating **Body-Strict Coverage** and **Wick Piercing Cap**; feasible candidates are ranked by yearly **Formation Span** tier (`touch_span_days // 365`), then **Independent Touch** count, then combined downward **Annualized Neckline Slope** and `0.5 ×` **Touch Gap Ratio**, ahead of raw high-tip residual.
_Avoid_: pair refit, unconstrained WLS

**Frozen Neckline**:
A candidate neckline locked on the confirmation bar of its latest supporting **Independent Touch**, after which its slope and intercept never change and only future bars may trigger a **Buffered Breakout**. While extending forward after freeze, slope and cumulative change are not re-checked and dipping below the formation-period low does not invalidate the candidate; extension validity is governed by the 180-day last-touch age cap and `[0.15, 0.60]` relative height guardrail.
_Avoid_: dynamic neckline, projected trendline

**Buffered Breakout**:
The first closing price strictly after the **Frozen Neckline** date that exceeds the projected neckline by `max(2 ticks, 1.0 * previous ATR14)`.
_Avoid_: weak crossing, intraday break

**Consumed Boundary Phase**:
A **Frozen Neckline** or **Support Floor** whose first breakout or reclaim confirmation (or invalidation) has already occurred, preventing duplicate or retroactive signals on equivalent boundaries.
_Avoid_: retired line, dead pair

**Support Pivot**:
A causally confirmed swing low produced by the single-scale reversal detector (`2 ATR` support pool) that serves as a candidate bottom touch location.
_Avoid_: swing bottom, raw bar low, multiscale trough

**Demand Corridor**:
The vertical price interval `[low, body_bottom]` of a **Support Pivot** candle, representing the demand absorption zone between intraday low and candle body bottom (`min(open, close)`).
_Avoid_: lower wick box, shadow range

**Support Touch**:
A **Support Pivot** whose one-sided **Demand Corridor** `[low, body_bottom + max(2 ticks, 0.5 ATR14)]` is intersected by a horizontal **Support Floor**, requiring every touch candle to physically contact the floor (`low <= floor`) with zero downward hovering gap.
_Avoid_: low hit, floor contact, hovering touch

**Support Floor**:
A strictly horizontal support boundary (`slope = 0`) established by at least two independent **Support Touch**es (separated by at least 10 daily sessions or 2 weekly bars with at least `1 ATR` intervening bounce), locked on the latest supporting touch's confirmation bar under body-strict formation support and a `1 ATR` lower-wick cap.
_Avoid_: lower neckline, bottom neckline, box bottom

**Base Duration**:
The calendar-day span from a **Support Floor**'s first **Independent Touch** (earliest **Support Touch**) to the first bar that closes below the **Support Floor** to initiate a breakdown.
_Avoid_: touch span, platform age, formation length

**Formation Span**:
The canonical interval from a pattern's first structural point through the date its boundary is frozen: `[pole.lo0_date, channel.frozen_date]` for **下飘旗形 (Bull Flag)**, `[first_trough_date, neckline_frozen_date]` for **Main Structure** (`pure_neckline_bottom` / `triangle_bottom`), and `[first_support_touch_date, breakdown_start_date]` for **Support Spring** (aligned with **Base Duration**). Its bar count spans the inclusive bars between both endpoints.
_Avoid_: zoom range, display window, confirmation-to-target span

**Support Spring**:
An independent low-position bullish reversal structure in which price closes below an established **Support Floor** within a bounded **Base Duration** (`30–365` calendar days daily, `60–730` calendar days weekly) and bounded breakdown depth (`max(min_breakdown_depth * floor, 0.5 ATR14, 2 ticks)` to `12%`), then closes back above the **Support Floor** by `max(2 ticks, 0.75 * previous ATR14)` within the reclaim window (25 daily sessions or 5 weekly bars).
_Avoid_: w_bottom_spring, box spring, false breakdown buy

**Flagpole**:
A short, sharp upward thrust (`4–25` daily sessions) preceding a **Parallel Flag Channel**, quantified by close-based Kaufman Efficiency Ratio and ATR-adaptive gain.
_Avoid_: prior trend, generic rally, zig-zag pole

**Parallel Flag Channel**:
A tight downward-sloping parallel envelope (`5–20` daily sessions) following a **Flagpole** under **Body-Strict Coverage** and a `0.5 ATR` **Wick Piercing Cap**, bounded to `12%–50%` retracement and at most `35%` vertical channel width relative to the **Flagpole**.
_Avoid_: flag box, 5-pivot flag

**Prior Rally** *(Legacy / Merged into **Flagpole** per ADR 0005)*:
A medium-short (`10–60` daily sessions) upward thrust preceding a **Converging Triangle Top**, quantified by close-based Kaufman Efficiency Ratio and ATR-adaptive gain without an absolute high-zone position gate.
_Avoid_: flagpole, bottom bounce

**Converging Triangle Top** *(Legacy / Merged into `bull_flag` per ADR 0005)*:
A bi-directional converging wedge (`triangle_top`) formerly detected after a **Prior Rally** over `10–60` sessions; in the default `unified_bull_flag_market` experiment, upward-confirmed converging bullish continuations are unified into `bull_flag` and `triangle_top` is retired from market scan options.
_Avoid_: bull_pennant, bearish-only triangle top

**Prior-High Confirmation**:
An informational market-scan progress state indicating that a confirmed `bull_flag` has closed above its **Flagpole** peak (`hi0`), unlocking its measured target; it does not alter full-history backtest entry.
_Avoid_: two-stage buy gate, delayed entry

**Frozen Research Snapshot**:
A versioned, content-checked copy of the fixed research universe, its historical OHLCV and instrument metadata at a named cutoff. The same snapshot can be replayed under different strategy rules.
_Avoid_: live data, cutoff date alone

**Scan Shape Scope**:
The set of enabled shapes a market scan evaluates and uses to decide its results. A result filter selects rows from a completed scan.
_Avoid_: result filter, all shapes by default regardless of selection

**Independent Pattern Trade**:
A backtest trade opened 1:1 for a single confirmed pattern instance using a fixed per-trade notional, with its own stop and target independent of any concurrent open positions on the same security.
_Avoid_: single-position account trade, multi-tag merged trade, shared-cash position

**Fixed-Notional Evaluation**:
A backtest accounting model in which every **Independent Pattern Trade** is sized against a constant notional baseline without cash contention or compounding from prior trades.
_Avoid_: all-in compounding account, shared capital pool

**Main Structure**:
A large-scale bottom reversal skeleton — strictly limited to Pure Neckline Bottom (`pure_neckline_bottom`) and Converging Triangle Bottom (`triangle_bottom`) — that receives display and thumbnail priority in market views without suppressing enclosed independent patterns.
_Avoid_: parent bottom, suppressing structure, w_bottom/inverse_head_shoulders main bottom

**Market Scan Watch Signal**:
An observational, non-plan market-scan signal attached to the `WATCH` action for a bullish buy-candidate pattern, carrying one or more independent labels and never creating a `selected_plan` or backtest entry.
_Avoid_: buy plan, executable order signal, strong buy

**Pending Breakout Confirmation Watch**:
A **Market Scan Watch Signal** whose close is strictly above the frozen boundary but still strictly below the **Frozen Confirmation Price** for an active breakout attempt.
_Avoid_: weak breakout buy, near-breakout buy plan

**Post-Breakout Pullback Watch**:
A **Market Scan Watch Signal** for a confirmed pattern whose candle range returns to the proximity band of either the frozen boundary or the confirmation bar's low while close remains at or above the frozen boundary and the pattern has neither invalidated nor reached its active measured target.
_Avoid_: retest order, pullback buy plan, second-chance confirmation

**Below-Boundary Proximity Watch**:
A **Market Scan Watch Signal** for an unconfirmed forming pattern whose close sits below its frozen boundary within the proximity band.
_Avoid_: near-boundary buy, pre-breakout plan

**Watch Proximity Band**:
The symmetric price interval around a frozen boundary or confirmation-bar low with half-width `max(2 ticks, 0.5 * previous ATR14)` used to judge whether a candle has returned near that level.
_Avoid_: retest tolerance, fixed-percent pullback zone

**Breakout Confirmation Bar Low**:
The low of the bar whose close first reaches the **Frozen Confirmation Price** and confirms the breakout attempt.
_Avoid_: crossing-bar low, breakout-leg low, prior low

**Invalidation Reference**:
The causal threshold calculated on the observed bar at which a confirmed pattern becomes invalid: its projected boundary minus the rule's ATR buffer, or the **Confirmed Structure Exit Threshold** when a **Structure Exit Floor** applies; it does not describe a trade stop loss.
_Avoid_: pattern.invalidation field, structure bottom reference, stop loss

**Dynamic Structure Exit**:
The confirmed-pattern exit price recomputed bar by bar from the frozen boundary's projection minus its causal ATR buffer: the frozen upper-rail projection minus `max(2 ticks, 1 × previous ATR14)` for a confirmed **下飘旗形 (Bull Flag)**, and the frozen neckline projection minus `2.5 × previous ATR14` for a confirmed `pure_neckline_bottom`. `triangle_bottom` retains its baseline `0.5 × previous ATR14` invalidation and does not create a backtest structure exit. On K-line charts, a confirmed or terminal `triangle_bottom` also plots that `0.5 × previous ATR14` invalidation trajectory as the chart-only dynamic exit line for visual comparison; it does not create a scan invalidation, trade-plan, or backtest structure exit.
_Avoid_: frozen confirmation price, forming boundary, fixed stop loss

**Structure Exit Floor**:
The fixed percentage floor applied to the confirmed `pure_neckline_bottom` structure exit threshold: confirmation close × `0.85` in market scan/recognition and trade plans, and actual entry fill price × `0.92` (the 8% protective stop level) in fixed backtests. Confirmed `bull_flag` and `triangle_bottom` use the baseline floorless rules.
_Avoid_: forming support, measured target, trailing stop

**Confirmed Structure Exit Threshold**:
The greater of a confirmed `pure_neckline_bottom`'s **Dynamic Structure Exit** and its **Structure Exit Floor** (`max(dynamic, floor)`). A close strictly below this threshold invalidates the pattern in market scan/recognition or schedules a next-session-open structure exit in fixed backtests, recording which component binds. Confirmed `bull_flag` uses its floorless dynamic exit; `triangle_bottom` uses its `0.5 ATR` invalidation.
_Avoid_: forming boundary, frozen confirmation price, trade stop loss

**Structure Bottom Reference**:
A confirmed **Main Structure**'s bottom support price retained for structural context, distinct from its **Invalidation Reference**.
_Avoid_: structure invalidation line, neckline invalidation

**Symbol Name**:
The display name for a local stock or ETF code, cached in `data/symbol_names.json` and refreshed alongside market data; a missing or code-like placeholder falls back to showing the code only.
_Avoid_: raw code as name, placeholder as name

**Decision Pattern**:
The specific pattern instance that actually triggered a scan row's synthesized action (`CONSIDER_BUY` or `WATCH`), distinguishing it from other coexisting patterns on the same symbol.
_Avoid_: matched pattern, first row pattern

**Action-Shape Linkage**:
The rule requiring that when a scan-result filter combines an action (`CONSIDER_BUY` or `WATCH`) with shape tags or quality thresholds, the same single pattern instance must satisfy the shape tag, quality thresholds, and be a **Decision Pattern** for that action.
_Avoid_: row-level AND filter, cross-pattern match

**Pattern Quality Filter**:
A post-scan filter or sort over completed scan results using per-pattern geometry, duration, slope, position, touch, and volume metrics, without altering recognition rules or backtest execution.
_Avoid_: recognition gate, **Scan Shape Scope**

**Curated Quality Preset**:
A transparent, editable bundle of **Pattern Quality Filter** thresholds targeting higher-conviction structures (such as 1-year bases with flatter **Annualized Neckline Slope** and tighter **Touch Gap Ratio**, low-position **Support Spring**s, and tight shallow-retrace **Bull Flag**s) rather than an opaque composite score.
_Avoid_: quality score, S/A/B grade

**Small-Sample Scan Run**:
A scan run explicitly constrained by a `limit` parameter or having `total <= 10`, treated as a debug or test run and hidden by default from the manual scan history list.
_Avoid_: failed scan, partial scan

**Intraday Alert Pool**:
The single unified list of symbols actively monitored during trading hours for intraday price alerts, combining user-confirmed Caisen-managed entries with manually maintained entries without letting automated cleanup touch manual entries.
_Avoid_: auto watchlist, shadow pool, duplicate alert list

**Pre-Breakout Watch Mode**:
An **Intraday Alert Pool** tracking mode for an unconfirmed **Market Scan Watch Signal** (`WATCH`) that alerts when intraday price crosses the **Frozen Confirmation Price** plus a configurable buffer as an intraday touch rather than a closing confirmation, and never carries a trade stop or target.
_Avoid_: breakout buy trigger, stop-loss watch

**Confirmed Pullback Follow-Up Mode**:
An **Intraday Alert Pool** tracking mode for an already-confirmed `pure_neckline_bottom` **Decision Pattern** (`CONSIDER_BUY`) that alerts when intraday price retreats into the upper edge of the **Watch Proximity Band** above the **Frozen Neckline** projection.
_Avoid_: breakout watch, automatic re-entry order

**Curated Recommendation Batch**:
The post-close set of `1d` `pure_neckline_bottom` candidates filtered by editable **Pattern Quality Filter** thresholds and presented for explicit individual or batch user confirmation before entering the **Intraday Alert Pool**.
_Avoid_: auto-enrolled picks, black-box top picks

## Proposed terminology

**下飘旗形 (Bull Flag)**:
上涨推动波之后的多头中继整理。整理上下轨可以近似平行或收敛，收敛时允许下轨走高。

**旗形前高确认 (Flag Prior-High Confirmation)**:
已确认的**下飘旗形**首次收盘严格站上前置上涨高点的事件，用于解锁等幅目标。

**Frozen Confirmation Price**:
The fixed price that a close must exceed to confirm a breakout or reclaim attempt. The first eligible close beyond the boundary fixes this price at that bar's boundary level plus its ATR buffer. Each new attempt establishes its own price.
_Avoid_: frozen neckline, moving ATR threshold
