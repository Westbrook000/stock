# 04: Build End-to-End Causal Support Spring Tracer Bullet

**What to build:** Deliver the first complete, opt-in experimental recognition path for **Support Spring**: single-scale `2 ATR` causal **Support Pivot** detection, strictly horizontal **Support Floor** construction from at least two independent **Support Touch**es using **Demand Corridor** alignment and Max-Touch Low-Tip Fit, bounded breakdown and zero-buffer reclaim confirmation, **Consumed Boundary Phase** deduplication, post-reclaim invalidation, and end-to-end Backtrader execution with fixed `+20% / -8%` exits.

**Blocked by:** 03: Support Per-Pattern Fixed +20% Target Policy for Support Spring

**Status:** done

- [x] Single-scale `2 ATR` causal **Support Pivot** detection confirms a swing low only when a subsequent close rebounds by at least `max(2.0 * ATR14, 2 ticks)` with zero lookahead.
- [x] A strictly horizontal **Support Floor** (`slope = 0`) forms from at least two independent **Support Touch**es (separated by `>= 10` daily sessions with `>= 1.0 ATR14` intervening bounce) whose **Demand Corridor**s expanded by `max(2 ticks, 0.5 ATR14)` intersect the floor, positioned via Max-Touch Low-Tip Fit while preserving body-strict formation support and a `1.0 ATR14` lower-wick cap.
- [x] Valid breakdown requires at least one close below the **Support Floor** with breakdown-phase intraday low depth between `max(2 ticks, 0.5 ATR14)` and `12%` of the floor; reclaim triggers on the first close above `floor + 2 ticks` (no `1 ATR` buffer) within `<= 25` daily sessions.
- [x] Exceeding `12%` breakdown depth, exceeding 25 sessions without reclaim, or triggering the first reclaim transitions the **Support Floor** into a **Consumed Boundary Phase** so equivalent floors cannot re-fire; a later close below the **Support Floor** invalidates the confirmed pattern.
- [x] Under an opt-in experiment flag, synthetic end-to-end tests verify prefix causality, breakdown/reclaim edge cases, phase consumption, and Backtrader simulation with `+20% / -8%` exits without altering the production default.
