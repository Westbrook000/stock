# 01: Experimentally Gate Bull Flag on Minimum 15% Flagpole Gain (A1)

**What to build:** Provide an opt-in recognition experiment switch that requires bull-flag candidates to have a first-wave flagpole gain of at least 15% relative to the impulse origin, wired end-to-end through causal signal recognition, signal-cache key isolation, and named daily research execution while leaving the production default unchanged.

**Blocked by:** None (can start immediately)

**Status:** done

- [x] A named recognition experiment enables the `>= 15%` bull-flag flagpole gain threshold (`impulse / impulse_low >= 0.15`) without changing the default production recognition behavior.
- [x] Signal caching isolates experiment runs from baseline runs so cached baseline signals cannot leak into A1 runs or vice versa.
- [x] Prefix causality holds: appending future bars never retroactively alters prior bull-flag formations or breakout signals under the A1 switch.
- [x] Automated unit and regression tests verify boundary cases (below 15% rejected, at/above 15% accepted, default profile unaffected) and the full test suite passes.
