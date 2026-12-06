# 03: Support Per-Pattern Fixed +20% Target Policy for Support Spring

**What to build:** Per ADR 0001, extend target resolution, Backtrader execution simulation, and trade-plan generation so confirmed **Support Spring** (`support_spring`) signals without structural measured targets execute with a fixed `+20%` take-profit above actual entry fill and the uniform `-8%` stop-loss, while all other buy patterns continue using their frozen first measured target unchanged.

**Blocked by:** None (can start immediately)

**Status:** done

- [x] A confirmed `support_spring` signal with empty structural targets is accepted (not rejected as missing measured target) and receives a fixed `+20%` take-profit limit and `-8%` stop-loss relative to actual entry fill in simulation.
- [x] Trade-plan generation produces a valid `CONSIDER_BUY` plan for a same-day confirmed `support_spring` signal with explicit `+20%` target metadata and `-8%` stop metadata.
- [x] All existing buy patterns (`pure_neckline_bottom`, `triangle_bottom`, `bull_flag`, `w_bottom`, `inverse_head_shoulders`) preserve bit-exact frozen first measured-target behavior and existing tests remain green.
- [x] Dedicated tests verify OCO take-profit (`+20%`), stop-loss (`-8%`), gap fills, and trade-plan output for `support_spring`.
