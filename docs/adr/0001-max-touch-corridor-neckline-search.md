# Max-Touch Supply-Corridor Neckline Search with High-Tip Fit

We are replacing two-point seed enumeration plus residual-driven WLS refit with a global **Max-Touch High-Tip Fit** search over **Supply Corridors**, paired with **Body-Strict Coverage**, an unlimited-count `1.0 ATR` **Wick Piercing Cap**, and an **Annualized Neckline Slope** (`[-25%/year, +5%/year]`, cumulative guardrail `[-35%, +8%]`, zero forced flattening). This aligns line drawing directly with Caisen's "点多为主，上下影线自然舍去" principle while ensuring a line never drops touches or drifts into candle bodies.

## Considered Options

- **Keep `v4_refit` (two-point `pair_direct` + gated unconstrained WLS)**: Rejected because unconstrained WLS minimizes squared residual rather than maximizing **Independent Touch** count, cannot discover 4+ touch lines when no two-point seed survives strict coverage, and still enforces a hard 2-bar wick-pierce count limit.
- **`v5_corridor_mixed` (hard endpoint corridor WLS + `high_body` / `body_high` / `corridor_flat`)**: Rejected after 1,000-symbol backtesting showed endpoint clamping degraded `inlier_refit` (PF `1.373` -> `1.206`) and `body_high` diluted overall PF (`1.104`), while remaining dependent on two-point seeds.
- **1D KDE horizontal fast-track**: Rejected after 1,000-symbol backtesting showed 54 trades at `12.96%` win rate, PF `0.419`, and `-¥222,054` net PnL.

## Consequences

- **Strict causality preserved**: Polygon constraints, cutting-plane non-touch bar checks, and **High-Tip Fit** only inspect bars up to the candidate's **Frozen Neckline** confirmation index; future bars never alter an earlier line.
- **Isolated rollout**: The new recognizer path lives under a dedicated experiment profile (`pure_neckline_bottom_v6_max_touch`) with a distinct cache key; prior profiles (`v1`–`v5`) and the production default (`v4_refit`) remain unchanged until verified by a 1,000-symbol historical comparison.
