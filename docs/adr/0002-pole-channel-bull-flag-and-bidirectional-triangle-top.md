# Pole-Channel Bull Flag V2 and Bi-Directional Converging Triangle Top

We replace `bull_flag`'s brittle 5-pivot `1.5 ATR` ZigZag detector with a max-ER **Flagpole** plus 1D minimum-width **Parallel Flag Channel** solver (retaining `pending_prior_high` unlock for apples-to-apples Phase 1 A/B ablation while fixing the `boundary + impulse` vs `pullback_low + impulse` target mismatch), and we migrate **Converging Triangle Top** (`triangle_top`) into the causal engine as a bi-directional converging wedge whose upward **Buffered Breakout** emits a bullish buy signal and whose downward breakdown invalidates the candidate without emitting buy or risk alerts.

## Considered Options

- **Rename upward-breaking `triangle_top` to `bull_pennant`**: Rejected to preserve the codebase's existing `triangle_top` taxonomy across `patterns.py`, `rules/patterns.v2.json`, and UI labels while determining bullish vs. invalidation outcome from the causal breakout direction.
- **Gate `triangle_top` with an absolute historical high-position threshold (`>= 0.65`)**: Rejected because Phase 1 treats `triangle_top` upward breakouts as bullish continuation buys; a high-zone gate would suppress valid mid-to-low-position breakouts after an initial **Prior Rally** (instead, `prior_position_ratio` is recorded in evidence for attribution).
- **Two-stage `bull_flag` backtest entry (wait for `close > hi0` before buying)**: Deferred to preserve Phase 1 A/B comparability with V7 and match the source book's channel-breakout entry rule; clearing `hi0` is surfaced purely as an informational **Prior-High Confirmation** tag in market scans.

## Consequences

- **Strict causality preserved**: **Flagpole**, **Prior Rally**, **Parallel Flag Channel**, and **Converging Triangle Top** boundaries only inspect bars strictly prior to the breakout bar and lock on confirmation via **Consumed Boundary Phase**.
- **Isolated rollout**: Both recognizers are gated behind explicit `RecognitionExperimentConfig` flags (`bull_flag_v2_mode` and `triangle_top_mode`) and V8 experiment profiles (`v8_pole_patterns_only`, `pure_neckline_bottom_v8_pole_patterns`) so V1–V7 baselines remain reproducible.
