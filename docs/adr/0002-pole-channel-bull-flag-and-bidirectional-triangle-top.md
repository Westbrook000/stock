# Pole-Channel Bull Flag V2 and Bi-Directional Converging Triangle Top

We replace `bull_flag`'s brittle 5-pivot `1.5 ATR` ZigZag detector with a max-ER **Flagpole** plus 1D minimum-width **Parallel Flag Channel** solver, and we migrate **Converging Triangle Top** (`triangle_top`) into the causal engine as a bi-directional converging wedge whose upward **Buffered Breakout** emits a bullish buy signal and whose downward breakdown invalidates the candidate without emitting buy or risk alerts.

## Considered Options

- **Rename upward-breaking `triangle_top` to `bull_pennant`**: Rejected to preserve the codebase's existing `triangle_top` taxonomy across `patterns.py`, `rules/patterns.v2.json`, and UI labels while determining bullish vs. invalidation outcome from the causal breakout direction.
- **Gate `triangle_top` with an absolute historical high-position threshold (`>= 0.65`)**: Rejected because Phase 1 treats `triangle_top` upward breakouts as bullish continuation buys; a high-zone gate would suppress valid mid-to-low-position breakouts after an initial **Prior Rally** (instead, `prior_position_ratio` is recorded in evidence for attribution).
- **Two-stage `bull_flag` backtest entry (wait for `close > hi0` before buying)**: Deferred; the buffered channel breakout remains the entry event. The measured objective stays locked until a later close strictly clears `hi0`, matching the source book's measurement stage.

## Consequences

- **Strict causality preserved**: **Flagpole**, **Prior Rally**, **Parallel Flag Channel**, and **Converging Triangle Top** boundaries only inspect bars strictly prior to the breakout bar and lock on confirmation via **Consumed Boundary Phase**.
- **Flag geometry is fitted once**: Keep the first valid fitted **Parallel Flag Channel** fixed through later bars and confirmation retries; newly observed bars do not refit an established channel.
- **Prior-High Confirmation unlocks measurement**: A buffered channel breakout can still trigger entry before `hi0`, but its measured target remains pending until a completed close strictly exceeds the **Flagpole** peak.
- **Isolated rollout**: Both recognizers are gated behind explicit `RecognitionExperimentConfig` flags (`bull_flag_v2_mode` and `triangle_top_mode`) and V8 experiment profiles (`v8_pole_patterns_only`, `pure_neckline_bottom_v8_pole_patterns`) so V1–V7 baselines remain reproducible.
