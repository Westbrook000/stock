# 02: Run 1,000-Symbol Daily Ablation & Gate Verdict for Bull Flag A1

**What to build:** Execute the fixed 1,000-symbol (800 stocks + 200 ETFs) full-history daily ablation comparing the V6 production baseline against V6 + Bull Flag A1, evaluate the results against the Stage 1 promotion gate, and record an explicit pass or reject verdict for Stage 2.

**Blocked by:** 01: Experimentally Gate Bull Flag on Minimum 15% Flagpole Gain (A1)

**Status:** done

- [x] Full-history 1,000-symbol daily research backtest completes with 1,000/1,000 accounts and 0 failures under the Bull Flag A1 experiment profile.
- [x] A reproducible comparison report contrasts baseline vs. A1 across total portfolio metrics (trades, win rate, net PnL, profit factor, max drawdown) and `bull_flag` standalone metrics (split by stocks vs. ETFs).
- [x] An explicit Stage 1 gate verdict is recorded: pass only if standalone `bull_flag` profit factor exceeds `1.063` and overall portfolio net PnL and profit factor do not regress; otherwise reject A1 from Stage 2 promotion.

## Comments

- **Run (`pure_neckline_bottom_v6_flag_a1`, `--date-to 2026-12-05`)**: Completed `1,000/1,000` accounts (`0` failures) in `170.84s` (`reports/daily-research/full1000-pure-v6-flag-a1-20261205`).
- **Portfolio vs V6 Baseline**: `6,839` trades (vs `6,965`), WR `32.46%` (vs `32.99%`), Net PnL `¥10,662,311.76` (vs `¥10,591,467.13`), PF `1.2614` (vs `1.2575`), MaxDD `1.96%` (vs `1.99%`).
- **Standalone `bull_flag` (Tagged)**: `1,569` trades (`1,657` signals), WR `34.29%` (vs `36.57%`), Net PnL `¥537,965.95` (vs `¥593,175.23`), PF **`1.057`** (vs `1.061` tagged / `1.063` gate). Stocks: `1,483` trades, WR `34.39%`, PF `1.059`, `¥527,723.08`; ETFs: `86` trades, WR `32.56%`, PF `1.021`, `¥10,242.87` (down from `128` trades, PF `1.278`, `¥147,312.59`).
- **Verdict: REJECT** — Standalone `bull_flag` PF (`1.057`) failed the `> 1.063` gate; do not promote A1 to Stage 2. See `caisen-system/reports/daily-research/stage1-ablation-v6-vs-flag-a1-vs-support-spring-20261205.md`.
