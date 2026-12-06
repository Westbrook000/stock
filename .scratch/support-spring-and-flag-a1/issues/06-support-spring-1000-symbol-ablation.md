# 06: Run 1,000-Symbol Daily Ablation & Gate Verdict for Support Spring

**What to build:** Execute the fixed 1,000-symbol (800 stocks + 200 ETFs) full-history daily ablation comparing the V6 production baseline against V6 + **Support Spring**, evaluate all Stage 1 return and risk gates, and publish an explicit go/no-go verdict for Stage 2.

**Blocked by:** 05: Enforce Support Spring Low-Position, Recency, No-Nesting & Same-Day Priority

**Status:** done

- [x] Full-history 1,000-symbol daily research backtest completes with 1,000/1,000 accounts and 0 failures under the **Support Spring** experiment profile.
- [x] A reproducible comparison and diagnostic report breaks down total portfolio performance, `support_spring` standalone metrics (stocks vs. ETFs, trade frequency, stop/target outcomes), and displacement impact on `pure_neckline_bottom` entries.
- [x] An explicit Stage 1 gate verdict is recorded against all thresholds: standalone `support_spring` net PnL > 0 and profit factor `>= 1.15`, clear portfolio net PnL lift over baseline, overall profit factor `>= 1.23`, portfolio max drawdown `<= 3.5%`, and full test suite green.

## Comments

- **Run (`pure_neckline_bottom_v6_support_spring`, `--date-to 2026-12-05`)**: Completed `1,000/1,000` accounts (`0` failures) in `418.55s` (`reports/daily-research/full1000-pure-v6-support-spring-20261205`).
- **Portfolio vs V6 Baseline**: `21,998` trades (vs `6,965`), WR `34.28%` (vs `32.99%`), Net PnL `¥42,671,933.94` (`+302.9%` vs `¥10,591,467.13`), PF `1.2824` (vs `1.2575`, clears `>= 1.23`), MaxDD **`8.15%`** (FAILS `<= 3.5%` gate).
- **Standalone `support_spring` (Tagged)**: `16,386` trades (`25,094` signals), WR `35.24%`, Net PnL `¥34,591,151.88` (> 0 PASS), PF `1.317` (>= 1.15 PASS); exits `5,599` TP / `10,504` SL / `283` EOP. Stocks: `15,804` trades, WR `35.34%`, PF `1.322`, `¥34,255,684.64`; ETFs: `582` trades, WR `32.47%`, PF `1.120`, `¥335,467.24`.
- **Displacement Impact**: `1,658 / 4,834` (`34.3%`) baseline `pure_neckline_bottom` entries displaced (`pure_neckline_bottom` dropped to `3,693` trades, PF `1.210`, `¥5,834,734.28`).
- **Verdict: REJECT (Risk Gate)** — Return and standalone quality thresholds passed, but portfolio MaxDD (`8.15%`) exceeded `<= 3.5%`. Hold Stage 2 pending user decision on tighter filtering vs risk-gate adjustment. See `caisen-system/reports/daily-research/stage1-ablation-v6-vs-flag-a1-vs-support-spring-20261205.md`.
