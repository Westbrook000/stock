# Stage 1 Daily Ablation Report: V6 Baseline vs. Bull Flag A1 vs. Support Spring

- **Date:** 2026-12-06
- **Universe:** `daily_800_stock_200_etf_v1` (800 stocks + 200 ETFs = 1,000 accounts, `--date-to 2026-12-05`, `--recognizer boundary_first`, `--workers 8`)
- **Production Default Status:** Untouched (`production_default_recognition_config()` remains `pure_neckline_bottom_v6_max_touch_experiment()`).
- **Runs Compared:**
  1. **V6 Baseline (`pure_neckline_bottom_v6_max_touch`)**: `reports/daily-research/full1000-pure-neckline-v6-max-touch-20261205` (1,000/1,000 accounts, 0 failures, 3,561s)
  2. **Ticket 02 — Bull Flag A1 (`pure_neckline_bottom_v6_flag_a1`)**: `reports/daily-research/full1000-pure-v6-flag-a1-20261205` (1,000/1,000 accounts, 0 failures, 170.84s)
  3. **Ticket 06 — Support Spring (`pure_neckline_bottom_v6_support_spring`)**: `reports/daily-research/full1000-pure-v6-support-spring-20261205` (1,000/1,000 accounts, 0 failures, 418.55s)

---

## 1. Stage 1 Gate Verdicts

| Ticket | Experiment | Verdict | Gate Summary |
| :--- | :--- | :--- | :--- |
| **Ticket 02** | `pure_neckline_bottom_v6_flag_a1` (`impulse / lo0 >= 0.15`) | **REJECT** | Standalone `bull_flag` PF dropped to **1.057** (below `> 1.063` gate and below baseline `1.061`). Portfolio lift (`+¥70,845`) came solely from displacing/unblocking 22 `pure_neckline_bottom` trades, while ETF `bull_flag` PF collapsed from `1.278` to `1.021`. |
| **Ticket 06** | `pure_neckline_bottom_v6_support_spring` (Horizontal Support Floor + `+20%` TP / `-8%` SL) | **REJECT (Risk Gate)** | Return & standalone quality gates **PASSED** (`support_spring` PF **1.317** >= 1.15, Net PnL **+¥34,591,152**, Portfolio Net PnL **+¥42,671,934** [+302.9%], Portfolio PF **1.282** >= 1.23), but **Portfolio MaxDD reached 8.15%** (exceeding the **`<= 3.5%`** gate) due to high trade volume (`16,386` new trades, 8.26% capital utilization) and `34.3%` displacement (`1,658 / 4,834`) of `pure_neckline_bottom` entries. |

---

## 2. Overall Portfolio Comparison

*Note: Overall portfolio numbers come directly from `run-manifest.json` (`summary`), where each executed trade is counted once. Per-pattern tables in Sections 3–4 count every `pattern_types` tag on a trade (`multi_tag_trade_count`: 102 in `flag_a1`, 115 in `support_spring`).*

| Metric | V6 Baseline | Bull Flag A1 (`flag_a1`) | Delta vs V6 | Support Spring (`support_spring`) | Delta vs V6 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Accounts (Success / Fail) | 1,000 / 0 | 1,000 / 0 | — | 1,000 / 0 | — |
| Signals | 11,697 | 11,522 | -175 (-1.5%) | 36,618 | +24,921 (+213.1%) |
| Executed Trades | 6,965 | 6,839 | -126 (-1.8%) | 21,998 | +15,033 (+215.8%) |
| Win Rate | 32.99% | 32.46% | -0.53 pp | 34.28% | +1.28 pp |
| Net PnL (¥) | ¥10,591,467.13 | ¥10,662,311.76 | +¥70,844.63 (+0.67%) | ¥42,671,933.94 | +¥32,080,466.81 (+302.89%) |
| Cumulative Return | 10.59% | 10.66% | +0.07 pp | 42.67% | +32.08 pp |
| Profit Factor | 1.2575 | 1.2614 | +0.0039 | 1.2824 | +0.0249 |
| Max Drawdown | 1.99% | 1.96% | -0.03 pp | **8.15%** | **+6.16 pp (FAIL > 3.5%)** |
| Avg PnL / Trade | ¥1,520.67 | ¥1,559.05 | +¥38.38 | ¥1,939.81 | +¥419.14 |
| Capital Utilization | — | 2.04% | — | 8.26% | — |
| Wall Runtime | 3,561s | 170.84s | -95.2% | 418.55s | -88.2% |

### Stock vs. ETF Overall Breakdown

| Universe Slice | V6 Baseline | Bull Flag A1 (`flag_a1`) | Support Spring (`support_spring`) |
| :--- | :--- | :--- | :--- |
| **Stocks (800)** | 6,679 trades · WR 32.58% · PF 1.250 · ¥9,971,518.45 | 6,594 trades · WR 32.32% · PF 1.256 · ¥10,135,289.09 | 21,221 trades · WR 34.26% · PF 1.284 · ¥41,854,550.53 |
| **ETFs (200)** | 286 trades · WR 42.66% · PF 1.477 · ¥619,948.68 | 245 trades · WR 36.33% · PF 1.422 · ¥527,022.67 | 777 trades · WR 34.75% · PF 1.221 · ¥817,383.41 |

---

## 3. Ticket 02 Diagnostic: Bull Flag A1 (`impulse / lo0 >= 0.15`)

### Standalone `bull_flag` Performance (Tagged Trades)

| Slice | V6 Baseline `bull_flag` | `flag_a1` `bull_flag` | Delta |
| :--- | :--- | :--- | :--- |
| **All `bull_flag`** | 1,690 trades (1,796 sigs) · WR 36.57% · PF **1.061** · ¥593,175.23 | 1,569 trades (1,657 sigs) · WR 34.29% · PF **1.057** · ¥537,965.95 | -121 trades · -2.28 pp WR · **-0.004 PF** · -¥55,209.28 |
| **Stocks** | 1,562 trades · WR 35.60% · PF 1.048 · ¥445,862.64 | 1,483 trades · WR 34.39% · PF 1.059 · ¥527,723.08 | -79 trades · +0.011 PF · +¥81,860.44 |
| **ETFs** | 128 trades · WR 48.44% · PF 1.278 · ¥147,312.59 | 86 trades · WR 32.56% · PF 1.021 · ¥10,242.87 | -42 trades · -15.88 pp WR · **-0.257 PF** · -¥137,069.72 |

- **Exit Reasons (`bull_flag`)**: V6 (`614` TP, `1,067` SL, `6` EOP, `3` target-passed) vs `flag_a1` (`535` TP, `1,029` SL, `3` EOP, `2` target-passed).
- **Why Rejected**: A uniform 15% flagpole threshold disproportionately strips profitable ETF `bull_flag` setups (`PF 1.278 -> 1.021`, `-¥137k`), only marginally lifts stock `bull_flag` PF (`1.048 -> 1.059`), and causes overall `bull_flag` PF (`1.057`) to fall below the `> 1.063` gate.

---

## 4. Ticket 06 Diagnostic: Support Spring (`support_spring`)

### Per-Pattern Breakdown (Tagged Trades)

| Pattern | V6 Baseline | `support_spring` Run | Delta |
| :--- | :--- | :--- | :--- |
| **`support_spring`** | — | **16,386 trades** (25,094 sigs) · WR **35.24%** · PF **1.317** · **¥34,591,151.88** | New pattern |
| **`pure_neckline_bottom`** | 4,834 trades (9,370 sigs) · WR 32.52% · PF 1.293 · ¥8,331,312.22 | 3,693 trades (9,238 sigs) · WR 30.52% · PF 1.210 · ¥5,834,734.28 | **-1,141 net trades** · -0.083 PF · **-¥2,496,577.94** |
| **`triangle_bottom`** | 544 trades (726 sigs) · WR 27.57% · PF 1.611 · ¥2,110,064.03 | 488 trades (727 sigs) · WR 26.64% · PF 1.448 · ¥1,953,304.02 | -56 trades · -0.163 PF · -¥156,760.01 |
| **`bull_flag`** | 1,690 trades (1,796 sigs) · WR 36.57% · PF 1.061 · ¥593,175.23 | 1,547 trades (1,796 sigs) · WR 35.55% · PF 1.054 · ¥579,716.60 | -143 trades · -0.007 PF · -¥13,458.63 |

### `support_spring` Standalone Split (Stocks vs. ETFs)

| Slice | Trades | Win Rate | Net PnL (¥) | Profit Factor | Avg Hold (Days) | Exit Reasons |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Stocks** | 15,804 | 35.34% | ¥34,255,684.64 | 1.322 | 44.1 | `5,444` TP · `10,131` SL · `229` EOP |
| **ETFs** | 582 | 32.47% | ¥335,467.24 | 1.120 | 82.9 | `155` TP · `373` SL · `54` EOP |
| **Total** | **16,386** | **35.24%** | **¥34,591,151.88** | **1.317** | — | `5,599` TP · `10,504` SL · `283` EOP |

### `pure_neckline_bottom` Displacement Impact

- Baseline `pure_neckline_bottom` executed `(code, entry_date, signal_date)` entries: **4,834**
- Retained identically in `support_spring` run: **3,176** (65.7%)
- **Displaced from baseline:** **1,658** (`34.3%`) — primarily because `support_spring` triggers earlier near the floor and occupies the symbol's single-position slot when `pure_neckline_bottom` later breaks out.
- Newly unblocked / shifted `pure_neckline_bottom` entries: **517** (net `3,693` trades).

### Gate Threshold Scorecard (Ticket 06)

| Gate Criterion | Threshold | Observed | Status |
| :--- | :--- | :--- | :--- |
| 1,000-symbol run completion | 1,000 / 1,000 (0 fail) | 1,000 / 1,000 (0 fail) | PASS |
| Standalone `support_spring` Net PnL | > 0 | +¥34,591,151.88 | PASS |
| Standalone `support_spring` PF | >= 1.15 | 1.317 | PASS |
| Clear portfolio Net PnL lift vs V6 | > ¥10,591,467 | ¥42,671,933.94 (+302.9%) | PASS |
| Overall portfolio PF | >= 1.23 | 1.2824 | PASS |
| Overall portfolio Max Drawdown | <= 3.5% | **8.15%** | **FAIL** |
| Full test suite green | 0 failures | 89 Python + 20 JS passed | PASS |

---

## 5. Next-Step Recommendation (For User Decision)

1. **Ticket 02 (`bull_flag` A1)**: Close as **REJECTED** — do not promote to Stage 2 or production.
2. **Ticket 06 (`support_spring`)**: Strong standalone alpha (`PF 1.317`, `+¥34.59M`) and +303% portfolio PnL lift, but raw frequency (`16,386` trades) pushes portfolio MaxDD to `8.15%` (`> 3.5%`) and displaces `34.3%` of `pure_neckline_bottom` entries. Before considering Stage 2 (Tickets 07–08), decide whether to:
   - **(A)** Tighten `support_spring` selectivity (e.g. minimum touches `>= 3`, tighter low-position/reclaim filters, or `support_spring` position sizing/risk cap) in a Stage 1b ablation to bring MaxDD `<= 3.5%`, or
   - **(B)** Relax/re-evaluate the `3.5%` MaxDD gate given that capital utilization rose 4x (`2.0% -> 8.3%`) and return/DD ratio (`42.67% / 8.15% = 5.24`) is comparable to V6 (`10.59% / 1.99% = 5.32`).
