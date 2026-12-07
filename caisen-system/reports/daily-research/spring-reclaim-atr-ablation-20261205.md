# Support Spring Reclaim `x × prev_ATR` Close-Buffer Ablation Report

- **Date:** 2026-12-07
- **Universe:** `daily_800_stock_200_etf_v1` (800 stocks + 200 ETFs = 1,000 accounts, `--date-to 2026-12-05`, `--recognizer boundary_first`, `--workers 8`)
- **Controlled Variable:** `support_spring_reclaim_buffer_atr` (`x ∈ {0.0, 0.5, 0.75, 1.0}`), changing only the reclaim close condition to `close_curr > floor + max(2 * tick_size, x * prev_ATR)`. Breakdown entry (`close_curr < floor`) and minimum dip depth (`>= 0.5 * atr_at_low`) were held strictly constant.
- **Production Default Status:** Untouched (`production_default_recognition_config()` remains at `x = 0.0` pending review).

---

## 1. Overall Portfolio Comparison (1,000 Accounts, 0 Failures Across All Runs)

| Config | Trades | Signals | Win Rate | Net PnL (¥) | Cum. Return | PF | MaxDD | Return / MaxDD | Capital Util. | Runtime |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **V6 Baseline** (no `support_spring`) | 6,965 | 11,697 | 32.99% | ¥10,591,467.13 | 10.59% | 1.2575 | 1.99% | 5.32 | 2.09% | 3,561s |
| **`x = 0.0`** (`floor + 2 ticks`) | 21,998 | 36,618 | 34.28% | ¥42,671,933.94 | 42.67% | 1.2824 | 8.15% | 5.24 | 8.26% | 418.55s |
| **`x = 0.5`** (`0.5 × prev_ATR`) | 20,178 | 32,971 | 34.51% | **¥43,720,673.03** | **43.72%** | 1.3195 | 7.40% | 5.91 | 7.67% | 419.68s |
| **`x = 0.75`** (`0.75 × prev_ATR`) | 19,106 | 30,941 | 34.73% | ¥43,295,400.44 | 43.30% | 1.3335 | 6.75% | 6.41 | 7.22% | 422.60s |
| **`x = 1.0`** (`1.0 × prev_ATR`) | 18,001 | 28,937 | **34.91%** | ¥41,353,424.94 | 41.35% | **1.3404** | **6.37%** | **6.49** | 6.75% | 410.65s |

---

## 2. Standalone `support_spring` Performance & Stock/ETF Split

| Config | `support_spring` Trades (Sigs) | WR | Net PnL (¥) | PF | Avg Hold | Exits (TP / SL / EOP) | Stocks (Trades · PF · Net PnL) | ETFs (Trades · PF · Net PnL) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| **`x = 0.0`** | 16,386 (25,094) | 35.24% | ¥34,591,151.88 | 1.3169 | 45.5d | 5,599 / 10,504 / 283 | 15,804 · 1.3221 · ¥34,255,684.64 | 582 · 1.1196 · ¥335,467.24 |
| **`x = 0.5`** | 14,674 (21,433) | 35.63% | **¥36,288,914.68** | 1.3787 | 46.4d | 5,091 / 9,327 / 256 | 14,132 · 1.3836 · ¥35,766,955.22 | 542 · 1.2017 · ¥521,959.46 |
| **`x = 0.75`** | 13,629 (19,413) | 35.97% | ¥35,384,407.55 | 1.3968 | 46.2d | 4,779 / 8,614 / 236 | 13,122 · 1.4032 · ¥34,979,383.59 | 507 · 1.1673 · ¥405,023.96 |
| **`x = 1.0`** | 12,559 (17,423) | **36.29%** | ¥33,363,105.27 | **1.4081** | 46.3d | 4,459 / 7,904 / 196 | 12,096 · **1.4112** · ¥32,719,365.50 | 463 · **1.2941** · ¥643,739.76 |

---

## 3. Noise-Filtering Diagnostics (`<= 3d` Flash & `< 2%` Shallow Breakdowns)

| Config | `<= 3d` Flash Sigs (Share) | `<= 3d` Trades · WR · PF · Net PnL | `< 2%` Shallow Sigs (Share) | `< 2%` Trades · WR · PF · Net PnL | Normal (`>3d` & `>=2%`) Trades · WR · PF · Net PnL |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`x = 0.0`** | 8,399 (33.5%) | 6,165 · 34.14% · 1.262 · ¥11,255,931.15 | 2,711 (10.8%) | 1,317 · 26.80% · **0.983 · -¥167,007.21** | 9,729 · 36.41% · 1.378 · ¥23,641,413.69 |
| **`x = 0.5`** | 4,222 (19.7%) | 3,223 · 34.94% · 1.356 · ¥7,659,992.72 | 2,179 (10.2%) | 1,127 · 27.60% · **1.040 · +¥334,201.12** | 10,769 · 36.38% · 1.411 · ¥28,527,205.68 |
| **`x = 0.75`** | 2,670 (13.8%) | 2,106 · 35.71% · 1.368 · ¥5,139,918.84 | 1,870 (9.6%) | 1,058 · 29.11% · **1.049 · +¥373,408.87** | 10,762 · 36.56% · 1.434 · ¥30,192,334.96 |
| **`x = 1.0`** | 1,727 (9.9%) | 1,395 · 35.20% · 1.353 · ¥3,300,537.93 | 1,655 (9.5%) | 994 · 31.09% · **1.147 · +¥1,025,468.74** | 10,385 · 36.89% · 1.438 · ¥29,327,341.15 |

### Key Takeaways from Diagnostics
1. **`< 2%` shallow noise turns from net-losing (`PF 0.983`, `-¥167k`) to net-profitable across all `x > 0`**, reaching `PF 1.147` (`+¥1.03M`) at `x = 1.0`.
2. **`<= 3` calendar-day flash break/reclaims drop by 49.7% (`x = 0.5`), 68.2% (`x = 0.75`), and 79.4% (`x = 1.0`)**, while their PF improves from `1.262` to `1.353–1.368`.
3. **Normal setups (`> 3d` & `>= 2%`) expand in both volume and quality** (`9,729` -> `10,762–10,769` trades; Net PnL `¥23.64M` -> `¥30.19M` at `x = 0.75`; PF `1.378` -> `1.434–1.438`) because weak immediate bounces no longer fire prematurely.

---

## 4. Displacement Impact on `pure_neckline_bottom`

| Config | `pure_neckline_bottom` Trades | WR | Net PnL (¥) | PF | Baseline Entries Displaced (of 4,834) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **V6 Baseline** | 4,834 | 32.52% | ¥8,331,312.22 | 1.2930 | — |
| **`x = 0.0`** | 3,693 | 30.52% | ¥5,834,734.28 | 1.2102 | 1,658 (34.3%) |
| **`x = 0.5`** | 3,588 | 30.21% | ¥5,584,764.32 | 1.2074 | 1,740 (36.0%) |
| **`x = 0.75`** | 3,565 | 30.69% | ¥5,944,298.71 | 1.2239 | 1,738 (36.0%) |
| **`x = 1.0`** | 3,531 | 30.90% | ¥6,146,818.56 | 1.2376 | 1,755 (36.3%) |

---

## 5. Summary & Selection Trade-Off

- **`x = 0.5` (Peak Net PnL):** Maximizes total portfolio Net PnL (**¥43.72M**, `+¥1.05M` vs `x=0.0`) and `support_spring` Net PnL (**¥36.29M**), while lifting portfolio PF (`1.2824 -> 1.3195`) and cutting MaxDD (`8.15% -> 7.40%`).
- **`x = 0.75` (Balanced Sweet Spot):** Retains **99.0%** of peak Net PnL (**¥43.30M**, still `+¥0.62M` above `x=0.0`), cuts MaxDD further to **6.75%** (`Ret/DD = 6.41`), and reaches `support_spring` PF **1.3968** (`1.4032` stocks).
- **`x = 1.0` (Highest Quality / Lowest Risk, Aligned with `pure_neckline_bottom`):** Highest portfolio PF (**1.3404**), lowest MaxDD (**6.37%**, `Ret/DD = 6.49`), highest `support_spring` PF (**1.4081**; ETF PF **1.2941**), and `< 2%` shallow bucket at **PF 1.147**, at a cost of `-¥1.32M` Net PnL vs `x = 0.0` (`-¥2.37M` vs `x = 0.5`).
