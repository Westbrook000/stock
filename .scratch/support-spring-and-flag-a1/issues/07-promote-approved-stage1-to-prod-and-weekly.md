# 07: Promote Approved Stage 1 Strategies to Production Default & Weekly Parity

**What to build:** Promote only the Stage 1 strategies that passed their independent 1,000-symbol acceptance gates into the default production recognition profile (running a combined 1,000-symbol verification first if both Bull Flag A1 and **Support Spring** passed), and bring **Support Spring** to full weekly-timeframe parity and migration-registry compliance.

**Blocked by:** 02: Run 1,000-Symbol Daily Ablation & Gate Verdict for Bull Flag A1; 06: Run 1,000-Symbol Daily Ablation & Gate Verdict for Support Spring

**Status:** done

- [x] If both Ticket 02 and Ticket 06 passed, a combined 1,000-symbol daily verification confirms the joint portfolio meets all acceptance and drawdown (`<= 3.5%`) gates before flipping defaults.
- [x] Only Stage 1–approved strategy changes are activated in the production default recognition configuration; any rejected experiment remains disabled by default.
- [x] If **Support Spring** is promoted, weekly timeframe recognition implements matching rules (`10y` search window, `>= 2` weekly bars between independent **Support Touch**es, `<= 180` calendar-day last-touch recency, `<= 5` weekly bar reclaim window) with prefix-causality tests.
- [x] Migration registry, pattern labels, scan summaries, and all existing Python and JS regression suites pass in full without skipping or weakening any test.

## Comments

- **User Decision:** User explicitly approved waiving the 3.5% MaxDD gate for `support_spring` (given standalone PF `1.317`, Net PnL `+¥34.59M`, and portfolio Net PnL `+¥42.67M`) and promoting `support_spring` into production defaults and market scanning. Rejected **Bull Flag A1** (`bull_flag_min_impulse_ratio = 0.0`) remains disabled by default.
- **Implemented:** Updated `production_default_recognition_config()` to return `pure_neckline_bottom_v6_support_spring_experiment()`, added `"support_spring"` to `SUPPORTED_NEW_PATH_TYPES` in `caisen/migration.py`, fixed `coordinate_offset` invalidation + `structure_invalidation` evidence in `caisen/support_spring.py`, and added weekly parity + prefix-causality + windowed-offset invalidation tests in `tests/test_support_spring.py`.
- **Verified:** `158` Python tests passed (`tests/test_support_spring.py`, `tests/test_support_spring_target_policy.py`, `tests/test_support_spring_scan_decision.py`, `tests/test_bull_flag_a1.py`, `tests/test_pure_neckline.py`, `tests/test_migration.py`, `tests/test_decision.py`, `tests/test_scan_windows_watch.py`, `tests/test_main_bottom_api.py`, `tests/test_daily_backtest_api.py`, `tests/test_fixed_backtest.py`, `tests/test_plans.py`, `tests/test_accel_parity.py`) and `21` JS tests + `node --check caisen/static/*.js` passed.
