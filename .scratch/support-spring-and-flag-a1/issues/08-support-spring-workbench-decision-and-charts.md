# 08: Integrate Support Spring into Workbench Decision Engine & Interactive Charts

**What to build:** Wire promoted **Support Spring** signals end-to-end into live market scans, decision synthesis (`WATCH` and `CONSIDER_BUY`), trade-plan display, and interactive workbench K-line charts so users can scan, filter, inspect, and act on **Support Spring** setups alongside pure-neckline bottoms.

**Blocked by:** 07: Promote Approved Stage 1 Strategies to Production Default & Weekly Parity

**Status:** done

- [x] Decision synthesis assigns `WATCH` to a **Support Spring** candidate only after a valid breakdown (`<= 12%` depth, within active reclaim window) when the latest close sits within `<= 2.0 ATR14` below the **Support Floor**; un-broken floors do not trigger `WATCH`.
- [x] Same-day confirmed primary **Support Spring** signals produce `CONSIDER_BUY` with an explicit fixed `+20%` take-profit and `-8%` stop-loss plan; post-confirmation closes below the **Support Floor** transition the pattern to invalidated history.
- [x] Market scan filters, scan result rows, and detail charts render **Support Spring** cleanly, showing the horizontal **Support Floor**, **Support Touch** markers, and breakdown/reclaim lifecycle events on both daily and weekly views.
- [x] API, decision engine, workbench, and frontend JS test suites (including syntax checks) all pass cleanly.

## Comments

- **Implemented:** Exported breakdown-phase `support_spring` forming patterns via `SupportSpringTracker.export_forming_patterns` + `daily_incremental.py`; wired `support_spring` into `caisen/api.py` (`_STANDALONE_NEW_PATH_TYPES`) and `caisen/decision.py` (`_watch_candidates` and `_label`); added `support_spring` filter/labels/plan copy/evidence formatters/invalidation markup in `caisen/static/app.js` and `caisen/static/fixed-backtest-report.js`; added horizontal `水平支撑底`, `支撑触点N`, and `跌破起始`/`破底最低`/`收盘收回` chart geometry in `caisen/static/pattern-chart.js`.
- **Verified:** Added `tests/test_support_spring_scan_decision.py` and JS tests in `tests/js/pattern-chart.test.cjs` and `tests/js/scan-filters.test.cjs`; `158` Python tests, `21` JS tests, `node --check caisen/static/*.js`, and live `_analyze_scan_instrument` smoke check all passed.
