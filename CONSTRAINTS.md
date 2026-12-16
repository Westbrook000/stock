# Caisen system quality constraints

Last reviewed: 2026-10-27. User decision: additional quality dimensions are recorded but do not block work.

## Always enforced

- Every behavior change has a focused regression test written before implementation.
- The focused tests and complete project test suite must pass before reporting the work as complete.
- Never delete, skip, or weaken an existing assertion to make a check pass without recording the reason and scope here.
- Preserve causal time boundaries: a pattern detected from an input prefix may use only bars in that prefix; appending future bars must not rewrite already-known pivots or events.
- Human-label calibration tools and records are retired; do not add blind-review pages, export human labels, or claim accuracy from deleted calibration records.
- Do not trigger full-universe network refreshes as a build or verification step.
- Use the executable [market release checks](docs/agents/market-release.md) for full-history performance and local server verification.

## Enforced checks

| Dimension | Rule | Check | When |
|---|---|---|---|
| Regression behavior | All tests pass; new behavior has focused tests | `scripts/check_tests.sh` | Task end and CI |
| Frontend typecheck, tests & build | React TypeScript compiles, unit tests pass, and Vite bundle builds | `scripts/check_tests.sh` (`npm --prefix frontend run typecheck`, `test`, `build`) | Task end and CI |
| Calibration retirement | No human-label calibration runtime, UI, or stored label artifacts remain after the approved migration | `SPEC-manual-review-retirement.md` | Any future change to pattern-evaluation workflow |

## Measured, not enforced

| Metric | Current baseline | Direction |
|---|---|---|
| Full test count | See the test gate result | Deletions and skips require recorded scope and authorization |
| Coverage | Not currently collected | Measure before setting a gate |
| External security scan | Not configured | Record findings if run; do not block work |
| Performance / accessibility | Not currently measured | Record findings; do not block work |

## Exceptions

2026-12-14 user-approved gate migration. Base commit `1479090d5e87593a1f2c68f3efe73d050f0119b7`, command `python -m pytest -q --tb=no`. The recorded baseline has 693 passes, 3 skips and 27 failures. Remove the 27 failing test functions and 12 additional functions dedicated to the older A1, V2 or max-touch flag profiles. Retain the shared OHLC builders and current unified flag execution, reentry, dynamic exit and API regressions.

The clean-checkout CI suite omits historical market cases only when their individual local CSV input is missing. Three archival audit modules likewise require their untracked research script. These tests execute normally in workspaces with those inputs. The official XSHG calendar and the two self-contained case fixture CSVs are versioned so calendar and portable case tests run in CI.

2026-10-27 user-approved feature retirement: remove tests exclusively covering deleted manual review, calibration, arbitrary cutoff replay, refresh recovery, old refresh hash/coverage validation, and pre-scan filters. Replace retained behavior assertions with current API/calendar/ambiguity tests; preserve prefix-causality and trading arithmetic assertions. Test-count decrease from retiring these features is authorized and is not evidence of lower detection quality.

2026-10-29 user-approved scope exception: create a new independent 120-case blind pattern review and preserve its newly generated labels and artifacts for that review only. This does not authorize restoring deleted historical calibration records, the retired calibration tools, or the old review UI.

2026-10-29 user-approved performance change: replace the scan's 10-thread analysis pool with up to 10 spawn-based processes after a same-instrument benchmark showed threads slower than serial and processes materially faster. Pattern rules and result scope stay unchanged; the parent process retains all SQLite writes. Spawn workers receive the market root explicitly and may use materially more memory, so record process-tree RSS in the performance report and do not claim a full-market runtime from the 10-instrument sample.

2026-11-01 user-approved strategy retirement: keep only daily four-shape, next-open, actual-fill 8% stop / 20% target, zero-cost, 100,000-per-symbol Backtrader execution. Retire executable baseline-v1, old main-parent-v2 strategy selection, weekly backtest, 7% structural-risk / 2R entry gates, structural stops and measured-target exits. Tests exclusively asserting those retired behaviors must be replaced by explicit rejection or fixed-policy assertions; do not remove causal-prefix, geometry or ledger invariants. Historical reports remain readable. Daily recognition now uses continuous ATR/pivot state with a five-year geometry window; record differences from old window-reset calculations. Multi-threading is explicitly requested for this backtest, without changing market-scan multiprocessing.

2026-11-04 user-approved candidate pressure-pivot change: confirm candidate resistance pivots only after a causal close reversal of 2 ATR, in both batch and incremental recognition. This changes candidate dates and potentially pattern/signal dates; retain exact 1 ATR reference expectations as explicit reference tests where outputs differ, and add exact 2 ATR outcomes with the cause recorded. Independent neckline-test departure (1 ATR), breakout buffer (1 prior ATR), and formation coverage rules remain unchanged. Tag new candidate pressure points with the configured reversal scale; untagged structural pivots remain usable for geometry only. Bump rule/engine metadata so old performance qualifications cannot silently certify this rule version; preserve archived reports.

2026-11-05 user-approved recross correction: a first buffered close above a frozen neckline consumes that same complete structure/boundary phase. If it occurs before the structure's maturity date, it is permanently rejected and a later recross of the equivalent frozen line cannot produce a buy; if it is the first eligible mature breakout, retain that confirmation and suppress repeat signals from the same phase. Distinct supported pressure lines and new complete structure anchors remain eligible. The corrected 600108 first-1200-bar regression intentionally changes from five v8 outputs to two: 1998-03-13 repeats the 1998-02-25 triangle boundary; 1999-06-28 is the first buffered cross before its six-month maturity; 1999-12-07 recrosses a boundary first crossed on 1999-06-21 before maturity. Retain 1998-02-25 and 2002-06-24. The 159718 direct-session regression uses production ETF tick 0.01 and consumes the 2023-09-22 / 2024-02-05 / 2024-11-22 IHS phase on 2025-04-01 (line slope -0.00024299065, intercept 0.91256075, 0.02 tolerance); the 2025-05-21 boundary projects within that frozen tolerance at the consumed phase's comparison indices and is suppressed in continuous streaming. Retain the distinct 2025-04-01 IHS and 2025-05-29 W. The bounded `detect_main_bottoms` batch replay still emits its 2025-05-21 IHS as the first buffered cross in its own prefix/ATR context; this pre-existing batch/stream history difference is documented and not forced into payload parity. Historical evidence from consumed phases is required; do not weaken the existing geometry, prefix-causality, weak-crossing, or batch/stream assertions.

2026-12-14 user-approved independent per-pattern backtest (ADR 0006): replace the single-position-per-symbol `position_already_open` constraint and same-day `multi_tag` signal merging with **Independent Pattern Trade** execution under **Fixed-Notional Evaluation** (`100,000` fixed notional per `pattern_id`). `DailyRecognitionSession` signal payloads remain unchanged for market scanning; the backtest expands `signal["patterns"]` 1:1 by `pattern_id`, preserves **Consumed Boundary Phase** deduplication and `bull_flag` `flag_pole_accounts` post-stop re-entry rules, and adds `avg_return_pct`, `avg_r_multiple`, `take_profit_rate`, and `stop_loss_rate` to trade/shape metrics. Update `test_primary_signal_target_is_not_borrowed_from_a_sibling_shape` and `test_runner_cuts_off_future_bars_and_writes_once_with_grouped_metrics` to assert independent per-pattern trades while preserving causal-prefix, T+1, 8% stop, and target invariants.

2026-12-16 user-approved SQLite fallback & summary-script retirement (ADR 0007): retire raw `sqlite3` DDL, migrations, `connect()`, `database_path()`, and `CAISEN_DB` fallback from `caisen/store.py` and `caisen/storage/__init__.py` so all persistence routes 100% through `StorageRepository`; default pytest runs in `tests/conftest.py` to `InMemoryStorageRepository` (with `tests/test_storage_postgres.py` targeting `caisen_test`). Retire `scripts/migrate_scan_summaries.py` and SQLite-specific migration tests (`test_offline_migration_preserves_rank_and_is_repeatable`, `test_offline_migration_refuses_active_source_and_existing_target`, `test_external_plain_sqlite_connection_supports_atomic_lifecycle_writes`, `test_legacy_review_and_refresh_checkpoints_are_removed_without_losing_patterns`, and the SQLite `PRAGMA user_version=1` UTC-shift branch in `tests/test_scan_summary_storage.py`), while migrating all remaining `StorageRepository`, scan-summary compaction, and Beijing-timestamp invariants to contract tests.
