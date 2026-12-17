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

Historical 2026-10–2026-11 exceptions are archived in [docs/constraints-archive.md](docs/constraints-archive.md).

2026-12-14 user-approved gate migration. Base commit `1479090d5e87593a1f2c68f3efe73d050f0119b7`, command `python -m pytest -q --tb=no`. The recorded baseline has 693 passes, 3 skips and 27 failures. Remove the 27 failing test functions and 12 additional functions dedicated to the older A1, V2 or max-touch flag profiles. Retain the shared OHLC builders and current unified flag execution, reentry, dynamic exit and API regressions.

The clean-checkout CI suite omits historical market cases only when their individual local CSV input is missing. Three archival audit modules likewise require their untracked research script. These tests execute normally in workspaces with those inputs. The official XSHG calendar and the two self-contained case fixture CSVs are versioned so calendar and portable case tests run in CI.

2026-12-14 user-approved independent per-pattern backtest (ADR 0006): replace the single-position-per-symbol `position_already_open` constraint and same-day `multi_tag` signal merging with **Independent Pattern Trade** execution under **Fixed-Notional Evaluation** (`100,000` fixed notional per `pattern_id`). `DailyRecognitionSession` signal payloads remain unchanged for market scanning; the backtest expands `signal["patterns"]` 1:1 by `pattern_id`, preserves **Consumed Boundary Phase** deduplication and `bull_flag` `flag_pole_accounts` post-stop re-entry rules, and adds `avg_return_pct`, `avg_r_multiple`, `take_profit_rate`, and `stop_loss_rate` to trade/shape metrics. Update `test_primary_signal_target_is_not_borrowed_from_a_sibling_shape` and `test_runner_cuts_off_future_bars_and_writes_once_with_grouped_metrics` to assert independent per-pattern trades while preserving causal-prefix, T+1, 8% stop, and target invariants.

2026-12-16 user-approved SQLite fallback & summary-script retirement (ADR 0007): retire raw `sqlite3` DDL, migrations, `connect()`, `database_path()`, and `CAISEN_DB` fallback from `caisen/store.py` and `caisen/storage/__init__.py` so all persistence routes 100% through `StorageRepository`; default pytest runs in `tests/conftest.py` to `InMemoryStorageRepository` (with `tests/test_storage_postgres.py` targeting `caisen_test`). Retire `scripts/migrate_scan_summaries.py` and SQLite-specific migration tests (`test_offline_migration_preserves_rank_and_is_repeatable`, `test_offline_migration_refuses_active_source_and_existing_target`, `test_external_plain_sqlite_connection_supports_atomic_lifecycle_writes`, `test_legacy_review_and_refresh_checkpoints_are_removed_without_losing_patterns`, and the SQLite `PRAGMA user_version=1` UTC-shift branch in `tests/test_scan_summary_storage.py`), while migrating all remaining `StorageRepository`, scan-summary compaction, and Beijing-timestamp invariants to contract tests.

2026-12-18 user-approved stock detail page optimization (handoff `stock-detail-page-optimization-handoff-2026-12-17.md`): intentionally removed the detail-page chart note, volume boilerplate line, timeframe-conflict alert, and engine/rule/data metadata line from the UI, and changed the ECharts viewport from pre-sliced bars to full-history bars controlled by `dataZoom` start/end. Updated the existing source-text/unit assertions in `tests/test_workbench.py` and `frontend/src/lib/__tests__/patternChart.test.ts` to assert the new intended behavior (tiered top banner, canonical Formation Span display, structured evidence sections, full-history chart option, wheel zoom/pan wiring) and added focused regression tests in `frontend/src/lib/__tests__/` and `tests/test_formation_span.py`.
