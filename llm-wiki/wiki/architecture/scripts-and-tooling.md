---
title: 脚本、测试布局与工具链
type: module
updated: 2026-12-24
sources:
  - scripts/serve.py
  - scripts/check_tests.sh
  - scripts/export_openapi.py
  - scripts/daily_refresh.py
  - scripts/run_daily_research.py
  - scripts/release_market_scan.py
  - scripts/bootstrap_worktree.sh
  - scripts/check_frontend_chart_lint.mjs
  - tests/conftest.py
  - pyproject.toml
---

# 脚本、测试布局与工具链

## 一句话摘要

`scripts/` 包含服务启动、统一门禁、行情刷新、研究运行器、发布闸门和大量历史研究/诊断脚本；测试位于 `tests/`（含 `tests/critical/` 关键守卫）与前端 `src/**/__tests__`。

## 运维与入口脚本（当前有效）

| 脚本 | 用途 |
|---|---|
| `scripts/serve.py` | `uvicorn.run("caisen.api:app", host="127.0.0.1", port=8301)` 启动工作台 |
| `scripts/check_tests.sh` | 全栈本地/CI 门禁：`uv lock --check`、`ruff check caisen tests`、`pyright`、`pytest -n auto --dist loadgroup`（默认排除 `slow`，`CAISEN_INCLUDE_SLOW=1` 包含）、前端 `lint`/`typecheck`/`test`/`build` |
| `scripts/check_frontend_chart_lint.mjs` | 前端图表 AST 约束（禁止 `dataZoom` 下 `filterMode: 'none'`） |
| `scripts/export_openapi.py` | 导出 FastAPI OpenAPI 到 `frontend/openapi.json` |
| `scripts/daily_refresh.py` | 遍历本地标的调用 `refresh_one`，单标的 `SIGALRM` 10 秒超时，失败退出码 1 |
| `scripts/run_daily_research.py` | 固定样本日线研究 CLI（`--snapshot-root`/`--live-data`、`--workers`、`--experiment` 等） |
| `scripts/release_market_scan.py` | 本机市场扫描发布闸门：隔离 worktree + 1000 账户固定样本回测验收 + 重启/切换 8301 服务 |
| `scripts/bootstrap_worktree.sh` | 隔离 worktree 启动前链接 `.venv`、`frontend/node_modules`、`caisen/_accel_native.so`（幂等） |

## 研究/实验脚本分组

- **固定样本/配对研究运行器**：`run_daily_research.py`、`run_frozen_paired_variant.py`、`run_min3_research.py`、`run_paired_symbol_repairs.py`、`run_e1_lifecycle_replay.py`、`run_structure_boundary_full_run.py`、`run_measured_target_paired100.py`。
- **输入冻结与基准**：`freeze_current_rule_36_inputs.py`、`freeze_paired_research_inputs.py`、`benchmark_current_rule_workers.py`、`bench_36_parity.py`、`benchmark_warm_signal_cache.py`、`run_structure_boundary_worker_benchmark.py`、`freeze*` 相关校验脚本。
- **报告/诊断（历史一次性）**：`annotate_min3_run.py`、`audit_loss_geometry_20261112.py`、`build_600108_multiscale_pivots_report.py`、`build_loss_five_cases_20261105.py`、`build_paired_composites.py`、`build_research_review_20261105.py`、`build_trade_slides.py`、`compare_baseline_vs_pure_neckline.py`、`diagnose_daily_research_losses.py`、`merge_research_experiments_20261105.py`、`plot_r02_current_candidates.py`、`render_*` 等；许多含历史固定路径（`caisen-system`、`/tmp/...`），不应视为当前运维入口。
- **wiki 检查**：`scripts/check_wiki.py`（独立脚本，不接入 `check_tests.sh`）。

## 测试布局

- `tests/`：约 70+ 顶层测试模块，覆盖 API 契约、决策/计划、行情/刷新、存储、识别各形态、回测/研究、发布、工具门禁等。
- `tests/critical/`：关键回归守卫（`test_accel_parity.py`、`test_daily_incremental_guards.py`、`test_rule_catalog.py`、`test_scan_backtest_strategy_parity.py`、`test_retired_features.py`、`test_backtest_economic_ledger_audit.py`）；`.githooks/pre-push` 在临时 worktree 中运行 `pytest tests/critical`（含 slow）并执行发布闸门（`CAISEN_SKIP_RELEASE_GATE=1` 可跳过）。
- `tests/conftest.py`：autouse fixture 默认注入 `InMemoryStorageRepository` 并重置 API runtime；指定 `pg_repo` 时连接本机 `CAISEN_TEST_DATABASE_URL`（默认 `caisen_test`）并执行 Alembic 迁移。
- `tests/fixtures/`：CSV/JSON 固定样本（如 `159122`、`000514`、`main_bottoms/`）。
- 前端测试：`frontend/src/**/__tests__/`（Vitest）。
- CI：`.github/workflows/tests.yml` 在 Ubuntu + PostgreSQL 17 上运行 `CAISEN_REQUIRE_TOOLCHAIN=1 scripts/check_tests.sh -q`。

## 工具配置（`pyproject.toml`）

- Python `>=3.9`，`uv` 管理依赖；dev 依赖 pytest、ruff、pyright、pytest-xdist。
- ruff：`line-length=120`，`select=["E4","E7","E9","F"]`，排除 `docs`/`reports`/`research`/`third_party`/`caisen/v16_baseline`。
- pyright：`basic` 模式；`strict` 列表包括 `caisen/api`、`caisen/backtest`、`caisen/market_data`、`caisen/pattern_engine/primitives.py`、`caisen/storage`；若干遗留模块/测试在 `ignore` 列表。
- pytest：`pythonpath=["."]`，`testpaths=["tests"]`，注册 `slow` marker。

## 现状与差异

- `pyproject.toml` 的 ruff/pyright 忽略列表仍引用已不存在的 `caisen/daily_incremental.py` 等历史文件。
- 部分脚本（`run_structure_boundary_full_run.py`、`audit_loss_geometry_20261112.py` 等）仍写死 `caisen-system` 或 `/tmp` 路径，是历史研究工具。
- `scripts/check_tests.sh` 只对 `caisen tests` 运行 ruff，不含 `scripts/`；新增的 `scripts/check_wiki.py` 未纳入主门禁（按设计独立）。

## 测试与出处

- 工具配置自身测试：`tests/test_tooling_gates.py`、`tests/test_test_runner_config.py`、`tests/test_frontend_hosting.py`。
