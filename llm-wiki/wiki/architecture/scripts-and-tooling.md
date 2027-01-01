---
title: 脚本、测试布局与工具链
type: module
updated: 2026-12-31
sources:
  - scripts/serve.py
  - scripts/check_tests.sh
  - scripts/export_openapi.py
  - scripts/daily_refresh.py
  - scripts/run_daily_research.py
  - scripts/release_market_scan.py
  - scripts/bootstrap_worktree.sh
  - scripts/check_frontend_chart_lint.mjs
  - scripts/check_wiki.py
  - caisen/cli.py
  - tests/conftest.py
  - pyproject.toml
---

# 脚本、测试布局与工具链

## 一句话摘要

`scripts/` 包含服务启动、统一门禁、行情刷新、研究运行器、发布闸门及历史研究脚本；包内 CLI 入口为 `python -m caisen.cli`；测试分布在 `tests/`（含 `tests/critical/` 6 个关键守卫文件，总计约 87 个 Python 测试文件）与 `frontend/src/**/__tests__/`（21 个测试文件）。

## 运维与入口

| 入口 | 用途 |
|---|---|
| `scripts/serve.py` | `uvicorn.run("caisen.api:app", host="127.0.0.1", port=8301)` |
| `python -m caisen.cli`（`caisen/cli.py`） | 子命令 `candidates`、`snapshot`、`card-preview`、`pool list/enroll/enroll-batch/remove`、`config get/set`、`pipeline close`；全局/子命令 `--json` |
| `scripts/check_tests.sh` | 全栈门禁：`uv lock --check`、`ruff check caisen tests`、`pyright --pythonpath`、`pytest -n auto --dist loadgroup`（默认排除 `slow`，`CAISEN_INCLUDE_SLOW=1` 包含）、前端 `lint`/`typecheck`/`test`/`build` |
| `scripts/check_frontend_chart_lint.mjs` | 前端图表 AST 约束（禁止 `dataZoom` 下 `filterMode: 'none'`） |
| `scripts/check_wiki.py` | LLM wiki 结构检查（frontmatter、断链、sources 路径、孤立页、index、log 格式）；独立脚本，不接入 `check_tests.sh` |
| `scripts/export_openapi.py` | 导出 FastAPI OpenAPI 到 `frontend/openapi.json` |
| `scripts/daily_refresh.py` | 刷新全部本地标的（`SIGALRM` 10 秒/标的超时），先同步 `data/symbol_names.json` 与扫描结果名称，失败退出码 1 |
| `scripts/run_daily_research.py` | 固定样本日线研究 CLI（`--snapshot-root`/`--live-data`、`--workers`、`--experiment` 等） |
| `scripts/release_market_scan.py` | 本机发布闸门：隔离 worktree、1000 账户回测验收或复用、重启/切换 8301 服务、写 receipt |
| `scripts/bootstrap_worktree.sh` | 隔离 worktree 链接 `.venv`、`frontend/node_modules`、`caisen/_accel_native.so` |

## 研究/实验脚本分组

- **运行器/基准**：`run_daily_research.py`、`run_frozen_paired_variant.py`、`run_min3_research.py`、`run_paired_symbol_repairs.py`、`run_e1_lifecycle_replay.py`、`run_structure_boundary_full_run.py`、`run_measured_target_paired100.py`、`benchmark_current_rule_workers.py`、`bench_36_parity.py`、`benchmark_warm_signal_cache.py`、`run_structure_boundary_worker_benchmark.py`、`freeze_*` 脚本、`verify_min3_*`、`audit_scan_vs_backtest_alignment.py`。
- **报告/诊断（历史一次性）**：`build_*`、`render_*`、`diagnose_daily_research_losses.py`、`compare_baseline_vs_pure_neckline.py`、`annotate_min3_run.py`、`merge_research_experiments_20261105.py` 等。

## 测试布局

- `tests/`：顶层测试 + `tests/critical/` 6 个关键守卫：`test_accel_parity.py`（含 market profile）、`test_backtest_economic_ledger_audit.py`、`test_daily_incremental_guards.py`、`test_retired_features.py`、`test_rule_catalog.py`、`test_scan_backtest_strategy_parity.py`。
- 新功能测试：`test_neckline_alert_service.py`、`test_neckline_alerts_api_and_cli.py`、`test_neckline_storage.py`、`test_neckline_thumbnails.py`、`test_close_pipeline_and_refresh.py`、`test_scan_quality_filters_api.py`、`test_pure_neckline.py` 新用例。
- `tests/conftest.py`：autouse 注入 `InMemoryStorageRepository` 并重置 API runtime；指定 `pg_repo` 时连接 `CAISEN_TEST_DATABASE_URL`（默认 `caisen_test`）并执行 Alembic 迁移。
- `tests/fixtures/`：CSV/JSON 固定样本（`159122`、`000514`、`000926`、`600108`、`main_bottoms/`、`fixed_backtest_archives/`）。
- 前端测试：`frontend/src/**/__tests__/`（Vitest，21 文件，含 `NecklineAlertPanel.test.tsx`）。
- CI：`.github/workflows/tests.yml` 在 Ubuntu + PostgreSQL 17 上运行 `CAISEN_REQUIRE_TOOLCHAIN=1 scripts/check_tests.sh -q`。
- pre-push：`.githooks/pre-push` 临时 worktree 中跑 `uv lock --check`、`ruff`、`pyright`、`pytest tests/critical`（含 slow）并调用发布闸门（`CAISEN_SKIP_RELEASE_GATE=1` 可跳过）。

## 工具配置（`pyproject.toml`）

- Python `>=3.9`，`uv` 管理依赖；dev 依赖 pytest、ruff、pyright、pytest-xdist。
- ruff：`line-length=120`，`select=["E4","E7","E9","F"]`，排除 `docs`/`reports`/`research`/`third_party`/`caisen/v16_baseline`。
- pyright：`basic`；`strict` 包含 `caisen/api`、`caisen/backtest`、`caisen/market_data`、`caisen/pattern_engine/primitives.py`、`caisen/storage`。
- pytest：`pythonpath=["."]`，`testpaths=["tests"]`，marker `slow`。

## 测试与出处

- `tests/test_tooling_gates.py`、`tests/test_test_runner_config.py`、`tests/test_frontend_hosting.py`、`tests/test_wiki_check.py`。
