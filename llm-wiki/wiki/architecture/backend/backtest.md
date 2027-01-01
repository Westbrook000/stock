---
title: 回测与研究（caisen/backtest）
type: module
updated: 2026-12-31
sources:
  - caisen/backtest/adapter.py
  - caisen/backtest/backtrader_adapter.py
  - caisen/backtest/fixed_runner.py
  - caisen/backtest/metrics.py
  - caisen/backtest/research_runner.py
  - caisen/backtest/research_report.py
  - caisen/backtest/research_benchmark.py
  - caisen/backtest/snapshot_loader.py
  - docs/adr/0006-independent-per-pattern-backtest.md
  - docs/adr/0009-backtest-execution-adapter-and-framework-parity.md
---

# 回测与研究（`caisen/backtest/`）

## 一句话摘要

基于 `ExecutionAdapter` 接缝的独立形态交易撮合引擎、固定样本（800 股票 + 200 ETF）日线研究运行器、绩效统计与 HTML/JSON 报告；API 入口 `POST /api/v1/backtests`，CLI 入口 `scripts/run_daily_research.py`。

## 执行接缝（`adapter.py`）

- `ExecutionAdapter` Protocol：`execute_trade(bars, signal, *, policy) -> ExecutionResult`。
- 领域编排：
  - `expand_signal_patterns`：把同日多形态 signal 按 `pattern_id` 1:1 展开（Independent Pattern Trade）；
  - `measured_pattern_target` / `select_measured_target`：按形态计算目标（`bull_flag` 前高解锁前 `pending_prior_high`；`support_spring` 固定 +20%；其他用存储 targets 或结构高度）；
  - `check_flag_reentry_eligibility`：`bull_flag` 同旗杆再入场限制（最多 3 次、上次退出须为 stop_loss/structure_exit、轨道在退出后已知）；
  - `simulate_independent_trades`、`simulate_flag_reentry`、`assemble_independent_result`；
  - 常量：`LOT_SIZE=100`、`TARGET_METHOD="signal_pattern_first_measured_target"`、`SUPPORT_SPRING_TARGET_FRACTION=0.20`、`SUPPORT_SPRING_TARGET_METHOD="fixed_20pct_entry_target"`、`MAIN_BOTTOM_TYPES={"triangle_bottom","pure_neckline_bottom"}`、`PATTERN_TYPES=set(MAIN_BOTTOM_TYPES)|{"bull_flag","triangle_top"}`。

## Backtrader 适配器（`backtrader_adapter.py`）

- `BacktraderExecutionAdapter`：`engine_name="backtrader_broker"`，用 `bt.Cerebro` 运行 `_FixedRiskRewardStrategy`；处理下一交易日开盘成交、T+1/T+2 止损与目标、动态结构退出、`bull_flag` 前高目标延迟解锁、期末收盘平仓。
- ADR 0009：Backtrader 隔离在适配器后，切换其它框架需通过关键基准与账本 parity 门禁。

## 差异与报告

- `fixed_runner.py`：`run_fixed_backtest`、`simulate_fixed_trades`、`simulate_flag_reentry_history`、策略实验入口；`STRATEGY_VERSION="daily_four_patterns_measured_target_v2"`，初始资金 100000、仅 1d。
- `metrics.py`：`STARTING_CASH=100000`、`STOP_FRACTION=0.08`、`calculate_metrics`、`calculate_trade_quality_metrics`（`avg_r_multiple = avg_return_pct / 0.08`）、`group_trade_metrics`。
- `research_runner.py`：`resolve_daily_research_config`、`prepare_account`、`account_from_prepared`、`complete_account_task`、`run_daily_research`（spawn 多进程、快照校验、信号缓存、逐账户 JSON、报告生成）；`CAISEN_DEFAULT_WORKERS`。
- `research_report.py`：`summarize_research`、`AggregateEquityCurve`、`write_research_reports`、`report_html`。
- `research_benchmark.py`：多 worker/重复次数性能与账本 parity 基准。
- `snapshot_loader.py`：`UNIVERSE_ID="daily_800_stock_200_etf_v1"`、`load_universe`、`load_research_bars`（记录 `mtime_ns:size` revision）、`current_execution_source_hashes`。

## 测试与出处

- `tests/test_backtest_adapter.py`、`tests/test_backtrader_engine.py`、`tests/test_independent_per_pattern_backtest.py`、`tests/test_fixed_backtest.py`、`tests/test_daily_execution.py`、`tests/test_daily_research.py`、`tests/test_daily_backtest_api.py`、`tests/test_benchmark_current_rule_workers.py`、`tests/test_research_release_manifest.py`、`tests/critical/test_backtest_economic_ledger_audit.py`。
