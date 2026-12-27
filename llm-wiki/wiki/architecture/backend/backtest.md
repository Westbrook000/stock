---
title: 回测与研究（caisen/backtest）
type: module
updated: 2026-12-24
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

基于 `ExecutionAdapter` 接缝的独立形态交易撮合引擎、固定样本（800 股票 + 200 ETF）日线研究运行器、绩效统计与 HTML/JSON 报告；生产入口为 `POST /api/v1/backtests` 与 `scripts/run_daily_research.py`。

## 执行接缝（`adapter.py`）

- `ExecutionAdapter` Protocol：`execute_trade(bars, signal, *, policy) -> ExecutionResult`。
- `adapter.py` 内的领域编排：
  - `expand_signal_patterns`：把同日多形态 signal 按 `pattern_id` 1:1 展开（独立形态交易，ADR 0006）；
  - `measured_pattern_target` / `select_measured_target`：按形态计算目标（`bull_flag` 前高解锁前返回 pending；`support_spring` 固定 +20%；其他用存储 targets 或结构高度）；
  - `check_flag_reentry_eligibility`：`bull_flag` 同旗杆再入场限制（最多 3 次、上次退出须为 stop_loss/structure_exit 且 rail 已知）；
  - `simulate_independent_trades`、`simulate_flag_reentry`、`assemble_independent_result`：固定名义账户合并与账本校验。
- 常量：`LOT_SIZE = 100`、`TARGET_METHOD = "signal_pattern_first_measured_target"`、`SUPPORT_SPRING_TARGET_FRACTION = 0.20`、`MAIN_BOTTOM_TYPES = {"triangle_bottom", "pure_neckline_bottom"}`。

## Backtrader 适配器（`backtrader_adapter.py`）

- `BacktraderExecutionAdapter`：`engine_name = "backtrader_broker"`，内部用 `bt.Cerebro` 运行 `_FixedRiskRewardStrategy`；对每笔独立交易处理下一交易日开盘成交、T+1/T+2 止损与目标、动态结构退出、`bull_flag` 前高目标延迟解锁、期末收盘平仓。
- ADR 0009：Backtrader 仅隔离在适配器后，未来切换 `backtesting.py` 需通过关键基准 100% 数值对齐门禁。

## 差异与报告

- `fixed_runner.py`：`run_fixed_backtest`、`simulate_fixed_trades`、`simulate_flag_reentry_history` 与策略实验入口；`STRATEGY_VERSION = "daily_four_patterns_measured_target_v2"`，初始资金严格 100000、仅 1d。
- `metrics.py`：`STARTING_CASH = 100000`、`STOP_FRACTION = 0.08`、`calculate_metrics`、`calculate_trade_quality_metrics`（`avg_r_multiple = avg_return_pct / 0.08`）、`group_trade_metrics`。
- `research_runner.py`：`resolve_daily_research_config`、`prepare_account`、`account_from_prepared`、`complete_account_task`、`run_daily_research`（spawn 多进程、快照校验、信号缓存、逐账户 JSON 落盘、报告生成）。
- `research_report.py`：`summarize_research`、`AggregateEquityCurve`、`write_research_reports`、`report_html`。
- `research_benchmark.py`：多 worker/重复次数性能与账本 parity 基准，对比信号事件签名和账户账本。
- `snapshot_loader.py`：`UNIVERSE_ID = "daily_800_stock_200_etf_v1"`、`load_universe`、`load_research_bars`（校验文件未变并记录 `mtime_ns:size` revision）、`current_execution_source_hashes`。

## 现状与差异

- 旧 `POST /api/v1/fixed-backtests` 已返回 410，历史 fixed 报告只读；每日回测统一走 `POST /api/v1/backtests`。
- README 说 `CAISEN_RESEARCH_SNAPSHOT` 可指定快照目录；`snapshot_loader.py` 的 `load_research_bars` 直接读 CSV，而 `research_runner.run_daily_research` 在传 `snapshot_root` 时会先 `verify_snapshot` 并把 `date_to` 对齐快照日期。
- `caisen/v16_baseline/` 是冻结的 v16 引擎副本（非 git HEAD），仅供同 cutoff 对照。

## 测试与出处

- `tests/test_backtest_adapter.py`、`tests/test_backtrader_engine.py`、`tests/test_independent_per_pattern_backtest.py`、`tests/test_fixed_backtest.py`、`tests/test_daily_execution.py`、`tests/test_daily_research.py`、`tests/test_daily_backtest_api.py`、`tests/test_benchmark_current_rule_workers.py`、`tests/test_research_release_manifest.py` 等。
