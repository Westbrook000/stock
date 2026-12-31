---
title: 固定样本日线研究与回测流程
type: flow
updated: 2026-12-31
sources:
  - caisen/api/routers/backtest.py
  - caisen/api/services/backtest.py
  - caisen/backtest/research_runner.py
  - caisen/backtest/research_report.py
  - caisen/backtest/adapter.py
  - caisen/backtest/backtrader_adapter.py
  - caisen/backtest/snapshot_loader.py
  - caisen/market_data/snapshot.py
  - scripts/run_daily_research.py
  - tests/test_daily_research.py
  - tests/test_daily_backtest_api.py
  - tests/test_independent_per_pattern_backtest.py
---

# 固定样本日线研究与回测流程

## 触发入口

- API：`POST /api/v1/backtests`（只接受空 body 或受支持的 `experiment`，否则 400 `daily backtest configuration is fixed`），返回 202 + `job_id`；前端 `DailyBacktestPage.tsx` 轮询 `GET /api/v1/backtests/{job_id}`（2 秒），完成后展示报告链接。
- CLI：`uv run --no-sync python scripts/run_daily_research.py --snapshot-root ... --output ...`（可用 `--live-data` 探索、`--workers`、`--experiment` 等）。
- 发布闸门内部：`scripts/release_market_scan.py` 自动在发布 checkout 中运行同一 CLI。

## 端到端步骤

1. `services/backtest.py:start_daily_backtest_service`：
   - 固定配置：universe `daily_800_stock_200_etf_v1`（800 股票 + 200 ETF）、`SNAPSHOT_ID = caisen-full1000-20261207-v1`、`date_to=SNAPSHOT_DATE=2026-12-07`、`trade_start=None`（全历史）、初始 100000、8% 止损、零费用；
   - 输出目录 `state/daily_backtests/<job_id>`；任务写入 `runtime.daily_backtest_jobs` 并持久化 `jobs`，启动后台线程 `_daily_backtest_worker`。
2. `_daily_backtest_worker` 调用 `backtest/research_runner.py:run_daily_research`：
   - 若传 `snapshot_root`：`market_data/snapshot.py:verify_snapshot` 校验 manifest id/date_to、universe 成员、精确文件集合与 SHA-256，强制 `date_to` 与快照一致；
   - `snapshot_loader.load_universe` 校验成员唯一/排序与 800/200 数量；默认 spawn 多进程池（`execution_mode`），对每个标的执行 `complete_account_task`：`prepare_account` 读取 CSV（校验文件未变、记录 `data_revision="mtime_ns:...,size:..."`）、按 `date_to` 截断、运行 `DailyRecognitionSession` 因果识别（可带信号缓存）→ `account_from_prepared` → `simulate_independent_trades`；
   - 执行引擎：`ExecutionAdapter`（`BacktraderExecutionAdapter`）逐笔独立形态交易：T+1 开盘成交、按实际成交价 −8% 止损、形态目标（`support_spring` 固定 +20%、`bull_flag` 前高解锁等）、按 ADR 0012 的结构退出、`bull_flag` 同旗杆最多 3 笔再入；
   - 逐账户写 `accounts/(stock|etf)-<code>.json`，更新进度（stage/completed/total/active_symbols/elapsed_seconds 等）；
   - `research_report.write_research_reports` 聚合组合权益曲线与分组指标，写 `report.html`、`daily-research.json`、`run-manifest.json`（含 status、artifacts、summary、release_evidence/accounting_checks、source_unchanged 等）；
   - Worker 校验返回的运行版本（strategy/recognizer/engine/source_rule/versions）未漂移，更新 job 与结果文件列表；账户不足 1000 且状态为 completed 时标为 `partial_failed`。
3. 查询与报告：`GET /api/v1/backtests`（历史分页 50）、`GET /api/v1/backtests/{job_id}`（详情、artifacts、account_files、current）、`GET /api/v1/backtests/{job_id}/accounts/{filename}`（严格校验账户文件名与目录防穿越）、`GET /api/v1/backtests/{job_id}/report`（仅完成/partial_failed/interrupted 且有 html 时返回，否则 409/404）。
4. 恢复：服务启动 `_recover_daily_backtests` 把重启前 queued/running 任务标为 `interrupted`，不自动续跑；旧 fixed 回测只保留只读历史端点。

## 不变式与边界

- **Independent Pattern Trade + Fixed-Notional Evaluation**（ADR 0006）：每个 `pattern_id` 独立 10 万元名义、100 股/份整手、零费用、期末收盘退出；并发交易不做杠杆权益相加，而是归一化合并；
- 账本检查：`cash_plus_position_equals_equity`、`realized_pnl_matches_ending_equity`；
- 因果识别：5 年扫描窗口与全历史回测信号一致（`tests/critical/test_scan_backtest_strategy_parity.py`，含 slow 本地多标的测试）；
- 发布闸门要求 1000 账户全部完成、0 失败、账本为真、`wall_seconds ≤ 900` 且干净来源（`verify_manifest`）。

## 测试与出处

- `tests/test_daily_research.py`、`tests/test_daily_execution.py`、`tests/test_daily_backtest_api.py`、`tests/test_independent_per_pattern_backtest.py`、`tests/test_backtrader_engine.py`、`tests/test_backtest_adapter.py`、`tests/test_research_release_manifest.py`、`tests/test_market_scan_release.py`、`tests/test_benchmark_current_rule_workers.py`。
