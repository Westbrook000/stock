---
title: 市场扫描流程
type: flow
updated: 2026-12-31
sources:
  - caisen/api/routers/scan.py
  - caisen/api/services/scan.py
  - caisen/api/services/recognition.py
  - caisen/api/services/jobs.py
  - caisen/decision.py
  - caisen/scan_summary.py
  - caisen/storage/postgres.py
  - frontend/src/pages/ScanPage.tsx
  - tests/test_v8_market_scan_api.py
  - tests/test_scan_process_workers.py
  - tests/test_scan_quality_filters_api.py
---

# 市场扫描流程

## 触发入口

- 前端：`frontend/src/pages/ScanPage.tsx` 新建扫描标签调用 `POST /api/v1/scans`，每 2 秒轮询 `GET /api/v1/jobs/{job_id}`，终态后请求 `GET /api/v1/scans/{scan_id}/results`。
- 默认参数：`timeframes=["1d","1w"]`、`kinds=["stock","etf"]`、`pattern_types=MARKET_SCAN_PATTERN_TYPES`（4 个）、实验 `unified_bull_flag_market`。

## 端到端步骤

1. `routers/scan.py:start_scan` → `services/scan.py:start_scan_service`：
   - 校验参数（`limit` 1–10000、日期 ISO 且 from≤to、`pattern_types` 属于 `PRODUCTION_SCAN_PATTERN_TYPES`、默认统一实验禁止显式 `triangle_top` 返回 400）；
   - 写入 `params["versions"]`（`_scan_version_metadata`）；`runtime.jobs` 标 queued；`create_scan_run` 落库；`_persist_job`；启动 daemon 线程 `_scan_worker`，返回 202。
2. `_scan_worker`：
   - `discover_instruments` 按 kinds/limit 过滤；创建 spawn `ProcessPoolExecutor`（最多 10 workers），登记到 runtime 支持中断，维持 `workers*2` 个 futures；
   - 每个标的在子进程 `_analyze_scan_instrument`：
     - 读日线，按 `date_to` 切 background；周线用完整历史聚合后过滤；`_recognition_window` 截取 trailing 5 年日线 / 10 年周线（`chart_offset`、`prior_price_context`）；在 `recognition_experiment` 上下文运行 `recognize_daily_history` / `recognize_weekly_history`；
     - 汇总形态（`_supported_main_patterns`、`current_pattern_snapshot`）、当日信号 IDs、调用 `synthesize_decision`；
     - `representative_patterns(by_type=True)` + `scan_summary` 生成结果行（含 `quality`、`thumbnail`、`breakout_attempt`、`watch`、`mini_candles_u8`、`selected_plan` 精简字段）；
     - 为 1d `pure_neckline_bottom` 构建 `_neckline_snapshot`（`build_snapshot_from_scan_row`），收集 `neckline_anchors`/`structure_bottom_price`/quality/thumbnail；
   - 逐条 `save_scan_result` 落库并更新进度；若持久化历史，同时 `save_neckline_snapshots(job_id, [snap])`（不可变；失败仅 warning）；全部完成后 `rank_scan_results` / `rank_saved_scan_results` 重排 ordinal；
   - 状态：全部 `data_error` → `failed`；部分 → `partial_failed`；否则 `completed`；写 inventory（stock/etf 数量、请求窗口、warning/failed 数）与 limitations。
3. 查询/操作：
   - `GET /api/v1/scans` 历史分页（50/页，`include_small` 默认隐藏 `total<=10` 或带 limit 的小样本运行）；
   - `GET /api/v1/scans/{scan_id}/results` 数据库侧过滤/排序/分页：基础字段、`watch_label_kinds`、质量阈值参数、7 个质量排序键；action 为 `CONSIDER_BUY`/`WATCH` 且带 pattern_types/timeframes/质量条件时执行 Action-Shape Linkage（同一形态实例匹配）；
   - `DELETE /api/v1/scans/{scan_id}` 删除运行（运行中 409），级联删除结果与颈线快照。
4. 中断与恢复：服务启动把 queued/running 扫描标为 `interrupted`，关闭时停止进程池；中断任务保留已写入的部分结果，不自动续跑。

## 不变式与边界

- 识别必须因果（未来 K 线不改写历史拐点/边界/确认）；周线只把已核验完整周计入正式 bars。
- 扫描与回测共享默认实验与策略常量（`STOP_FRACTION=0.08`、`STRATEGY_VERSION`、`TARGET_METHOD`），由 `tests/critical/test_scan_backtest_strategy_parity.py` 守卫。
- 结果筛选/质量过滤不改变扫描范围（Scan Shape Scope）；`scan_summary` 剥离历史 suppression 字段。
- `GET /api/v1/patterns/{pattern_id}` 固定 410。

## 测试与出处

- `tests/test_workbench.py`、`tests/test_scan_process_workers.py`、`tests/test_v8_market_scan_api.py`、`tests/test_scan_windows_watch.py`、`tests/test_scan_summary_storage.py`、`tests/test_scan_quality_filters_api.py`、`tests/test_api_contracts.py`、`tests/test_neckline_storage.py`、`tests/critical/test_scan_backtest_strategy_parity.py`。
