---
title: 市场扫描流程
type: flow
updated: 2026-12-24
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
---

# 市场扫描流程

## 触发入口

- 前端：`frontend/src/pages/ScanPage.tsx` 新建扫描标签，调用 `POST /api/v1/scans`，随后每 2 秒轮询 `GET /api/v1/jobs/{job_id}`，终态后请求 `GET /api/v1/scans/{scan_id}/results`。
- 默认参数：`timeframes=["1d","1w"]`、`kinds=["stock","etf"]`、`pattern_types=MARKET_SCAN_PATTERN_TYPES`（4 个）、实验 `MARKET_RECOGNITION_EXPERIMENT="unified_bull_flag_market"`。

## 端到端步骤

1. `caisen/api/routers/scan.py:start_scan` → `services/scan.py:start_scan_service`：
   - 校验参数（`limit` 1–10000、日期 ISO 且 from≤to、`pattern_types` 必须在 `PRODUCTION_SCAN_PATTERN_TYPES`、默认统一实验禁止显式 `triangle_top` 返回 400）；
   - 生成 `job_id`，写入扫描版本元数据 `params["versions"]`（`_scan_version_metadata` 记录规则/引擎/配置 cache_key 等）；
   - 在 `runtime.jobs` 标记 queued，调用 `create_scan_run` 持久化，启动 daemon 线程 `_scan_worker`，返回 202。
2. `_scan_worker`：
   - `discover_instruments`（`data/stocks`、`data/etfs`）按 kinds/limit 过滤；创建 `ProcessPoolExecutor(mp_context=get_context("spawn"))`，登记到 runtime 以支持中断，workers 数 `max(1, min(10, len(instruments)))`，维持最多 `workers*2` 个 futures；
   - 每个标的在子进程执行 `_analyze_scan_instrument`：
     - 读取日线（`load_daily_bars`），按 `date_to` 切 background；周线用 `aggregate_weekly`（完整历史）；
     - `_recognition_window` 截取 trailing 5 年日线 / 10 年周线并附加 `chart_offset`、`prior_price_context`（含 2 年高点）；在 `recognition_experiment` 上下文运行 `recognize_daily_history` / `recognize_weekly_history`；
     - `current_pattern_snapshot` 选当前形态；`_decision_patterns_by_timeframe` 与 `_same_day_signal_ids` 限定当日决策形态；调用 `synthesize_decision`；
     - `scan_summary`、`representative_patterns`、缩略图与代表形态压缩，返回结果行与排序键；
   - 结果逐条 `save_scan_result` 入库并更新进度；全部完成后 `rank_scan_results`/`rank_saved_scan_results` 重排；
   - 根据 `data_error` 数量设置 `completed` / `partial_failed` / `failed`，更新 `scan_runs` 与 jobs，写 `inventory`（stock/etf 数量、请求窗口、失败数）与限制说明。
3. 查询：
   - `GET /api/v1/scans` 列出历史运行（每页 50，倒序）；
   - `GET /api/v1/scans/{scan_id}/results` 经 `query_scan_results` 在数据库侧过滤/排序/分页：`q`（code/name）、`kind`、`category`、`action`、`pattern_types`、`timeframes`、`watch_label_kinds`，排序 `rank|code|name|category|action`；返回代表形态摘要与 `detail_notice`。
4. 中断与恢复：服务 `_lifespan` 启动时把 queued/running 扫描标为 `interrupted`，关闭时 `_stop_scan_executors` 停止进程池；中断任务保留已写入的部分结果，不自动续跑。

## 不变式与边界

- 识别必须因果：未来 K 线不改写过去已知拐点/确认事件；周线只把已核验完整周计入正式 bars（未完成周为预览）。
- 扫描与回测共享默认实验与策略常量（`STOP_FRACTION=0.08`、`STRATEGY_VERSION`、`TARGET_METHOD`），由 `tests/critical/test_scan_backtest_strategy_parity.py` 守卫。
- 结果筛选是已完成扫描的过滤，不改变扫描范围（Scan Shape Scope）。
- `patterns/{pattern_id}` 已停用（410）；详情页重新分析最新本地行情。

## 现状与差异

- 默认扫描形态 4 个，与 README 中“5 个形态（含收敛三角形头部）”不一致。
- 扫描结果 `scan_summary` 会剥离历史 suppression 字段（`strip_legacy_suppression_metadata`，ADR 0011）。
- 旧固定回测提交已退役（410）；当前扫描历史只涉及 `scan_runs`/`scan_results` 与 jobs。

## 测试与出处

- `tests/test_v8_market_scan_api.py`、`tests/test_scan_process_workers.py`、`tests/test_scan_windows_watch.py`、`tests/test_scan_summary_storage.py`、`tests/test_api_contracts.py`、`tests/critical/test_scan_backtest_strategy_parity.py`。
