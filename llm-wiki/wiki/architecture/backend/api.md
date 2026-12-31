---
title: API 层（caisen/api）
type: module
updated: 2026-12-31
sources:
  - caisen/api/app.py
  - caisen/api/runtime.py
  - caisen/api/schemas.py
  - caisen/api/routers/health.py
  - caisen/api/routers/analysis.py
  - caisen/api/routers/scan.py
  - caisen/api/routers/market_data.py
  - caisen/api/routers/jobs.py
  - caisen/api/routers/backtest.py
  - caisen/api/routers/neckline_alerts.py
  - caisen/api/services/scan.py
  - caisen/api/services/analysis.py
  - caisen/api/services/backtest.py
  - caisen/api/services/market_data.py
  - caisen/api/services/recognition.py
  - caisen/api/services/jobs.py
---

# API 层（`caisen/api/`）

## 一句话摘要

FastAPI 应用与 Pydantic v2 契约层：暴露 `/api/v1` 的 health、analysis、scan、data refresh、jobs、backtest 与 neckline-alerts 路由，同时托管 `frontend/dist` 静态资源和 SPA 回退（`/`、`/scan`、`/detail`、`/alert-pool`、`/daily-backtest`）。启动入口 `scripts/serve.py`（uvicorn `127.0.0.1:8301`，导入 `caisen.api:app`）。

## 应用工厂与生命周期

- `caisen/api/app.py:create_app` 注册 router：health、analysis、scan、market_data、jobs、backtest、neckline_alerts（`routers/__init__.py` 统一导出）。
- 前端托管：存在 `frontend/dist/assets` 时挂载 `/assets`；SPA 路径返回 `frontend/dist/index.html`，缺失时 503。
- `_lifespan` 启动顺序：`_import_legacy_scan_jobs` → `sync_scan_result_names` → `interrupt_active_scan_runs` → `_recover_fixed_backtests` → `_recover_daily_backtests`；关闭时 `_stop_scan_executors`。
- `caisen/api/runtime.py:ApiRuntimeContext` 保存可变任务状态与可替换钩子（行情加载、识别、决策、job 持久化、线程/时间、executor 等），测试通过 `set_runtime` / `use_runtime` 替换。

## 路由清单

### 基础与风险相关

| 方法与路径 | 处理函数 | 说明 |
|---|---|---|
| `GET /api/v1/health` | `routers/health.py:health` | 返回 `status`、`system`、`rule_version`、`app_version`、`broker_orders`、`scan_pattern_types`、`recognition_experiment`、`recognition_config`、`source_identity`、`pid`、`research_snapshot_date`、`research_snapshot_id` |
| `GET /api/v1/analysis` | `routers/analysis.py:analysis` | query `code`、`kind`（stock/etf）、`timeframe`（1d/1w）、`experiment`；返回最新分析、图表行情、形态证据与决策；拒绝 `asof/as_of`（422） |
| `GET /api/v1/patterns/{pattern_id}` | `routers/analysis.py:pattern_detail` | 固定 410（历史形态详情已停用） |

### 扫描

| 方法与路径 | 说明 |
|---|---|
| `POST /api/v1/scans` | 202 启动异步扫描；`ScanCreateRequest` 字段 `timeframes`、`kinds`、`limit`、`date_from`、`date_to`、`pattern_types`、`experiment` |
| `GET /api/v1/scans` | 历史列表分页（50/页）；query `page`、`include_small`（默认隐藏小样本运行） |
| `DELETE /api/v1/scans/{scan_id}` | 删除扫描运行；运行中返回 409，成功返回 `{run_id, deleted}` |
| `GET /api/v1/scans/{scan_id}/results` | 结果过滤/排序/分页（50/页）：`q`、`kind`、`category`、`action`、`pattern_types`、`timeframes`、`watch_label_kinds`、质量阈值参数（见 [扫描范围与决策动作](../../domain/scan-and-decision.md)）、`page`、`sort`、`order` |

### 行情刷新与任务

| 方法与路径 | 说明 |
|---|---|
| `POST /api/v1/data/refresh` | 202；`DataRefreshRequest`：`code`/`kind`（单标的）或 `scope="all"`，`workers` 1–8（可选；默认 all=4、单标的=1） |
| `GET /api/v1/jobs/{job_id}` | 先查 `scan_runs`，再查运行时/持久化 jobs；返回状态、进度、inventory（dict 或 list）、refresh 的 `symbol_names_updated*`/`symbol_names_error` 等 |

### 日线回测

| 方法与路径 | 说明 |
|---|---|
| `POST /api/v1/backtests` | 202 提交固定样本日线研究；body 为空或只含受支持 `experiment` |
| `GET /api/v1/backtests` | 历史任务分页（50/页） |
| `GET /api/v1/backtests/{job_id}` | 任务详情、artifacts、`account_files`、current 等 |
| `GET /api/v1/backtests/{job_id}/accounts/{filename}` | 单账户 JSON（严格校验文件名 `(stock|etf)-\d{6}.json` 与目录） |
| `GET /api/v1/backtests/{job_id}/report` | 完成任务返回 HTML 报告，否则 409/404 |
| `POST /api/v1/fixed-backtests` | 固定返回 410 |
| `GET /api/v1/fixed-backtests`、`/{job_id}`、`/{job_id}/report` | 只读历史 fixed 任务与报告 |

### 颈线提醒池

`caisen/api/routers/neckline_alerts.py`（每个请求构造 `NecklineAlertService(resolve_repository())`，返回普通 dict）：

| 方法与路径 | 说明 |
|---|---|
| `GET /api/v1/neckline-alerts/recommendations?run_id=&strict=` | 推荐结果（confirmed_pullback / pre_breakout_watch 及 raw 列表） |
| `GET /api/v1/neckline-alerts/snapshots/{run_id}/{code}` | 不可变快照；不存在 404 |
| `GET /api/v1/neckline-alerts/pool?status=` | 托管池条目 `{items,total}` |
| `POST /api/v1/neckline-alerts/pool/enroll` | `{code, run_id?, enrolled_via="web", dry_run=false}` |
| `POST /api/v1/neckline-alerts/pool/enroll-batch` | `{run_id?, enrolled_via, dry_run}` → `{run_id, enrolled, conflicts}` |
| `DELETE /api/v1/neckline-alerts/pool/{code}?reason=manual&dry_run=false` | 移除条目 |
| `GET /api/v1/neckline-alerts/config`、`PUT .../config` | 读取/更新 9 个提醒池配置字段（未知键 400） |
| `GET /api/v1/neckline-alerts/monitor` | 统一提醒池（合并 stock-monitor 与本地池） |
| `PUT /api/v1/neckline-alerts/monitor/enabled` | 启停监控 |
| `PUT /api/v1/neckline-alerts/monitor/symbols/{code}`、`DELETE ...` | 手动新增/编辑/删除监控标的（`upper > lower` 校验） |
| `POST /api/v1/mobile-hooks/feishu` | 飞书卡片回调：HMAC 签名校验、白名单校验、event_id 去重，返回 401/400/403/200 |

## 契约与 Service 分层

- `caisen/api/schemas.py`：Pydantic v2 请求/响应模型；`DecisionAction`（`CONSIDER_BUY`、`WATCH`、`SELL_IF_HELD`、`WAIT`、`INSUFFICIENT_DATA`）；`ScanPatternQuality`、`ScanPatternSummary`、`ScanWatchLabel`、`ScanWatchItem`、`ScanRunItem`（含 `inventory`、`params`、`versions`）、`DataRefreshRequest`（`workers`）、`JobStatusResponse`（`inventory` 允许 dict 或 list）等；历史 suppression 字段在模型层静默剔除。
- `caisen/api/services/` 业务编排：
  - `scan.py`：参数校验、进程池扫描、保存扫描结果与 `neckline_snapshots`、结果查询/删除/小样本处理；
  - `analysis.py`：日/周识别、形态/计划/决策、图表与 formation span；
  - `recognition.py`：实验配置、版本元数据、窗口裁剪、`MARKET_SCAN_PATTERN_TYPES`、`DISPLAY_DERIVATION_VERSION="scan_decision_v4_watch_2atr"`；
  - `market_data.py`：单标的/并发全量刷新与 symbol name 更新；
  - `backtest.py`：固定样本日线研究提交、恢复、列表、账户与报告；
  - `jobs.py`：统一 job 查询；
  - `state.py`：job 持久化辅助。
- `caisen/services/`：`neckline_alerts.py`（提醒池/飞书/回调/统一池）、`close_pipeline.py`（收盘流水线）、`thumbnail_renderer.py`（PNG 缩略图与锚点摘要），详见 [颈线提醒池与飞书推送](../../domain/neckline-alerts.md) 与 [收盘流水线与提醒发布](../../flows/close-pipeline-and-alerts.md)。

## 关键行为

- `data_refresh` 任务只保存在进程内 `runtime.jobs`，不落库；扫描/回测任务持久化。
- 服务重启：进行中的扫描与 fixed/daily 回测标为 `interrupted`，不自动续跑；legacy 扫描 job 导入。
- `/api/v1/neckline-alerts/*` 与 `/api/v1/mobile-hooks/feishu` 路由响应不声明 Pydantic `response_model`。
- OpenAPI 契约导出 `frontend/openapi.json` 并由 `npm --prefix frontend run generate:api` 生成 `frontend/src/api/schema.d.ts`；`tests/test_api_contracts.py` 校验两者与 app schema 一致。

## 测试与出处

- `tests/test_api_contracts.py`、`tests/test_workbench.py`、`tests/test_main_bottom_api.py`、`tests/test_v8_market_scan_api.py`、`tests/test_daily_backtest_api.py`、`tests/test_data_refresh.py`、`tests/test_scan_quality_filters_api.py`、`tests/test_neckline_alerts_api_and_cli.py`、`tests/test_close_pipeline_and_refresh.py`。
