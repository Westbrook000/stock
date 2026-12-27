---
title: API 层（caisen/api）
type: module
updated: 2026-12-24
sources:
  - caisen/api/app.py
  - caisen/api/runtime.py
  - caisen/api/schemas.py
  - caisen/api/services/scan.py
  - caisen/api/services/analysis.py
  - caisen/api/services/backtest.py
  - caisen/api/services/market_data.py
  - caisen/api/services/recognition.py
  - caisen/api/services/jobs.py
---

# API 层（`caisen/api/`）

## 一句话摘要

FastAPI 应用与 Pydantic v2 契约层：暴露 `/api/v1` 的 health、analysis、scan、data refresh、jobs、backtest 路由，并同进程托管 `frontend/dist` 静态资源和 SPA 回退。启动入口为 `scripts/serve.py`（`uv.run("caisen.api:app", 127.0.0.1:8301)`）。

## 应用工厂与生命周期

- `caisen/api/app.py:create_app` 注册 6 个 router（health、analysis、scan、market_data、jobs、backtest）；模块级 `app = create_app()`。
- 前端托管：存在 `frontend/dist/assets` 时挂载 `/assets`；`/`、`/scan`、`/detail`、`/daily-backtest` 返回 `frontend/dist/index.html`，缺失时返回 503。
- `_lifespan`：启动时导入 legacy scan jobs、把 queued/running 扫描标为 `interrupted`、把重启前的 fixed/daily 回测标为 `interrupted`（不自动续跑）；关闭时停止活跃扫描进程池。
- `caisen/api/runtime.py:ApiRuntimeContext` 集中保存可变任务状态与可替换钩子（行情加载、识别、决策、job 持久化、线程/时间等），测试通过 `set_runtime` / `use_runtime` 替换。

## 路由清单

| 方法与路径 | 处理函数 | 说明 |
|---|---|---|
| `GET /api/v1/health` | `routers/health.py:health` | 返回版本、`scan_pattern_types`、`recognition_experiment`、source identity、`research_snapshot_date` 等 |
| `GET /api/v1/analysis` | `routers/analysis.py:analysis` | 查询参数 `code`、`kind`（stock/etf）、`timeframe`（1d/1w）、`experiment`；返回最新分析、图表行情、形态与决策 |
| `GET /api/v1/patterns/{pattern_id}` | `routers/analysis.py:pattern_detail` | 固定 410（历史形态证据不再保存） |
| `POST /api/v1/scans` | `routers/scan.py:start_scan` | 202 启动异步市场扫描 |
| `GET /api/v1/scans` | `routers/scan.py:list_scans` | 扫描历史分页（每页 50，倒序） |
| `GET /api/v1/scans/{scan_id}/results` | `routers/scan.py:scan_results` | 结果过滤、排序、分页（每页 50） |
| `POST /api/v1/data/refresh` | `routers/market_data.py:start_data_refresh` | 202 刷新单标或 `scope="all"` |
| `GET /api/v1/jobs/{job_id}` | `routers/jobs.py:get_job` | 先查 scan_runs，再查 jobs/runtime |
| `POST /api/v1/backtests` | `routers/backtest.py:start_daily_backtest` | 202 启动固定样本日线研究；只接受空 body 或受支持 `experiment` |
| `GET /api/v1/backtests` | `routers/backtest.py:list_daily_backtests` | 日线回测历史分页（每页 50） |
| `GET /api/v1/backtests/{job_id}` | `routers/backtest.py:get_daily_backtest` | 任务详情与 artifacts |
| `GET /api/v1/backtests/{job_id}/accounts/{filename}` | `routers/backtest.py:daily_backtest_account` | 返回单账户 JSON，严格校验文件名与目录防穿越 |
| `GET /api/v1/backtests/{job_id}/report` | `routers/backtest.py:daily_backtest_report` | 完成任务返回 HTML 报告，否则 409/404 |
| `POST /api/v1/fixed-backtests` | `routers/backtest.py:start_fixed_backtest` | 固定 410（旧固定回测提交已退役） |
| `GET /api/v1/fixed-backtests`、`/{job_id}`、`/{job_id}/report` | `routers/backtest.py` | 只读历史 fixed 回测任务与报告 |

## 契约与 Service 分层

- `caisen/api/schemas.py`：Pydantic v2 请求/响应模型；`DecisionAction` 枚举（`CONSIDER_BUY`、`WATCH`、`SELL_IF_HELD`、`WAIT`、`INSUFFICIENT_DATA`）；历史 suppression 字段（`parent_id`、`parent_pattern_id`、`execution_suppressed`）在模型层被静默剔除（ADR 0011）。
- `caisen/api/services/` 承担业务编排：
  - `scan.py`：参数校验与默认值（默认时间框架 `1d/1w`、范围 stock+etf、默认形态 `MARKET_SCAN_PATTERN_TYPES`），`ProcessPoolExecutor` 多进程扫描，结果摘要与排名入库；
  - `analysis.py`：加载本地日线并聚合周线，运行日/周识别，生成形态、交易计划与决策；
  - `recognition.py`：实验配置解析、版本元数据、形态窗口裁剪、展示派生常量（`DEFAULT_MARKET_RECOGNITION_EXPERIMENT = "unified_bull_flag_market"`、`MARKET_SCAN_PATTERN_TYPES`、`DISPLAY_DERIVATION_VERSION`）；
  - `market_data.py`：单标的 / 全量刷新后台线程；
  - `backtest.py`：固定样本日线回测任务提交、恢复与报告读取；
  - `jobs.py`：统一 job 查询。

## 现状与差异

- `caisen/api/app.py` 未挂载 `/static`，但历史 fixed 回测报告链接改写仍引用 `/static/fixed-backtest-report.js` 路径。
- `data_refresh` 任务只保存在进程内 `runtime.jobs`，不落库；服务重启后不可恢复。
- 当前 `caisen/api/routers/` 与 `caisen/api/services/` 是 API 层的实际组织结构，`caisen/api/__init__.py` 仍提供兼容 re-export。
- 端点行为与 README「接口」一节基本一致；README 未列出 `GET /api/v1/scans`、`GET /api/v1/backtests`（列表）、账户 JSON 和只读 fixed 端点。

## 测试与出处

- API 契约与端到端行为：`tests/test_api_contracts.py`、`tests/test_main_bottom_api.py`、`tests/test_v8_market_scan_api.py`、`tests/test_daily_backtest_api.py`、`tests/test_data_refresh.py`、`tests/test_workbench.py`。
- 路由与服务实现见上表路径；`AGENTS.md` 的页面/API 变更发布要求见 [本机发布与 live 服务](../../operations/release-and-live-service.md)。
