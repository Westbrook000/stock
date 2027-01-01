---
title: 行情刷新流程
type: flow
updated: 2026-12-31
sources:
  - caisen/api/routers/market_data.py
  - caisen/api/services/market_data.py
  - caisen/market_data/refresh.py
  - caisen/market_data/bars.py
  - caisen/market_data/instruments.py
  - caisen/market_data/names.py
  - scripts/daily_refresh.py
  - tests/test_data_refresh.py
  - tests/test_close_pipeline_and_refresh.py
---

# 行情刷新流程

## 触发入口

- 详情页单标的刷新 / 扫描页“更新全部”：`POST /api/v1/data/refresh`，body `{"code":"000001","kind":"stock"}` 或 `{"scope":"all"}`，可带 `workers`（1–8）；返回 202 + `job_id`，前端轮询 `GET /api/v1/jobs/{job_id}`。
- 收盘流水线 `pipeline close` 通过 `POST /api/v1/data/refresh {"scope":"all","workers":N}` 触发。
- 本地定时：`scripts/daily_refresh.py` 遍历 `discover_instruments` 逐个刷新（单标的 `SIGALRM` 10 秒超时），先同步 `data/symbol_names.json` 与扫描结果名称，失败退出码 1。

## 端到端步骤

1. `services/market_data.py:start_data_refresh_service`：
   - 单标的校验（6 位数字、kind、文件存在）或 `scope="all"`；
   - `workers = max(1, min(8, params.workers or (4 if scope=="all" else 1)))`；
   - 构造 inventory，写入 `runtime.jobs[job_id]`（仅进程内，不落库），启动 daemon 线程 `_refresh_worker`。
2. `_refresh_worker`：当 `workers > 1` 且标的多于 1 个时使用 `ThreadPoolExecutor` 并发刷新（`as_completed` 累加进度/成功/失败，单标的异常进入 failures）；否则串行（`scope=="all"` 每处理一个后 `sleep(0.25)`）；更新 `symbol_names_updated*` 等字段。
3. `market_data/refresh.py:refresh_one` → `_refresh_one_unlocked`：
   - `fetch_history`：股票 `ak.stock_zh_a_daily(..., adjust="qfq")`；ETF `ak.fund_etf_hist_sina`；瞬态网络错误最多重试 3 次（`0.5×2^attempt`）；
   - `_normalize`：列名别名、日期格式 `YYYY-MM-DD`、补 `code`/`name`；
   - `_update_market_data_basis` 在模块锁内更新 `data/market_data_current/.market-data-basis.json`（复权基准/来源 API）；抓取/CSV 原子写/缓存重建可并发；
   - `_atomic_write` 写 `data/{stocks|etfs}/<code>.csv`；`invalidate_parquet_cache` 删除同目录 `.parquet` 边车并调用 `load_daily_bars` 重建；
   - 返回行数、首末日、复权方式、来源与重试次数。
4. `load_daily_bars` 读取时：缓存命中校验 schema 版本/CSV mtime/size/代码/kind；未命中读 CSV、清无效行、去重排序、断点分段并原子写 Parquet 边车。

## 不变式与边界

- 只整理字段与日期格式，不校验 OHLCV 数值、历史覆盖或行数；不保存旧文件哈希/快照/刷新清单。
- 下载/格式/写入失败保留旧行情；临时替换保证文件原子性；基准元数据写串行化。
- 进度与结果仅保存在当前进程 `runtime.jobs`，无恢复/续跑/重启恢复。
- 分析与扫描完全离线，不触发行情刷新。

## 测试与出处

- `tests/test_data_refresh.py`、`tests/test_market_data.py`、`tests/test_market_data_parquet.py`、`tests/test_instrument_ticks.py`、`tests/test_symbol_names.py`、`tests/test_close_pipeline_and_refresh.py`、`tests/test_workbench.py`、`tests/critical/test_retired_features.py`。
