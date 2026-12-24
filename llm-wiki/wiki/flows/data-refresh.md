---
title: 行情刷新流程
type: flow
updated: 2026-12-24
sources:
  - caisen/api/routers/market_data.py
  - caisen/api/services/market_data.py
  - caisen/market_data/refresh.py
  - caisen/market_data/bars.py
  - caisen/market_data/instruments.py
  - scripts/daily_refresh.py
  - tests/test_data_refresh.py
---

# 行情刷新流程

## 触发入口

- 详情页单标的刷新 / 扫描页“更新全部”：`POST /api/v1/data/refresh`，body 为 `{"code":"000001","kind":"stock"}` 或 `{"scope":"all"}`，返回 202 与 `job_id`，前端轮询 `GET /api/v1/jobs/{job_id}`。
- 本地定时：`scripts/daily_refresh.py`（README 提到每天上海时间 05:00 调用），遍历 `discover_instruments` 的结果逐个刷新，`SIGALRM` 单标的 10 秒超时，失败退出码 1。

## 端到端步骤

1. `services/market_data.py:start_data_refresh_service`：
   - 单标的校验：6 位数字代码、`kind∈{stock,etf}`、本地文件存在；或 `scope="all"`；
   - 构造 inventory，写入 `runtime.jobs[job_id]`（仅进程内，不落库），启动后台线程 `_refresh_worker`。
2. `_refresh_worker`：按顺序对每个标的调用 `runtime.refresh_one(root, code, kind)`，更新进度/成功/失败计数；全量刷新每处理完一个标的 `sleep(0.25)` 限速；异常将 job 标为 failed。
3. `caisen/market_data/refresh.py:refresh_one`（模块级锁串行化）：
   - `fetch_history`：股票 - `ak.stock_zh_a_daily(symbol, adjust="qfq")`；ETF - `ak.fund_etf_hist_sina`；瞬态网络错误最多重试 3 次（退避 `0.5×2^attempt`）；
   - `_normalize`：列名别名映射、日期格式化为 `YYYY-MM-DD`、补 `code`/`name`、固定列顺序；
   - `_atomic_write`：同目录临时文件 + fsync + `os.replace` 写入 `data/market_data_current/.market-data-basis.json`（复权基准/API 来源）与 `data/{stocks|etfs}/<code>.csv`；
   - `invalidate_parquet_cache` 删除同目录 `.parquet` 边车，并调用 `load_daily_bars` 重建缓存；返回行数、首末日、复权方式、来源与重试次数。
4. `load_daily_bars` 读取行情时：缓存命中条件为 schema 版本、CSV mtime/size、代码/kind 匹配；未命中则读 CSV、丢弃无效行、去重排序、检测隔夜跳空 >35% 分段并原子写 Parquet 边车。

## 不变式与边界

- 只整理字段与日期格式，**不校验** OHLCV 数值、历史覆盖或行数；不保存旧文件哈希/快照/刷新清单。
- 下载、格式转换或写入失败时保留旧行情文件；临时替换保证文件原子性。
- 进度与结果仅保存在当前进程的 `runtime.jobs`，没有恢复接口、续跑检查点或服务重启恢复；中断后重新发起整次更新。
- 分析与扫描完全离线，不会触发行情刷新。

## 现状与差异

- `scripts/daily_refresh.py` 的自动化依赖电脑与桌面端保持运行；README 提到 05:00 调度，但仓库中没有内嵌调度器配置，需外部定时任务触发。
- 刷新任务不持久化，与扫描/回测任务保存到 `jobs` 表不同。

## 测试与出处

- `tests/test_data_refresh.py`、`tests/test_market_data.py`、`tests/test_market_data_parquet.py`、`tests/test_instrument_ticks.py`、`tests/critical/test_retired_features.py`（确认刷新进度不落库）。
