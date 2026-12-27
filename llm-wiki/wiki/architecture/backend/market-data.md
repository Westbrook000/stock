---
title: 行情数据层（caisen/market_data）
type: module
updated: 2026-12-24
sources:
  - caisen/market_data/__init__.py
  - caisen/market_data/instruments.py
  - caisen/market_data/bars.py
  - caisen/market_data/calendar.py
  - caisen/market_data/refresh.py
  - caisen/market_data/snapshot.py
  - caisen/data/xshg-official-closures.json
---

# 行情数据层（`caisen/market_data/`）

## 一句话摘要

本地股票/ETF 日线的发现、规范化、质量标记、Parquet 透明缓存、XSHG 交易日历周线聚合、AkShare 增量刷新，以及固定研究快照的清单校验。

## 模块划分

### 标的与 tick 规则（`instruments.py`）

- `discover_instruments(root)`：扫描 `data/stocks/*.csv`（stock）与 `data/etfs/*.csv`（etf），排序后返回 `InstrumentFile`。
- `resolve_instrument_tick(root, instrument)`：优先读取 `config/instruments.json`（可由 `CAISEN_INSTRUMENTS` 覆盖）注册的 tick size；否则按资产类别默认（stock `0.01`、etf `0.001`）；来源记录为 `registry` 或 `exchange_asset_class`。当前注册表为空。

### 日线、Parquet 缓存与质量（`bars.py`）

- `load_daily_bars(instrument, root) -> MarketDataResult`：
  - 优先命中同目录 `<code>.parquet` 边车缓存（校验 schema 版本、CSV mtime/size、代码/kind 等）；
  - 未命中则读 CSV，支持中英文列别名，丢弃无效行（价格 > 0、volume ≥ 0、high/low 一致），重复日期保留最后一行；
  - 检测隔夜跳空 `> 35%` 的数据断点并分段（`segments`、`segment_id`）；
  - 写 Parquet 缓存（原子替换，失败静默）。
- `data_version` 由文件 sha256、kind/code、复权基准、tick 规则等哈希得到；`quality_status` 为 `usable` / `usable_with_warnings` / `unavailable` / `insufficient`。
- 复权与 API 基准记录在 `data/market_data_current/.market-data-basis.json`；`invalidate_parquet_cache(csv_path)` 删除边车。
- 其他公开函数：`normalize_bars`、`load_local_history`、`audit_market_inventory`。

### 交易日历与周线（`calendar.py`）

- `ChinaXSHGCalendar`：读取 `caisen/data/xshg-official-closures.json`（2020–2026 已核验年份的 SSE 官方休市区间）；未核验年份可用 `exchange_calendars` 预览。
- `ObservedFridayCalendar` 为保守回退；`default_china_calendar()` 提供缓存单例。
- `aggregate_weekly(bars, calendar)`：按周一分组的 OHLCV 聚合；只有该周已核验且覆盖完整交易周时才计入 `completed`，否则进入 `provisional_bars`（预览），并更新 `calendar_version` 与 `data_version`。

### AkShare 刷新（`refresh.py`）

- `fetch_history(code, kind)`：股票走 `ak.stock_zh_a_daily(..., adjust="qfq")`，ETF 走 `ak.fund_etf_hist_sina`；仅对瞬态网络错误重试（最多 3 次，退避 `0.5*2**attempt`）。
- `refresh_one(root, code, kind)`：抓取 → 规范化 → 原子写 CSV 与基准文件 → 使 Parquet 缓存失效并重建；模块级锁串行化写入。
- 局限（README）：只整理字段和日期，不校验 OHLCV 数值、历史覆盖或行数；不保存旧文件快照/刷新清单；失败保留旧行情；刷新进度只在当前进程，无恢复/续跑。

### 冻结研究快照（`snapshot.py`）

- 常量：`SNAPSHOT_ID = "caisen-full1000-20261207-v1"`、`SNAPSHOT_DATE = "2026-12-07"`。
- `default_snapshot_root()`：`CAISEN_RESEARCH_SNAPSHOT` 环境变量，否则仓库父目录 `caisen-backtest-snapshots/<snapshot_id>`。
- `verify_snapshot(root)`：校验 manifest 的 id/date_to、universe（800 stock + 200 ETF）、精确文件集合与所有文件 SHA-256，失败抛 `ValueError`。
- `capture_snapshot(...)`：从参考运行报告生成不可变快照目录（暂存、校验后原子 rename）。

## 现状与差异

- `config/instruments.json` 当前为空注册表，因此 tick 默认按资产类别推断，质量信息中的 registry 绑定验证标记多为未验证（`usable_with_warnings`）。
- 文档 `docs/data-and-validation.md` 记录的数据口径与本地库存限制仍需以实际文件为准；见 [数据口径与验证](../../operations/data-and-validation.md)。

## 测试与出处

- `tests/test_market_data.py`、`tests/test_market_data_parquet.py`、`tests/test_instrument_ticks.py`、`tests/test_data_refresh.py`、`tests/test_market_scan_release.py`（快照/发布相关）、`tests/test_research_release_manifest.py`。
