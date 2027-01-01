---
title: 行情数据层（caisen/market_data）
type: module
updated: 2026-12-31
sources:
  - caisen/market_data/__init__.py
  - caisen/market_data/instruments.py
  - caisen/market_data/bars.py
  - caisen/market_data/calendar.py
  - caisen/market_data/names.py
  - caisen/market_data/refresh.py
  - caisen/market_data/snapshot.py
  - caisen/data/xshg-official-closures.json
---

# 行情数据层（`caisen/market_data/`）

## 一句话摘要

本地股票/ETF 日线的发现、规范化、质量标记、Parquet 透明缓存、XSHG 交易日历周线聚合、并发 AkShare 增量刷新、标的简称缓存与固定研究快照校验。

## 模块划分

### 标的与 tick 规则（`instruments.py`）

- `discover_instruments(root)`：扫描 `data/stocks/*.csv`（stock）与 `data/etfs/*.csv`（etf）并排序。
- `resolve_instrument_tick(root, instrument)`：优先读取 `config/instruments.json`（`CAISEN_INSTRUMENTS` 可覆盖）注册的 tick size；否则 stock `0.01`、etf `0.001`。
- 常量：`TICK_RULE_VERSION="exchange-asset-class-tick-v1"`。

### 标的简称（`names.py`）

- 缓存文件 `data/symbol_names.json`（`NAMES_RELATIVE_PATH`）。
- `load_symbol_names`、`resolve_display_name`、`fetch_symbol_names`、`update_symbol_names`；行情刷新服役期间会更新简称并同步已保存扫描结果中的名称（`sync_scan_result_names` 在服务启动和刷新后调用）。

### 日线、Parquet 缓存与质量（`bars.py`）

- `load_daily_bars(instrument, root) -> MarketDataResult`：先查 `<code>.parquet` 边车缓存（校验 schema 版本、CSV mtime/size、代码/kind 等）；未命中读 CSV，规范化列别名、丢弃无效行、重复日期保留最后一行、检测隔夜跳空 `>35%` 并分段；原子写 Parquet 缓存。
- `data_version` 由文件 sha256、kind/code、复权基准、tick 规则等哈希得到；`quality_status` 为 `usable` / `usable_with_warnings` / `unavailable` / `insufficient`。
- 复权与 API 基准记录在 `data/market_data_current/.market-data-basis.json`；`invalidate_parquet_cache(csv_path)` 删除边车。
- 其他：`normalize_bars`、`load_local_history`、`audit_market_inventory`。

### 交易日历与周线（`calendar.py`）

- `ChinaXSHGCalendar`：读取 `caisen/data/xshg-official-closures.json`（2020–2026 已核验年份）；未核验年份可用 `exchange_calendars` 预览。
- `ObservedFridayCalendar` 回退；`default_china_calendar()` 缓存单例。
- `aggregate_weekly(bars, calendar)`：按周一分组 OHLCV；只有年份已核验且覆盖完整交易周的 bars 进入 `completed`，否则进入 `provisional_bars`（预览）。

### 并发 AkShare 刷新（`refresh.py`）

- `fetch_history(code, kind)`：股票 `ak.stock_zh_a_daily(..., adjust="qfq")`，ETF `ak.fund_etf_hist_sina`；瞬态错误重试最多 3 次，退避 `0.5×2^attempt`。
- `refresh_one(root, code, kind)`：抓取 → 规范化 → 更新基准元数据（`_update_market_data_basis` 在模块锁内串行写入 `.market-data-basis.json`）→ 原子写 CSV → 使 Parquet 缓存失效并重建；**抓取、CSV 写入与缓存重建可并发执行**，仅共享基准写入串行化。
- 常量：`SOURCE_NAME="AkShare Sina daily history"`、`PROVIDER_RETRY_ATTEMPTS=3`、`PROVIDER_RETRY_BASE_SECONDS=0.5`。
- 刷新只整理字段与日期，不校验 OHLCV 数值、历史覆盖或行数；失败保留旧行情。

### 冻结研究快照（`snapshot.py`）

- 常量：`SNAPSHOT_ID="caisen-full1000-20261207-v1"`、`SNAPSHOT_DATE="2026-12-07"`。
- `default_snapshot_root()`：`CAISEN_RESEARCH_SNAPSHOT` 环境变量，否则仓库父目录 `caisen-backtest-snapshots/<snapshot_id>`。
- `verify_snapshot(root)`：校验 manifest 的 id/date_to、universe（800 stock + 200 ETF）、精确文件集合与所有文件 SHA-256，失败抛 `ValueError`。
- `capture_snapshot(...)`：从参考运行报告生成不可变快照目录（暂存、校验后原子 rename）。

## 测试与出处

- `tests/test_market_data.py`、`tests/test_market_data_parquet.py`、`tests/test_instrument_ticks.py`、`tests/test_data_refresh.py`、`tests/test_symbol_names.py`、`tests/test_close_pipeline_and_refresh.py`、`tests/test_research_release_manifest.py`。
