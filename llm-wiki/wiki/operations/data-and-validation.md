---
title: 数据口径与验证边界
type: operation
updated: 2026-12-24
sources:
  - docs/data-and-validation.md
  - README.md
  - caisen/market_data/bars.py
  - caisen/market_data/snapshot.py
  - tests/critical/test_daily_incremental_guards.py
  - tests/critical/test_accel_parity.py
---

# 数据口径与验证边界

## 一句话摘要

系统读取本地 `data/stocks`、`data/etfs` 行情，结果保留来源、最新日期与数据版本；刷新只做字段/日期整理，不保证完整历史与数值正确；周线正式 bar 依赖已核验 SSE 交易日历；固定研究回测依赖仓库外冻结快照清单。

## 行情数据口径

- 股票使用前复权日线（AkShare `stock_zh_a_daily(adjust="qfq")`），ETF 使用原始日线（`fund_etf_hist_sina`）；复权/API 基准记录在 `data/market_data_current/.market-data-basis.json`。
- `load_daily_bars` 会丢弃无效行、重复日期保留最后一行、检测隔夜跳空 >35% 的数据断点并分段；质量状态为 `usable` / `usable_with_warnings` / `unavailable` / `insufficient`。
- 刷新（README 与 `docs/data-and-validation.md`）**不校验** OHLCV 数值、历史覆盖或行数；不保存旧文件哈希、快照或刷新清单；原子临时替换，失败保留旧行情；网络临时错误最多重试 3 次（0.5/1 秒）；进度仅保存在当前进程，无恢复/续跑。
- 本地库存、复权与量能口径不等于完整历史市场；功能运行不代表策略盈利有效。

## 周线与因果性

- 周线按 XSHG 官方交易日历聚合；2020–2026 为已核验年份（`caisen/data/xshg-official-closures.json`），未核验年份或未完成周只作预览（`provisional_bars`），不进入正式识别。
- 前缀因果性：未来 K 线不能改写过去已知的拐点、冻结边界与确认事件；增量与批处理结果需保持一致（`tests/critical/test_daily_incremental_guards.py`）。
- 关键守卫还包括 C99 加速核与纯 Python 参考实现数值一致（`tests/critical/test_accel_parity.py`）、扫描与回测共用策略常量与信号（`tests/critical/test_scan_backtest_strategy_parity.py`）。

## 固定研究快照

- 基准快照 `caisen-full1000-20261207-v1`（截止 `2026-12-07`）固定 800 股票 + 200 ETF 成员、行情、最小价格变动信息和清单；快照在仓库外 `caisen-backtest-snapshots/` 下，可由 `CAISEN_RESEARCH_SNAPSHOT` 指定。
- `verify_snapshot` 校验 manifest id/date_to、成员数量、精确文件集合与 SHA-256，失败中止回测；运行清单记录快照版本与 manifest SHA-256。
- 日线回测默认固定 10 万元名义金额、100 股/份整手、零费用、期末收盘退出；独立形态交易（`Independent Pattern Trade`）与固定名义评估（`Fixed-Notional Evaluation`）语义见 `docs/adr/0006`。

## 已移除/不提供的能力

- 不提供任意历史截止日期分析（`GET /api/v1/analysis` 拒绝 `asof/as_of`）。
- 不提供历史形态单独详情接口（`GET /api/v1/patterns/{id}` 返回 410），已结束形态通过标的详情当前图表查看。
- 人工复核、盲标校准、任意历史回放工具已移除（`tests/critical/test_retired_features.py`）。

## 现状与差异

- 当前 `config/instruments.json` 注册表为空，tick 默认按资产类别推断，质量标记中授权验证多为未验证。
- `docs/data-and-validation.md` 描述的是产品口径；具体实现常量（如跳空阈值、重试次数）以 `caisen/market_data/bars.py` 与 `refresh.py` 为准。

## 测试与出处

- `docs/data-and-validation.md`、`tests/test_market_data.py`、`tests/test_market_data_parquet.py`、`tests/test_instrument_ticks.py`、`tests/test_data_refresh.py`、`tests/critical/`。
