---
title: ADR 索引与结论摘要
type: decision
updated: 2026-12-31
sources:
  - docs/adr/0001-max-touch-corridor-neckline-search.md
  - docs/adr/0001-support-spring-horizontal-floor-and-fixed-target.md
  - docs/adr/0002-pole-channel-bull-flag-and-bidirectional-triangle-top.md
  - docs/adr/0003-pin-daily-research-inputs.md
  - docs/adr/0004-freeze-breakout-confirmation-price.md
  - docs/adr/0005-unify-bullish-continuation-patterns.md
  - docs/adr/0006-independent-per-pattern-backtest.md
  - docs/adr/0007-postgresql-state-and-columnar-market-files.md
  - docs/adr/0008-react-typescript-frontend-and-openapi-contract.md
  - docs/adr/0009-backtest-execution-adapter-and-framework-parity.md
  - docs/adr/0010-modular-python-compute-with-c-adapter.md
  - docs/adr/0011-main-structure-scope-and-remove-nested-suppression.md
  - docs/adr/0012-confirmed-structure-exit-floor-and-main-bottom-one-atr.md
  - docs/adr/0012-scan-quality-filters-and-action-pattern-linkage.md
  - docs/adr/0013-intraday-alert-pool-and-stock-monitor-integration.md
---

# ADR 索引与结论摘要

## 一句话摘要

`docs/adr/` 当前有 15 篇记录，覆盖形态识别、回测、存储、前端、提醒池与质量筛选的关键决策。本页只给一句话结论和原文路径，细节以 ADR 原文为准；相同编号存在两篇 `0001` 与两篇 `0012`。

## 形态与规则

| ADR | 结论 |
|---|---|
| `docs/adr/0001-max-touch-corridor-neckline-search.md` | 纯颈线大底采用 Max-Touch High-Tip Fit + Supply Corridor + Body-Strict Coverage + 1.0 ATR 影线封顶与年化斜率约束，保证严格因果。 |
| `docs/adr/0001-support-spring-horizontal-floor-and-fixed-target.md` | Support Spring 为独立单尺度（2 ATR）水平支撑底结构，固定 +20% 目标与全局 −8% 止损。 |
| `docs/adr/0002-pole-channel-bull-flag-and-bidirectional-triangle-top.md` | `bull_flag` 采用最大 ER 旗杆 + 一维最小宽度平行旗面求解；`triangle_top` 作为因果双向收敛楔形（上破看多买点、下破静默失效）；前高确认后解锁测幅。 |
| `docs/adr/0004-freeze-breakout-confirmation-price.md` | 首次合格收盘越过边界时冻结确认价（边界 + 前一根 ATR 缓冲）；跌回边界取消本次尝试，结构失效禁止重试；`bull_flag` 首条有效轨道固定。 |
| `docs/adr/0005-unify-bullish-continuation-patterns.md` | 下飘旗形与向上确认的收敛三角形统一为 `bull_flag`；上缘有效突破为入场信号，收盘越过前高后解锁等幅目标。 |
| `docs/adr/0011-main-structure-scope-and-remove-nested-suppression.md` | **Main Structure** 仅限 `pure_neckline_bottom` 与 `triangle_bottom`；移除嵌套子形态抑制与同日主结构硬拒绝；所有形态独立竞争、独立回测。 |
| `docs/adr/0012-confirmed-structure-exit-floor-and-main-bottom-one-atr.md` | 确认结构退出按形态区分：`pure_neckline_bottom` 用 `max(2.5 ATR 动态退出, 确认日 close×0.85 / 成交价×0.92 floor)`；`bull_flag` 与 `triangle_bottom` 回到无 floor 基线；其它形态不变。 |

## 回测、数据与扫描

| ADR | 结论 |
|---|---|
| `docs/adr/0003-pin-daily-research-inputs.md` | 固定样本研究使用 `caisen-full1000-20261207-v1` 冻结快照（仓库外、带校验清单），校验失败中止；实时探索需显式 `--live-data`。 |
| `docs/adr/0006-independent-per-pattern-backtest.md` | 回测使用 **Independent Pattern Trade** + **Fixed-Notional Evaluation**：每个 `pattern_id` 独立 10 万元名义、自己的 8% 止损与形态目标。 |
| `docs/adr/0009-backtest-execution-adapter-and-framework-parity.md` | 引入 `ExecutionAdapter` 接缝隔离 Backtrader；换用其它框架前需通过关键与 10 标的账本 parity 门禁。 |
| `docs/adr/0012-scan-quality-filters-and-action-pattern-linkage.md` | 扫描结果层增加 `Pattern Quality Filter`、`Curated Quality Preset`、`Action-Shape Linkage`、`Small-Sample Scan Run` 默认隐藏与扫描删除；结果筛选不改变识别/回测。 |

## 架构、提醒池与工程

| ADR | 结论 |
|---|---|
| `docs/adr/0007-postgresql-state-and-columnar-market-files.md` | 应用状态迁至本机 PostgreSQL（psycopg v3 + SQLAlchemy 2 + Alembic），行情 OHLCV 保留本地 CSV/Parquet 列式文件；持久化统一走 `StorageRepository`。 |
| `docs/adr/0008-react-typescript-frontend-and-openapi-contract.md` | 前端使用 React + TypeScript + Vite + Tailwind + TanStack Query + React Router + ECharts；通过 OpenAPI 生成类型客户端；全栈门禁覆盖前后端。 |
| `docs/adr/0010-modular-python-compute-with-c-adapter.md` | 保持 Python 主计算语言，拆分为六大深模块；C99 加速隔离在 `ComputeKernelAdapter` 后。 |
| `docs/adr/0013-intraday-alert-pool-and-stock-monitor-integration.md` | Caisen PostgreSQL 作为不可变快照/配置/飞书状态/池成员真源；ScheduleTask `stock-monitor` 负责盘中轮询与推送；Pre-Breakout Watch `upper = Frozen Confirmation Price × (1+buffer)`，Confirmed Pullback `lower = Frozen Neckline + max(2 ticks, 0.5×ATR14)`；共享监控池经 `/alert-pool` 管理。 |

## 测试与出处

- 相关测试：`tests/test_confirmed_structure_exit_regressions.py`、`tests/test_main_bottom_structure_exit.py`、`tests/test_unified_bull_flag.py`、`tests/test_structure_boundary.py`、`tests/test_independent_per_pattern_backtest.py`、`tests/test_backtest_adapter.py`、`tests/test_scan_quality_filters_api.py`、`tests/test_neckline_alert_service.py`、`tests/test_neckline_storage.py`、`tests/test_close_pipeline_and_refresh.py`。
