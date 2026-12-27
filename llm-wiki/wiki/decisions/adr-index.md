---
title: ADR 索引与结论摘要
type: decision
updated: 2026-12-24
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
---

# ADR 索引与结论摘要

## 一句话摘要

`docs/adr/` 记录了形态识别、回测、存储、前端与架构接缝的关键决策；本页只给一句话结论和原文路径，细节以 ADR 原文为准。同编号有两篇 0001。

## 形态与规则

| ADR | 结论 |
|---|---|
| `docs/adr/0001-max-touch-corridor-neckline-search.md` | 纯颈线大底采用 Max-Touch High-Tip Fit + Supply Corridor + Body-Strict Coverage + 1.0 ATR 影线封顶与年化斜率约束，替代两点种子 + WLS 重拟；保证严格因果。 |
| `docs/adr/0001-support-spring-horizontal-floor-and-fixed-target.md` | Support Spring 作为独立水平支撑底结构（单尺度 2 ATR），目标策略为固定 +20%，全局止损 -8%；不复活 `w_bottom_spring` 或书内 4 触点箱体 `spring`。 |
| `docs/adr/0002-pole-channel-bull-flag-and-bidirectional-triangle-top.md` | `bull_flag` 改用最大 ER 旗杆 + 一维最小宽度平行旗面求解；`triangle_top` 作为因果双向收敛楔形（上破看多买点、下破失效）；前高确认才解锁测幅。 |
| `docs/adr/0004-freeze-breakout-confirmation-price.md` | 首次合格收盘越过边界时冻结确认价（边界 + 前一根 ATR 缓冲）；跌回边界取消本次尝试，结构失效禁止重试；`bull_flag` 首条有效轨道固定不再重拟。 |
| `docs/adr/0005-unify-bullish-continuation-patterns.md` | 将下飘旗形与向上确认的收敛三角形头部统一为 `bull_flag`，使用一套识别与交易规则；上缘有效突破为入场信号，收盘越过前高后解锁等幅目标。 |
| `docs/adr/0011-main-structure-scope-and-remove-nested-suppression.md` | **Main Structure** 仅限 `pure_neckline_bottom` 与 `triangle_bottom`；移除嵌套子形态抑制（`parent_id`/`execution_suppressed`）与同日主结构硬拒绝；所有形态独立竞争、独立回测。 |
| `docs/adr/0012-confirmed-structure-exit-floor-and-main-bottom-one-atr.md` | 确认结构退出按形态区分：`pure_neckline_bottom` 用 `max(2.5 ATR 动态退出, 确认日 close×0.85 / 入场成交价×0.92 floor)`；`bull_flag` 与 `triangle_bottom` 回退基线规则，不加 floor；其它形态不变。 |

## 回测与数据

| ADR | 结论 |
|---|---|
| `docs/adr/0003-pin-daily-research-inputs.md` | 固定样本研究使用 `caisen-full1000-20261207-v1` 冻结快照（仓库外、带校验清单），校验失败中止；实时行情探索需显式 `--live-data`。 |
| `docs/adr/0006-independent-per-pattern-backtest.md` | 回测改为 **Independent Pattern Trade** + **Fixed-Notional Evaluation**：每个 `pattern_id` 独立 10 万元名义、自己的 8% 止损与形态目标，无资金争用/路径依赖。 |
| `docs/adr/0009-backtest-execution-adapter-and-framework-parity.md` | 引入 `ExecutionAdapter` 接缝隔离 Backtrader；换用其它框架前必须通过关键与 10 标的账本 parity 门禁。 |

## 架构与工程

| ADR | 结论 |
|---|---|
| `docs/adr/0007-postgresql-state-and-columnar-market-files.md` | 应用状态迁至本机 PostgreSQL（psycopg v3 + SQLAlchemy 2 + Alembic），行情 OHLCV 保留本地 CSV/Parquet 列式文件；持久化统一走 `StorageRepository`。 |
| `docs/adr/0008-react-typescript-frontend-and-openapi-contract.md` | 前端迁至 React + TypeScript + Vite + Tailwind + TanStack Query + React Router + ECharts；通过 OpenAPI 生成类型客户端；全栈门禁覆盖前后端。 |
| `docs/adr/0010-modular-python-compute-with-c-adapter.md` | 保持 Python 主计算语言，拆分为六大深模块（market_data/pattern_engine/decision/backtest/storage/api）；C99 加速隔离在 `ComputeKernelAdapter` 后。 |

## 现状与差异

- ADR 0004、0005 头部标注 `Proposed` /「设计已确认，待实现」，但当前代码已存在对应的冻结确认价与统一 `bull_flag` 实现（见 [架构：形态识别引擎](../architecture/backend/pattern-engine.md) 与规则页）；ADR 的状态字段可能滞后于实现。
- ADR 0012 在 `docs/adr` 列表中存在，早期分支/文档中可能还有其它同名编号内容，以当前文件为准。

## 测试与出处

- ADR 相关实现测试：`tests/test_confirmed_structure_exit_regressions.py`、`tests/test_main_bottom_structure_exit.py`、`tests/test_unified_bull_flag.py`、`tests/test_structure_boundary.py`、`tests/test_independent_per_pattern_backtest.py`、`tests/test_backtest_adapter.py`。
