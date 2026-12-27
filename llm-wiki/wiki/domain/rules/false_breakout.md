---
title: 规则 false_breakout（假突破）
type: rule
updated: 2026-12-24
sources:
  - caisen/rules/patterns.v2.json
  - docs/rule-cards.md
  - caisen/pattern_engine/patterns.py
  - caisen/migration.py
---

# false_breakout（假突破）

## 书本定义与来源

- 规则 ID：`false_breakout`，别名“整理区上破后收回”，方向 bearish。
- 原书出处：印刷页 41 / PDF 页 56，「整理区上破收回及下缘跌破示例」，已核验。
- 书本拓扑：既有整理区上缘被向上突破后，价格回落并收回整理区；下缘是后续延续边界。
- 确认：收盘回到箱体内确认假突破事件；再跌破箱体下缘作为更完整的空头延续确认单独记录（`followthrough_confirmed_by`）。失效—再次收盘站上原整理区上缘。
- 目标：无统一测幅目标（`targets=[]`）。
- 工程参数与 `spring` 相同：箱体 4 次交替边界触点、最短 10 根、边界容差 `max(0.5 ATR, 5%中位价)`、最大宽度 6 ATR、箱内收盘比例 ≥0.8、回收窗口 20 根。无成交量硬条件。

## 当前系统实现

- 生产启用：**否**。
- 仅旧批量 `caisen/pattern_engine/patterns.py:_detect_box_reclaims` 在 `detect_patterns` 产生（带 `ambiguous_structure` 与 `reclaim_event` flags）；`caisen/migration.py` 标为 `unsupported`。
- 不参与 `decision`、交易计划或回测；生产不做空。

## 决策 / 目标 / 退出

- 无生产计划/退出实现。

## 现状与差异

- 产品范围仍保留审计目录条目，但当前工作台不提供该形态扫描或图表。

## 测试与出处

- 目录校验：`tests/critical/test_rule_catalog.py`；旧批量：`tests/test_patterns.py`；迁移：`tests/test_migration.py`。
