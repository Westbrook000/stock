---
title: 规则 spring（破底翻）
type: rule
updated: 2026-12-24
sources:
  - caisen/rules/patterns.v2.json
  - docs/rule-cards.md
  - caisen/pattern_engine/patterns.py
  - caisen/pattern_engine/support_spring.py
  - caisen/migration.py
  - docs/adr/0001-support-spring-horizontal-floor-and-fixed-target.md
---

# spring（破底翻）

## 书本定义与来源

- 规则 ID：`spring`，别名“破底翻多头买进信号”，方向 bullish。
- 原书出处：印刷页 5 / PDF 页 20，「破底翻整理区示例及操作方式」，已核验。
- 拓扑：既有整理区下缘被向下跌破，之后价格收复箱体下缘；箱体上缘仍是后续边界。
- 生命线：形成—先建立可定位整理箱体，价格向下越过下缘但未收复；确认—收盘重新回到原整理区内（收复后收盘突破箱体上缘作为更强后续事件单独记录）；失效—收复前继续破坏结构低点，或收复后再收盘跌破箱体下缘。
- 目标：**无统一测幅目标**（`targets=[]`）。
- 箱体工程初值：交替边界触点 4、最短跨度 10 根、边界容差 `max(0.5 ATR, 5%中位价)`、最大宽度 6 ATR、箱内收盘比例 ≥0.8、回收窗口 20 根。无成交量硬条件。

## 当前系统实现

- 生产启用：**否**（`spring` 本身不参与生产扫描/决策）。
- 仅旧批量 `caisen/pattern_engine/patterns.py:_detect_box_reclaims` 在 `detect_patterns` 中生成 4 触点整理箱的 `spring`（带 `ambiguous_structure` 与 `reclaim_event` flags），参数硬编码与目录一致。
- 生产替代形态是独立设计的 [support_spring](support_spring.md)：单尺度 2 ATR、水平 **Support Floor**（不要求 4 触点箱体）、至少 2 个独立支撑触点、固定 **+20%** 目标（ADR 0001）。ADR 0001 明确不迁移书内 4-touch box `spring`。

## 决策 / 目标 / 退出

- `caisen/decision.py` 只处理 `SUPPORTED_NEW_PATH_TYPES`，`spring` 不生成买卖计划。
- 生产 `support_spring` 的目标与止损见 [support_spring](support_spring.md) 与 [目标、止损与退出](../targets-stops-exits.md)。

## 现状与差异

- `docs/rule-cards.md` 将“破底翻”描述为 4 触点整理箱工程初值，但这是目录/旧批量规则；工作台实际用的是 `support_spring`（2 触点水平支撑，不在 10 条目录中），两者名称容易混淆。
- `caisen/migration.py` 将 `spring` 列入目录不支持的新路径族之外（`unsupported`）。

## 测试与出处

- 目录校验：`tests/critical/test_rule_catalog.py`；旧批量箱体行为：`caisen/pattern_engine/patterns.py`。
- 生产替代：`tests/test_support_spring.py`、`tests/test_support_spring_scan_decision.py`、`tests/test_support_spring_target_policy.py`。
