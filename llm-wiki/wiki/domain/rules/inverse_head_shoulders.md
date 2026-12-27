---
title: 规则 inverse_head_shoulders（头肩底涨幅满足计算）
type: rule
updated: 2026-12-24
sources:
  - caisen/rules/patterns.v2.json
  - docs/rule-cards.md
  - caisen/pattern_engine/patterns.py
  - caisen/migration.py
---

# inverse_head_shoulders（头肩底涨幅满足计算）

## 书本定义与来源

- 规则 ID：`inverse_head_shoulders`，别名“头肩底”，方向 bullish。
- 原书出处：印刷页 75 / PDF 页 90，「头肩底颈线操作示意」，已核验。
- 拓扑：左肩、较低的头、右肩及连接两处反弹点的颈线组成底部结构。
- 确认：收盘突破按两个颈线锚点冻结的颈线；失效—形成中跌破头部，或确认后重新收盘跌回颈线下方。
- 目标：`head_neckline_projection`（示例 head 60 / neckline 65 / break 65 → 70），确认后可用。
- 工程参数：`shoulder_tolerance = 0.07`；无成交量硬条件。

## 当前系统实现

- 生产启用：**否**。
- 当前活动代码**没有** `inverse_head_shoulders` 识别器（`patterns.py:BOOK_PATTERNS` 仅保留标签）；`caisen/migration.py` 标为 `unsupported`。
- ADR 0011 明确将 `inverse_head_shoulders` 从活动代码、UI 与测试移除，由 `pure_neckline_bottom` 替代大底结构。
- `main_structure_extension` 中仍留有 `inverse_head_shoulders` 相关参数，仅作历史/目录参数保留。

## 决策 / 目标 / 退出

- 不参与生产决策/回测。

## 现状与差异

- 目录保留审计条目，但当前系统不可识别；`docs/rule-cards.md` 的“当前启用 10 种形态”表述过时。

## 测试与出处

- 目录校验：`tests/critical/test_rule_catalog.py`；迁移：`tests/test_migration.py`。
