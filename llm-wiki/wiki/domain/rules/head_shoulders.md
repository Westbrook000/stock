---
title: 规则 head_shoulders（头肩顶跌幅满足计算）
type: rule
updated: 2026-12-24
sources:
  - caisen/rules/patterns.v2.json
  - docs/rule-cards.md
  - caisen/pattern_engine/patterns.py
  - caisen/migration.py
---

# head_shoulders（头肩顶跌幅满足计算）

## 书本定义与来源

- 规则 ID：`head_shoulders`，别名“头肩顶”，方向 bearish。
- 原书出处：印刷页 61 / PDF 页 76，「头肩顶颈线操作示例」，已核验。
- 拓扑：左肩、较高的头、右肩及连接两处回落点的颈线组成顶部结构。
- 确认：收盘跌破按两个颈线锚点冻结的颈线；失效—形成中突破头部，或确认后重新收盘站回颈线上方。
- 目标：`head_neckline_projection`（示例 head 105 / neckline 80 / break 80 → 55），确认后可用。
- 工程参数：`shoulder_tolerance = 0.07`（双肩价差 / 头至颈线高度 ≤7%，固定工程初值，非原书数字）；无成交量硬条件。

## 当前系统实现

- 生产启用：**否**。
- 仅旧批量 `caisen/pattern_engine/patterns.py:detect_patterns` 的 5 点拓扑检测使用 `_passes_shoulder_tolerance`（读取目录 0.07）；`caisen/migration.py` 标为 `unsupported`。
- 不参与生产决策/回测；生产不做空。

## 决策 / 目标 / 退出

- 无生产计划/退出实现。

## 现状与差异

- `docs/rule-cards.md` 指出该 7% 阈值来自规则集 v4 的工程初值，不是原书硬规则，仍需独立验证；生产因果引擎未迁移该形态。

## 测试与出处

- 目录校验：`tests/critical/test_rule_catalog.py`；旧批量 7% 容差：`tests/test_patterns.py`；迁移：`tests/test_migration.py`。
