---
title: 规则 m_top（M头跌幅满足计算）
type: rule
updated: 2026-12-24
sources:
  - caisen/rules/patterns.v2.json
  - docs/rule-cards.md
  - caisen/pattern_engine/patterns.py
  - caisen/migration.py
---

# m_top（M头跌幅满足计算）

## 书本定义与来源

- 规则 ID：`m_top`，别名“M头”，方向 bearish。
- 原书出处：印刷页 33 / PDF 页 48，「M头跌幅计算与操作示例」，已核验。
- 拓扑：两个摆动高点由一个中间回落低点分隔，形成可定位颈线。
- 确认：收盘跌破由结构锚点冻结的颈线；失效—形成中突破结构高点，或确认后重新收盘站回颈线上方。
- 目标：`head_neckline_projection`（示例 head 105 / neckline 80 / break 80 → 55），确认后可用。
- 工程参数：`pivot_tolerance`（初值待定）；`max_leg_duration_ratio=2.5`。无成交量硬条件。

## 当前系统实现

- 生产启用：**否**。
- 仅旧批量 `caisen/pattern_engine/patterns.py:detect_patterns` 有 5 点拓扑与 3 点 high-low-high 两种 M 顶检测；`caisen/migration.py` 标为 `unsupported`。
- `caisen/decision.py` 过滤非 `SUPPORTED_NEW_PATH_TYPES` 形态，不产生 `SELL_IF_HELD`、计划或回测。

## 决策 / 目标 / 退出

- 不参与生产决策/回测；目录目标仅用于书本核对。

## 现状与差异

- `docs/rule-cards.md` 提到相邻结构段时长比上限 2.5，仅旧批量 `patterns.detect_patterns` 对 m_top/triangle_top/triangle_bottom 生效，生产因果引擎不使用该检查。

## 测试与出处

- 目录校验：`tests/critical/test_rule_catalog.py`；旧批量：`tests/test_patterns.py`；迁移：`tests/test_migration.py`。
