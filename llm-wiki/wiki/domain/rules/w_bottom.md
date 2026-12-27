---
title: 规则 w_bottom（W底涨幅满足计算）
type: rule
updated: 2026-12-24
sources:
  - caisen/rules/patterns.v2.json
  - docs/rule-cards.md
  - caisen/pattern_engine/patterns.py
  - caisen/migration.py
---

# w_bottom（W底涨幅满足计算）

## 书本定义与来源

- 规则 ID：`w_bottom`，别名“W底”“双底”，方向 bullish。
- 原书出处：印刷页 3 / PDF 页 18，「计算方式与操作示例」，已核验。
- 拓扑：两个摆动低点由一个中间反弹高点分隔，颈线可按结构锚点表示。
- 生命线：形成中—出现两个低点及中间反弹高点，第二低点可先作未确认候选；确认—收盘突破按当时已知锚点冻结的颈线；失效—形成中跌破第二底结构，或确认后重新收盘跌回颈线下方。
- 目标：`neckline_height_projection`，距颈线的代表高度从突破位置等幅投影（示例：break 18 / neckline 19 / structure_extreme 14 → 23），确认后可用。
- 工程参数：`pivot_tolerance`（初值待定）；`max_leg_duration_ratio=2.5`；`max_trough_gap_ratio=0.15`（底间距超过较高底部 15% 拒绝，固定工程阈值）。无成交量硬条件。

## 当前系统实现

- 生产启用：**否**。
- 当前活动代码**没有** `w_bottom` 识别器；`caisen/pattern_engine/patterns.py:BOOK_PATTERNS` 仅保留中文标签。
- `caisen/migration.py:migration_status()` 将 `w_bottom` 标为 `unsupported`（`not_migrated_to_causal_main_engine`）。
- ADR 0011 明确将 `w_bottom` 从活动代码、UI 过滤与测试中移除；生产由 `pure_neckline_bottom` 承担大底结构。

## 决策 / 目标 / 退出

- `caisen/decision.py` 只对 `SUPPORTED_NEW_PATH_TYPES` 形态生成计划，`w_bottom` 不会产生 `CONSIDER_BUY`、`WATCH` 或回测入场。
- 规则目录中的目标公式仅作为书本核对依据，不会进入交易计划。

## 现状与差异

- 目录仍保留 `w_bottom`（审计纳入），但当前系统不可识别、不可扫描；`docs/rule-cards.md` 的“当前启用 10 种形态”表述已过时。
- `docs/rule-cards.md` 提到的 `max_leg_duration_ratio=2.5` 仅由旧批量 `patterns.detect_patterns` 的部分族使用，与生产主引擎无关。

## 测试与出处

- 目录校验：`tests/critical/test_rule_catalog.py`；迁移状态：`caisen/migration.py`、`tests/test_migration.py`。
- 规则数据：`caisen/rules/patterns.v2.json`；书本对照：`docs/rule-cards.md`、`docs/rule-source-audit.md`。
