---
title: 规则 triangle_top（收敛三角形头部）
type: rule
updated: 2026-12-24
sources:
  - caisen/rules/patterns.v2.json
  - docs/rule-cards.md
  - caisen/pattern_engine/pole_patterns.py
  - caisen/pattern_engine/patterns.py
  - caisen/research_config.py
  - caisen/api/services/scan.py
  - docs/adr/0002-pole-channel-bull-flag-and-bidirectional-triangle-top.md
  - docs/adr/0005-unify-bullish-continuation-patterns.md
  - tests/test_triangle_top.py
  - tests/test_v8_market_scan_api.py
---

# triangle_top（收敛三角形头部）

## 书本定义与来源

- 规则 ID：`triangle_top`，别名“收敛三角形头部”，目录方向 **bearish**。
- 原书出处：印刷页 82 / PDF 页 97「1/2–3/4有效破位示意」；印刷页 83 / PDF 页 98「三角形跌幅计算示例」，已核验。
- 书本拓扑：下降上边界与上升下边界收敛并形成交替触点；自起点至交点约 1/2–3/4 区间向下破位。
- 确认：在有效区间收盘跌破下边界；失效—重新收盘站回下边界上方，或边界/触点不再构成收敛结构。
- 目标：`triangle_width_projection`（示例 80/60/65 → 45），确认后可用；工程参数 `max_leg_duration_ratio=2.5`。无成交量硬条件。

## 当前系统实现

- 生产启用：**默认否**（`unified_bull_flag_market` 下 `triangle_top_mode=False`；`MARKET_SCAN_PATTERN_TYPES` 排除 `triangle_top`；默认实验显式请求 `triangle_top` 返回 400）。
- 可在实验 profile 开启（如 `v8_triangle_top_only`、`v8_pole_patterns_only`、`pure_neckline_bottom_v8_pole_patterns`、历史 `production_default_recognition_config()`）；`PRODUCTION_SCAN_PATTERN_TYPES` 仍包含它。
- 因果实现 `PolePatternTracker._step_triangle_top`（`caisen/pattern_engine/pole_patterns.py`）是**双向收敛楔形**（ADR 0002）：
  - 参数示例：先行上涨 10–60 根、ER ≥0.35、涨幅 ≥12% 且 ≥4.5 ATR；整理 10–60 根、端点间隔、上涨边界下降幅度、收敛度 0.50–0.825 等；
  - **向上收盘突破**上边界（缓冲 `max(2 tick, 1.0×前 ATR)`，有效比例 1/2–3/4 且不超过 apex）发出 **bullish** 信号，目标 = 确认收盘 + 三角形起始宽度；
  - **向下破位**只静默失效（记录 consumed phase），不产生任何信号或风险提醒。
- 旧批量 `patterns.detect_patterns` 仍可产生 bearish `triangle_top`（5 点拓扑 + 时长比 2.5）。
- ADR 0005 将向上确认的收敛三角形合并进 `bull_flag`；当前默认统一旗形 profile 用它替代本形态。

## 决策 / 目标 / 退出

- 实验启用时：8% 固定止损；确认后失效参考为冻结颈线投影 − `0.5×前 ATR`（无 floor）；固定回测不发结构退出（ADR 0012）；目标为 `确认收盘 + 起始宽度`。
- 展示标签：向上突破的因果 `triangle_top` 在 `decision._label` 中显示“收敛三角形”（不带“头部”）。
- 默认生产下不参与任何决策/扫描。

## 现状与差异

- 目录说 bearish 向下破位测幅，而因果实现向上突破为看多信号、下破静默失效，语义相反（ADR 0002/0005）。
- `README.md` 仍把收敛三角形头部列入当前 V8 使用的 5 个形态；实际默认扫描只含 4 个且不含它。
- `GLOSSARY.md` 标注 `triangle_top` Legacy/Merged into `bull_flag` 且从市场扫描选项退役。

## 测试与出处

- `tests/test_triangle_top.py`、`tests/test_v8_market_scan_api.py`、`tests/test_triangle_top` 相关 profile 测试、`tests/test_pole_touch_ranked_rails.py`、`tests/test_confirmed_structure_exit_regressions.py`。
