---
title: 规则 triangle_bottom（收敛三角形底部）
type: rule
updated: 2026-12-24
sources:
  - caisen/rules/patterns.v2.json
  - docs/rule-cards.md
  - caisen/pattern_engine/main_bottoms.py
  - caisen/pattern_engine/session.py
  - caisen/pattern_engine/patterns.py
  - caisen/backtest/adapter.py
  - docs/adr/0011-main-structure-scope-and-remove-nested-suppression.md
  - docs/adr/0012-confirmed-structure-exit-floor-and-main-bottom-one-atr.md
  - tests/test_main_bottoms.py
  - tests/test_main_bottom_structure_exit.py
---

# triangle_bottom（收敛三角形底部）

## 书本定义与来源

- 规则 ID：`triangle_bottom`，别名“收敛三角形底部”，方向 bullish。
- 原书出处：印刷页 90 / PDF 页 105「1/2–3/4有效破位示意」；印刷页 91 / PDF 页 106「三角形涨幅计算示例」，已核验。
- 拓扑：下降上边界与上升下边界收敛并形成交替触点；自起点至交点约 1/2–3/4 区间向上突破。
- 确认：在有效区间收盘突破上边界；失效—重新收盘跌回上边界下方，或边界/触点不再构成收敛结构。
- 目标：`triangle_width_projection`（示例 55/40/50 → 65），确认后可用；工程参数 `max_leg_duration_ratio=2.5`。无成交量硬条件。

## 当前系统实现（生产默认启用）

- **生产启用：是**，属于 **Main Structure**（仅 `pure_neckline_bottom` 与 `triangle_bottom`，ADR 0011），由 `main_bottoms._make_main_pattern` + `DailyRecognitionSession` 识别。
- 多尺度摆动点：`2atr_5pct`、`3atr_8pct`、`5atr_12pct`；结构窗口 daily 5 年、weekly 10 年；最短结构时长 daily 6 个月、weekly 12 个月。
- 候选过滤：
  - 上升低点序列（至少 3 个逐步抬高低点）与递减高点形成收敛楔形；边界不得被区间内已确认高低点突破；
  - 颈线独立测试至少 2 组（daily 间隔 ≥10 交易日、weekly ≥2 周，期间回撤 ≥1 ATR）；`neckline_relative_height ≤ 1.0`；颈线斜率累计上升 ≤5%；
  - 形成期全段 Body-Strict 覆盖；低位置满足：全历史位置 `0–0.30` **或** 2 年回撤 ≥0.30；`low_position`、`volume_support` 等写 evidence，量能不是硬门槛（`volume_required=false`）。
- 突破确认：有效比例为 `(index − 首低点) / (apex − 首低点)` 的 0.5–0.75；`start_confirmation_attempt` 使用 `max(2 tick, 1.0×前 ATR)` 缓冲并冻结确认价；超过 apex 或 75% 后失效。失败后需至少 2 个新的 post-failure 独立测试才形成新颈线。
- 代码：`caisen/pattern_engine/main_bottoms.py`（`detect_main_bottoms`、`_make_main_pattern`、`_structure_candidates`、`_triangle_apex_index`）、`caisen/pattern_engine/session.py`（`_refresh_structures`、`_maintain_candidates`）。
- 旧批量 `patterns.detect_patterns` 仍有 5-pivot 版本（带 3 个月 maturity 门禁与 2.5 时长比），不用于生产。

## 决策 / 目标 / 退出

- **目标**：确认时 `height = 上颈线(首低点) − 下边界(首低点)`；`targets = [突破收盘 + height, 突破收盘 + 2×height]`，计划/回测使用第一个等幅目标（`triangle_width_projection`）。
- **固定止损**：实际成交价 −8%。
- **确认后失效**（ADR 0012，已回退基线）：收盘 < 冻结颈线投影 − `0.5×前 ATR14` 时形态 `invalidated`，**无 floor、无 2.5 ATR**；固定回测**不为 `triangle_bottom` 创建结构退出**（只有 8% 止损 + 目标）。
- 形成期失效：收盘 < 支撑下边界 − `0.5×前 ATR`；滚动结构窗口结束会 retire 候选。
- 不再嵌套抑制其它形态（ADR 0011）：同日常见仅保留一个代表，跨日多尺度独立触发。

## 现状与差异

- `docs/rule-cards.md` 的 2.5 时长比仅旧批量路径使用，生产主引擎不调用 `_passes_duration_balance`。
- 目录工程参数 `touchpoint_and_apex_estimation=null` 为初值；实际参数由 `main_structure_extension` 与实验配置决定。
- `caisen/backtest/adapter.py` 的 `MAIN_BOTTOM_TYPES = {"triangle_bottom","pure_neckline_bottom"}` 与 `research_runner` assumptions 列表一致；但同一文件的 `PATTERN_TYPES` 未列 `support_spring`。

## 测试与出处

- `tests/test_main_bottoms.py`、`tests/test_main_bottom_structure_exit.py`、`tests/test_confirmed_structure_exit_regressions.py`、`tests/test_main_structure_independent_patterns.py`、`tests/test_formation_span.py`、`tests/critical/test_scan_backtest_strategy_parity.py`。
