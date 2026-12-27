---
title: 扫描范围、决策动作与观察信号
type: domain
updated: 2026-12-24
sources:
  - caisen/decision.py
  - caisen/plans.py
  - caisen/api/services/scan.py
  - caisen/api/services/recognition.py
  - caisen/research_config.py
  - caisen/scan_summary.py
  - tests/test_decision.py
  - tests/test_scan_windows_watch.py
---

# 扫描范围、决策动作与观察信号

## 一句话摘要

`caisen/decision.py:synthesize_decision` 把单标的日/周识别结果合成 6 种动作（优先级 `CONSIDER_BUY` → `WATCH` → `WAIT` → `HOLD` → `SELL_IF_HELD` → `INSUFFICIENT_DATA`）；`WATCH` 是基于 2 ATR 邻近带的只读观察信号，不生成交易计划或回测入场；扫描范围（Scan Shape Scope）与结果过滤是两个不同概念。

## Scan Shape Scope（扫描范围）

- 生产默认：`MARKET_SCAN_PATTERN_TYPES = ("pure_neckline_bottom", "support_spring", "bull_flag", "triangle_bottom")`（`api/services/recognition.py` 从 `PRODUCTION_SCAN_PATTERN_TYPES` 排除 `triangle_top` 得到）。
- `POST /api/v1/scans` 省略 `pattern_types` 时默认上述 4 个；显式传 `triangle_top` 在默认 `unified_bull_flag_market` 实验下返回 400；可传其它受支持实验 profile。
- 结果过滤（查询参数 `action`、`pattern_types`、`timeframes`、`watch_label_kinds`、`q`、`kind`、`category`、排序）只是在已完成扫描结果中筛选，不改变扫描范围。

## 决策动作与优先级（`decision.py`）

1. 输入过滤：仅 `SUPPORTED_NEW_PATH_TYPES`（`triangle_bottom`、`pure_neckline_bottom`、`bull_flag`、`support_spring`、`triangle_top`），排除终态；数据质量须 `usable` 或 `usable_with_warnings`，否则 `INSUFFICIENT_DATA`。
2. Buy 候选：仅“当日首次确认”（`confirmation_date == 最新 bar 日期`）、allowed IDs（扫描中来自当日 signal）、非 `ambiguous_structure`、看多的形态调用 `plans.build_trade_plan`；通过的计划按 `(-min(reward_risk,10), planned_risk_pct, pattern_id, timeframe)` 排序选 `selected_plan`。
3. 动作判定优先级：
   - 方向冲突且无选中 → `WAIT`（`timeframe_direction_conflict`）
   - 有 `selected_plan` → `CONSIDER_BUY`
   - 有确认看空 → `SELL_IF_HELD`
   - `has_position` 且存在活跃看多形态 → `HOLD`
   - 有 watch 候选 → `WATCH`
   - 有计划但未通过 gates → `WAIT`（聚合 plan reason codes）
   - 有活跃形态/歧义 → `WAIT`；否则 `WAIT`（`no_current_pattern`）
4. 返回字段含 `action`、`reason_codes`、`explanation`、`patterns`、`selected_plan`、`candidate_plans`、`watch`、`rank`、`order_submitted=False`。
5. `rank_scan_results` 排序：`(action_priority, -confirmed_timeframes, -reward_risk, risk_pct, -confirmation_ordinal, kind, code)`，声明不代表概率。

## WATCH 观察信号（2 ATR 邻近带）

- 常量：`WATCH_MAX_DISTANCE_ATR = 2.0`、`WATCH_TOLERANCE_ATR = 0.5`；半宽（Watch Proximity Band）= `max(2 tick, 0.5×前 ATR14)`。
- 标签与文案（`WATCH_LABEL_TEXTS` / `WATCH_REASON_CODES`）：
  - `pending_breakout_confirmation` — “站上颈线待确认”（已越过边界但未达冻结确认价）
  - `pullback_to_neckline` — “回调至颈线附近”（确认后最新 K 线区间回到边界邻近带）
  - `pullback_to_breakout_bar_low` — “回调至突破K线低点附近”
  - `below_boundary_proximity` — “颈线下2ATR内接近”（未确认形态收盘在边界下方 0–2 ATR）
- 约束：只针对看多买入候选、非 ambiguous、活跃（forming/confirmed）形态；`support_spring` forming 须已破底且深度 ≤12%、在回收窗口内；已触及目标的确认形态不生成回调 watch；WATCH 永不产生 `selected_plan` 或 `order_submitted=True`。
- 前端展示：`frontend/src/components/WatchLabelPills.tsx`、`patternEvidence.ts:WATCH_LABEL_NAMES`。

## 交易计划的 Gates（`plans.build_trade_plan`）

- 零费用模型（佣金/滑点/最低佣金必须为 0，否则 ValueError）。
- 形态类型属于 5 个买入候选；方向 bullish、状态 confirmed、非 ambiguous；`main_structure` 必须 `role="main"` 且 `signal_eligible=True`。
- `confirmation_date` 必须等于最新 bar 日期（否则 `historical_confirmation`）；最新价必须有效。
- 目标可用：`support_spring` 固定 +20%；其他取存储目标的第一个有效目标（`missing_measured_target` / `measured_target_not_above_reference_entry` 时 `WAIT`）；`bull_flag` 前高未突破时目标 pending 仍可 `CONSIDER_BUY`。
- 资金与手数：`shares = floor(cash / (entry × 100)) × 100`，不足 1 手为 `insufficient_cash_or_liquidity`。
- 输出：`entry_price`（最新收盘参考）、`stop_price`（−8%）、`targets`、`planned_risk_pct=0.08`、`reward_risk`、`structure_level`、`exit_plan`、`main_bottom_reference` 等；细节见 [目标、止损与退出](targets-stops-exits.md)。

## 现状与差异

- **数据质量门控**：`usable_with_warnings` 可以正常生成买入计划，未验证元数据不阻塞（`tests/test_decision.py`）。
- **SELL_IF_HELD**：生产默认所有启用形态为看多，只有实验/旧数据的看空形态才可能触发；系统不自动做空。
- 扫描摘要 `scan_summary` 会把 WATCH 项压缩保存（不保存完整 close/ATR 细节），前端通过 `watch_label_kinds` 过滤；`GLOSSARY.md` 中的 Pattern Quality Filter / Curated Quality Preset / Small-Sample Scan Run 在当前 main 尚未实现接口。

## 测试与出处

- `tests/test_decision.py`、`tests/test_plans.py`、`tests/test_scan_windows_watch.py`、`tests/test_scan_summary_storage.py`、`tests/critical/test_scan_backtest_strategy_parity.py`。
