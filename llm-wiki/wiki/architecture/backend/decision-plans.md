---
title: 决策与交易计划（decision / plans / scan_summary）
type: module
updated: 2026-12-24
sources:
  - caisen/decision.py
  - caisen/plans.py
  - caisen/scan_summary.py
  - caisen/fixed_batch.py
---

# 决策与交易计划（`caisen/decision.py`、`plans.py`、`scan_summary.py`）

## 一句话摘要

纯函数式决策合成：把单标的日/周形态结果合成为 `CONSIDER_BUY` / `WATCH` / `SELL_IF_HELD` / `WAIT` / `INSUFFICIENT_DATA`，生成带 8% 止损、形态目标和结构退出的交易计划，并对扫描结果排名与摘要。

## 决策合成（`decision.py`）

- 动作优先级 `_ACTION_ORDER`：`CONSIDER_BUY` → `WATCH` → `WAIT` → `HOLD` → `SELL_IF_HELD` → `INSUFFICIENT_DATA`。
- `synthesize_decision(...)`：只保留 `SUPPORTED_NEW_PATH_TYPES` 形态；只对「当日首次确认」、allowed IDs、非 `ambiguous_structure` 的看多候选调用 `build_trade_plan`；按 reward-risk 等排序选出 `selected_plan`。
- 决策分支：有选中计划 → `CONSIDER_BUY`；看空确认 → `SELL_IF_HELD`；持仓且有活跃看多 → `HOLD`；有 watch 候选 → `WATCH`；否则 `WAIT`（附 reason code）。
- `WATCH` 观察信号（非计划、不产生回测入场）：`_watch_candidates` 基于冻结边界、待确认尝试、突破后回调、目标距离生成，常量 `WATCH_MAX_DISTANCE_ATR = 2.0`、`WATCH_TOLERANCE_ATR = 0.5`，标签见 `WATCH_LABEL_TEXTS` / `WATCH_REASON_CODES`。
- `rank_scan_results(results)`：按 `(action_priority, -confirmed_timeframes, -reward_risk, risk_pct, -confirmation_ordinal, kind, code)` 排序；声明不代表概率。
- 不连接券商、不下单：返回中固定 `order_submitted=False`。

## 交易计划（`plans.py`）

- `BUY_CANDIDATE_PATTERN_TYPES = {"triangle_bottom", "pure_neckline_bottom", "bull_flag", "support_spring", "triangle_top"}`。
- `build_trade_plan(pattern, entry_price, ...)`：
  - 固定成本模型必须全为 0（佣金/滑点/最低佣金），否则 `ValueError`；
  - 校验形态类型、方向、状态、非 ambiguous、确认日等于最新 bar（否则 `historical_confirmation`）；
  - 止损：`entry * (1 - 0.08)`（8%）；`shares = floor(cash / (entry * 100)) * 100`；`planned_risk_pct = 0.08`；
  - 目标：`support_spring` 使用固定 +20%（`fixed_20pct_entry_target`），其他用 `signal_pattern_first_measured_target`（见 [目标、止损与退出](../../domain/targets-stops-exits.md)）；
  - 附带 `structure_level`、`dynamic_structure_exit`、目标解锁字段与 `main_bottom_reference`。
- 计划 `decision` 默认为 `CONSIDER_BUY`，不满足条件时降级 `WAIT` 并附 reason。

## 扫描摘要（`scan_summary.py`）

- `scan_summary(row)`：生成持久化/API 用的精简 payload（字段限长、去 NaN），包含代表形态、WATCH 项、`mini_candles_u8` 等。
- `representative_patterns`、`pattern_thumbnail`、`encode_mini_bars` 支撑前端缩略图与形态展示。
- `strip_legacy_suppression_metadata` 递归移除 ADR 0011 前的 `parent_id` / `parent_pattern_id` / `execution_suppressed` 字段。

## 辅助批量统计（`fixed_batch.py`）

- `summarize_batch(results)`：按 shape/timeframe/kind/year 汇总交易数与质量指标；`_equal_initial_cash_portfolio` 等权合并账户权益曲线。

## 现状与差异

- 模块名 `fixed_batch.py` 与 `fixed_runner.py` 保留历史命名，当前回测入口为独立形态交易 + 固定名义评估（ADR 0006）。
- 前端/API 仍会从扫描结果读取 `watch`、`selected_plan` 等摘要字段，完整字段契约见 `caisen/api/schemas.py`。

## 测试与出处

- `tests/test_decision.py`、`tests/test_plans.py`、`tests/test_support_spring_scan_decision.py`、`tests/test_scan_windows_watch.py`、`tests/test_scan_summary_storage.py`、`tests/test_fixed_batch.py`。
