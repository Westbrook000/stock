---
title: 决策与交易计划（decision / plans / scan_summary）
type: module
updated: 2026-12-31
sources:
  - caisen/decision.py
  - caisen/plans.py
  - caisen/scan_summary.py
  - caisen/fixed_batch.py
---

# 决策与交易计划（`caisen/decision.py`、`plans.py`、`scan_summary.py`）

## 一句话摘要

纯函数式决策合成：把单标的日/周形态结果合成为动作（`CONSIDER_BUY` / `WATCH` / `SELL_IF_HELD` / `WAIT` / `HOLD` / `INSUFFICIENT_DATA`），生成带 8% 止损、形态目标和结构退出的交易计划，并对扫描结果生成摘要、质量指标、缩略图几何与排名。

## 决策合成（`decision.py`）

- 动作顺序 `_ACTION_ORDER`：`CONSIDER_BUY` → `WATCH` → `WAIT` → `HOLD` → `SELL_IF_HELD` → `INSUFFICIENT_DATA`。
- `synthesize_decision(...)`：只保留 `SUPPORTED_NEW_PATH_TYPES` 形态；只对「当日首次确认」、allowed IDs、非 `ambiguous_structure` 的看多候选调用 `build_trade_plan`；按 reward-risk 等排序选出 `selected_plan`。
- 决策分支：有选中计划 → `CONSIDER_BUY`；看空确认 → `SELL_IF_HELD`；持仓且有活跃看多 → `HOLD`；有 watch 候选 → `WATCH`；否则 `WAIT`（附 reason code）。
- `WATCH` 观察信号（非计划、不产生回测入场）：`_watch_candidates` 基于冻结边界、待确认尝试、突破后回调、目标距离生成；常量 `WATCH_MAX_DISTANCE_ATR = 2.0`、`WATCH_TOLERANCE_ATR = 0.5`；标签见 `WATCH_LABEL_TEXTS` / `WATCH_REASON_CODES`。
- `rank_scan_results(results)`：按 `(action_priority, -confirmed_timeframes, -reward_risk, risk_pct, -confirmation_ordinal, kind, code)` 排序；返回中固定 `order_submitted=False`。

## 交易计划（`plans.py`）

- `BUY_CANDIDATE_PATTERN_TYPES = {"triangle_bottom", "pure_neckline_bottom", "bull_flag", "support_spring", "triangle_top"}`。
- `build_trade_plan(pattern, entry_price, ...)`：
  - 固定成本模型必须全为 0（`ValueError`）；
  - 校验形态类型、方向、状态、非 ambiguous、确认日等于最新 bar（否则 `historical_confirmation`）；
  - 止损：`entry * (1 − 0.08)`；`shares = floor(cash / (entry × 100)) × 100`；`planned_risk_pct = 0.08`；
  - 目标：`support_spring` 固定 +20%（`fixed_20pct_entry_target`），其它用 `signal_pattern_first_measured_target`；
  - 附带 `structure_level`、`dynamic_structure_exit`、`exit_plan`、目标解锁字段与 `main_bottom_reference`。

## 扫描摘要与质量（`scan_summary.py`）

- `scan_summary(row)`：生成持久化/API 用的精简 payload（字段限长、去 NaN），`summary_version=2`，包含代表形态、`watch`、`mini_candles_u8`、`selected_plan` 摘要等。
- `representative_patterns(row, by_type=True)`：每个形态类型一个代表，附 `decision_pattern`、`breakout_attempt`、`quality`、`thumbnail`。
- `extract_pattern_quality(pattern)`：按形态族抽取质量指标（formation_days、annualized_slope、touch_count、position_ratio、prepattern_drawdown、volume_ratio、correction_ratio、channel_width_ratio、pole_gain_pct、pole_er、prior_high_cleared）。
- `pattern_thumbnail`、`encode_mini_bars`；`strip_legacy_suppression_metadata` 移除历史 suppression 字段。

## 批量统计（`fixed_batch.py`）

- `summarize_batch(results)`：按 shape/timeframe/kind/year 汇总交易数与质量指标；`_equal_initial_cash_portfolio` 等权合并账户权益曲线。

## 测试与出处

- `tests/test_decision.py`、`tests/test_plans.py`、`tests/test_support_spring_scan_decision.py`、`tests/test_scan_windows_watch.py`、`tests/test_scan_summary_storage.py`、`tests/test_scan_quality_filters_api.py`、`tests/test_fixed_batch.py`。
