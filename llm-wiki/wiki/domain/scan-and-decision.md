---
title: 扫描范围、质量筛选、决策动作与观察信号
type: domain
updated: 2026-12-31
sources:
  - caisen/decision.py
  - caisen/plans.py
  - caisen/api/services/scan.py
  - caisen/api/services/recognition.py
  - caisen/research_config.py
  - caisen/scan_summary.py
  - caisen/storage/repository.py
  - caisen/storage/postgres.py
  - caisen/storage/memory.py
  - frontend/src/lib/scanResults.ts
  - docs/adr/0012-scan-quality-filters-and-action-pattern-linkage.md
  - tests/test_decision.py
  - tests/test_scan_windows_watch.py
  - tests/test_scan_quality_filters_api.py
---

# 扫描范围、质量筛选、决策动作与观察信号

## 一句话摘要

`caisen/decision.py:synthesize_decision` 把单标的日/周识别结果合成 `CONSIDER_BUY` / `WATCH` / `WAIT` / `HOLD` / `SELL_IF_HELD` / `INSUFFICIENT_DATA`；扫描结果层支持质量指标筛选与排序、Curated Quality Preset、Action-Shape Linkage（同一形态实例匹配）、小样本隐藏与删除；`WATCH` 是基于 2 ATR 邻近带的只读观察信号，不生成交易计划或回测入场。

## Scan Shape Scope（扫描范围）

- 生产默认：`MARKET_SCAN_PATTERN_TYPES = ("pure_neckline_bottom", "support_spring", "bull_flag", "triangle_bottom")`（`api/services/recognition.py` 从 `PRODUCTION_SCAN_PATTERN_TYPES` 排除 `triangle_top`）。
- `POST /api/v1/scans` 省略 `pattern_types` 默认上述 4 个；显式传 `triangle_top` 在默认 `unified_bull_flag_market` 下返回 400；可传受支持实验 profile（`UNIFIED_BULL_FLAG_EXPERIMENTS` 等）或带 `pattern_types` 的特定实验名。
- 结果过滤/排序/质量筛选只针对已完成扫描结果，不改变扫描范围。

## 决策动作与优先级（`decision.py`）

1. 输入过滤：仅 `SUPPORTED_NEW_PATH_TYPES`（`triangle_bottom`、`pure_neckline_bottom`、`bull_flag`、`support_spring`、`triangle_top`），排除终态（`expired`、`invalidated`、`target_reached`、`followthrough_confirmed`）；数据质量须 `usable` 或 `usable_with_warnings`，否则 `INSUFFICIENT_DATA`。
2. Buy 候选：仅“当日首次确认”（`confirmation_date == 最新 bar 日期`）、allowed IDs（扫描中来自当日 signal）、非 `ambiguous_structure`、看多形态调用 `plans.build_trade_plan`；通过计划按 `(-min(reward_risk,10), planned_risk_pct, pattern_id, timeframe)` 排序选 `selected_plan`。
3. 动作判定优先级：
   - 方向冲突且无选中 → `WAIT`（`timeframe_direction_conflict`）
   - 有 `selected_plan` → `CONSIDER_BUY`
   - 有确认看空 → `SELL_IF_HELD`
   - `has_position` 且存在活跃看多形态 → `HOLD`
   - 有 watch 候选 → `WATCH`
   - 有计划但未通过 gates → `WAIT`（聚合 plan reason codes）
   - 有活跃形态/歧义 → `WAIT`；否则 `WAIT`（`no_current_pattern`）
4. 返回字段含 `action`、`reason_codes`、`explanation`、`patterns`、`selected_plan`、`candidate_plans`、`watch`、`rank`、`pattern_migration`、`order_submitted=False`。
5. `rank_scan_results` 排序：`(action_priority, -confirmed_timeframes, -reward_risk, risk_pct, -confirmation_ordinal, kind, code)`。

## WATCH 观察信号（2 ATR 邻近带）

- 常量：`WATCH_MAX_DISTANCE_ATR = 2.0`、`WATCH_TOLERANCE_ATR = 0.5`；半宽 = `max(2 tick, 0.5×前 ATR14)`。
- 标签（`WATCH_LABEL_TEXTS` / `WATCH_REASON_CODES`）：
  - `pending_breakout_confirmation` — “站上颈线待确认”
  - `pullback_to_neckline` — “回调至颈线附近”
  - `pullback_to_breakout_bar_low` — “回调至突破K线低点附近”
  - `below_boundary_proximity` — “颈线下2ATR内接近”
- 只针对看多买入候选、非 ambiguous、活跃（forming/confirmed）形态；`support_spring` forming 须已破底且深度 ≤12%、在回收窗口内；已触及目标的确认形态不生成回调 watch；WATCH 永不产生 `selected_plan` 或 `order_submitted=True`。
- 前端展示：`frontend/src/components/WatchLabelPills.tsx`、`patternEvidence.ts:WATCH_LABEL_NAMES`。

## 交易计划 Gates（`plans.build_trade_plan`）

- 零费用模型（佣金/滑点/最低佣金必须为 0，否则 ValueError）。
- 形态类型属于 5 个买入候选；方向 bullish、状态 confirmed、非 ambiguous；`main_structure` 必须 `role="main"` 且 `signal_eligible=True`。
- `confirmation_date` 必须等于最新 bar 日期（否则 `historical_confirmation`）；最新价必须有效。
- 目标：`support_spring` 固定 +20%；其它取首个有效目标；`bull_flag` 前高未突破时目标 `pending_prior_high` 仍可 `CONSIDER_BUY`。
- 手数：`shares = floor(cash / (entry × 100)) × 100`，不足 1 手为 `insufficient_cash_or_liquidity`。
- 输出包括 `entry_price`、`stop_price`（−8%）、`targets`、`planned_risk_pct=0.08`、`reward_risk`、`structure_level`、`exit_plan`、`main_bottom_reference` 等。

## 扫描结果质量指标与筛选（ADR 0012）

- `caisen/scan_summary.py:extract_pattern_quality()` 为每个代表形态保存质量指标：
  - `pure_neckline_bottom` / `triangle_bottom`：`formation_days`、`annualized_slope`、`touch_count`、`position_ratio`、`prepattern_drawdown`、`volume_ratio`
  - `support_spring`：`formation_days`、`touch_count`、`position_ratio`、`volume_ratio`
  - `bull_flag`：`formation_days`、`correction_ratio`、`channel_width_ratio`、`pole_gain_pct`、`pole_er`、`prior_high_cleared`、`volume_ratio`
- 扫描摘要 `scan_summary`：`summary_version=2`，每个形态带 `decision_pattern`、`breakout_attempt`、`quality`、`thumbnail`；`pattern_thumbnail` 归一化几何；`mini_candles_u8` 迷你 K 线。
- 查询参数（`GET /api/v1/scans/{scan_id}/results`）：
  - 通用：`q`、`kind`、`category`、`action`、`pattern_types`、`timeframes`、`watch_label_kinds`、`page`、`sort`、`order`
  - 质量阈值：`min_formation_days`、`min_bottom_formation_days`、`min_annualized_slope`、`max_bottom_position_ratio`、`min_prepattern_drawdown`、`min_bottom_touch_count`、`max_spring_position_ratio`、`min_spring_touch_count`、`min_spring_formation_days`、`min_volume_ratio`、`max_correction_ratio`、`max_correction_ratio_exclusive`、`max_channel_width_ratio`、`min_pole_gain_pct`、`min_pole_er`、`prior_high_cleared`
  - 排序键：`rank`、`code`、`name`、`category`、`action` + 质量键 `formation_days`、`annualized_slope`、`position_ratio`、`touch_count`、`volume_ratio`、`correction_ratio`、`channel_width_ratio`；缺失指标排最后。
- **Action-Shape Linkage**：当 `action ∈ {CONSIDER_BUY, WATCH}` 且存在 `pattern_types` / `timeframes` / 任一质量条件时，要求**同一个形态实例**同时是 `decision_pattern=true` 并满足所有形态/周期/质量条件；不带 action 时按行级匹配。
- **Curated Quality Preset**（前端 `scanResults.ts:CURATED_QUALITY_PRESET`）：`min_bottom_formation_days=365`、`min_annualized_slope=-0.10`、`max_bottom_position_ratio=0.35`、`min_bottom_touch_count=3`、`max_spring_position_ratio=0.25`、`min_spring_touch_count=2`、`max_correction_ratio=0.25`（`max_correction_ratio_exclusive=true`）、`max_channel_width_ratio=0.25`。
- **Small-Sample Scan Run**：`total <= 10` 或请求带 `limit`；`GET /api/v1/scans` 默认隐藏，传 `include_small=true` 显示；`DELETE /api/v1/scans/{scan_id}` 删除（运行中返回 409）。
- **删除/小样本**：`list_scan_runs(include_small=False)` 在仓储层过滤；`delete_scan_run` 级联删除结果与 `neckline_snapshots`。

## 现状

- 扫描结果与提醒池的关联见 [颈线提醒池与飞书推送](neckline-alerts.md)；扫描摘要持久化时同步保存不可变 1d 纯颈线快照。
- 生产默认启用形态均为看多；系统不自动做空/不下单。

## 测试与出处

- `tests/test_decision.py`、`tests/test_plans.py`、`tests/test_scan_windows_watch.py`、`tests/test_scan_summary_storage.py`、`tests/test_scan_quality_filters_api.py`、`tests/test_neckline_storage.py`、`tests/critical/test_scan_backtest_strategy_parity.py`。
- ADR：`docs/adr/0012-scan-quality-filters-and-action-pattern-linkage.md`。
