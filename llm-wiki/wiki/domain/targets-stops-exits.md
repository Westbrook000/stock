---
title: 目标、止损与退出规则
type: domain
updated: 2026-12-24
sources:
  - caisen/plans.py
  - caisen/backtest/adapter.py
  - caisen/backtest/backtrader_adapter.py
  - caisen/backtest/metrics.py
  - caisen/pattern_engine/primitives.py
  - caisen/pattern_engine/session.py
  - docs/adr/0012-confirmed-structure-exit-floor-and-main-bottom-one-atr.md
  - docs/adr/0006-independent-per-pattern-backtest.md
  - tests/test_main_bottom_structure_exit.py
  - tests/test_bull_flag_dynamic_exit.py
  - tests/test_support_spring_target_policy.py
---

# 目标、止损与退出规则

## 一句话摘要

所有生产形态统一使用 **8% 固定止损**与形态各自目标；确认后的结构退出按形态区分（ADR 0012）：`pure_neckline_bottom` 用 2.5 ATR + floor，`bull_flag` 用无 floor 的动态上轨退出，`triangle_bottom`/`support_spring`/`triangle_top` 回测不设结构退出。固定回测按独立形态交易、T+1 开盘成交、零费用、期末收盘退出。

## 目标（针对实际入场价）

| 形态 | 目标方法 | 公式/说明 | 何时可用 |
|---|---|---|---|
| `pure_neckline_bottom` | 首个等幅目标（`signal_pattern_first_measured_target`） | `确认收盘 + (冻结颈线@首低点 − base_low)`，第二目标 `+2×height`；计划/回测取第一目标 | 确认时 |
| `triangle_bottom` | 同上（`triangle_width_projection`） | `突破收盘 + (上颈线@首低点 − 下边界@首低点)`；第二目标 `+2×` | 确认时 |
| `support_spring` | `fixed_20pct_entry_target` | 实际入场价 × 1.20（+20%） | 入场时 |
| `bull_flag` | `bull_flag_pullback_low_plus_first_wave_impulse` | `pullback_low + 旗杆高度` | **收盘严格越过旗杆前高后解锁**；此前 `status="pending_prior_high"`，计划仍可为 `CONSIDER_BUY` |
| `triangle_top`（实验） | 突破收盘 + 三角形起始宽度 | 仅实验 profile | 确认时 |

- 目标/方法实现：`caisen/backtest/adapter.py:measured_pattern_target`、`select_measured_target`、`fixed_20pct_target_payload`；计划层 `caisen/plans.py:build_trade_plan`；回测在 `BacktraderExecutionAdapter` 中挂限价止盈单，解锁目标最早从下一交易日生效（`bull_flag`）。
- 固定回测按实际 T+1 开盘成交价重算止损/目标（跳空时以成交价为准）。

## 固定止损

- 常量：`STOP_FRACTION = 0.08`（`caisen/backtest/metrics.py`），计划 `planned_risk_pct=0.08`。
- 计划：`stop_price = entry_price × (1 − 0.08)`，计划标注 `stop_basis="actual_entry_fixed_fraction"`。
- 回测：`stop_price = 实际成交价 × 0.92`，从入场次日起生效的盘中保护单；跳空开盘低于止损价由止损优先成交。

## 确认后结构退出（ADR 0012 按形态区分）

| 形态 | 有效阈值（收盘触发） | floor | 固定回测结构退出 |
|---|---|---|---|
| `pure_neckline_bottom` | `max(动态退出, floor)`；动态 = 冻结颈线投影 − `2.5×前 ATR14` | 扫描/识别/计划：确认日收盘 ×0.85；固定回测：实际入场价 ×0.92 | 有：收盘触发，次日开盘平仓 |
| `bull_flag` | 冻结上轨投影 − `max(2 tick, 1×前 ATR14)`（动态重置，无 floor） | 无 | 有：收盘触发，次日开盘平仓（跳空 ≤ 止损价时止损优先） |
| `triangle_bottom` | 失效参考 = 冻结颈线投影 − `0.5×前 ATR14`（仅识别状态，无 floor） | 无 | **无**（只有 8% 止损 + 目标） |
| `support_spring` | 识别失效 = `breakdown_min_low − 0.5×前 ATR`；回测不创建结构退出 | 无 | **无** |
| `triangle_top`（实验） | 冻结上轨投影 − `0.5×前 ATR`；回测不创建结构退出 | 无 | **无** |

- 计划字段：`exit_plan.structure_exit_basis`、`dynamic_structure_exit`（`neckline`/`upper_rail`、`confirmation_index`、`confirmation_atr14`、`confirmation_close`、`floor_fraction`、`atr_multiple`、`tick_size`），若确认日为最新 bar 还会给出 `next_session_dynamic_price`、`next_session_price`、`next_session_threshold_basis`。
- 识别失效参考：`session._invalidation_reference` 为 confirmed 形态写 `invalidation_reference`（与交易止损不同，`GLOSSARY` 的 **Invalidation Reference**）。
- 回测优先级：盘中 8% 止损/目标限价单优先于收盘结构退出；结构退出在下一交易日开盘执行，若开盘价 ≤ 止损价则由 `stop_loss` 替代（`tests/test_bull_flag_dynamic_exit.py`）。
- 代码常量与函数：`primitives.py` 的 `PURE_NECKLINE_INVALIDATION_ATR_MULTIPLE=2.5`、`CONFIRMED_STRUCTURE_EXIT_FLOOR_FRACTION=0.85`、`build_main_bottom_dynamic_exit`、`flag_structure_exit_buffer`、`confirmed_structure_exit_threshold`；执行在 `backtrader_adapter._advance_position_at_close` 与 `session._advance_flag_lifecycles`。

## 回测语义（ADR 0006 / 0009）

- **Independent Pattern Trade** + **Fixed-Notional Evaluation**：每个确认的 `pattern_id` 独立交易、固定名义 100,000 元、100 股/份整手、零费用/滑点、期末收盘退出；无资金竞争/路径依赖。
- 策略版本：`daily_four_patterns_measured_target_v2`（`fixed_runner.py`），只支持 1d；日线信号在下一交易日开盘成交。
- `bull_flag` 同旗杆再入：最多 3 次实际成交，上次退出必须为止损或结构退出，且新轨道在退出后形成（`adapter.check_flag_reentry_eligibility`）。
- 账本校验：`cash + position == equity`、实现盈亏与期末权益一致（发布闸门强制）。

## 现状与差异

- `backtest/adapter.py` 的 `PATTERN_TYPES` 仅列四个（main bottoms + bull_flag + triangle_top），不含 `support_spring`，但实际执行支持 `support_spring`（见 [support_spring](rules/support_spring.md)）。
- ADR 0012 标题含“main-bottom-one-atr”，正文明确已取代旧 `1 ATR + floor` 统一实验；以正文为准。
- 旧规则卡中的 7% 风险上限/2R 规则已退役，当前固定 8% 止损（`tests/test_plans.py`）。

## 测试与出处

- `tests/test_plans.py`、`tests/test_main_bottom_structure_exit.py`、`tests/test_bull_flag_dynamic_exit.py`、`tests/test_unified_bull_flag.py`、`tests/test_support_spring_target_policy.py`、`tests/test_independent_per_pattern_backtest.py`、`tests/test_backtrader_engine.py`、`tests/test_fixed_backtest.py`。
