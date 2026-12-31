---
title: 术语与词汇表
type: domain
updated: 2026-12-31
sources:
  - GLOSSARY.md
  - caisen/decision.py
  - caisen/pattern_engine/structure_boundary.py
  - caisen/api/schemas.py
  - caisen/services/neckline_alerts.py
---

# 术语与词汇表

## 一句话摘要

规范术语以仓库根 `GLOSSARY.md` 为准（英文 Canonical 词条 + Proposed terminology）；本页只列最常用概念、对应 wiki 页面与代码/展示映射。

## 核心术语速查

| 术语（GLOSSARY） | 含义 | 何时看/代码位置 |
|---|---|---|
| **Pressure Pivot / Supply Corridor** | 2 ATR 压力摆动高点及其实体顶到最高价的供给区 | [pure_neckline_bottom](rules/pure_neckline_bottom.md)，`pattern_engine/pure_neckline.py` |
| **Support Pivot / Demand Corridor / Support Floor** | 2 ATR 支撑摆动低点、[low, body_bottom] 需求区与水平支撑底 | [support_spring](rules/support_spring.md)，`pattern_engine/support_spring.py` |
| **Independent Touch** | 相邻至少 10 日/2 周（生产 market profile 另加 `eff_gap = max(base, int(0.10×span_bars))`）且期间离开边界的独立触点 | 各规则页；`main_bottoms._independent_neckline_tests`、`pure_neckline._group_independent_touches` |
| **Body-Strict Coverage / Wick Piercing Cap** | 形成期实体严格在边界内、单根影线穿越受限 | 规则总览与各规则页；`primitives.py`、`main_bottoms.py` |
| **Frozen Neckline / Support Floor** | 最后一个支持触点确认 bar 上锁定的边界，之后斜率/截距不变 | `pattern_engine/structure_boundary.py` |
| **Buffered Breakout / Frozen Confirmation Price** | 首次越过边界 + ATR/最小 tick 缓冲；确认价冻结后须严格收盘超过 | `structure_boundary.start_confirmation_attempt` |
| **Consumed Boundary Phase** | 已触发/失效的边界相位不再重复发信号 | `structure_boundary.py`、`session.py` |
| **Main Structure** | 仅 `pure_neckline_bottom` 与 `triangle_bottom` | ADR 0011；`api/services/recognition.py:_supported_main_patterns` |
| **Flagpole / Parallel Flag Channel** | 旗杆推动波与下飘/收敛旗面双轨 | [bull_flag](rules/bull_flag.md)，`pattern_engine/pole_patterns.py` |
| **Prior-High Confirmation** | 收盘越过旗杆前高，解锁等幅目标 | `plans.py`、`backtest/adapter.py`；前端 `bull_flag_prior_high_cleared` |
| **Frozen Research Snapshot** | 仓库外带清单校验的固定研究快照 | [数据口径与验证边界](../operations/data-and-validation.md) |
| **Independent Pattern Trade / Fixed-Notional Evaluation** | 每形态独立 10 万名义交易、无资金竞争 | [回测与研究](../architecture/backend/backtest.md) |
| **Invalidation Reference / Structure Bottom Reference** | 形态失效参考阈值（非交易止损）与主结构底部参考 | `session._invalidation_reference`、`plans.py` |
| **Decision Pattern / Action-Shape Linkage** | 真正触发某行决策的单个形态实例；带 action 的结果筛选要求同一形态满足标签/周期/质量与决策 | [扫描范围与决策动作](scan-and-decision.md) |
| **Pattern Quality Filter / Curated Quality Preset** | 结果层质量指标阈值筛选与预设（不改变识别/回测） | `scan_summary.extract_pattern_quality`、`storage/repository.py`、前端 `scanResults.ts` |
| **Small-Sample Scan Run** | `total <= 10` 或带 `limit` 的扫描，默认在列表隐藏 | `storage/repository.py:is_small_sample_scan_run` |
| **Market Scan Watch Signal** | 只读观察信号（WATCH），不产生计划/回测入场 | `decision.py:_watch_candidates` |
| **Watch Proximity Band** | 边界/确认日低点周围半宽 `max(2 tick, 0.5×前 ATR)` 的邻近区间 | `decision.py`（`WATCH_TOLERANCE_ATR=0.5`、`WATCH_MAX_DISTANCE_ATR=2.0`） |
| **Intraday Alert Pool** | 由扫描批次生成、托管在 `stock-monitor` 的盘中提醒池 | [颈线提醒池与飞书推送](neckline-alerts.md)，`services/neckline_alerts.py` |
| **Pre-Breakout Watch Mode** | 待突破观察模式 `pre_breakout_watch`：`upper = required_close × (1 + buffer_pct)` | `services/neckline_alerts.py` |
| **Confirmed Pullback Follow-Up Mode** | 已确认回踩跟踪模式 `confirmed_pullback`：`lower = frozen_neckline + max(2 ticks, 0.5×ATR14)` | `services/neckline_alerts.py` |
| **Curated Recommendation Batch** | 经 Curated Bottom Preset 过滤得到的推荐批次 | `services/neckline_alerts.py:DEFAULT_ALERT_CONFIG` / `CURATED_BOTTOM_PRESET` |

## 动作与状态映射

- 决策动作（`caisen/api/schemas.py:DecisionAction`）：`CONSIDER_BUY`、`WATCH`、`SELL_IF_HELD`、`WAIT`、`INSUFFICIENT_DATA`（后端还出现 `HOLD`）。
- 形态状态：`forming`、`confirmed` 与终态 `expired`、`invalidated`、`target_reached`、`followthrough_confirmed`（前端 `scanFilters.ts:TERMINAL_PATTERN_STATES`）。
- 生命周期 schema：`joint-pattern-instance-v4`（`structure_boundary.py:JOINT_LIFECYCLE_SCHEMA_VERSION`）。

## 相关页面

- [规则总览与当前实现](rules-overview.md)
- [目标、止损与退出](targets-stops-exits.md)
- [颈线提醒池与飞书推送](neckline-alerts.md)
