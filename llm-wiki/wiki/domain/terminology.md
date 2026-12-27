---
title: 术语与词汇表
type: domain
updated: 2026-12-24
sources:
  - GLOSSARY.md
  - caisen/decision.py
  - caisen/pattern_engine/structure_boundary.py
  - caisen/api/schemas.py
---

# 术语与词汇表

## 一句话摘要

规范术语以仓库根 `GLOSSARY.md` 为准（英文 Canonical 词条 + 部分 Proposed terminology）；本页只列最常用概念、对应 wiki 页面与代码/展示映射，不重复整份词汇表。

## 核心术语速查

| 术语（GLOSSARY） | 含义 | 何时看/代码位置 |
|---|---|---|
| **Pressure Pivot / Supply Corridor** | 2 ATR 压力摆动高点及其实体顶到最高价的供给区 | [pure_neckline_bottom](rules/pure_neckline_bottom.md)，`pattern_engine/pure_neckline.py` |
| **Support Pivot / Demand Corridor / Support Floor** | 2 ATR 支撑摆动低点、[low, body_bottom] 需求区与水平支撑底 | [support_spring](rules/support_spring.md)，`pattern_engine/support_spring.py` |
| **Independent Touch** | 相邻至少 10 日/2 周且期间约 1 ATR 离开边界的独立触点 | 各规则页；`main_bottoms._independent_neckline_tests` |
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
| **Decision Pattern / Action-Shape Linkage** | 真正触发某行决策的单个形态实例；筛选时同一形态须同时满足标签/质量与决策 | [决策与交易计划](../architecture/backend/decision-plans.md) |
| **Market Scan Watch Signal** | 只读观察信号（WATCH），不产生计划/回测入场 | `decision.py:_watch_candidates` |
| **Watch Proximity Band** | 边界/确认日低点周围半宽 `max(2 tick, 0.5×前 ATR)` 的邻近区间 | `decision.py`（`WATCH_TOLERANCE_ATR=0.5`、`WATCH_MAX_DISTANCE_ATR=2.0`） |
| **Pattern Quality Filter / Curated Quality Preset / Small-Sample Scan Run** | 术语表中为“候选质量筛选/预设/小样本扫描”预留的术语 | 当前 main 分支尚未实现独立质量筛选接口；扫描接口见 [API 层](../architecture/backend/api.md) |

## 动作与状态映射

- 决策动作（`caisen/api/schemas.py:DecisionAction`）：`CONSIDER_BUY`、`WATCH`、`SELL_IF_HELD`、`WAIT`、`INSUFFICIENT_DATA`（后端还出现 `HOLD`）。
- 形态状态：`forming`、`confirmed` 与终态 `expired`、`invalidated`、`target_reached`、`followthrough_confirmed`（前端 `scanFilters.ts:TERMINAL_PATTERN_STATES`）。
- 生命周期 schema：`joint-pattern-instance-v4`（`structure_boundary.py:JOINT_LIFECYCLE_SCHEMA_VERSION`）。

## 现状与差异

- `GLOSSARY.md` 中 **Pattern Quality Filter / Curated Quality Preset / Small-Sample Scan Run** 等术语来自另一功能分支的设计；当前 main 的扫描接口与代码尚未提供对应的质量筛选参数，术语可视为预留/待实现。
- `GLOSSARY.md` 的 Converging Triangle Top 标注为 Legacy/Merged into `bull_flag`，与默认配置一致；但 `README.md` 仍将三角形头部列为当前形态，见 [规则总览](rules-overview.md)。

## 相关页面

- [规则总览与现状对照](rules-overview.md)
- [目标、止损与退出](targets-stops-exits.md)
