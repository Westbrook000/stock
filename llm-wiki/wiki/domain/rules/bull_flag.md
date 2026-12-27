---
title: 规则 bull_flag（下飘旗形上涨中继）
type: rule
updated: 2026-12-24
sources:
  - caisen/rules/patterns.v2.json
  - docs/rule-cards.md
  - caisen/pattern_engine/pole_patterns.py
  - caisen/pattern_engine/session.py
  - caisen/pattern_engine/patterns.py
  - caisen/research_config.py
  - caisen/backtest/adapter.py
  - caisen/plans.py
  - docs/adr/0002-pole-channel-bull-flag-and-bidirectional-triangle-top.md
  - docs/adr/0005-unify-bullish-continuation-patterns.md
  - docs/adr/0012-confirmed-structure-exit-floor-and-main-bottom-one-atr.md
  - tests/test_unified_bull_flag.py
  - tests/test_bull_flag_reentry.py
  - tests/test_bull_flag_dynamic_exit.py
---

# bull_flag（下飘旗形上涨中继）

## 书本定义与来源

- 规则 ID：`bull_flag`，别名“下飘旗形”“波段涨幅满足计算”，方向 bullish。
- 原书出处：印刷页 15 / PDF 页 30，「波段涨幅满足计算及突破前高操作示例」，已核验。
- 书本拓扑：上涨推动波后出现逆势回档整理，随后向上突破旗面边界并越过前高。
- 书本确认：收盘突破旗面向上边界确认结构；只有收盘突破前一推动波前高时才解锁等幅测幅目标；失效—收盘有效跌破旗面下缘或推动结构失效。
- 书本目标：`first_wave_projection`，第一推动波涨幅从回档低点向上等幅投影（示例 35/20/30 → 45），确认后可用。
- 目录工程参数（旧批量参考）：5 个确认摆动点、搜索窗 500 根、pivot 1.5 ATR、推动波 ≥4 根、回档比例 0.12–0.5、旗面振幅 ≤0.6 推动波。无成交量硬条件。

## 当前系统实现（生产默认启用）

- **生产启用：是**，当前默认 profile `unified_bull_flag_market` 下由 `PolePatternTracker._step_unified_flag` 统一识别（`unified_v1`）。
- 统一形态将“下飘旗形”与“向上确认的收敛三角形头部”合并为 `bull_flag`（ADR 0005）；允许旗面双轨近似平行或收敛，收敛时允许下轨走高；拒绝双水平轨道与扩张形态。
- 关键参数（`caisen/research_config.py` 默认 market profile）：
  - 旗杆（`find_best_prior_thrust`）：4–60 根、收盘 ER ≥0.45、收盘涨幅 ≥8% 且 ≥ `2.0 × ATR/前高收盘价`（market profile 门槛）、完整旗杆优先；
  - 整理：5–60 根、最低影线回撤 12%–50%、起点轨距 ≤ 旗杆高度 35%、末端轨距 ≤ 起点轨距、首穿收敛度 ≤0.825；双轨各 ≥2 个独立触点（同轨触点至少隔 2 根、中间离轨至少 25% 平均轨距）；旗杆前高为必需上轨触点；
  - 全段实体留在双轨内，单根影线越轨 ≤ `max(2 tick, 0.5×当根 ATR)`；
  - 生产开启动态退出与止损后再入（`dynamic_flag_exit=True`、`flag_stop_reentry=True`）。
- 确认机制（`structure_boundary.start_confirmation_attempt`）：首穿把确认价冻结为当根外推上轨 + `max(2 tick, 0.5×前一根 ATR)`；收盘严格超过才确认；等待期间收盘跌回锁定上轨下方取消尝试，可重画/新鲜穿越重试；`bull_flag` 首次有效通道固定不再重拟合。
- 代码位置：`caisen/pattern_engine/pole_patterns.py`（`PolePatternTracker`、`_fit_unified_flag`、`fit_converging_triangle`、`_build_flag_pattern`）、`caisen/pattern_engine/session.py:_advance_flag_lifecycles`。旧批量 `patterns.py:_detect_flags` 仍保留 5-pivot 路径但不用于生产。

## 决策 / 目标 / 退出

- **目标解锁**：通道突破即可产生入场信号（`CONSIDER_BUY`）；等幅目标锁定直到某根**收盘严格站上旗杆前高**（`hi0_price`），解锁后 `target = pullback_low + 旗杆高度`（`pullback_low` 取前高之后、解锁前的最低影线）。计划中 `measured_target_status = "pending_prior_high"` 时仍可为 `CONSIDER_BUY`。
- **固定止损**：按实际成交价 −8%（`STOP_FRACTION=0.08`）。
- **结构退出**（ADR 0012）：动态退出 = 冻结上轨投影 − `max(2 tick, 1×前 ATR14)`，**无 floor**；收盘低于阈值触发，固定回测次日开盘平仓（若开盘 ≤ 止损价则由 8% 止损优先）。扫面/计划/回测的阈值字段分别见 `plans.build_trade_plan`、`backtrader_adapter._advance_position_at_close`。
- **再入**（`flag_stop_reentry`）：同一旗杆（`pole_id`）最多 3 笔实际成交（首笔 + 2 次再入）；上次退出必须是 `stop_loss` 或 `structure_exit`（止盈/到期不再入）；新轨道须在退出日之后形成且信号日晚于退出日；实际由 `caisen/backtest/adapter.py:check_flag_reentry_eligibility` 判定。
- **形成期终止**（同 ADR 0012）：超过 60 根、回撤 >50%、双轨相交、收盘跌破下轨缓冲等结束为 expired/invalidated。

## 现状与差异

- 书本 `triangle_top` 已合并入本形态（ADR 0005）；默认工作台不含单独的 `triangle_top` 形态。
- 书本规则 `docs/rule-cards.md` 仅描述 5-pivot 工程参数；生产实际使用 ADR 0002/0005 的旗杆 + 双轨通道拟合参数，两者不同。
- 来源目录说目标确认后可用；生产把“结构确认”和“前高确认解锁目标”分为两个事件，目标可处于 `pending_prior_high` 状态。
- ADR 0005 文档头部仍写“待实现”，与当前已落地代码/默认 profile 不一致。
- `caisen/backtest/adapter.py` 的 `PATTERN_TYPES` 常量与 `research_runner` assumptions 列了 4 类，元数据列表漏掉 `support_spring`（但执行路径支持）。

## 测试与出处

- `tests/test_unified_bull_flag.py`、`tests/test_bull_flag_research_profiles.py`、`tests/test_bull_flag_reentry.py`、`tests/test_bull_flag_dynamic_exit.py`、`tests/test_bull_flag_prior_high_scan.py`、`tests/test_pole_touch_ranked_rails.py`、`tests/test_prior_thrust.py`、`tests/critical/test_scan_backtest_strategy_parity.py`。
