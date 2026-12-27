---
title: 生产形态 support_spring（水平破底翻）
type: rule
updated: 2026-12-24
sources:
  - caisen/pattern_engine/support_spring.py
  - caisen/pattern_engine/primitives.py
  - caisen/pattern_engine/session.py
  - caisen/research_config.py
  - caisen/backtest/adapter.py
  - caisen/plans.py
  - docs/adr/0001-support-spring-horizontal-floor-and-fixed-target.md
  - docs/adr/0012-confirmed-structure-exit-floor-and-main-bottom-one-atr.md
  - tests/test_support_spring.py
  - tests/test_support_spring_scan_decision.py
  - tests/test_support_spring_target_policy.py
---

# support_spring（水平破底翻）

## 定义与定位

- 引擎形态标签 `support_spring`（`EXPERIMENTAL_PATTERN_LABELS` 中的“水平破底翻”），**不属于**书本 10 条规则目录；它是 ADR 0001 引入的独立、单尺度（2 ATR）水平 **Support Floor** 破底翻结构，不等于目录里的 4 触点整理箱 `spring`。
- 书本依据：原书“破底翻”缺少统一测幅公式；该系统不发明测幅，改用固定 +20% 目标。

## 当前系统实现（生产默认启用）

- 代码：`caisen/pattern_engine/support_spring.py:SupportSpringTracker`（`on_bar`、`refresh_candidates`、`step_bar`、`_build_pattern`、`export_forming_patterns`），由 `DailyRecognitionSession` 在 `support_spring_mode=True` 时驱动。
- 关键参数（v7 生产配置）：
  - 支撑触点 ≥2（**Support Pivot**，2 ATR 反转确认）；独立触点 daily 间隔 ≥10 交易日 / weekly ≥2 周，期间反弹 ≥1 ATR；
  - 触点走廊：`low ≤ floor ≤ body_bottom + max(2 tick, 0.5 ATR)`；floor 由加权平均拟合并 clamp 到触点区间交集；
  - 基底时长 base duration：daily 30–365 天、weekly 60–730 天；最后触点距破日 ≤180 天；
  - 破底深度：`0.5 ATR/2 tick` 至 12%，最小破底深度 3%；
  - 回收窗口：daily 25 根、weekly 5 根；回收确认缓冲 `max(2 tick, 0.75×前 ATR14)`；
  - 低位置：全历史位置 ≤0.35（v7 `allow_drawdown_only=False`，仅位置条件）；2 年回撤 ≥0.40 作为参数保留但不单独放行。
- 状态机：`forming → breakdown → reclaim_pending → confirmed`；只有收盘站回 floor 才启动回收尝试，收盘 > `floor + 0.75×前 ATR` 才确认；跌回 floor 下方取消尝试可重试；破底过深、超时则消耗 floor。
- 形成期 `export_forming_patterns` 只导出 `breakdown/reclaim_pending` 且 close > floor 的候选。

## 决策 / 目标 / 退出

- **目标**：`fixed_20pct_entry_target`，按实际入场成交价 **+20%**（`SUPPORT_SPRING_TARGET_FRACTION=0.20`）；识别输出 `targets=[]`，evidence 记录目标方法；计划/回测 `select_measured_target` 对 `support_spring` 优先使用固定 20%。
- **固定止损**：实际成交价 −8%；跳空开盘成交时目标与止损从实际成交价重算（`backtrader_adapter`）。
- **确认后失效**：收盘 < `breakdown_min_low − 0.5×前 ATR` 时 `invalidated`（reason `close_below_spring_low`，无 floor）；**固定回测没有结构退出订单**（ADR 0012），只依赖 8% 止损与 +20% 目标。
- **WATCH（观察信号）**：破底后尚未站回支撑底（close ≤ floor）不生成 WATCH；已站回但未达回收确认价（`floor < close ≤ floor + 0.75×前 ATR`）时为 `pending_breakout_confirmation`（“站上颈线待确认”）。
- 独立 sleeve：`support_spring` 与 main 形态可并发回测，互不挤占（`adapter._run_isolated_pattern_trade`）。

## 现状与差异

- `docs/rule-cards.md` 和目录 `spring` 描述的是书内 4 触点箱体；生产使用的是本页的 2 触点水平支撑形态，两者不要混淆。
- `caisen/backtest/adapter.py:PATTERN_TYPES` 与 `research_runner` assumptions 元数据未包含 `support_spring`，但执行与目标/止损逻辑完整支持它。
- 目标固定 +20%、止损 −8% 是产品规则，不是原书公式；文档明确其非盈利保证。

## 测试与出处

- `tests/test_support_spring.py`、`tests/test_support_spring_scan_decision.py`、`tests/test_support_spring_target_policy.py`、`tests/test_confirmed_structure_exit_regressions.py`、`tests/test_formation_span.py`。
