---
title: 规则 bear_flag（上飘旗形下跌中继）
type: rule
updated: 2026-12-24
sources:
  - caisen/rules/patterns.v2.json
  - docs/rule-cards.md
  - caisen/pattern_engine/patterns.py
  - caisen/migration.py
---

# bear_flag（上飘旗形下跌中继）

## 书本定义与来源

- 规则 ID：`bear_flag`，别名“上飘旗形”“波段跌幅满足计算”，方向 bearish。
- 原书出处：印刷页 25 / PDF 页 40，「上飘旗形形态及波段跌幅章节」，已核验。
- 书本拓扑：下跌推动波后出现逆势上飘整理，随后向下突破旗面边界并跌破前低。
- 确认：收盘突破旗面向下边界确认；收盘突破前一推动波前低后解锁等幅测幅目标；失效—收盘有效站上旗面上缘或推动结构失效。
- 目标：`first_wave_projection`（示例 35/20/30 → 15），确认后可用。工程参数与 `bull_flag` 旧参数一致（5 摆动点、500 根窗口、1.5 ATR、推动 ≥4 根、回档 0.12–0.5、旗面 ≤0.6 推动）。无成交量硬条件。

## 当前系统实现

- 生产启用：**否**。
- 仅旧批量 `caisen/pattern_engine/patterns.py:_detect_flags` 可生成 bearish 5-pivot 旗形；`caisen/migration.py` 标为 `unsupported`（`not_migrated_to_causal_main_engine`）。
- 生产不做空、不发卖空订单；`caisen/decision.py` 使用的 `SUPPORTED_NEW_PATH_TYPES` 不含 `bear_flag`，不会产生 `SELL_IF_HELD` 或交易计划。

## 决策 / 目标 / 退出

- 不参与生产决策/回测；无止损或结构退出实现（仅旧批量形态数据）。

## 现状与差异

- 当前默认工作台只覆盖多头形态，`bear_flag` 仅为书本审计与旧兼容代码。

## 测试与出处

- 目录校验：`tests/critical/test_rule_catalog.py`；迁移状态：`tests/test_migration.py`；旧批量：`tests/test_patterns.py`。
