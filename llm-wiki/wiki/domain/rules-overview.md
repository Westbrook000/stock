---
title: 规则总览与当前实现
type: domain
updated: 2026-12-31
sources:
  - caisen/rules/patterns.v2.json
  - caisen/rules/catalog.py
  - caisen/migration.py
  - caisen/research_config.py
  - caisen/pattern_engine/session.py
  - caisen/pattern_engine/patterns.py
  - caisen/api/services/recognition.py
  - caisen/api/services/scan.py
  - tests/critical/test_rule_catalog.py
  - tests/test_bull_flag_research_profiles.py
---

# 规则总览与当前实现

## 一句话摘要

当前系统有两套相关的形态清单：

1. **规则目录**：`caisen/rules/patterns.v2.json`（`rule_set_version = caisen-rules-v7`）包含 10 条 `rule_id`，供校验、审计、旧批量识别与迁移状态使用。
2. **当前因果识别引擎支持的形态族**（`caisen/migration.py:SUPPORTED_NEW_PATH_TYPES`）：`triangle_bottom`、`pure_neckline_bottom`、`bull_flag`、`support_spring`、`triangle_top`（5 个）。
3. **当前工作台默认生产扫描**：`MARKET_RECOGNITION_EXPERIMENT = "unified_bull_flag_market"`，`MARKET_SCAN_PATTERN_TYPES` 为 **4 个形态**：`pure_neckline_bottom`、`support_spring`、`bull_flag`、`triangle_bottom`；`triangle_top` 默认关闭，仅通过实验 profile 显式启用。

## 规则目录 10 条条目与当前实现

| rule_id | 名称 | 方向 | 当前代码实现 | 默认扫描启用 | 页面 |
|---|---|---|---|---|---|
| `w_bottom` | W底涨幅满足计算 | bullish | 无活动识别器（仅标签） | 否 | [w_bottom](rules/w_bottom.md) |
| `spring` | 破底翻 | bullish | 仅旧批量 `patterns.detect_patterns` 的箱体 reclaim | 否 | [spring](rules/spring.md) |
| `bull_flag` | 下飘旗形上涨中继 | bullish | 生产 `PolePatternTracker` 统一旗形（`unified_v1`） | **是** | [bull_flag](rules/bull_flag.md) |
| `bear_flag` | 上飘旗形下跌中继 | bearish | 仅旧批量 `patterns.detect_patterns` | 否 | [bear_flag](rules/bear_flag.md) |
| `m_top` | M头跌幅满足计算 | bearish | 仅旧批量 `patterns.detect_patterns` | 否 | [m_top](rules/m_top.md) |
| `false_breakout` | 假突破 | bearish | 仅旧批量 `patterns.detect_patterns` 箱体 reclaim | 否 | [false_breakout](rules/false_breakout.md) |
| `head_shoulders` | 头肩顶跌幅满足计算 | bearish | 仅旧批量 `patterns.detect_patterns` | 否 | [head_shoulders](rules/head_shoulders.md) |
| `inverse_head_shoulders` | 头肩底涨幅满足计算 | bullish | 无活动识别器（仅标签） | 否 | [inverse_head_shoulders](rules/inverse_head_shoulders.md) |
| `triangle_top` | 收敛三角形头部 | bearish（目录） | 因果 `PolePatternTracker._step_triangle_top`（向上突破看多信号，下破静默失效）；旧批量路径另有 bearish 检测 | 否（实验 profile 可开） | [triangle_top](rules/triangle_top.md) |
| `triangle_bottom` | 收敛三角形底部 | bullish | 生产 `main_bottoms` + `DailyRecognitionSession` | **是** | [triangle_bottom](rules/triangle_bottom.md) |

## 引擎形态（不在 10 条目录中）

| 形态 | 当前实现 | 页面 |
|---|---|---|
| `pure_neckline_bottom` | 生产 Main Structure 之一；Max-Touch 颈线拟合 | [pure_neckline_bottom](rules/pure_neckline_bottom.md) |
| `support_spring` | 水平支撑底破底翻；固定 +20% 目标 | [support_spring](rules/support_spring.md) |
| `w_bottom_spring`、`false_breakout_head_shoulders` | `LEGACY_PATTERN_LABELS` 中的历史标签 | — |

## 生产默认配置（`unified_bull_flag_market`）

- `resolve_named_experiment("unified_bull_flag_market")` 解析结果：
  - `pure_neckline_mode=True`、`support_spring_mode=True`、`bull_flag_v2_mode=True`、`unified_bull_flag=True`、`triangle_top_mode=False`；
  - `complete_flag_pole=True`、`dynamic_flag_exit=True`、`flag_stop_reentry=True`；
  - `bull_flag_v2_pole_min_gain_atr=2.0`、`bull_flag_v2_pole_max_bars=60`、`bull_flag_v2_flag_max_bars=60`；
  - `pure_neckline_min_departure_atr=1.5`、`pure_neckline_min_gap_span_ratio=0.10`；
  - 继承 v6/v7 的 pure neckline 与 support spring 参数。
- `production_default_recognition_config()` 返回历史完整 V8 参考配置（`pure_neckline_bottom_v8_pole_patterns`：`triangle_top_mode=True`、`unified_bull_flag=False`、`flag_stop_reentry=False`、`pole_min_gain_atr=4.0`）；当前工作台默认使用 `resolve_named_experiment(MARKET_RECOGNITION_EXPERIMENT)`。
- `GET /api/v1/health` 返回的 `scan_pattern_types` 为 4 个生产形态；`POST /api/v1/scans` 在默认/统一实验下显式请求 `triangle_top` 返回 400。

## 规则目录公共约定（`patterns.v2.json`）

- 所有条目 `audit_status = "included"`、`volume.required = []`、`volume.supporting = []`。
- 条目字段包括 `lifecycle`（forming / confirmed_by / invalidated_by）、`targets`（`formula_id`、`available_after`、`source_example`）、`source_refs`（`printed_page`、`pdf_page`、`figure`、`source_status="verified"`）。
- 目标公式白名单：`neckline_height_projection`、`head_neckline_projection`、`first_wave_projection`、`triangle_width_projection`。
- `main_structure_extension` 定义主结构识别参数：1d/1w 结构窗口（5 年/10 年，最短 6/12 个月）、多尺度 pivot（2ATR/5%、3ATR/8%、5ATR/12%）、颈线独立测试间隔（10 日/2 周、1 ATR 回撤）、Body-Strict 覆盖、突破缓冲 `max(2 tick, 1.0×前 ATR)`、斜率上限、低位置（位置 ≤0.30 或 2 年回撤 ≥0.30）、相对颈线高度 ≤1.0 等。

## 相关页面

- [扫描范围、决策动作与观察信号](scan-and-decision.md)
- [颈线提醒池与飞书推送](neckline-alerts.md)
- [目标、止损与退出](targets-stops-exits.md)
- [术语与词汇表](terminology.md)
- [规则目录实现](../architecture/backend/shared-modules.md)
- [系统总览](../overview.md)
