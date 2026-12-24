---
title: 规则总览与现状对照
type: domain
updated: 2026-12-24
sources:
  - caisen/rules/patterns.v2.json
  - caisen/rules/catalog.py
  - docs/rule-cards.md
  - docs/rule-source-audit.md
  - caisen/migration.py
  - caisen/research_config.py
  - caisen/pattern_engine/session.py
  - caisen/pattern_engine/patterns.py
  - caisen/api/services/recognition.py
  - caisen/api/services/scan.py
  - tests/critical/test_rule_catalog.py
  - tests/test_bull_flag_research_profiles.py
---

# 规则总览与现状对照

## 一句话摘要

规则体系有三层且**不能混为一谈**：

1. **书本规则目录**：`caisen/rules/patterns.v2.json`（`rule_set_version = caisen-rules-v7`）有 10 条 `rule_id`，是原书《多空转折一手抓》的核对/审计目录。
2. **当前引擎支持的形态族**（`caisen/migration.py:SUPPORTED_NEW_PATH_TYPES`）：`triangle_bottom`、`pure_neckline_bottom`、`bull_flag`、`support_spring`、`triangle_top`（5 个）。
3. **当前工作台默认生产扫描**：`MARKET_RECOGNITION_EXPERIMENT = "unified_bull_flag_market"`，默认 `MARKET_SCAN_PATTERN_TYPES` 只扫描 **4 个形态**：`pure_neckline_bottom`、`support_spring`、`bull_flag`、`triangle_bottom`；`triangle_top` 在统一实验下关闭（可由实验 profile 开启）。

## 10 条书本规则 ↔ 代码现状

| rule_id | 书本名称 | 方向 | 当前代码 | 生产默认启用 | 说明 |
|---|---|---|---|---|---|
| [`w_bottom`](rules/w_bottom.md) | W底涨幅满足计算 | bullish | 无活动识别器（仅标签） | 否 | 被 `pure_neckline_bottom` 替代（ADR 0011） |
| [`spring`](rules/spring.md) | 破底翻 | bullish | 仅旧批量 `patterns.detect_patterns` 的箱体 reclaim | 否 | 生产用独立的 [support_spring](rules/support_spring.md)（ADR 0001） |
| [`bull_flag`](rules/bull_flag.md) | 下飘旗形上涨中继 | bullish | 是：生产 `PolePatternTracker` 统一旗形（`unified_v1`） | **是** | ADR 0005 将向上收敛三角合并进 `bull_flag` |
| [`bear_flag`](rules/bear_flag.md) | 上飘旗形下跌中继 | bearish | 仅旧批量 `patterns.detect_patterns` | 否 | 未迁入因果主引擎 |
| [`m_top`](rules/m_top.md) | M头跌幅满足计算 | bearish | 仅旧批量 `patterns.detect_patterns` | 否 | 未迁入因果主引擎 |
| [`false_breakout`](rules/false_breakout.md) | 假突破 | bearish | 仅旧批量 `patterns.detect_patterns` 箱体 reclaim | 否 | 未迁入因果主引擎 |
| [`head_shoulders`](rules/head_shoulders.md) | 头肩顶跌幅满足计算 | bearish | 仅旧批量 `patterns.detect_patterns` | 否 | 未迁入因果主引擎 |
| [`inverse_head_shoulders`](rules/inverse_head_shoulders.md) | 头肩底涨幅满足计算 | bullish | 无活动识别器（仅标签） | 否 | 被 `pure_neckline_bottom` 替代（ADR 0011） |
| [`triangle_top`](rules/triangle_top.md) | 收敛三角形头部 | bearish（目录） | 是：因果 `PolePatternTracker._step_triangle_top`（向上突破为**看多**信号，下破静默失效） | 否（默认关闭） | 统一实验合并进 `bull_flag`；仅实验 profile 可扫描 |
| [`triangle_bottom`](rules/triangle_bottom.md) | 收敛三角形底部 | bullish | 是：生产 `main_bottoms` + `DailyRecognitionSession` | **是** | 生产 Main Structure 之一 |

## 引擎额外形态（不在 10 条目录中）

| 形态 | 说明 |
|---|---|
| [`pure_neckline_bottom`](rules/pure_neckline_bottom.md) | 纯颈线大底，生产 Main Structure 之一；采用 Max-Touch 颈线拟合（ADR 0001），非目录条目 |
| [`support_spring`](rules/support_spring.md) | 水平破底翻（独立 Support Floor + 固定 +20% 目标，ADR 0001） |
| `w_bottom_spring`、`false_breakout_head_shoulders` | 旧复合形态，仅 `LEGACY_PATTERN_LABELS` 与历史显示，不在活动目录 |

## 生产默认配置要点

- 默认实验 `unified_bull_flag_market` 解析结果（`caisen/research_config.py:resolve_named_experiment`）：
  - `pure_neckline_mode=True`、`support_spring_mode=True`、`bull_flag_v2_mode=True`、`unified_bull_flag=True`、`triangle_top_mode=False`；
  - `complete_flag_pole=True`、`dynamic_flag_exit=True`、`flag_stop_reentry=True`；
  - `bull_flag_v2_pole_min_gain_atr=2.0`、`bull_flag_v2_pole_max_bars=60`、`bull_flag_v2_flag_max_bars=60`；
  - 继承 v6/v7 的 pure neckline 与 support spring 参数。
- 注意 `production_default_recognition_config()` 返回的是历史完整 V8 参考（`pure_neckline_bottom_v8_pole_patterns`，含 `triangle_top_mode=True`、`unified_bull_flag=False`、`flag_stop_reentry=False`、`pole_min_gain_atr=4.0`），**不是**当前工作台默认。
- `GET /api/v1/health` 的 `scan_pattern_types` 为 4 个生产形态；`POST /api/v1/scans` 显式传 `triangle_top` 在默认统一下飘旗形实验下返回 400；显式传其它未支持形态同样受限。

## 书本规则公共约定（`patterns.v2.json`）

- 所有规则 `audit_status = "included"`、`volume.required = []`、`volume.supporting = []`；不把量能作为硬条件。
- 每条规则带 `lifecycle`（forming / confirmed_by / invalidated_by）、`targets`（含 `formula_id`、`available_after` 与书内示例）、`source_refs`（`printed_page`、`pdf_page`、figure、`source_status="verified"`）。
- 公式白名单：`neckline_height_projection`、`head_neckline_projection`、`first_wave_projection`、`triangle_width_projection`。
- `main_structure_extension`（同文件）定义主结构参数：1d/1w 结构窗口（5 年/10 年，最短 6/12 个月）、多尺度 pivot（2ATR/5%、3ATR/8%、5ATR/12%）、颈线独立测试间隔（10 日/2 周、1 ATR 回撤）、Body-Strict 覆盖、突破缓冲 `max(2 tick, 1.0×前 ATR)`、斜率上限、低位置（位置 ≤0.3 或 2 年回撤 ≥0.3）、相对颈线高度 ≤1.0 等。其中 `child_suppression` 字段仍留在 JSON 中，但 ADR 0011 已移除嵌套抑制。

## 现状与差异

- `docs/rule-cards.md` 说机器规则以 `caisen-rules-v6` 为准，实际 JSON 为 **`caisen-rules-v7`**；文档仍把 10 条目录称为“当前启用的 10 种形态”，实际生产默认只有 4 个。
- `README.md` 写当前 V8 使用 5 个形态（含“收敛三角形头部”），但默认 `unified_bull_flag_market` 下 `triangle_top_mode=False`、`MARKET_SCAN_PATTERN_TYPES` 排除 `triangle_top`；`GLOSSARY.md` 也标注 `triangle_top` 已合并进 `bull_flag` 并退出市场扫描选项。
- 目录 `triangle_top` 方向为 `bearish`（向下破位测幅），而因果实现 `_step_triangle_top` 向上突破发看多信号、向下破位静默失效（ADR 0002）。
- `docs/neckline-selection-v2.md`、`docs/neckline-envelope-v7.md` 中的规则版本号落后于当前 JSON（实际 `caisen-main-bottoms-v17-relative-neckline-height-100`、`joint_structure_boundary_v4_relative_height`、`caisen-v27-relative-neckline-height`）。
- `docs/rule-cards.md` 声称“未确认结构不得展示已解锁测幅目标”，但 `pure_neckline.py:export_forming_patterns` 在 forming 形态 evidence 中写入了 tentative targets（实际交易计划只对 confirmed 生成）。

## 相关页面

- [pure_neckline_bottom](rules/pure_neckline_bottom.md)、[support_spring](rules/support_spring.md)、[bull_flag](rules/bull_flag.md)、[triangle_bottom](rules/triangle_bottom.md)、[triangle_top](rules/triangle_top.md)
- [扫描范围、决策动作与观察信号](scan-and-decision.md)、[决策与交易计划](../architecture/backend/decision-plans.md)、[目标、止损与退出](targets-stops-exits.md)、[术语与词汇表](terminology.md)
- [规则目录实现](../architecture/backend/shared-modules.md)、[系统总览](../overview.md)
