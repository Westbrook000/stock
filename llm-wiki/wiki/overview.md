---
title: 蔡森量价结构分析系统 Wiki
type: overview
updated: 2026-12-31
sources:
  - README.md
  - AGENTS.md
  - GLOSSARY.md
  - caisen/__init__.py
  - caisen/rules/patterns.v2.json
  - caisen/research_config.py
  - caisen/services/neckline_alerts.py
  - caisen/services/close_pipeline.py
  - caisen/cli.py
  - frontend/src/App.tsx
---

# 蔡森量价结构分析系统 Wiki

## 一句话摘要

本地量化研究与形态分析工作台（默认 `http://127.0.0.1:8301`）：React/TypeScript 前端 + FastAPI 后端 + PostgreSQL 状态库，提供市场扫描、形态详情图表、颈线提醒池（Intraday Alert Pool）与飞书卡片推送、收盘流水线、交易提示和固定样本日线回测；不连接券商。本 wiki 只描述当前代码与测试的实际状态。

## 快速导航

- **规则与领域**：[规则总览与现状对照](domain/rules-overview.md)、[生产形态 pure_neckline_bottom](domain/rules/pure_neckline_bottom.md)、[生产形态 support_spring](domain/rules/support_spring.md)、[扫描范围与决策动作](domain/scan-and-decision.md)、[颈线提醒池与飞书推送](domain/neckline-alerts.md)、[目标、止损与退出](domain/targets-stops-exits.md)、[术语与词汇表](domain/terminology.md)
- **系统架构**：[架构总览](architecture/overview.md)、[形态识别引擎](architecture/backend/pattern-engine.md)、[回测与研究](architecture/backend/backtest.md)、[前端总览](architecture/frontend/overview.md)、[脚本与工具链](architecture/scripts-and-tooling.md)
- **核心流程**：[流程总览](flows/overview.md)、[市场扫描](flows/market-scan.md)、[标的详情分析](flows/analysis-detail.md)、[行情刷新](flows/data-refresh.md)、[固定样本研究与回测](flows/daily-research-backtest.md)、[收盘流水线与提醒发布](flows/close-pipeline-and-alerts.md)、[本机发布与启动](flows/local-release.md)
- **运维与决策**：[运维总览](operations/overview.md)、[环境准备与启动](operations/setup-and-startup.md)、[检查与测试门禁](operations/checks-and-tests.md)、[本机发布与 live 服务](operations/release-and-live-service.md)、[常见排障](operations/troubleshooting.md)、[ADR 索引](decisions/adr-index.md)

## 当前现状速览

- **版本**：`caisen.__version__ = "0.9.0"`，`RULE_VERSION = "caisen-v17"`；规则目录 `caisen/rules/patterns.v2.json` 为 `caisen-rules-v7`，包含 10 条规则条目。
- **生产默认形态**（`unified_bull_flag_market`，`MARKET_SCAN_PATTERN_TYPES`）：`pure_neckline_bottom`、`support_spring`、`bull_flag`、`triangle_bottom` 共 4 个；`triangle_top` 保留在实验 profile 与 `PRODUCTION_SCAN_PATTERN_TYPES` 中。
- **当前 market profile 参数增量**：`pure_neckline_min_departure_atr = 1.5`、`pure_neckline_min_gap_span_ratio = 0.10`（C99 与纯 Python 同步）。
- **扫描质量筛选**：结果层支持每个形态的质量指标、Curated Quality Preset、Action-Shape Linkage、小样本隐藏与扫描删除（ADR `0012-scan-quality-filters-and-action-pattern-linkage`）。
- **颈线提醒池**：`caisen/services/neckline_alerts.py` + PostgreSQL 6 张新表（迁移 `0002_neckline_alert_pool`）；两种模式 `confirmed_pullback` / `pre_breakout_watch`，不可变快照、托管池生命周期、飞书 Card 2.0 推送与 HMAC 回调、与 ScheduleTask `stock-monitor` 的统一提醒池；Web 控制台为 `/alert-pool`。
- **收盘流水线**：`caisen/services/close_pipeline.py` 与 `python -m caisen.cli pipeline close` 串联行情刷新（并发 workers）、市场扫描、清理、飞书发布；外部调度调用。
- **存储与数据**：应用状态存本机 PostgreSQL 17（`CAISEN_DATABASE_URL`，Alembic 已含 `0001` + `0002` 共 15 张表）；行情是本地 `data/stocks`、`data/etfs` CSV + Parquet 缓存；固定研究快照位于仓库外 `caisen-backtest-snapshots/caisen-full1000-20261207-v1`。
- **回测语义**：Independent Pattern Trade + Fixed-Notional Evaluation，每笔固定 10 万元名义、100 股/份整手、零费用、8% 止损、按形态目标/结构退出（ADR 0006、0012）。

## 本 Wiki 的使用规则

- 维护规则见 `llm-wiki/wiki/SCHEMA.md`；只在明确说“更新 wiki / ingest / lint wiki”时修改 wiki。
- 目录见 [index.md](index.md)，操作历史见 [log.md](log.md)。
- 事实以当前代码 + 测试为准；只描述当前实现，不写与规则来源或旧文档的差异对照。
