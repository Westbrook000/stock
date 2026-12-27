---
title: 蔡森量价结构分析系统 Wiki
type: overview
updated: 2026-12-24
sources:
  - README.md
  - AGENTS.md
  - GLOSSARY.md
  - caisen/__init__.py
  - caisen/rules/patterns.v2.json
  - frontend/src/App.tsx
---

# 蔡森量价结构分析系统 Wiki

## 一句话摘要

本地量化研究与形态分析工作台（默认 `http://127.0.0.1:8301`）：React/TypeScript 前端 + FastAPI 后端，提供市场扫描、形态详情图表、交易提示与固定样本日线回测；不连接券商。本 wiki 是当前项目现状的综合层，面向本人阅读并供 AI Agent 作为持久上下文。

## 快速导航

- **规则与领域**：[规则总览与现状对照](domain/rules-overview.md)、[生产形态 pure_neckline_bottom](domain/rules/pure_neckline_bottom.md)、[生产形态 support_spring](domain/rules/support_spring.md)、[扫描范围与决策动作](domain/scan-and-decision.md)、[目标、止损与退出](domain/targets-stops-exits.md)、[术语与词汇表](domain/terminology.md)
- **系统架构**：[架构总览](architecture/overview.md)、[形态识别引擎](architecture/backend/pattern-engine.md)、[回测与研究](architecture/backend/backtest.md)、[前端总览](architecture/frontend/overview.md)、[脚本与工具链](architecture/scripts-and-tooling.md)
- **核心流程**：[流程总览](flows/overview.md)、[市场扫描](flows/market-scan.md)、[标的详情分析](flows/analysis-detail.md)、[行情刷新](flows/data-refresh.md)、[固定样本研究与回测](flows/daily-research-backtest.md)、[本机发布与启动](flows/local-release.md)
- **运维与决策**：[运维总览](operations/overview.md)、[环境准备与启动](operations/setup-and-startup.md)、[检查与测试门禁](operations/checks-and-tests.md)、[本机发布与 live 服务](operations/release-and-live-service.md)、[常见排障与文档漂移](operations/troubleshooting.md)、[ADR 索引](decisions/adr-index.md)

## 当前现状速览

- **版本**：`caisen.__version__ = "0.9.0"`，`RULE_VERSION = "caisen-v17"`；规则目录 `caisen/rules/patterns.v2.json` 为 `caisen-rules-v7`，含 10 条书本规则（其中多项仅保留审计/旧批量实现）。
- **生产默认形态**（`unified_bull_flag_market`，`MARKET_SCAN_PATTERN_TYPES`）：`pure_neckline_bottom`、`support_spring`、`bull_flag`、`triangle_bottom` 共 4 个；`triangle_top` 默认关闭。生产默认 6 条主模块：`api`、`storage`、`market_data`、`pattern_engine`、`decision/plans`、`backtest`。
- **存储与数据**：应用状态存本机 PostgreSQL 17（`CAISEN_DATABASE_URL`，Alembic 管理表结构）；行情是本地 `data/stocks`、`data/etfs` CSV + Parquet 缓存；固定研究快照位于仓库外 `caisen-backtest-snapshots/caisen-full1000-20261207-v1`。
- **回测语义**：Independent Pattern Trade + Fixed-Notional Evaluation，每笔固定 10 万元名义、100 股/份整手、零费用、8% 止损、按形态目标/结构退出（ADR 0006、0012）。
- **主要文档漂移**：README 仍写 5 个生产形态（含收敛三角形头部）；`docs/rule-cards.md` 写 `caisen-rules-v6` 且称 10 条为当前启用；详见 [规则总览](domain/rules-overview.md) 与 [常见排障与文档漂移](operations/troubleshooting.md)。

## 本 Wiki 的使用规则

- 维护规则见 `llm-wiki/wiki/SCHEMA.md`；只在明确说“更新 wiki / ingest / lint wiki”时修改 wiki。
- 目录见 [index.md](index.md)，操作历史见 [log.md](log.md)。
- 事实冲突以当前代码 + 测试为准；页面中的「现状与差异」记录已知不一致，细节链接仓库原文档而不重复。
