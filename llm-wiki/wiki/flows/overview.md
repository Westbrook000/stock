---
title: 核心流程总览
type: overview
updated: 2026-12-31
sources:
  - caisen/api/services/scan.py
  - caisen/api/services/analysis.py
  - caisen/api/services/market_data.py
  - caisen/api/services/backtest.py
  - caisen/services/neckline_alerts.py
  - caisen/services/close_pipeline.py
  - scripts/release_market_scan.py
  - scripts/daily_refresh.py
---

# 核心流程总览

## 一句话摘要

本目录按端到端请求链路追踪：市场扫描、标的详情分析、行情刷新、固定样本日线研究与回测、收盘流水线与提醒发布、本机发布与启动。

## 页面

- [市场扫描](market-scan.md)：`POST /api/v1/scans` → 多进程识别/决策 → 结果与颈线快照落库、质量筛选/分页查询/删除。
- [标的详情分析](analysis-detail.md)：`GET /api/v1/analysis` → 日/周识别、形态与交易计划、前端图表与提醒池纳入。
- [行情刷新](data-refresh.md)：`POST /api/v1/data/refresh`（并发 workers）与 `scripts/daily_refresh.py` → AkShare 抓取、原子写入、基准串行写与缓存失效。
- [固定样本日线研究与回测](daily-research-backtest.md)：`POST /api/v1/backtests` / `scripts/run_daily_research.py` → 快照校验、千账户独立形态交易、报告生成。
- [收盘流水线与提醒发布](close-pipeline-and-alerts.md)：`python -m caisen.cli pipeline close` → 交易日/单飞锁检查 → 刷新 → 扫描 → 清理 → 飞书卡片推送；以及 `neckline-alerts` API 与统一监控池。
- [本机发布与启动](local-release.md)：`scripts/serve.py`、`scripts/release_market_scan.py` 与独立发布 worktree。

## 现状

- 分析流程只读本地数据；行情刷新是唯一主动访问网络的流程（AkShare）；飞书推送依赖外部 `lark-cli`，监控池依赖本机 ScheduleTask `stock-monitor`（`127.0.0.1:8765`）。
- 本机 8301 服务由发布 worktree 提供，开发工作树改动不会自动生效（见 [本机发布与 live 服务](../operations/release-and-live-service.md)）。
