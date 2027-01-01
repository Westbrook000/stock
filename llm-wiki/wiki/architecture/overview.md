---
title: 架构总览
type: overview
updated: 2026-12-31
sources:
  - README.md
  - caisen/__init__.py
  - caisen/api/app.py
  - caisen/services/neckline_alerts.py
  - caisen/services/close_pipeline.py
  - caisen/cli.py
  - caisen/pattern_engine/session.py
  - caisen/backtest/adapter.py
  - caisen/storage/repository.py
  - frontend/src/App.tsx
---

# 架构总览

## 一句话摘要

本地量化研究与形态分析工作台（默认 `http://127.0.0.1:8301`）：React/TS/ECharts 前端调用 FastAPI `/api/v1`；后端包括 `api`、`storage`、`market_data`、`pattern_engine`、`decision/plans`、`backtest`、`services`（提醒池/收盘流水线/缩略图）与 CLI；状态存 PostgreSQL 17（迁移 0001+0002），行情存本地 CSV/Parquet，C99 加速与 Backtrader 分别隔离在适配器后。

## 目录与模块地图

| 位置 | 职责 | Wiki 页 |
|---|---|---|
| `caisen/api/` | FastAPI 路由、Pydantic 契约、后台任务、静态前端托管 | [API 层](backend/api.md) |
| `caisen/storage/` | PostgreSQL 仓储缝与内存实现、Alembic 迁移（15 表） | [存储层](backend/storage.md) |
| `caisen/market_data/` | 行情发现/规范化/Parquet 缓存/日历/并发刷新/简称/快照 | [行情数据层](backend/market-data.md) |
| `caisen/pattern_engine/` | 因果增量形态识别、边界生命周期、C 加速适配 | [形态识别引擎](backend/pattern-engine.md) |
| `caisen/decision.py`、`plans.py`、`scan_summary.py` | 决策合成、交易计划、扫描摘要/质量指标/排序 | [决策与交易计划](backend/decision-plans.md) |
| `caisen/backtest/` | 独立形态交易回测、固定样本研究、指标与报告 | [回测与研究](backend/backtest.md) |
| `caisen/services/` | 颈线提醒池、飞书卡片与回调、收盘流水线、缩略图渲染 | [颈线提醒池](../domain/neckline-alerts.md)、[收盘流水线](../flows/close-pipeline-and-alerts.md) |
| `caisen/rules/`、顶层共享模块 | 规则目录、实验配置、源身份、指标/拐点/模型 | [共享模块与规则目录](backend/shared-modules.md) |
| `caisen/cli.py` | `python -m caisen.cli`：候选/快照/卡片预览/pool/config/pipeline | [收盘流水线](../flows/close-pipeline-and-alerts.md) |
| `frontend/` | 市场扫描、形态详情、颈线提醒池、日线回测四页 React 工作台 | [前端总览](frontend/overview.md)、[组件与图表](frontend/components.md)、[lib 与 API](frontend/lib-and-api.md) |
| `scripts/`、`tests/` | 服务/门禁/研究/发布脚本与测试布局 | [脚本、测试与工具链](scripts-and-tooling.md) |

## 三条核心接缝

1. `StorageRepository`（`caisen/storage/repository.py`）：API/worker/服务通过 `caisen/store.py` 或 `resolve_repository()` 访问状态库。
2. `ExecutionAdapter`（`caisen/backtest/adapter.py`）：领域编排按 `pattern_id` 展开独立形态交易，Backtrader 仅隔离在 `BacktraderExecutionAdapter`。
3. `ComputeKernelAdapter`（`caisen/pattern_engine/compute_adapter.py`）：C99 `_accel` 实现位于适配器后，不可用时回退纯 Python 核；max-touch 新增参数（`min_departure_atr`、`min_gap_span_ratio`）在两层保持一致。

## 核心流程入口

- [市场扫描](../flows/market-scan.md)
- [标的详情分析](../flows/analysis-detail.md)
- [行情刷新](../flows/data-refresh.md)
- [固定样本日线研究与回测](../flows/daily-research-backtest.md)
- [收盘流水线与提醒发布](../flows/close-pipeline-and-alerts.md)
- [本机发布与启动](../flows/local-release.md)

## 运维与决策

- [环境准备与启动](../operations/setup-and-startup.md)
- [检查与测试门禁](../operations/checks-and-tests.md)
- [本机发布与 live 服务](../operations/release-and-live-service.md)
- [数据口径与验证边界](../operations/data-and-validation.md)
- [常见排障](../operations/troubleshooting.md)
- [ADR 索引与结论摘要](../decisions/adr-index.md)

返回 [系统总览](../overview.md) / [规则总览](../domain/rules-overview.md)。
