---
title: 架构总览
type: overview
updated: 2026-12-24
sources:
  - README.md
  - caisen/__init__.py
  - caisen/api/app.py
  - caisen/pattern_engine/session.py
  - caisen/backtest/adapter.py
  - caisen/storage/repository.py
  - frontend/src/App.tsx
  - docs/superpowers/specs/2026-12-15-architecture-upgrade-design.md
---

# 架构总览

## 一句话摘要

系统是本地量化研究与形态分析工作台（默认 `http://127.0.0.1:8301`）：前端 React/TS/ECharts 调用 FastAPI `/api/v1`；后端由 `market_data`、`pattern_engine`、`decisions/plans`、`backtest`、`storage`、`api` 组成，状态存 PostgreSQL 17，行情存本地 CSV/Parquet，C99 加速与 Backtrader 分别隔离在适配器后。

## 目录与模块地图

| 位置 | 职责 | Wiki 页 |
|---|---|---|
| `caisen/api/` | FastAPI 路由、Pydantic 契约、后台任务与静态前端托管 | [API 层](backend/api.md) |
| `caisen/storage/` | PostgreSQL 状态仓储缝与内存实现、Alembic 表结构 | [存储层](backend/storage.md) |
| `caisen/market_data/` | 行情发现/规范化/Parquet 缓存/交易日历/刷新/快照校验 | [行情数据层](backend/market-data.md) |
| `caisen/pattern_engine/` | 因果增量形态识别、边界生命周期、C 加速适配 | [形态识别引擎](backend/pattern-engine.md) |
| `caisen/decision.py`、`plans.py`、`scan_summary.py` | 决策合成、交易计划、扫描摘要与排序 | [决策与交易计划](backend/decision-plans.md) |
| `caisen/backtest/` | 独立形态交易回测、固定样本研究、指标与报告 | [回测与研究](backend/backtest.md) |
| 顶层共享模块、`caisen/rules/` | 指标/拐点/模型、规则目录、实验配置、源身份 | [共享模块与规则目录](backend/shared-modules.md) |
| `frontend/` | 市场扫描、形态详情、日线回测三页 React 工作台 | [前端总览](frontend/overview.md)、[组件与图表](frontend/components.md)、[lib 与 API](frontend/lib-and-api.md) |
| `scripts/`、`tests/` | 服务/门禁/研究/发布脚本与测试布局 | [脚本、测试与工具链](scripts-and-tooling.md) |

## 三条核心接缝

1. `StorageRepository`（`caisen/storage/repository.py`）：API/worker 通过 `caisen/store.py` 或 `resolve_repository()` 访问状态库，不写裸 SQL。
2. `ExecutionAdapter`（`caisen/backtest/adapter.py`）：领域编排按 `pattern_id` 展开独立形态交易，Backtrader 仅隔离在 `BacktraderExecutionAdapter`。
3. `ComputeKernelAdapter`（`caisen/pattern_engine/compute_adapter.py`）：C99 `_accel` 实现位于适配器后，不可用时回退纯 Python 核。

## 核心流程入口

- [市场扫描](../flows/market-scan.md)
- [标的详情分析](../flows/analysis-detail.md)
- [行情刷新](../flows/data-refresh.md)
- [固定样本日线研究与回测](../flows/daily-research-backtest.md)
- [本机发布与启动](../flows/local-release.md)

返回 [系统总览](../overview.md) / [规则总览](../domain/rules-overview.md)。

## 运维与决策

- [环境准备与启动](../operations/setup-and-startup.md)
- [检查与测试门禁](../operations/checks-and-tests.md)
- [本机发布与 live 服务](../operations/release-and-live-service.md)
- [数据口径与验证边界](../operations/data-and-validation.md)
- [常见排障与文档漂移](../operations/troubleshooting.md)
- [ADR 索引与结论摘要](../decisions/adr-index.md)

## 现状与差异

- 设计文档 `docs/superpowers/specs/2026-12-15-architecture-upgrade-design.md` 提到的部分文件名/门禁细节（如新的 `backtesting.py` 替换）仍是演进规划；当前 Backtrader 仍在 `ExecutionAdapter` 后运行。
- 旧兼容模块 `caisen/v16_baseline/` 是冻结引擎副本，不参与当前主引擎导入。
