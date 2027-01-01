# Wiki 目录

## 总览

- [系统总览](overview.md) — 项目定位、当前现状速览（含提醒池/质量筛选/流水线）与导航。

## 领域与规则（domain/）

- [规则总览与当前实现](domain/rules-overview.md) — 规则目录 10 条条目、因果引擎 5 个形态族、默认生产扫描 4 形态的当前映射。
- [扫描范围、决策动作与观察信号](domain/scan-and-decision.md) — 动作优先级、交易计划 gates、WATCH 2 ATR、质量指标/Curated Preset、Action-Shape Linkage、小样本与删除。
- [颈线提醒池与飞书推送](domain/neckline-alerts.md) — Intraday Alert Pool 双模式、不可变快照、托管池生命周期、飞书卡片/回调、统一监控池、前端 `/alert-pool`。
- [目标、止损与退出规则](domain/targets-stops-exits.md) — 各形态目标、8% 止损、ADR 0012 结构退出与回测成交语义。
- [术语与词汇表](domain/terminology.md) — GLOSSARY 核心术语速查（含提醒池/质量筛选/小样本术语）与动作/状态映射。

### 规则目录条目（caisen-rules-v7）

- [w_bottom（W底涨幅满足计算）](domain/rules/w_bottom.md) — 规则目录条目；无活动识别器。
- [spring（破底翻）](domain/rules/spring.md) — 规则目录条目；仅旧批量箱体 reclaim，生产使用 support_spring。
- [bull_flag（下飘旗形上涨中继）](domain/rules/bull_flag.md) — 生产启用；统一旗形、前高解锁目标、动态退出与再买限制。
- [bear_flag（上飘旗形下跌中继）](domain/rules/bear_flag.md) — 仅旧批量识别，不参与生产决策。
- [m_top（M头跌幅满足计算）](domain/rules/m_top.md) — 仅旧批量识别，不参与生产决策。
- [false_breakout（假突破）](domain/rules/false_breakout.md) — 仅旧批量箱体回收识别。
- [head_shoulders（头肩顶跌幅满足计算）](domain/rules/head_shoulders.md) — 仅旧批量识别，7% 双肩容差。
- [inverse_head_shoulders（头肩底涨幅满足计算）](domain/rules/inverse_head_shoulders.md) — 规则目录条目；无活动识别器。
- [triangle_top（收敛三角形头部）](domain/rules/triangle_top.md) — 默认关闭；因果实现双向楔形，向上突破看多，实验 profile 可开启。
- [triangle_bottom（收敛三角形底部）](domain/rules/triangle_bottom.md) — 生产启用 Main Structure；1/2–3/4 窗口与 0.5 ATR 失效、回测无结构退出。

### 生产引擎形态

- [pure_neckline_bottom（纯颈线大底）](domain/rules/pure_neckline_bottom.md) — 生产 Main Structure；Max-Touch 颈线、Body-Strict 覆盖、market profile `min_departure_atr=1.5` / `min_gap_span_ratio=0.10`、2.5 ATR+floor 退出。
- [support_spring（水平破底翻）](domain/rules/support_spring.md) — 生产启用；水平 Support Floor、固定 +20% 目标、无结构退出订单。

## 架构（architecture/）

- [架构总览](architecture/overview.md) — 模块地图、三条核心接缝、services 与 CLI、流程入口。

### 后端（architecture/backend/）

- [API 层（caisen/api）](architecture/backend/api.md) — 路由表（含 neckline-alerts / 扫描删除 / mobile-hooks）、契约、runtime 钩子与生命周期。
- [存储层（caisen/storage）](architecture/backend/storage.md) — StorageRepository 缝、PostgreSQL 15 表（迁移 0001+0002）、质量筛选与服务仓储方法。
- [行情数据层（caisen/market_data）](architecture/backend/market-data.md) — 标的/tick、简称缓存、CSV+Parquet、XSHG 周线、并发 AkShare 刷新、快照校验。
- [形态识别引擎（caisen/pattern_engine）](architecture/backend/pattern-engine.md) — DailyRecognitionSession、各 tracker、冻结边界、C 加速新参数同步。
- [决策与交易计划](architecture/backend/decision-plans.md) — decision、plans、scan_summary/质量指标与批量统计。
- [回测与研究（caisen/backtest）](architecture/backend/backtest.md) — ExecutionAdapter、Backtrader 适配、固定样本运行器与报告。
- [后端共享模块与规则目录](architecture/backend/shared-modules.md) — 指标/拐点/Pattern、规则目录校验、实验配置、源身份、CLI 入口。

### 前端（architecture/frontend/）

- [前端总览（frontend/）](architecture/frontend/overview.md) — 工具链、四个路由页面（含 `/alert-pool`）与页面职责。
- [前端组件与图表约束](architecture/frontend/components.md) — 组件清单（含 NecklineAlertPanel/质量筛选/对比抽屉）、patternChart 与 dataZoom/边界加密约束。
- [前端 lib 模块与 API 客户端](architecture/frontend/lib-and-api.md) — 业务 lib、提醒池手写 API、caisenApi 封装与 schema 生成。

### 工具链

- [脚本、测试布局与工具链](architecture/scripts-and-tooling.md) — scripts、`caisen/cli.py`、87 个 Python 测试与前端测试、ruff/pyright/pytest 配置。

## 流程（flows/）

- [核心流程总览](flows/overview.md) — 六条主流程入口索引。
- [市场扫描流程](flows/market-scan.md) — POST /scans → 多进程识别/决策 → 结果与颈线快照落库、质量筛选/分页查询/删除。
- [标的详情分析流程](flows/analysis-detail.md) — GET /analysis → 日/周识别、计划、前端图表与提醒池纳入。
- [行情刷新流程](flows/data-refresh.md) — 单标的/全量并发刷新、AkShare 重试、基准串行写、原子写入与缓存重建。
- [固定样本日线研究与回测流程](flows/daily-research-backtest.md) — 快照校验、千账户独立形态交易、报告与 API。
- [收盘流水线与提醒发布流程](flows/close-pipeline-and-alerts.md) — CLI pipeline close、交易日/单飞锁、刷新/扫描、清理与飞书发布、回调与前端控制台。
- [本机服务启动与发布流程](flows/local-release.md) — serve、release_market_scan 闸门、回测复用与 active-service 切换。

## 运维（operations/）

- [运维总览](operations/overview.md) — 运维页面索引。
- [环境准备与启动](operations/setup-and-startup.md) — uv/npm/PostgreSQL 初始化、环境变量（含飞书）、服务、CLI 与 worktree bootstrap。
- [检查与测试门禁](operations/checks-and-tests.md) — check_tests.sh 步骤、CI、pre-push、15 表测试库与 wiki 独立检查。
- [本机发布与 live 服务](operations/release-and-live-service.md) — 1000 账户验收、回测复用、切换服务、active-service 核对。
- [数据口径与验证边界](operations/data-and-validation.md) — 刷新限制、并发刷新、周线日历、因果性与冻结快照。
- [常见排障](operations/troubleshooting.md) — 常见问题与处理方式（含提醒池/飞书/流水线）。

## 决策（decisions/）

- [ADR 索引与结论摘要](decisions/adr-index.md) — docs/adr 15 篇文件的结论与关联测试。

## 规则文件

- `SCHEMA.md` — LLM Wiki 结构、ingest/query/lint 与写作规范（规则文件，非内容页）。
- `log.md` — 只追加操作日志。
