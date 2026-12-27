# Wiki 目录

## 总览

- [系统总览](overview.md) — 项目一句话介绍、当前现状速览与导航。

## 领域与规则（domain/）

- [规则总览与现状对照](domain/rules-overview.md) — 书本 10 条规则、引擎 5 族、生产默认 4 形态三层对照表。
- [扫描范围、决策动作与观察信号](domain/scan-and-decision.md) — `synthesize_decision` 动作优先级、交易计划 gates 与 WATCH 2 ATR 规则。
- [目标、止损与退出规则](domain/targets-stops-exits.md) — 各形态目标、8% 止损、ADR 0012 结构退出与回测成交语义。
- [术语与词汇表](domain/terminology.md) — GLOSSARY 核心术语速查、动作/状态映射。

### 书本规则页（caisen-rules-v7）

- [w_bottom（W底涨幅满足计算）](domain/rules/w_bottom.md) — 目录审计项，当前无识别器。
- [spring（破底翻）](domain/rules/spring.md) — 目录 4 触点箱体规则，生产不启用，由 support_spring 替代。
- [bull_flag（下飘旗形上涨中继）](domain/rules/bull_flag.md) — 生产启用；统一旗形、前高解锁目标、动态退出与再入。
- [bear_flag（上飘旗形下跌中继）](domain/rules/bear_flag.md) — 仅旧批量识别，未迁入因果引擎。
- [m_top（M头跌幅满足计算）](domain/rules/m_top.md) — 仅旧批量识别，生产禁用。
- [false_breakout（假突破）](domain/rules/false_breakout.md) — 仅旧批量箱体回收识别。
- [head_shoulders（头肩顶跌幅满足计算）](domain/rules/head_shoulders.md) — 仅旧批量识别，7% 双肩容差。
- [inverse_head_shoulders（头肩底涨幅满足计算）](domain/rules/inverse_head_shoulders.md) — 目录审计项，当前无识别器。
- [triangle_top（收敛三角形头部）](domain/rules/triangle_top.md) — 默认关闭；因果实现双向楔形，向上突破看多，实验 profile 可开启。
- [triangle_bottom（收敛三角形底部）](domain/rules/triangle_bottom.md) — 生产启用 Main Structure；1/2–3/4 窗口与 0.5 ATR 失效、回测无结构退出。

### 引擎形态页

- [pure_neckline_bottom（纯颈线大底）](domain/rules/pure_neckline_bottom.md) — 生产 Main Structure；Max-Touch 颈线、Body-Strict 覆盖、2.5 ATR+floor 退出。
- [support_spring（水平破底翻）](domain/rules/support_spring.md) — 生产启用；水平 Support Floor、固定 +20% 目标、无结构退出订单。

## 架构（architecture/）

- [架构总览](architecture/overview.md) — 模块地图、三条核心接缝与流程入口。

### 后端（architecture/backend/）

- [API 层（caisen/api）](architecture/backend/api.md) — 路由表、Pydantic 契约、runtime 钩子与生命周期。
- [存储层（caisen/storage）](architecture/backend/storage.md) — StorageRepository 缝、PostgreSQL 表、Alembic 迁移。
- [行情数据层（caisen/market_data）](architecture/backend/market-data.md) — 标的/tick、CSV+Parquet、XSHG 周线、AkShare 刷新、快照校验。
- [形态识别引擎（caisen/pattern_engine）](architecture/backend/pattern-engine.md) — DailyRecognitionSession、各 tracker、冻结边界与 C 加速适配。
- [决策与交易计划](architecture/backend/decision-plans.md) — decision、plans、scan_summary 与批量统计。
- [回测与研究（caisen/backtest）](architecture/backend/backtest.md) — ExecutionAdapter、Backtrader 适配、固定样本运行器与报告。
- [后端共享模块与规则目录](architecture/backend/shared-modules.md) — 指标/拐点/Pattern、规则目录校验、实验配置、源身份。

### 前端（architecture/frontend/）

- [前端总览（frontend/）](architecture/frontend/overview.md) — 工具链、路由与三个页面职责。
- [前端组件与图表约束](architecture/frontend/components.md) — 组件、patternChart 几何与 dataZoom/边界加密约束。
- [前端 lib 模块与 API 客户端](architecture/frontend/lib-and-api.md) — 业务 lib 模块、caisenApi 封装与 schema 生成。

### 工具链

- [脚本、测试布局与工具链](architecture/scripts-and-tooling.md) — scripts 分组、tests 布局与 ruff/pyright/pytest 配置。

## 流程（flows/）

- [核心流程总览](flows/overview.md) — 五条主流程入口索引。
- [市场扫描流程](flows/market-scan.md) — POST /scans → 多进程识别/决策 → 落库与分页查询。
- [标的详情分析流程](flows/analysis-detail.md) — GET /analysis → 日/周识别、计划、前端图表渲染。
- [行情刷新流程](flows/data-refresh.md) — 单标的/全量刷新、AkShare 重试、原子写入与缓存重建。
- [固定样本日线研究与回测流程](flows/daily-research-backtest.md) — 快照校验、千账户独立形态交易、报告与 API。
- [本机服务启动与发布流程](flows/local-release.md) — serve、release_market_scan 闸门与 active-service 切换。

## 运维（operations/）

- [运维总览](operations/overview.md) — 运维页面索引与核心要求。
- [环境准备与启动](operations/setup-and-startup.md) — uv/npm/PostgreSQL 初始化、服务与 worktree bootstrap。
- [检查与测试门禁](operations/checks-and-tests.md) — check_tests.sh 步骤、CI、pre-push、测试库与 wiki 独立检查。
- [本机发布与 live 服务](operations/release-and-live-service.md) — 1000 账户验收、切换服务、active-service 核对。
- [数据口径与验证边界](operations/data-and-validation.md) — 刷新限制、周线日历、因果性与冻结快照。
- [常见排障与文档漂移](operations/troubleshooting.md) — 常见问题表与已知文档/代码漂移。

## 决策（decisions/）

- [ADR 索引与结论摘要](decisions/adr-index.md) — docs/adr 13 篇文件的结论与关联测试。

## 规则文件

- `SCHEMA.md` — LLM Wiki 结构、ingest/query/lint 与写作规范（规则文件，非内容页）。
- `log.md` — 只追加操作日志。
