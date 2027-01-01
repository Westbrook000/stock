# Wiki 操作日志

## [2026-12-24] ingest | 初始建库：全仓规则、架构、流程、运维与 ADR

- 创建 `llm-wiki/` Vault 结构（`raw/`、`templates/`、`wiki/`）与 `SCHEMA.md`，在根 `AGENTS.md` 增加 LLM Wiki 硬规则与指针。
- 首批 ingest 覆盖：规则总览、10 条书本规则页、2 个生产专属形态页、决策/目标止损/术语；后端 API/存储/行情/识别/决策/回测/共享模块；前端总览/组件/lib；5 条核心流程；5 个运维页；ADR 索引。
- 来源：源码、测试、`README.md`、`GLOSSARY.md`、`docs/` 与 `docs/adr/`。
- 发现的差异已写入各页「现状与差异」并汇总给用户（规则版本号、生产形态数量、triangle_top 语义、ADR 状态滞后、发布脚本 legacy CAISEN_DB、前端 by_shape 字段等）。
- 新增独立检查 `scripts/check_wiki.py`（不接入 `scripts/check_tests.sh`）。

## [2026-12-31] ingest | pure_neckline_bottom 独立触点分组规则更新

- 更新 [pure_neckline_bottom.md](domain/rules/pure_neckline_bottom.md)：记录生产 `unified_bull_flag_market` 新增的 `pure_neckline_min_departure_atr=1.5` 与 `pure_neckline_min_gap_span_ratio=0.10`（`eff_gap = max(min_gap, int(0.10 * span_bars))`），以及 `caisen/_accel.c` 中 `discover_max_touch_sets` 与 `discover_and_solve_cached` 两处分组循环的 C99/Python 同步要求。
- 实证依据：1,000 标的冻结快照（`caisen-full1000-20261207-v1`）基线 11,132 笔交易归因与消融（`F_dep_1.5atr` PF 1.378 → 1.391、`+106.14 R`；`B_rel_gap_10pct` 清除 `600790` 退化形态、PF 1.378 → 1.383、`+175.51 R`）。

## [2026-12-31] ingest | 按当前代码全量更新：质量筛选、颈线提醒池、收盘流水线与纯颈线参数

- 按当前分支代码全量刷新 wiki，只描述当前实现；移除各页「现状与差异」及与规则来源/旧文档的差异对照。
- 新增 [颈线提醒池与飞书推送](domain/neckline-alerts.md)、[收盘流水线与提醒发布](flows/close-pipeline-and-alerts.md)；更新规则总览与全部规则页、决策/扫描页（质量筛选、Action-Shape Linkage、Curated Quality Preset、小样本隐藏与删除）、术语页。
- 更新后端：API 新路由（neckline-alerts、mobile-hooks/feishu、扫描删除、refresh workers）、存储迁移 `0002_neckline_alert_pool` 与 15 张业务表、行情并发刷新与简称同步、`caisen/cli.py`、识别引擎 pure neckline 新参数（`min_departure_atr=1.5`、`min_gap_span_ratio=0.10`，C99/Python 同步）、services（提醒池/收盘流水线/缩略图）。
- 更新前端：`/alert-pool` 页面与导航、`NecklineAlertPanel`、质量筛选组件、详情页纳入提醒池与对比抽屉、lib/API 客户端。
- 更新运维/流程/ADR 索引：新环境变量（飞书等）、CLI 入口、发布闸门回测复用及参数、ADR `0012-scan-quality-filters-and-action-pattern-linkage` 与 `0013-intraday-alert-pool-and-stock-monitor-integration`。
- 更新 `SCHEMA.md` 与根 `AGENTS.md`：只记录当前代码+测试事实，不做差异对照。
