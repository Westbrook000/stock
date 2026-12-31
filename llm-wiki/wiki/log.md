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
