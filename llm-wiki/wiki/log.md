# Wiki 操作日志

## [2026-12-24] ingest | 初始建库：全仓规则、架构、流程、运维与 ADR

- 创建 `llm-wiki/` Vault 结构（`raw/`、`templates/`、`wiki/`）与 `SCHEMA.md`，在根 `AGENTS.md` 增加 LLM Wiki 硬规则与指针。
- 首批 ingest 覆盖：规则总览、10 条书本规则页、2 个生产专属形态页、决策/目标止损/术语；后端 API/存储/行情/识别/决策/回测/共享模块；前端总览/组件/lib；5 条核心流程；5 个运维页；ADR 索引。
- 来源：源码、测试、`README.md`、`GLOSSARY.md`、`docs/` 与 `docs/adr/`。
- 发现的差异已写入各页「现状与差异」并汇总给用户（规则版本号、生产形态数量、triangle_top 语义、ADR 状态滞后、发布脚本 legacy CAISEN_DB、前端 by_shape 字段等）。
- 新增独立检查 `scripts/check_wiki.py`（不接入 `scripts/check_tests.sh`）。
