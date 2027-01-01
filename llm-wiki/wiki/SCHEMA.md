# LLM Wiki Schema

本文件定义 `llm-wiki/` 知识库的结构、约定与工作流。仓库根 `AGENTS.md` 只保留硬规则和指针，详细规范以本文件为准。

## 目的（Purpose）

本 wiki 是「蔡森量价结构分析系统」的项目现状知识库，主要给仓库维护者本人阅读，同时供 AI Agent 作为持久上下文使用。它回答：

- 当前系统由哪些模块组成、各自职责和边界是什么；
- 每个形态规则是什么样，当前是否在生产中启用、对应哪段代码、哪些参数、哪些测试；
- 核心数据流与操作流程如何运转；
- 只描述当前代码与测试的实际行为，不做规则来源或旧文档的差异对照。

wiki 是**综合层与总览索引**，不是现有文档的替代品。细节以仓库原文档、源码和测试为准。

## 三层结构

```text
仓库根/
├── AGENTS.md                 # 硬规则 + 指向本文件、文档、来源的指针
├── scripts/check_wiki.py     # 独立结构检查
└── llm-wiki/                 # Obsidian Vault
    ├── raw/                  # 只读原始资料（见 raw/README.md）
    ├── templates/            # 页面模板
    └── wiki/                 # AI 维护的知识库页面（本目录）
        ├── SCHEMA.md         # 本规则文件
        ├── index.md          # 全站目录
        ├── log.md            # 只追加操作日志
        ├── overview.md       # 系统总览
        ├── domain/           # 领域与规则
        ├── architecture/     # 架构与模块
        ├── flows/            # 端到端流程
        ├── operations/       # 环境、检查、发布与排障
        └── decisions/        # ADR 索引摘要
```

- **raw**：只读事实来源。仓库源码、测试、文档本身就是 raw，不复制到 `raw/`；后续外部资料才放进 `raw/`。任何操作都不得修改 raw。
- **wiki**：由 AI 创建和维护的 Markdown 页面，人阅读、AI 写入。
- **schema**：本文件 + 根 `AGENTS.md` 中的硬规则，规定写作和操作约定。

## 更新时机

- **只有用户明确说「更新 wiki」「ingest」「lint wiki」时才修改 `llm-wiki/wiki/`**。普通代码修改、排查、问答不自动改 wiki。
- 回答提问时以只读方式查阅 wiki；如果 wiki 与源码/测试不一致，以当前代码 + 测试为准，并告诉用户需要更新 wiki。

## Ingest 工作流

新增/重写页面时按以下步骤：

1. 明确本次 ingest 的范围（模块、规则或流程），读取对应的源码、测试、文档与 ADR；不改动这些原始来源。
2. 按页面类型选择 `templates/` 中的模板，写入或更新 `llm-wiki/wiki/` 下对应页面。
3. 每个页面填写 frontmatter：`title`、`type`、`updated`（`YYYY-MM-DD`）、`sources`（仓库根相对路径列表，必须真实存在）。
4. 正文中的论断尽量给出处在同一行的出处（行内代码写仓库相对路径，可加符号名，如 `` `caisen/decision.py` ``）；以当前代码 + 测试为事实基准，只写现状，不写与规则来源的差异对照或旧文档漂移评论。
5. 更新 `llm-wiki/wiki/index.md`：把新增页面加入对应分类，每页一行链接 + 一句摘要；修改既有页面后如摘要过时一并更新。
6. 向 `llm-wiki/wiki/log.md` 追加一条记录，格式严格为：
   `## [YYYY-MM-DD] ingest | 批次说明`
   下面写本次涉及页面与更新内容。
7. 运行检查：`.venv/bin/python scripts/check_wiki.py`，修复所有 `[broken-link]`、`[missing-source]`、`[frontmatter]`、`[orphan]`、`[index]`、`[log]` 报错。

## Query 行为

1. 先读 `llm-wiki/wiki/index.md` 找到相关页面，再读页面；不要一上来全仓扫描。
2. 回答时引用所用 wiki 页面（相对链接）和关键出处路径；wiki 没写到的再回源码/文档核对。
3. 信息不确定或 wiki 未覆盖时明确说明，不要编造。
4. 好的综合回答可以由用户要求后回填为新页面，并走 ingest 流程。

## Lint 行为

用户说「lint wiki」时只读检查并报告（除非同时要求修复）：

- 页面间矛盾、被新代码/新来源推翻的过时说法；
- 没有其他内容页入链的孤立页；
- 提到但缺少独立页的重要概念/模块/规则；
- 断链、缺失引用、frontmatter 不完整、`index.md` 漏收、`log.md` 格式问题；
- 先运行 `scripts/check_wiki.py` 获取结构问题，再做语义检查。

## 页面格式规则

- 语言：中文为主；代码符号、规则 ID、术语保留英文，术语沿用 `GLOSSARY.md` 的标准词。
- 链接：wiki 页面之间使用标准相对 Markdown 链接（如 `[规则总览](domain/rules-overview.md)`）；引用源码/文档路径用行内代码，不写成 Obsidian `[[wikilink]]`。
- frontmatter 字段：

```yaml
---
title: 页面标题
type: overview | domain | rule | module | flow | operation | decision | source
updated: 2026-12-31
sources:
  - caisen/decision.py
  - docs/rule-cards.md
---
```

- 每页顶部先给一句话结论/摘要，再展开细节。
- 不搬运现有文档的大段内容；需要细节时链接到 `docs/` 等原文并给出路径。
- 不手抄易变的运行时状态（当前服务 commit、任务进度、扫描结果数量等）；只写「去哪里看 / 怎么查」及命令或文件路径。
- 规则页固定结构：目录元数据（如适用）→ 当前系统实现（是否生产启用、位置、参数）→ 决策/目标/退出 → 测试与出处；只描述现状。
- `index.md` 不要求 frontmatter；`log.md` 只追加；`SCHEMA.md` 是规则文件，不属于内容页。

## 修改边界

- ingest/lint 过程中不得修改 `caisen/`、`frontend/`、`tests/`、`docs/`、`README.md`、`GLOSSARY.md` 等原始来源。
- 文档与代码/测试不一致时以当前代码 + 测试为准，只写现状，不写与规则来源/旧文档的差异对照；不自动创建 `.scratch/` issue，不自动修代码或文档。
- 检查脚本：`.venv/bin/python scripts/check_wiki.py`（独立脚本，不接入 `scripts/check_tests.sh`）。
