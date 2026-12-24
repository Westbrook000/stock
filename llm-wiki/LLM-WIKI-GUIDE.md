# LLM Wiki 构建指南

> 依据视频《Karpathy's LLM Wiki - Full Beginner Setup Guide》（Teacher's Tech，15:05）的章节结构与公开摘要，以及 Karpathy 原始 gist 整理。可用于把同一套方法交给任意 AI Coding Agent，在新仓库或新主题中从零搭一个 LLM Wiki。
>
> 来源：
> - 视频：https://www.youtube.com/watch?v=iXd0t60YmMw
> - Karpathy 原始 gist：https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f
> - 说明：YouTube 字幕抓取受限，细节结合视频章节、公开文章摘要与 gist 原文核对；不是逐字稿。

---

## 1. 核心思想

传统 RAG（ChatGPT 上传文件、NotebookLM 等）：每次提问都从原始文档重新检索片段、临时拼答案；知识不积累，跨多份资料的综述题每次重做。

LLM Wiki：让 AI 读一次资料，增量编写并维护一个**持久、互链的 Markdown 知识库**。新资料进来时，AI 提取要点、更新既有页面、创建新概念页、补交叉引用、标注矛盾。知识“编译一次、持续更新”。

分工：

- **人**：收集/筛选资料、提问、判断重点、决定方向。
- **AI**：读资料、总结、归类、互链、记账、维护索引与日志、定期 lint。

一句话比喻（视频里 Karpathy 的说法）：Obsidian 是 IDE，LLM 是程序员，wiki 是代码库。

---

## 2. 三层架构（必须理解）

| 层 | 目录/文件 | 谁拥有 | 规则 |
|---|---|---|---|
| Raw sources | `raw/` | 人 | 原始资料，只读；AI 读取但绝不修改，是事实来源 |
| The wiki | `wiki/` | AI | AI 生成与维护的 Markdown 页面：摘要、概念页、实体页、对比、综合 |
| The schema | `CLAUDE.md` / `AGENTS.md` 等 | 人与 AI 共同演化 | 告诉 AI 如何组织 wiki、如何 ingest/查询/lint、页面格式与引用规范 |

可选第四层：索引与日志（通常放在 `wiki/` 内）：

- `wiki/index.md`：内容目录，按类别列出每页链接 + 一句话摘要；每次 ingest 更新。AI 回答问题时先读它定位页面。
- `wiki/log.md`：只追加的时间线，记录每次 ingest/query/lint；统一前缀便于检索，例如 `## [YYYY-MM-DD] ingest | 标题`。

---

## 3. 视频步骤拆解（含时间点）

### Step 0：理解 RAG 的问题与 LLM Wiki 的解法（0:00–3:54）

- RAG 无记忆、不积累；跨文档问题每次重做。
- LLM Wiki 让 AI 读一次即建立结构化互链页面；新资料到来时整合进已有页面并标矛盾。
- 三层架构：raw（只读原文）/ wiki（AI 维护的 Markdown）/ schema（规则文件）。

**完成标准**：能用自己的话说清“为什么不是每次检索原文，而是编译成持久 wiki”。

### Step 1：准备工具（3:54–4:59）

- **Obsidian**（免费，可选其图谱视图；wiki 本质只是 Markdown 文件夹，也可用任何编辑器）。
- **AI Coding Agent**：能读写本地文件的工具，视频用 Claude Code，也可 OpenAI Codex、Cursor、OpenCode 等。
- 注意：Obsidian 只是查看器，真正干活的是 Agent。

**完成标准**：Obsidian 与一个能在 Vault 目录读写的 Agent 可用。

### Step 2：建立文件夹结构（4:59–5:48）

在 Vault/仓库内创建：

```text
<vault>/
├── raw/         # 原始参考资料（只读）
├── wiki/        # AI 生成和维护的页面
└── templates/   # 可选：手动创建固定格式笔记时使用
```

配套在 `wiki/` 中建 `index.md` 与 `log.md`（gist 约定的两个特殊文件）。

**完成标准**：三个目录存在；`raw/`、`wiki/` 的用途明确；若是代码仓库，明确哪些现有目录充当 raw（见第 5 节）。

### Step 3：创建规则文件 Schema（5:48–8:03）

视频：在 Vault/仓库根目录创建 `CLAUDE.md`（Claude Code 会自动读取；其他工具用 `AGENTS.md` 或等价规则文件）。模板包含 5 个核心部分：

1. **Purpose（目的）**：一句话说明知识库主题（通常在模板只需改这一行）。
2. **Folder structure（目录结构）**：`raw/` 与 `wiki/` 的位置与用途。
3. **Ingest workflow（导入工作流）**：加入新资料后 AI 的标准动作——读取、提取关键概念、创建/更新页面、更新 `index.md`、追加 `log.md`；可要求逐个 ingest 并与人确认要点。
4. **Page formatting rules（页面格式规则）**：每页顶部摘要；每个论断注明来源；相关概念页面互链；统一术语；可加 YAML frontmatter。
5. **Question answering behavior（问答行为）**：先查 wiki（先读 `index.md`），引用来源页面；信息不确定要明说；好的回答回填成新页面。

建议补充（gist 与实战扩展）：
6. **Lint 行为**：定期健康检查（矛盾、过时说法、孤立页、缺失页面、断链、缺失交叉引用）。
7. **更新时机/边界**：哪些操作允许修改 wiki；raw 永不修改；与现有文档的权威关系；冲突时以谁为准。

schema 是让 LLM 成为“有纪律的 wiki 维护者”而不是通用聊天机器人的关键配置（gist 原文称其为 key configuration file）。

**完成标准**：Agent 在新会话中无需额外解释就能按规则执行 ingest/query/lint；发一份可复制的 schema 模板见第 4 节。

### Step 4：放入第一份原始资料（8:03–8:12）

- 用 **Obsidian Web Clipper** 浏览器插件把网页剪成 Markdown；也可手动放入 PDF、TXT、Markdown、笔记等。
- 图片可选：Obsidian 设置附件目录为 `raw/assets/`，剪藏后下载图片到本地，便于 Agent 直接引用（视模型能力分步读图文）。
- 文件放进 `raw/`；Agent（如 Claude Code）通常原生可读 PDF/Markdown/文本。

**完成标准**：`raw/` 中有一份可读的原始资料，且未被 AI 修改。

### Step 5：触发第一次 Ingest（8:12–10:23）

在 Vault/仓库目录启动 Agent（确保工作目录是 Vault），发出类似指令：

> 我刚在 `raw/` 放了一份新资料，请阅读并更新 wiki。

Agent 应执行：
- 读取原文；
- 提取关键概念/实体/主题；
- 写摘要页（`wiki/` 下，按 schema 分类）；
- 创建概念页/实体页；
- 更新 `wiki/index.md`；
- 追加 `wiki/log.md`。

一个来源可能触及 10–15 个页面。建议一次一份、人跟着看重点；也可批量。

**完成标准**：`wiki/` 出现摘要页与相关页面、互链成立、`index.md` 与 `log.md` 已更新、raw 未改动。

### Step 6：查看 wiki 与图谱（10:23–10:42）

在 Obsidian 打开页面、点链接、查看 Graph View：哪些是枢纽页、哪些孤立。也可不做图谱，只读 Markdown。

**完成标准**：能从 `index.md` 进入所有页面，链接可跳转。

### Step 7：加入第二份资料并观察更新（10:42–11:31）

再放一份来源（例如同一主题的另一篇文章）并 ingest。重点观察 Agent 是否：
- **更新已有页面**（补充/修正），而不只是新增孤立页面；
- 建立新页面并与旧页面互链；
- 记录矛盾或更新结论；
- 更新 `index.md`/`log.md`。

**完成标准**：第二份资料后，既有页面内容或链接被增量更新，图谱节点/边增加。

### Step 8：跨来源提问与回填（11:31–12:10）

问需要综合多份资料的问题，例如视频中的例：既想离美食近又想靠近主要寺庙，应住哪个街区？Agent 应：
- 先读 `index.md` 找相关页，再读页面综合回答；
- 引用所用 wiki 页面（而非临时搜原文）；
- 不确定处说明。

**重要**：好的综合回答可以回填成新页面（对比表、分析、新连接），让探索也复利增长，不丢在聊天记录里。

**完成标准**：回答带页面引用；需要时把回答沉淀为新 wiki 页面并走 index/log 更新。

### Step 9：定期 Lint（12:10–13:00）

让 Agent 做“健康检查”（lint the wiki），检查：
- 页面间矛盾；
- 被新来源推翻的过时说法；
- 无入链的孤立页（orphan）；
- 被提到但缺少独立页面的重要概念；
- 缺失交叉引用、断链；
- 数据缺口/可继续研究的新问题/新资料建议。

可让 Agent 给出报告并修复问题。早期 AI 可能分类错误或链接错误，lint 很重要。

**完成标准**：产生 lint 报告；结构问题（断链、孤立、索引漏收）清零；语义问题记录并处理。

### Step 10：规模变大后的可选增强（gist Tips）

- **搜索工具**：来源约 100 份/数百页时 `index.md` 足够；更大规模可用 `qmd`（本地 Markdown 混合 BM25/向量搜索与重排，有 CLI 与 MCP）或自写简单搜索脚本。
- **Obsidian 图谱**：看结构、枢纽与孤页。
- **Marp**：把 wiki 内容生成幻灯片。
- **Dataview**：对页面 YAML frontmatter 做动态查询与表格。
- **Git**：整个 wiki 是 Markdown git 仓库，天然版本历史/分支/协作。
- **图片本地化**：Web Clipper + 附件目录 + 下载快捷键（可选）。

---

## 4. 可直接复制的 Schema 模板

把 `<主题>` 换成你的目标，保存为 `CLAUDE.md`（Claude Code）或 `AGENTS.md`（其它 Agent）：

```markdown
# LLM Wiki Schema

## Purpose
本 wiki 是关于 <主题> 的持久知识库。事实来源只来自 raw/ 与仓库原始资料；
wiki 由 AI 维护，用于回答问题与沉淀综合结论。

## 目录结构
- raw/：原始资料，只读。AI 不得修改、移动或删除 raw/ 中的文件。
- wiki/：AI 编写的 Markdown 页面（摘要、概念页、实体页、对比、综合、问答回填）。
  - wiki/index.md：全站目录，按类别列出「链接 + 一句话摘要」，每次 ingest 必更新。
  - wiki/log.md：只追加日志；条目格式 `## [YYYY-MM-DD] ingest|query|lint | 标题`。
- templates/：可选模板。

## Ingest 工作流
当用户说「ingest」「更新 wiki」或放入新 raw 资料并要求处理时：
1. 读 raw/ 中的新资料；不改 raw。
2. 提炼关键概念、实体、结论。
3. 按模板写摘要/概念/实体页到 wiki/；每页顶部写摘要。
4. 每个论断标注来源（raw 文件路径/链接/页码）。
5. 更新已有相关页面，补双向链接；发现矛盾在页面「矛盾/差异」写明。
6. 更新 wiki/index.md。
7. 向 wiki/log.md 追加 `## [YYYY-MM-DD] ingest | 标题`。
默认一次 ingest 一份资料，先向我汇报要点与拟改页面；除非我说批量。

## 页面格式规则
- 语言：<中文/英文>；术语统一，可放 wiki/glossary 或术语页。
- 每页 frontmatter 可选：title、type、updated、sources。
- wiki 内页面使用标准相对 Markdown 链接（如 `[概念](../concepts/x.md)`）；
  引用 raw 出处写路径/链接。
- 不复制整篇 raw；写综合与导航。
- 不手抄会变的运行时数字，只写查询入口。

## 问答行为
- 先读 wiki/index.md 找相关页面，再读页面回答。
- 引用所使用的 wiki 页面与出处；不确定或 wiki 未覆盖时明说。
- 好的综合回答经用户要求后回填为新 wiki 页面（走 ingest 流程）。

## Lint
当用户说「lint wiki」时检查：页面矛盾、过时结论、孤立页（无入链）、
提到但缺页的概念、缺失交叉引用、断链。先出报告；用户要求时修复并记录日志。

## 修改边界
- 只在明确要求 ingest/更新 wiki/lint 时修改 wiki/。
- 永不修改 raw/；不顺手改代码/业务文档（若在代码仓库）。

## 日志格式
## [YYYY-MM-DD] ingest | 资料标题
## [YYYY-MM-DD] query | 问题摘要
## [YYYY-MM-DD] lint | 检查摘要
```

---

## 5. 给其他 Agent 的开场指令（复制即用）

**从零初始化（在目标仓库/Vault 根目录）：**

> 请按 LLM Wiki 方法初始化知识库：创建 `raw/`、`wiki/`、`wiki/index.md`、`wiki/log.md`；根据下面的 schema 在根目录创建/更新 `AGENTS.md`（或 `CLAUDE.md`）。先读仓库现有文档与结构再写 schema 中的 Purpose 与目录约定。初始化后告诉我下一步如何放入第一份 raw 资料。
> [粘贴第 4 节模板]

**Ingest：**

> 我在 `raw/` 加入了新资料 `<路径/标题>`。请按 schema 的 Ingest 工作流处理：先给出要点与拟创建/更新的页面清单，再写入 wiki、更新 index 与 log，并列出改动文件。

**Query：**

> 一个需要综合多页的问题：`<问题>`。请先读 `wiki/index.md`，再查阅相关页面作答；引用具体 wiki 页面与来源，明确不确定处。

**Lint：**

> 请对 wiki 做一次 lint：检查矛盾、过时说法、孤立页、缺页概念、缺失交叉引用与断链，输出问题清单（带文件路径）；确认后修复并追加 `log.md`。

**定期维护：**

> 请读取 `wiki/log.md` 最近记录与 `wiki/index.md`，检查是否有未更新索引的新页面、断链、应合并的重复页或需要独立页面的概念，给出报告。

---

## 6. 代码仓库的适配要点（可选）

LLM Wiki 最初面向资料/文章，但同样适用于代码仓库：

- **raw 不必复制**：仓库源码、测试、`docs/`、`README`、`GLOSSARY`、`docs/adr/` 本身就是只读 raw；`raw/` 只放后续外部资料与说明，不复制源码（避免双份真相）。
- **wiki 是综合层不是替代品**：现有 `docs/`/ADR 保留权威，wiki 写跨模块总览、现状对照、流程与差异；细节链接原路径。
- **schema 放哪**：若仓库已有根 `AGENTS.md`，可在其中加简短硬规则并指向独立 `llm-wiki/wiki/SCHEMA.md`，或直接把完整 schema 写进 `AGENTS.md`；避免同时维护两份权威。
- **规则/实现现状页**：对“某个规则/配置现在是什么样”这类问题，以当前代码 + 测试为事实基准，并在页面「现状与差异」记录文档与代码不一致。
- **出处**：页面 frontmatter 用 `sources` 列仓库相对路径；正文引用写行内代码路径（如 `caisen/rules/catalog.py`）；wiki 内链用相对 Markdown 链接。
- **独立检查**：可加一个小脚本检查 frontmatter 必填、内部断链、sources 路径存在、孤立页、index 收录与 log 格式；按仓库节奏决定是否接入主测试门禁。
- **更新时机**：明确约定“仅在用户要求「更新 wiki / ingest / lint wiki」时修改”，普通代码改动不自动改 wiki，避免漂移和噪声。
- **目录示例**：

```text
llm-wiki/                  # 可作 Obsidian Vault
├── raw/README.md
├── templates/
└── wiki/
    ├── SCHEMA.md          # 若不在根 AGENTS.md
    ├── index.md
    ├── log.md
    ├── overview.md
    ├── domain/            # 规则/概念
    ├── architecture/      # 模块
    ├── flows/             # 端到端流程
    ├── operations/        # 环境/测试/发布/排障
    └── decisions/         # ADR 索引摘要
```

本仓库已按此模式落地（见同级 `llm-wiki/wiki/`）。

---

## 7. 限制与注意事项（视频结尾 13:00–15:05）

- **规模**：适合个人尺度（约 100 份资料/数百页）；上万页需要更健壮检索/基础设施。
- **来源质量**：garbage in, garbage out；策展仍重要。
- **必须有 Agent**：Obsidian 只负责展示，不负责生成与维护。
- **AI 会犯错**：可能分类错、乱链、过时；lint 与早期人工抽查关键。
- **不要让 schema 膨胀**：规则应精简可执行；流程细节放模板，导航放 index，日志只追加。
- **避免双份真相**：同一事实只放一个权威位置；wiki 做综合与导航，原文/源码/ADR 保持权威。

---

## 8. 验收清单

- [ ] `raw/`、`wiki/`（含 `index.md`、`log.md`）与 schema 文件就位。
- [ ] schema 覆盖：目的、目录、ingest 流程、页面格式、问答行为、lint、修改边界。
- [ ] 第一份 raw 经 ingest 生成摘要页/概念页，index 与 log 已更新，raw 未被改。
- [ ] 第二份来源能触发既有页面更新与互链，不是只增孤立页。
- [ ] 跨来源提问能引用 wiki 页面；答案可按需回填成页面。
- [ ] 执行一次 lint，结构问题清零并记录日志。
- [ ] 确认 git/备份与“何时允许修改 wiki”的约定。
