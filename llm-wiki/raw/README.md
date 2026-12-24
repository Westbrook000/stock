# raw — 只读原始资料

本目录对应 LLM Wiki 的 **raw sources** 层，只作为事实来源，AI 在 ingest 过程中**不得修改**这里的资料。

## 当前 raw 来源

本仓库是代码仓库，主要原始来源已经在仓库其他位置，**不复制进本目录**：

- 源码：`caisen/`、`frontend/src/`、`scripts/`
- 测试：`tests/`、`frontend/src/**/__tests__/`
- 文档与规则：`README.md`、`GLOSSARY.md`、`docs/`、`caisen/rules/patterns.v2.json`
- 版本历史：git 提交记录与 `docs/adr/`

这些路径由 `llm-wiki/wiki/` 页面的 `sources` 字段和正文出处直接引用。

## 后续外部资料

新增的外部资料（文章、摘录、研究笔记等）放在本目录下，按用途建子目录（如 `raw/articles/`、`raw/notes/`）。注意：

- 不要把受版权保护的原书 PDF 或整本提取文本放进 `raw/`（它们已被 `.gitignore` 排除）。
- 参考资料只放必要摘录，并记录来源链接或出处。
