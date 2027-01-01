## Agent skills
### Issue tracker

Issues are tracked as local Markdown files under `.scratch/`. See `docs/agents/issue-tracker.md`.

### Domain docs

Single-context layout. See `docs/agents/domain.md`.

## Problem Solving

- 请用第一性原理分析和解决问题。

## LLM Wiki

- 项目知识库在 `llm-wiki/wiki/`，详细规则见 `llm-wiki/wiki/SCHEMA.md`，目录见 `llm-wiki/wiki/index.md`。
- 回答项目问题前可先读 `index.md`；只在明确说「更新 wiki / ingest / lint wiki」时才修改 `llm-wiki/wiki/`，其余操作只读。
- 事实以当前代码 + 测试为准，只描述当前实现（不做书本/旧文档差异对照），不改原始来源、不自动建 issue。
- 检查：`.venv/bin/python scripts/check_wiki.py`（独立脚本，不接入 `scripts/check_tests.sh`）。

## Automated checks

- 能由 lint、测试、类型检查、CI 或其他自动检查判定的要求，写进可执行检查。此处只保留入口。
- 测试入口为 `scripts/check_tests.sh`。
- 页面/API 改动要让本地可见：提交完成后串行运行 `.venv/bin/python scripts/release_market_scan.py --ref HEAD --snapshot-root <冻结快照目录> --workers 8` 完成千标验收并重启服务；本机 `127.0.0.1:8301` 由 `state/market-releases/active-service.json` 的独立发布工作树提供服务，不读取开发工作树；结束前核对 `active-service.json` 的 `commit` 与目标提交一致，若尚未发布必须告知用户本地服务仍是旧版本。
- 在隔离 git worktree 中启动工作前，先运行 `sh scripts/bootstrap_worktree.sh` 链接本地 `.venv`、`frontend/node_modules` 与 `_accel_native.so`。
