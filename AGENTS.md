## Agent skills
### Issue tracker

Issues are tracked as local Markdown files under `.scratch/`. See `docs/agents/issue-tracker.md`.

### Domain docs

Single-context layout. See `docs/agents/domain.md`.

## Problem Solving

- 请用第一性原理分析和解决问题。

## Automated checks

- 能由 lint、测试、类型检查、CI 或其他自动检查判定的要求，写进可执行检查。此处只保留入口。
- 测试入口为 `scripts/check_tests.sh`。
- 页面/API 改动要让本地可见，按 [本机发布验收](docs/agents/market-release.md) 发布并核对 `active-service.json`。
- 在隔离 git worktree 中启动工作前，先运行 `sh scripts/bootstrap_worktree.sh` 链接本地 `.venv`、`frontend/node_modules` 与 `_accel_native.so`。
