## Agent skills
### Issue tracker

Issues are tracked as local Markdown files under `.scratch/`. See `docs/agents/issue-tracker.md`.

### Domain docs

Single-context layout. See `docs/agents/domain.md`.

## Problem Solving

- 请用第一性原理分析和解决问题。

## Automated checks

- 能由 lint、测试、类型检查、CI 或其他自动检查判定的要求，写进可执行检查。此处只保留入口。
- 前端图表缩放/边界线渲染约束与测试入口见 [前端图表测试与约束](docs/agents/frontend-chart.md)。
- 测试入口为 `scripts/check_tests.sh`。本机 `127.0.0.1:8301` 由 `state/market-releases/active-service.json` 的独立发布工作树提供服务，不读取开发工作树；市场扫描相关的发布、千标回测验收与服务重启由 [本机发布验收](docs/agents/market-release.md) 统一处理。页面/API 改动要在本地可见，也需通过该发布入口重启服务，并核对 `active-service.json` 的 `commit` 与 `HEAD` 一致。
- 在隔离 git worktree 中启动工作前，先运行 `sh scripts/bootstrap_worktree.sh` 链接本地 `.venv`、`frontend/node_modules` 与 `_accel_native.so`。
