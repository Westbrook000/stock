## Agent skills
### Issue tracker

Issues are tracked as local Markdown files under `.scratch/`. See `docs/agents/issue-tracker.md`.

### Domain docs

Single-context layout. See `docs/agents/domain.md`.

## Problem Solving

- 请用第一性原理分析和解决问题。

## Automated checks

- 能由 lint、测试、类型检查、CI 或其他自动检查判定的要求，写进可执行检查。此处只保留入口。
- 测试入口为 `scripts/check_tests.sh`。市场扫描相关的发布、千标回测验收与服务重启由 [本机发布验收](docs/agents/market-release.md) 统一处理。
