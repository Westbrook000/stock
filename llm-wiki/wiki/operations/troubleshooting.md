---
title: 常见排障与文档漂移
type: operation
updated: 2026-12-24
sources:
  - caisen/api/app.py
  - scripts/serve.py
  - caisen/market_data/snapshot.py
  - caisen/storage/postgres.py
  - README.md
  - docs/executable-verification-audit.md
  - AGENTS.md
---

# 常见排障与文档漂移

## 一句话摘要

快速定位本地工作台常见问题（前端 503、PostgreSQL 连接、快照校验失败、发布不一致）以及当前仓库中已知的文档/代码过时点。

## 常见问题

| 现象 | 可能原因与处理 |
|---|---|
| 访问 `/` 或 `/scan` 返回 503 `Frontend build not found` | 未构建前端；执行 `npm --prefix frontend run build` 生成 `frontend/dist` |
| 服务启动/测试连接数据库失败 | 确认 PostgreSQL 17 已启动、`createdb caisen` 与 `caisen_test` 已建、`alembic upgrade head` 已执行；检查 `CAISEN_DATABASE_URL` / `CAISEN_TEST_DATABASE_URL` |
| 日线研究回测报快照校验失败 | 检查 `CAISEN_RESEARCH_SNAPSHOT` 或默认 `../caisen-backtest-snapshots/caisen-full1000-20261207-v1` 是否完整；`verify_snapshot` 会校验 manifest 与全部文件 SHA-256 |
| 隔离 worktree 缺少 `.venv` / `node_modules` / `_accel_native.so` | 在该 worktree 运行 `sh scripts/bootstrap_worktree.sh` |
| 新增页面/接口后本地 8301 看不到变化 | live 服务由独立发布 worktree 提供；需提交后运行 `scripts/release_market_scan.py` 并核对 `active-service.json` 的 `commit` 等于目标提交 |
| 扫描/回测任务重启后消失或显示 interrupted | 设计如此：启动恢复只把进行中任务标为 interrupted，不自动续跑；刷新任务仅在进程内保存 |
| C 加速结果与参考不一致 | 设置 `CAISEN_DISABLE_ACCEL=1` 对比纯 Python 参考核，并运行 `tests/critical/test_accel_parity.py` |
| 测试被跳过 `slow` | 默认 `check_tests.sh` 排除 `-m "not slow"`；设置 `CAISEN_INCLUDE_SLOW=1` |

## 已知文档/代码漂移（截至当前 main）

- `docs/rule-cards.md` 写规则集版本 `caisen-rules-v6`，而 `caisen/rules/patterns.v2.json` 实际为 `caisen-rules-v7`；`docs/rule-cards.md` 文字还提到旧 ID `w_bottom_spring` / `false_breakout_head_shoulders` 仅保留历史显示。
- `docs/agents/frontend-chart.md`、`docs/agents/market-release.md` 在当前 main 已删除；对应要求仍在 `AGENTS.md`、lint 脚本、测试与 `scripts/release_market_scan.py`。
- `docs/executable-verification-audit.md` 是历史审计（引用已不存在的 `pytest.ini`、`caisen/static/*.js`、`tests/js/*.test.cjs` 等），不能当作当前实现说明。
- `README.md` 写当前 V8 使用 5 个形态（含收敛三角形头部）；后端 `MARKET_SCAN_PATTERN_TYPES` 默认排除 `triangle_top`（4 个），且统一实验禁止扫描 `triangle_top`；详见 [规则总览](../domain/rules-overview.md)。
- `pyproject.toml` 的 ruff/pyright 忽略列表仍保留已不存在的 `caisen/daily_incremental.py` 等条目。
- 旧 `docs/deployment-planning.md` 的 `CAISEN_DB=state/caisen.sqlite3` 为 legacy；默认存储已是 PostgreSQL。
- 历史研究脚本中存在 `caisen-system` 或 `/tmp/...` 固定路径，不代表当前可运行入口。
- `scripts/run_daily_research.py` 以 `root=REPO.parent` 运行；`--live-data` 依赖父目录下存在 `data/`（当前仓库数据在 `data/` 内，父目录不存在时会找不到标的）；默认快照模式不受影响。
- `DailyBacktestPage` 预期 `summary.by_shape`，runner 实际输出 `groups.shape`，两者字段未对齐。
- 发布脚本仍向服务传 legacy `CAISEN_DB`（`state/caisen.sqlite3`），而应用状态库实际由 `CAISEN_DATABASE_URL`（PostgreSQL）决定。

## 测试与出处

- `tests/test_frontend_hosting.py`、`tests/test_storage_postgres.py`、`tests/test_market_scan_release.py`、`tests/test_tooling_gates.py`、`tests/critical/test_rule_catalog.py`。
