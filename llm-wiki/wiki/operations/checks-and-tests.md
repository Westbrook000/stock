---
title: 检查与测试门禁
type: operation
updated: 2026-12-31
sources:
  - scripts/check_tests.sh
  - .github/workflows/tests.yml
  - .githooks/pre-push
  - pyproject.toml
  - scripts/check_wiki.py
  - scripts/check_frontend_chart_lint.mjs
---

# 检查与测试门禁

## 一句话摘要

统一本地/CI 入口为 `scripts/check_tests.sh`，串行执行 uv lock 校验、ruff、pyright、pytest（含 PostgreSQL 集成测试）与前端 lint/typecheck/vitest/build；pre-push 额外运行 `tests/critical` 与发布闸门。

## 统一门禁

```sh
CAISEN_REQUIRE_TOOLCHAIN=1 scripts/check_tests.sh
```

脚本步骤（按顺序，`set -eu`）：

1. `uv lock --check`（无 `uv` 时：`CAISEN_REQUIRE_TOOLCHAIN=1` 则失败，否则警告跳过）。
2. `ruff check caisen tests`（缺失同理）。
3. `pyright --pythonpath <python>`（缺失同理）。
4. `pytest`：
   - 默认：`.venv/bin/python -m pytest -n auto --dist loadgroup -m "not slow"`；
   - `CAISEN_INCLUDE_SLOW=1`：去掉 `-m "not slow"`；
   - 可透传额外参数（CI 用 `-q`）。
5. 若存在 `frontend/node_modules`：`npm --prefix frontend run lint`（图表约束）→ `typecheck`（`tsc --noEmit`）→ `test`（`vitest run`）→ `build`（`tsc --noEmit && vite build`）。

## CI 与钩子

- GitHub Actions `.github/workflows/tests.yml`：push/PR 到 `main`；Ubuntu 24.04 + PostgreSQL 17 service（`caisen_test`）；Python 3.9、Node 22；`uv sync --locked`、`npm ci`；环境 `CAISEN_REQUIRE_TOOLCHAIN=1`、`CAISEN_TEST_DATABASE_URL` 指向 service；运行 `scripts/check_tests.sh -q`。
- `.githooks/pre-push`：在临时 detached worktree（bootstrap 链接依赖）中运行 `uv lock --check`、`ruff`、`pyright`、`pytest tests/critical -n auto --dist loadgroup -q`（包含 slow），随后运行发布闸门 `scripts/release_market_scan.py --ref HEAD ...`；设置 `CAISEN_SKIP_RELEASE_GATE=1` 或该提交已发布可跳过闸门。

## 测试数据与 PostgreSQL

- `tests/conftest.py` 默认注入内存仓储并隔离 API runtime；请求 `pg_repo` fixture 的测试使用本机 `CAISEN_TEST_DATABASE_URL`（默认 `caisen_test`），测试开始时 Alembic `upgrade head`，每个用例清理 15 张业务表，标记 `xdist_group("postgres")`。
- 当前 Python 测试约 87 个文件（含 `tests/critical/` 6 个关键守卫）；新增功能测试包括 `test_neckline_alert_service.py`、`test_neckline_alerts_api_and_cli.py`、`test_neckline_storage.py`、`test_neckline_thumbnails.py`、`test_close_pipeline_and_refresh.py`、`test_scan_quality_filters_api.py`。
- 新增需要数据库的测试应显式使用 `pg_repo`，不要在默认内存仓储上假装验证 SQL 行为。

## Wiki 独立检查

```sh
.venv/bin/python scripts/check_wiki.py            # 默认检查 llm-wiki/
.venv/bin/python scripts/check_wiki.py --vault llm-wiki
```

检查项：frontmatter 必填字段、wiki 内部相对链接、`sources` 仓库路径存在、孤立页（无其他内容页入链）、`index.md` 收录、`log.md` 条目格式与日期。按设计**不接入** `scripts/check_tests.sh`；测试见 `tests/test_wiki_check.py`。

## 测试与出处

- 门禁自身测试：`tests/test_tooling_gates.py`、`tests/test_test_runner_config.py`、`tests/critical/test_rule_catalog.py`、`tests/critical/test_retired_features.py`、`tests/test_wiki_check.py`。
