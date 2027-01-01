---
title: 环境准备与启动
type: operation
updated: 2026-12-31
sources:
  - README.md
  - pyproject.toml
  - alembic.ini
  - scripts/serve.py
  - scripts/daily_refresh.py
  - caisen/cli.py
  - docs/deployment-planning.md
---

# 环境准备与启动

## 一句话摘要

本机 macOS 开发环境：`uv` 管理 Python、`npm` 管理前端、PostgreSQL 17 存状态、行情文件放在 `data/`；`scripts/serve.py` 启动 FastAPI + 静态前端到 `http://127.0.0.1:8301`（只读本地数据，不连接券商）。

## 首次准备

```sh
# 1. Python 依赖与前端产物
uv sync
npm --prefix frontend install
npm --prefix frontend run build

# 2. 本机 PostgreSQL 17 与库表
brew services start postgresql@17
createdb caisen || true
createdb caisen_test || true
uv run --no-sync alembic upgrade head

# 3. 启动服务（http://127.0.0.1:8301）
uv run --no-sync python scripts/serve.py
```

前端热更新调试：先启动后端，再执行 `npm --prefix frontend run dev`（Vite 5173 代理 `/api` 到 8301）。

## 关键环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `CAISEN_DATABASE_URL` | `postgresql+psycopg://localhost:5432/caisen` | 状态库连接 |
| `CAISEN_TEST_DATABASE_URL` | `postgresql+psycopg://localhost:5432/caisen_test` | PostgreSQL 集成测试库 |
| `CAISEN_RESEARCH_SNAPSHOT` | 仓库外 `caisen-backtest-snapshots/caisen-full1000-20261207-v1` | 固定研究快照目录 |
| `CAISEN_DISABLE_ACCEL` | 未设置 | 设为 1 禁用 C 加速，回退纯 Python 核 |
| `CAISEN_INSTRUMENTS` | `config/instruments.json` | 可覆盖标的注册表路径（见 `caisen/market_data/instruments.py`） |
| `CAISEN_INCLUDE_SLOW` | 未设置 | 设为 1 时测试门禁包含 `slow` 测试 |
| `CAISEN_FEISHU_CHAT_ID` / `CAISEN_FEISHU_OWNER_OPEN_ID` / `CAISEN_FEISHU_WEBHOOK_SECRET` | 未设置 | 飞书卡片推送目标与回调 HMAC/白名单校验（为空时回调 fail-closed） |
| `CAISEN_DEFAULT_WORKERS` | 未设置 | 日线研究默认并发 worker（1/2/4/6/8/10 校验） |
| `CAISEN_CODE_ROOT` / `CAISEN_SOURCE_REPO` / `CAISEN_RELEASE_REPO` | 自动推导 | 发布/worktree/外部工具路径覆盖 |
| `CAISEN_SKIP_RELEASE_GATE` / `CAISEN_RELEASE_MANIFEST` / `CAISEN_RELEASE_WORKERS` | 未设置 | pre-push 发布闸门选项 |
| `CAISEN_DB` | `state/caisen.sqlite3`（发布脚本传递的兼容路径） | 应用状态库实际由 `CAISEN_DATABASE_URL` 决定 |

## 日常运行

- 市场扫描与详情分析完全离线读取本地行情；不触发行情更新。
- 行情刷新入口：详情页单标的刷新、扫描页“更新全部”（支持 `workers` 并发）、`pipeline close`，或本地自动化每天上海时间 05:00 执行 `uv run --no-sync python scripts/daily_refresh.py`（需要电脑与桌面端保持运行）。
- 状态库表结构由 Alembic 管理（`alembic.ini` → `caisen/storage/migrations`，当前含 `0001_initial_schema` 与 `0002_neckline_alert_pool`，共 15 张业务表）。
- CLI：`uv run --no-sync python -m caisen.cli --help`（子命令见 [收盘流水线与提醒发布](../flows/close-pipeline-and-alerts.md)）。
- 提醒池/飞书/收盘流水线额外依赖：外部 `lark-cli`、本机 ScheduleTask `stock-monitor`（`http://127.0.0.1:8765`）、Python `Pillow`（当前 `.venv` 已安装）。

## 隔离 worktree 开发

在隔离 git worktree 中开始工作前，按 `AGENTS.md` 要求先运行：

```sh
sh scripts/bootstrap_worktree.sh
```

脚本会按 `CAISEN_SOURCE_REPO`（默认源仓库根）把 `.venv`、`frontend/node_modules`、`caisen/_accel_native.so` 链接进当前 worktree（幂等）。

## 测试与出处

- `tests/test_tooling_gates.py`（bootstrap 幂等）、`tests/test_frontend_hosting.py`（dist 托管）、`tests/test_storage_postgres.py`（测试库迁移）。
