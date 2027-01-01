---
title: 常见排障
type: operation
updated: 2026-12-31
sources:
  - caisen/api/app.py
  - scripts/serve.py
  - caisen/market_data/snapshot.py
  - caisen/storage/postgres.py
  - caisen/services/neckline_alerts.py
  - caisen/services/close_pipeline.py
  - caisen/cli.py
  - AGENTS.md
---

# 常见排障

## 一句话摘要

快速定位本地工作台常见问题（前端 503、PostgreSQL 连接、快照校验失败、发布与 live 服务、提醒池/飞书回调、收盘流水线）。

## 常见问题

| 现象 | 原因与处理 |
|---|---|
| 访问 `/` 或 `/scan` 返回 503 `Frontend build not found` | 未构建前端；执行 `npm --prefix frontend run build` 生成 `frontend/dist` |
| 服务启动/测试连接数据库失败 | 确认 PostgreSQL 17 运行、`createdb caisen` / `caisen_test` 已建、`alembic upgrade head` 已执行；检查 `CAISEN_DATABASE_URL` / `CAISEN_TEST_DATABASE_URL` |
| 提示缺少迁移表（如 `neckline_snapshots`） | 运行 `uv run --no-sync alembic upgrade head` 应用 `0002_neckline_alert_pool` |
| 日线研究回测报快照校验失败 | 检查 `CAISEN_RESEARCH_SNAPSHOT` 或默认 `../caisen-backtest-snapshots/caisen-full1000-20261207-v1` 是否完整；`verify_snapshot` 校验 manifest 与全部文件 SHA-256 |
| 隔离 worktree 缺少 `.venv` / `node_modules` / `_accel_native.so` | 在该 worktree 运行 `sh scripts/bootstrap_worktree.sh` |
| 新增页面/接口后本地 8301 看不到变化 | live 服务由独立发布 worktree 提供；提交后运行 `scripts/release_market_scan.py` 并核对 `state/market-releases/active-service.json` 的 `commit` 等于目标提交 |
| 发布闸门提示需要 1000 账户回测或 900s 超时 | 发布脚本校验 `run-manifest.json` 的 `release_evidence`（1000 账户、账本检查、`wall_seconds ≤ 900`、干净来源）；可先用 `--workers 8` 重跑或用已通过的回测复用 |
| 扫描/回测任务重启后消失或显示 interrupted | 启动恢复把进行中任务标为 interrupted，不自动续跑；`data_refresh` 进度仅在进程内 `runtime.jobs` |
| C 加速结果异常或需要对比 | 设置 `CAISEN_DISABLE_ACCEL=1` 使用纯 Python 参考核，运行 `tests/critical/test_accel_parity.py`；`_accel_native.so` 随 `_accel.c` 变化会懒编译（`clang`/`gcc`） |
| 飞书回调返回 401/403 | 回调做 HMAC-SHA256 校验（`X-Caisen-Timestamp` + `X-Caisen-Signature`，偏差 ≤300s）并校验 `CAISEN_FEISHU_OWNER_OPEN_ID` / `CAISEN_FEISHU_CHAT_ID`；变量为空时 fail-closed |
| 飞书卡片发不出或缩略图缺失 | 发送依赖外部 `lark-cli`；缩略图依赖 Pillow；检查 `CAISEN_FEISHU_*` 环境变量与本地 `lark-cli` 可用性 |
| 提醒池条目显示冲突 `sync_status=conflict` | 目标 `stock-monitor` 条目 note 不是 `[Caisen ` 前缀（手动条目），Caisen 不会覆盖/删除；需人工处理该条目 |
| 收盘流水线 `skipped` | `pipeline close` 在非交易日（缺 `chinese_calendar` 时仅按周一至周五判断）、单飞锁 `state/locks/full_market_scan.lock` 被占用、或当日已有健康扫描可复用时跳过；`dry-run` 返回 `planned_actions` 不执行刷新/扫描/发布 |
| 提醒池创建失败提示缺 Pillow 或导入错误 | `thumbnail_renderer.py` 依赖 Pillow（当前 `.venv` 已安装 Pillow）；换机器需保证 `from PIL import Image, ImageDraw` 可用 |
| 测试被跳过 `slow` | 默认 `check_tests.sh` 排除 `-m "not slow"`；设置 `CAISEN_INCLUDE_SLOW=1` |
| 研究 CLI `--live-data` 找不到标的 | `run_daily_research.py` 以 `root=REPO.parent` 调用，`--live-data` 时需父目录存在 `data/`；默认快照模式不受影响 |

## 测试与出处

- `tests/test_frontend_hosting.py`、`tests/test_storage_postgres.py`、`tests/test_market_scan_release.py`、`tests/test_tooling_gates.py`、`tests/test_neckline_alert_service.py`、`tests/test_close_pipeline_and_refresh.py`、`tests/test_neckline_alerts_api_and_cli.py`。
