---
title: 本机发布与 live 服务
type: operation
updated: 2026-12-31
sources:
  - scripts/release_market_scan.py
  - scripts/serve.py
  - AGENTS.md
  - tests/test_market_scan_release.py
  - tests/test_release_health.py
  - scripts/bootstrap_worktree.sh
---

# 本机发布与 live 服务

## 一句话摘要

本机 `127.0.0.1:8301` 由独立发布 worktree 提供服务，不读取开发工作树；涉及市场扫描、识别、决策、API、页面的改动，按 `AGENTS.md` 要求提交后必须通过 `scripts/release_market_scan.py` 完成冻结 1000 账户回测验收并在切换后核对 `state/market-releases/active-service.json` 的 `commit` 等于目标提交。

## 发布命令

```sh
.venv/bin/python scripts/release_market_scan.py \
  --ref HEAD \
  --snapshot-root <冻结快照目录> \
  --workers 8
```

- 默认快照根：仓库外 `../caisen-backtest-snapshots/caisen-full1000-20261207-v1`（可由 `CAISEN_RESEARCH_SNAPSHOT` 覆盖）。
- 该命令串行执行；文件锁为 `state/market-releases/release.lock`；stdout 输出 JSON 摘要（`status`、`commit`、`service_pid`、`scan_job_id`、`receipt` 或 `error`）。
- 其他参数：`--workers {1,2,4,6,8,10}`（默认 8）、`--manifest`（复用指定回测清单）、`--force-backtest`（强制重跑回测）、`--state-dir`、`--timeout`、`--adopt-legacy-pid`/`--legacy-commit`。

## 发布闸门做什么（`scripts/release_market_scan.py`）

1. 解析 `--ref` 为目标提交，创建隔离发布 worktree `state/market-releases/checkouts/<commit>`（共享 `data/`、`research/universes`、`state/daily_backtests`、`state/signal_cache` 等运行目录，bootstrap 依赖，构建前端）。
2. 在发布 checkout 中读取候选识别 profile（默认 `MARKET_RECOGNITION_EXPERIMENT = "unified_bull_flag_market"`）并校验固定快照（`verify_snapshot`）。
3. 复用或运行 `scripts/run_daily_research.py --snapshot-root ... --date-to ... --workers N --recognizer boundary_first` 生成 1000 账户回测（800 股票 + 200 ETF）：在 `state/market-releases/runs/*/release-receipt.json` 中查找匹配后端路径 Git tree、快照与识别 profile 的已通过 receipt；匹配则记录 `backtest_reused_from` 并仍构建新前端、重启服务与 smoke 检查，否则新跑（`--force-backtest` 强制重跑）。
4. `verify_manifest` 严格校验：状态 complete、干净且符合目标提交、快照/实验一致、全历史 `trade_start is None` 与 `date_to` 正确、1000 账户且无失败、账本检查（`cash_plus_position_equals_equity`、`realized_pnl_matches_ending_equity`）、`wall_seconds <= 900`，并核对伴随的 `daily-research.json`。
5. `switch_service`：停止旧服务 → 启动新候选服务 → 健康检查 `/api/v1/health` → 前端页面与 `/assets/*.js` 验证 → 小型扫描（`limit: 1`）验证 → 原子写入 `active-service.json`；任一步失败则回滚并恢复旧服务。
6. 写入发布 receipt 到 `state/market-releases/runs/<UTC 时间戳>-<uuid>/release-receipt.json`。

## 发布后核对

- 检查 `state/market-releases/active-service.json` 的 `commit` 是否等于目标提交；若尚未发布，必须告知用户本地 8301 仍是旧版本。
- 健康接口 `/api/v1/health` 返回 `source_identity`（`caisen/runtime_identity.py:capture_source_identity`），与 `/api/v1/scans` 的版本元数据共享源身份。
- pre-push 钩子默认也会运行该闸门（`CAISEN_SKIP_RELEASE_GATE=1` 或已发布才跳过）。

## 相关机制

- 服务重启恢复：扫描/回测进行中的任务在启动时被标为 `interrupted`，不自动续跑；`GET /api/v1/jobs/{id}` 会返回中断状态。
- 旧 fixed 回测提交已退役（`POST /api/v1/fixed-backtests` 返回 410），历史报告仍可读。
- 隔离 worktree 启动前运行 `sh scripts/bootstrap_worktree.sh`。
- 发布脚本当前仍向子服务传递 `CAISEN_DB`（默认 `state/caisen.sqlite3`）并记录在 `active-service.json` 的 `database` 字段；应用状态库实际由 `CAISEN_DATABASE_URL`（PostgreSQL）决定。

## 测试与出处

- `tests/test_market_scan_release.py`（23 项：manifest 阈值、身份/快照/profile/账户校验、服务回滚恢复、前端 smoke、后端树复用、ref 漂移等）、`tests/test_release_health.py`、`tests/test_frontend_hosting.py`。
