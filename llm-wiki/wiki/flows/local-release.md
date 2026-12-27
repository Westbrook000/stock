---
title: 本机服务启动与发布流程
type: flow
updated: 2026-12-24
sources:
  - scripts/serve.py
  - scripts/release_market_scan.py
  - scripts/bootstrap_worktree.sh
  - caisen/api/app.py
  - caisen/api/runtime.py
  - AGENTS.md
  - tests/test_market_scan_release.py
---

# 本机服务启动与发布流程

## 触发入口

- 开发/手动启动：`uv run --no-sync python scripts/serve.py`（uvicorn 监听 `127.0.0.1:8301`，导入 `caisen.api:app`）。
- 正式本地发布：提交后运行

```sh
.venv/bin/python scripts/release_market_scan.py --ref HEAD --snapshot-root <冻结快照目录> --workers 8
```

- pre-push 钩子在临时 worktree 中运行关键测试并默认调用上述闸门。

## 端到端步骤

1. **解析与准备隔离 worktree**（`release_market_scan.py:perform_release`）：
   - 解析目标 `--ref` 为 commit，检查该提交是否已有通过 receipt 可复用；
   - 在 `state/market-releases/checkouts/<commit>` 创建 detached worktree，共享 `data/`、`research/universes`、`state/daily_backtests`、`state/signal_cache` 等运行目录；运行 `bootstrap_worktree.sh` 链接 `.venv`/`node_modules`/`_accel_native.so`；构建前端产物并确认工作树干净。
2. **读取候选配置与快照**：用发布 checkout 的 Python 读取 `MARKET_RECOGNITION_EXPERIMENT` 解析配置，校验冻结快照（默认 `../caisen-backtest-snapshots/caisen-full1000-20261207-v1`，`CAISEN_RESEARCH_SNAPSHOT` 可覆盖）。
3. **千账户回测验收**：若没有可复用的通过回测，在发布 checkout 运行 `scripts/run_daily_research.py --snapshot-root ... --date-to ... --workers N --recognizer boundary_first`，生成 1000 账户（800 股票 + 200 ETF）完整回测。
4. **校验 manifest**：`verify_manifest` 检查状态 complete、来源提交干净且匹配、快照/实验配置一致、全历史 `trade_start is None`、0 失败、账本检查通过、`wall_seconds ≤ 900`、伴随 `daily-research.json` 匹配。
5. **切换服务**（`LocalService.switch_service`）：
   - 停止旧服务（验证 PID 归属：listener 必须是 8301、argv 为 `python scripts/serve.py`）；
   - 启动新服务（日志写到 `state/market-releases/runs/...`）；
   - 健康检查 `/api/v1/health`；
   - 前端页面 `/` 与 `/assets/*.js` 验证；
   - 小型扫描 `POST /api/v1/scans {kinds:["stock"], timeframes:["1d"], limit:1}` 并确认任务完成；
   - 原子写入 `state/market-releases/active-service.json`（`commit`、`checkout`、`profile`、`snapshot_root`、`python`、`database`、`pid`、`started`、`log`）；
   - 任一步失败：停止候选服务、恢复旧服务（必要时从恢复 checkout 重建），并更新 receipt 状态。
6. **记录**：写出 `state/market-releases/runs/<UTC时间>-<uuid>/release-receipt.json`，stdout 输出 JSON 摘要。
7. **服务生命周期**（`caisen/api/app.py:_lifespan`）：启动时导入 legacy 扫描任务、把未完成扫描/回测标为 interrupted；关闭时停止活跃扫描进程池。

## 不变式与边界

- 本机 `127.0.0.1:8301` 由独立发布 worktree 提供服务，**不读取开发工作树**；页面/API 改动要在本地可见必须通过发布入口重启。
- 提交后必须在结束前核对 `state/market-releases/active-service.json` 的 `commit` 与目标提交一致；若尚未发布，必须告知用户本地服务仍是旧版本。
- 服务只看本地数据，不下单（`order_submitted=False`、`broker_orders=False`）。

## 现状与差异

- 观察到的 `state/market-releases/active-service.json` 中 `database` 字段仍指向 `state/caisen.sqlite3`（legacy），而当前默认状态库为 PostgreSQL；发布脚本只给子服务设置 `CAISEN_DB` 环境变量。
- 观察到的 `active-service.json` commit 可能落后于当前 `HEAD`；需按上述核对步骤确认。
- 原 `docs/agents/market-release.md` 已删除，规则保留在 `AGENTS.md`、`.githooks/pre-push` 与发布脚本。

## 测试与出处

- `tests/test_market_scan_release.py`（manifest 校验、服务启动/回滚/恢复、前端 smoke、后端树复用、ref 漂移）、`tests/test_release_health.py`、`tests/test_frontend_hosting.py`、`tests/test_tooling_gates.py`。
