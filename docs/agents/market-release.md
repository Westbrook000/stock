# 市场扫描发布验收

本机 `127.0.0.1:8301` 由独立发布工作树提供服务，运行中的进程信息与提交记录在 `state/market-releases/active-service.json`；它不会读取开发工作树里的代码或前端构建产物。市场扫描、识别、决策、API 或页面改动要在本地可见，必须通过本发布入口完成千标回测验收并重启服务。结束前核对 `active-service.json` 的 `commit` 与当前 `HEAD` 一致；若尚未发布，必须明确告知用户本地服务仍是旧版本。

仓库测试统一运行 `scripts/check_tests.sh`。GitHub 的 `Caisen tests` 检查执行同一入口，覆盖 Python 和前端测试。远程 `main` 应将该检查设为必需状态检查。

市场扫描、识别、决策或 API 有变动时，使用本机发布入口。指定冻结快照，从已提交的候选创建干净发布工作树，开发工作树继续保留原有改动。

```sh
.venv/bin/python scripts/release_market_scan.py --ref HEAD --snapshot-root /path/to/frozen/snapshot --workers 8
```

如已有同一提交、快照哈希和默认配置下的合格结果，可附 `--manifest /path/to/run-manifest.json`。运行清单包含源码身份、冻结快照、识别配置、账户成功数、对账结论及实测时间。千标时限为从冻结快照校验完成到报表写完 **900 秒**。超时仍写完报表，本次发布验收失败。预测 ETA 只显示进度。

发布入口会在 `state/market-releases/runs/` 中查找后端等价且已通过的旧回执：比较后端路径（`caisen/`、`scripts/`、`pyproject.toml`、`uv.lock`）的 Git tree、冻结快照哈希与识别配置；全部一致时复用该次千标证据并记录 `backtest_reused_from`，仍构建新前端、重启服务并完成健康/前端/小扫描检查。需要强制重跑完整千标时加 `--force-backtest`。

发布入口开始时固定 `--ref` 解析出的 commit，在切换服务前再次解析；若 ref 在发布过程中移动（例如并行提交导致 `HEAD` 变化）则失败且不切换服务。`--ref HEAD`/分支名会触发该保护，显式提交哈希按固定提交发布。

`.githooks/pre-push` 在临时干净 worktree 中检查待推送 `HEAD` 的锁文件、ruff、pyright 和关键测试，不受开发工作区未提交改动影响；若 `active-service.json` 已指向该 commit 且存在 passed 回执，则跳过重复的发布验收。发布验收仍应在提交完成后串行执行。

发布工作树由发布入口调用 `scripts/bootstrap_worktree.sh` 准备运行时链接（`.venv`、`frontend/node_modules`、`caisen/_accel_native.so`），并执行 `npm --prefix frontend run build` 生成 `frontend/dist`；这些生成物和链接必须在 `.gitignore` 中保持忽略，以便候选工作树仍为干净提交。发布工作树与开发工作树共用 `scripts/bootstrap_worktree.sh` 的运行时链接逻辑，避免前后端依赖准备分叉。

发布入口结束时标准输出只打印一行摘要（`status`、`commit`、`service_pid`、`scan_job_id`、`receipt` 及失败时的 `error`）；完整发布回执保存在摘要中的 `receipt` 文件。

千标验收通过后才重启 `127.0.0.1:8301`。发布入口检查进程启动时记录的提交、实际识别配置、前端页面可访问性（`GET /` 返回 200，包含应用根节点且引用的 `/assets/*.js` 可访问）和真实小扫描的保存结果。健康检查、前端烟雾检查或小扫描失败时恢复上一条可用服务，用验收记录确认恢复是否成功。发布目录保留候选、千标、扫描和恢复证据。

老服务没有发布记录时，首次发布可用 `--adopt-legacy-pid` 和 `--legacy-commit` 指定已核实的进程及源码版本。自动流程只接管核验通过的监听者。 legacy 服务的回退验证口径记录在本次验收结果中。
