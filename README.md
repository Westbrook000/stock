# 蔡森量价结构分析系统

本地工作台，默认 http://127.0.0.1:8301 。提供市场扫描、当前形态与已结束形态图表、买卖提示和 Backtrader 模拟；不连接券商。

## 使用

从仓库根目录启动：

```sh
.venv/bin/python scripts/serve.py
```

- **市场扫描**：支持日线、周线和任务级形态多选。默认扫描本地股票、ETF 和当前 V8 启用的形态；缩略图展示该结果的结构区间和边界。完成后可按行动或形态筛选。
- **形态详情**：显示当前形态及已结束形态。点击“查看该形态”后自动切换对应日/周线，定位到形态区间，标出结构点、颈线/边界、确认点和结束位置。“回到最新”清除历史选择。
- **交易提示**：当前 V8 使用纯颈线大底、水平破底翻、下飘旗形、收敛三角形底部和头部。日线回测在有效信号后的下一交易日开盘介入，按实际成交价设置 8% 止损并使用对应形态的目标；水平破底翻采用固定 20% 目标。
- **日线回测**：固定 800 只股票、200 只 ETF，默认读取截至 2026-12-07 的冻结行情快照并校验清单。`CAISEN_RESEARCH_SNAPSHOT` 可指定快照目录，CLI 的 `--live-data` 用于现有行情上的探索。生产 V8 逐账户撮合，每账户 10 万元、100 股/份整手、零费用、期末收盘退出。

工作台提供市场扫描、形态详情和日线策略回测三个入口。

## 行情更新

详情可更新单个标的，市场扫描页可更新全部本地标的。AkShare 获取股票前复权日线和 ETF 原始日线；仅整理字段和日期格式，不校验 OHLCV 数值、历史覆盖或行数，不保存旧文件哈希、快照或刷新清单。采用临时文件原子替换；下载、格式转换或写入失败时保留对应旧行情。临时网络错误最多请求3次，间隔0.5/1秒。

刷新仅在当前进程中保留进度和结果；没有恢复接口、续跑检查点或服务重启恢复。中断后重新发起整次更新。每天上海时间05:00的本地自动化调用：

```sh
.venv/bin/python scripts/daily_refresh.py
```

运行需要电脑可用且 Codex 桌面端保持运行。分析和扫描本身离线，不触发行情更新。

## 接口

- `GET /api/v1/analysis?code=000001&kind=stock&timeframe=1d`：最新分析、全部图表行情与形态证据；不支持历史截止日期。
- `POST /api/v1/scans`：`{"timeframes":["1d","1w"],"pattern_types":["pure_neckline_bottom"]}` 只扫纯颈线大底。省略 `pattern_types` 默认使用全部生产形态，可从 `GET /api/v1/health` 读取形态列表。
- `GET /api/v1/jobs/{job_id}`：读取当前任务进度。
- `POST /api/v1/data/refresh`：`{"scope":"all"}` 或 `{"code":"000001","kind":"stock"}`。
- `GET /api/v1/scans/{scan_id}/results`：分页读取当时保存的列表；形态和周期须匹配同一条代表形态。
- `GET /api/v1/patterns/{pattern_id}`：已停用（410）。通过标的详情重新分析最新本地行情。
- `POST /api/v1/backtests`：提交固定样本日线回测，返回任务ID；GET同路径查询历史任务，GET `/api/v1/backtests/{id}` 查询进度，GET `/api/v1/backtests/{id}/report` 查看报告。旧固定回测POST返回410，旧报告继续可读。

状态库默认 `state/caisen.sqlite3`，可用 `CAISEN_DB` 指定。行情目录为仓库的 `data/stocks`、`data/etfs`。分析结果继续保留数据版本标识。

## 扫描历史存储

扫描历史只存任务和列表摘要。新任务按形态和周期保存代表形态及缩略图几何。旧任务仍能显示已保存的迷你 K 线。打开详情会按最新行情重新识别。

迁移旧库前，确认没有任务写入并停止服务。以下命令只读打开旧库，目标必须是一个新路径。

```sh
.venv/bin/python scripts/migrate_scan_summaries.py \
  state/caisen.sqlite3 state/caisen-compact-candidate.sqlite3
```

核对每个任务的行数和校验摘要。成功后保留旧库作为备份，再将通过完整性检查的候选库切换为工作库并重启服务。迁移失败时，原库可继续使用。备份仍占用原有磁盘空间。

## 验证

```sh
.venv/bin/python -m pytest -q tests
node --test tests/js/*.test.cjs
node --check caisen/static/app.js
```

前缀因果性检查保留：未来 K 线不能改写过去已知的拐点与确认事件。周线按已核验的交易日历判断完整周；未完成周只作预览。现有本地库存、复权和量能口径不等于完整历史市场，功能运行不代表策略盈利有效。


## 固定日线研究样本

基准快照 `caisen-full1000-20261207-v1` 固定成员、行情、最小价格变动信息和截止日。快照放在仓库外的 `caisen-backtest-snapshots/` 下，清单校验失败会中止回测。运行清单记录快照版本和清单 SHA-256。

```sh
# 在 caisen-system 目录查看当前 CLI 参数
python3 scripts/run_daily_research.py --help
# 运行固定样本，输出到新目录
python3 scripts/run_daily_research.py --output reports/daily-research/new-frozen-run
```

旧 `--benchmark` 流程需要 v8/2ATR 历史账本时，可以用 `--archive-reference` 指向归档后的 `full-20261104-v8-thread2-boundary` 目录。退役报告归档的原路径见 `state/retired-shape-reports-20261208/restore-manifest.json`。
