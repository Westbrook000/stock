# 蔡森量价结构分析系统

本地量化研究与形态分析工作台，默认 http://127.0.0.1:8301 。提供市场扫描、当前形态与已结束形态图表、买卖提示和 Backtrader 独立形态回测；不连接券商。

## 架构概览

- **前端（`frontend/`）**：React 18 + TypeScript + Vite + Tailwind CSS + TanStack Query + React Router + ECharts。通过 FastAPI 导出的 OpenAPI Schema 同步强类型客户端，构建产物（`frontend/dist/`）由 FastAPI 静态托管。
- **后端与领域深模块（`caisen/`）**：
  - `caisen/api/`：模块化 FastAPI 路由与 Pydantic v2 契约。
  - `caisen/storage/`：基于 PostgreSQL 17（`psycopg` v3 + SQLAlchemy 2.0 + Alembic）的 `StorageRepository` 状态库。
  - `caisen/market_data/`：本地股票/ETF 行情读取、XSHG 交易日历周线聚合、透明 Parquet 边车缓存、**Frozen Research Snapshot** 清单校验与 AkShare 增量刷新。
  - `caisen/pattern_engine/`：拐点/ATR/边界几何原语、批处理与增量识别会话，以及隔离 C99 `_accel` 内核的 `ComputeKernelAdapter`。
  - `caisen/decision.py`：单标的日/周形态决策合成与扫描排序。
  - `caisen/backtest/`：基于 `ExecutionAdapter`（`BacktraderExecutionAdapter`）的独立形态撮合引擎、固定样本研究运行器与绩效统计。

## 环境准备与启动

仓库使用 `uv` 管理 Python 环境，前端使用 `npm`，状态库使用本机 PostgreSQL 17。

```sh
# 1. 同步 Python 依赖并构建前端产物（首次或变更依赖/前端后执行）
uv sync
npm --prefix frontend install
npm --prefix frontend run build

# 2. 启动本机 PostgreSQL 17 并初始化数据库与表结构
brew services start postgresql@17
createdb caisen || true
createdb caisen_test || true
uv run --no-sync alembic upgrade head

# 3. 启动工作台服务（http://127.0.0.1:8301）
uv run --no-sync python scripts/serve.py
```

如需前端热更新调试，可在启动后端后另开终端运行 `npm --prefix frontend run dev`。

- **市场扫描**：支持日线、周线和任务级形态多选。默认扫描本地股票、ETF 和当前 V8 启用的形态；缩略图展示该结果的结构区间和边界。完成后可按行动或形态筛选。
- **形态详情**：显示当前形态及已结束形态。点击“查看该形态”后自动切换对应日/周线，定位到形态区间，标出结构点、颈线/边界、确认点和结束位置。“回到最新”清除历史选择。
- **交易提示**：当前 V8 使用纯颈线大底、水平破底翻、下飘旗形、收敛三角形底部和头部。日线回测在有效信号后的下一交易日开盘介入，按实际成交价设置 8% 止损并使用对应形态的目标；水平破底翻采用固定 20% 目标。
- **日线回测**：固定 800 只股票、200 只 ETF，默认读取截至 2026-12-07 的冻结行情快照并校验清单。`CAISEN_RESEARCH_SNAPSHOT` 可指定快照目录，CLI 的 `--live-data` 用于现有行情上的探索。生产 V8 按 `pattern_id` 独立执行（**Independent Pattern Trade** + **Fixed-Notional Evaluation**），每笔固定 10 万元名义金额、100 股/份整手、零费用、期末收盘退出。

## 行情更新

详情页可更新单个标的，市场扫描页可更新全部本地标的。AkShare 获取股票前复权日线和 ETF 原始日线；仅整理字段和日期格式，不校验 OHLCV 数值、历史覆盖或行数，不保存旧文件哈希、快照或刷新清单。采用临时文件原子替换并同步更新/失效 Parquet 边车缓存；下载、格式转换或写入失败时保留对应旧行情。临时网络错误最多请求 3 次，间隔 0.5/1 秒。

刷新仅在当前进程中保留进度和结果；没有恢复接口、续跑检查点或服务重启恢复。中断后重新发起整次更新。每天上海时间 05:00 的本地自动化调用：

```sh
uv run --no-sync python scripts/daily_refresh.py
```

运行需要电脑可用且桌面端保持运行。分析和扫描本身离线，不触发行情更新。

## 接口

- `GET /api/v1/analysis?code=000001&kind=stock&timeframe=1d`：最新分析、全部图表行情与形态证据；不支持历史截止日期。
- `POST /api/v1/scans`：`{"timeframes":["1d","1w"],"pattern_types":["pure_neckline_bottom"]}` 只扫纯颈线大底。省略 `pattern_types` 默认使用全部生产形态，可从 `GET /api/v1/health` 读取形态列表。
- `GET /api/v1/jobs/{job_id}`：读取当前任务进度。
- `POST /api/v1/data/refresh`：`{"scope":"all"}` 或 `{"code":"000001","kind":"stock"}`。
- `GET /api/v1/scans/{scan_id}/results`：分页读取当时保存的列表；形态和周期须匹配同一条代表形态。
- `GET /api/v1/patterns/{pattern_id}`：已停用（410）。通过标的详情重新分析最新本地行情。
- `POST /api/v1/backtests`：提交固定样本日线回测，返回任务 ID；GET 同路径查询历史任务，GET `/api/v1/backtests/{id}` 查询进度，GET `/api/v1/backtests/{id}/report` 查看报告。旧固定回测 POST 返回 410，旧报告继续可读。

状态库默认通过 `CAISEN_DATABASE_URL` 连接本机 PostgreSQL（默认 `postgresql+psycopg://localhost:5432/caisen`）。行情目录为仓库的 `data/stocks`、`data/etfs`。分析结果继续保留数据版本标识。

## 存储与历史数据迁移

- **从旧版 SQLite 迁移到 PostgreSQL**：若本地有存量 `state/caisen.sqlite3`，确认无任务写入并停止服务后，可执行幂等迁移脚本导入扫描任务、结果、生命周期事件、后台任务与回测报告：
  ```sh
  uv run --no-sync python scripts/migrate_sqlite_to_postgres.py
  ```
- **扫描摘要压缩（旧 SQLite 维护）**：如需先在 SQLite 上压缩旧库，可使用只读迁移脚本 `scripts/migrate_scan_summaries.py`。
- **未来上线/容器化部署规划**：见 [docs/deployment-planning.md](docs/deployment-planning.md)。

## 验证

全栈自动化门禁串联 `ruff`、`pyright`、`pytest`（含本机 PostgreSQL `caisen_test` 集成测试）与前端 `tsc --noEmit`、`vitest`、`vite build`：

```sh
CAISEN_REQUIRE_TOOLCHAIN=1 scripts/check_tests.sh
```

前缀因果性检查保留：未来 K 线不能改写过去已知的拐点与确认事件。周线按已核验的交易日历判断完整周；未完成周只作预览。现有本地库存、复权和量能口径不等于完整历史市场，功能运行不代表策略盈利有效。

## 固定日线研究样本

基准快照 `caisen-full1000-20261207-v1` 固定成员、行情、最小价格变动信息和截止日。快照放在仓库外的 `caisen-backtest-snapshots/` 下，清单校验失败会中止回测。运行清单记录快照版本和清单 SHA-256。

```sh
# 在仓库根目录查看当前 CLI 参数
uv run --no-sync python scripts/run_daily_research.py --help
# 运行固定样本，输出到新目录
uv run --no-sync python scripts/run_daily_research.py --output reports/daily-research/new-frozen-run
```

旧 `--benchmark` 流程需要 v8/2ATR 历史账本时，可以用 `--archive-reference` 指向归档后的 `full-20261104-v8-thread2-boundary` 目录。退役报告归档的原路径见 `state/retired-shape-reports-20261208/restore-manifest.json`。
