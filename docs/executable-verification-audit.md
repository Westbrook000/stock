# 可执行检查替代自然语言指令：项目现状审计与工程建议

> 研究范围：基于 `/Volumes/ZhiTai/stock/.worktrees/executable-checks`（分支 `feat/executable-checks`，已同步至 `main` **`e031b1204`**，包含 PR #1、#2、#3）的一手源码、文档、配置文件与测试套件审计。
>
> 核心结论：PR #1–#3 已经落地了重要基建（`AGENTS.md` 瘦身、`scripts/check_tests.sh`、`.github/workflows/tests.yml`、`/api/v1/health` 源码指纹 `caisen/runtime_identity.py`、`scripts/release_market_scan.py` 900 秒发布门禁），但**静态类型检查、Lint、`caisen/static/*.js` 全量语法检查、架构边界 AST 守卫与跨端枚举契约**仍未可执行化，且仓库中仍存在已实证的代码/文档漂移。

---

## 一、现状盘点：基础设施、近期进展与剩余漂移

### 1.1 运行环境与现有检查能力（基于 `e031b1204`）

- **Python 运行时与工具链**：`.venv/bin/python --version` 为 `Python 3.9.6`；`.venv/bin` 下仅安装 `pytest`、`pip` 等基础包，**尚未安装** `mypy`、`pyright`、`ruff`、`flake8`、`black`、`isort`、`pre-commit`。
- **配置文件与 CI**：
  - 已有 [`scripts/check_tests.sh`](../scripts/check_tests.sh) 与 [`.github/workflows/tests.yml`](../.github/workflows/tests.yml)（Python 3.9 + Node 22，在 `pull_request` / `push` 到 `main` 时执行 `scripts/check_tests.sh -q`）。
  - 仓库根目录仍使用 [`pytest.ini`](../pytest.ini)（`pythonpath = .`, `testpaths = tests`）与 [`requirements.txt`](../requirements.txt)；**尚不存在** `pyproject.toml` 与 `.pre-commit-config.yaml`。
- **测试规模（实测）**：
  - `./scripts/check_tests.sh` 实测结果：**Python `707 passed, 3 skipped`**；**JS `27 passed, 0 failed`**（`node --test tests/js/*.test.cjs`）。
- **静态类型覆盖率（AST 实测）**：
  - `caisen/` 下 29 个 `.py` 文件共 **23,898** 行，**640** 个函数/方法，完整标注参数与返回值的仅 **118/640（18.4%）**，**498** 个函数缺少返回类型标注。
  - 核心入口与胶水层几乎零标注：`caisen/api.py`（`0/52`）、`caisen/daily_research.py`（`0/75`）、`caisen/main_bottoms.py`（`1/59`）、`caisen/fixed_backtest.py`（`0/39`）、`caisen/daily_incremental.py`（`3/66`）、`caisen/patterns.py`（`0/22`）、`caisen/decision.py`（`0/14`）、`caisen/plans.py`（`0/3`）、`caisen/store.py`（`2/39`）。
  - 全仓 `caisen/` 与 `scripts/` 仅使用 `@dataclass`（共 12 处），**零使用** `TypedDict`、`Protocol`、`Enum`、`Literal`、`NewType`。

### 1.2 已经落地的好实践（含 PR #1–#3 新增）

1. **规则目录与文档双向同步**：[`tests/test_rule_catalog.py`](../tests/test_rule_catalog.py) 自动校验 [`caisen/rules/patterns.v2.json`](../caisen/rules/patterns.v2.json)、[`docs/rule-source-audit.md`](rule-source-audit.md) 与 [`docs/rule-cards.md`](rule-cards.md)，并重算原书测幅算例。
2. **退役功能防回潮**：[`tests/test_retired_features.py`](../tests/test_retired_features.py) 验证 SQLite 迁移删表、OpenAPI 路由、核心函数不含 `asof`/`as_of` 参数与前端退役面板清理。
3. **C99 原生加速与纯 Python 数值等价性**：[`tests/test_accel_parity.py`](../tests/test_accel_parity.py) 通过 `CAISEN_DISABLE_ACCEL=1` 对比纯 Python 与 C99 内核信号输出。
4. **回测账目与增量因果守卫**：[`tests/test_backtest_economic_ledger_audit.py`](../tests/test_backtest_economic_ledger_audit.py)、[`tests/test_daily_incremental_performance.py`](../tests/test_daily_incremental_performance.py) 与 [`tests/test_daily_incremental_guards.py`](../tests/test_daily_incremental_guards.py)。
5. **`AGENTS.md` 瘦身与发布验收可执行化（PR #1）**：
   - [`AGENTS.md`](../AGENTS.md) 已精简为 17 行，删去长段手工告警，明确“能由 lint、测试、类型检查、CI 判定的要求写进可执行检查”，入口收敛至 [`scripts/check_tests.sh`](../scripts/check_tests.sh) 与 [`docs/agents/market-release.md`](agents/market-release.md)。
   - [`CONSTRAINTS.md`](../CONSTRAINTS.md) 已清理过时的 `caisen-system/tests` 与静态 `132 passing` 计数，并补齐 `2026-12-14` 门禁迁移与 ADR 0006 例外记录。
   - [`caisen/runtime_identity.py`](../caisen/runtime_identity.py) + [`scripts/release_market_scan.py`](../scripts/release_market_scan.py) + [`tests/test_release_health.py`](../tests/test_release_health.py) 已实现 `/api/v1/health` 源码指纹校验、900 秒千标硬门禁与 `127.0.0.1:8301` 自动重启/恢复验证。

### 1.3 当前仍存在的自然语言/代码漂移实证

1. **前后端终端状态枚举悄然分叉（真实 Bug）**：
   - [`caisen/structure_boundary.py`](../caisen/structure_boundary.py#L15) 第 15 行：`TERMINAL_PATTERN_STATES = frozenset({"expired", "invalidated", "target_reached"})`。
   - [`caisen/static/app.js`](../caisen/static/app.js#L69) 第 69 行与 [`caisen/static/scan-results.js`](../caisen/static/scan-results.js#L12) 第 12 行均包含 `'expired'`。
   - **但 [`caisen/static/scan-filters.js`](../caisen/static/scan-filters.js#L6) 第 6 行** `TERMINAL_STATES = new Set(['invalidated', 'target_reached', 'followthrough_confirmed'])` **漏掉了 `'expired'`**，导致按形态筛选扫描列表时无法过滤已过期形态。
2. **源码与 README 仍残留 `caisen-system` 历史路径**：
   - 配置文件实际位于根目录 `config/instruments.json`（[`caisen/research_snapshot.py`](../caisen/research_snapshot.py#L17)），但 [`caisen/market.py`](../caisen/market.py#L65) 第 65、266、337 行仍默认拼接 `caisen-system/config/instruments.json`；[`README.md`](../README.md#L73) 第 73 行亦保留 `# 在 caisen-system 目录查看当前 CLI 参数`。
3. **ADR 0006 与遗留代码字段未完全清理**：
   - [`CONSTRAINTS.md`](../CONSTRAINTS.md#L50) 与 [`docs/adr/0006-independent-per-pattern-backtest.md`](adr/0006-independent-per-pattern-backtest.md) 已切换为按 `pattern_id` 1:1 独立开仓，但 [`caisen/fixed_backtest.py`](../caisen/fixed_backtest.py#L408) 第 408 行仍保留 `position_already_open`（非独立模式路径），[`caisen/daily_research.py`](../caisen/daily_research.py#L893) 第 893 行仍统计 `multi_tag_trade_count`，[`caisen/static/fixed-backtest-report.js`](../caisen/static/fixed-backtest-report.js#L26) 第 26 行仍保留 `position_already_open` 文案映射（需明确是历史报告兼容还是可清理遗留）。
4. **`GLOSSARY.md` 与默认统一旗形实验存在表述张力**：
   - [`GLOSSARY.md`](../GLOSSARY.md#L83-L89) 第 83–89 行仍将 `Prior Rally` / `Converging Triangle Top` 作为独立多头中继概念保留，而 [`docs/adr/0005-unify-bullish-continuation-patterns.md`](adr/0005-unify-bullish-continuation-patterns.md) 与 [`caisen/research_config.py`](../caisen/research_config.py#L884) 默认配置 `MARKET_RECOGNITION_EXPERIMENT = "unified_bull_flag_market"` 已将多头中继统一为 `bull_flag`（PR #3 刚在前端 `historyPatterns` 中过滤掉了 `triangle_top`）。
5. **JS 语法检查未纳入 `scripts/check_tests.sh` 且覆盖不全**：
   - [`scripts/check_tests.sh`](../scripts/check_tests.sh) 目前仅运行 `pytest` 与 `node --test tests/js/*.test.cjs`，未执行 `node --check`；[`CONSTRAINTS.md`](../CONSTRAINTS.md#L20) 与 [`README.md`](../README.md#L62) 仅对单文件手工 `node --check`，未覆盖 `caisen/static/` 下全部 7 个业务 JS 文件（`app.js`、`fixed-backtest-report.js`、`http-client.js`、`pattern-chart.js`、`refresh_report.js`、`scan-filters.js`、`scan-results.js`）。

---

## 二、从第一性原理重构：哪些要求应转化为哪类可执行检查

第一性原理：**把“每次改代码都要靠人/Agent 记住的约束”按验证时机与成本分层下沉——能用编译期/静态分析解决的不用测试，能用快速单测/AST 解决的不靠人工评审，只把真正的业务语义与价值判断留在自然语言。**

### 2.1 类型系统（`pyright` / `mypy` + Python 3.9 兼容类型原语）

> 注意：当前运行环境与 CI 均为 Python 3.9，应使用 `class X(str, Enum)` 或 `typing.Literal` + `from __future__ import annotations`（不使用 3.11+ `StrEnum`）。

| 当前纯靠约定/散落字符串的问题 | 实际代码位置（实证） | 类型系统落地方案 |
|---|---|---|
| **字符串字面量枚举分散在 10+ 文件**，拼写错误只能运行时暴露 | `confirmed`、`bull_flag`、`invalidated`、`spring`、`triangle_top`、`WATCH`/`CONSIDER_BUY`/`WAIT`/`INSUFFICIENT_DATA` 散落多文件 | 在 [`caisen/schemas.py`](../caisen/schemas.py) 集中定义 `PatternType`、`BookPatternType`、`PatternState`、`ActionCode`、`Direction`、`Timeframe`、`InstrumentKind`（`str, Enum` + `Literal` 别名），全仓引用常量而非裸字符串。 |
| **`Pattern` 核心字段为无类型容器**，消费端反复手写字典解包 | [`caisen/schemas.py`](../caisen/schemas.py#L27-L31) `key_points: Dict[str, Any]`、`evidence: List[Dict[str, Any]]`；[`plans.py`](../caisen/plans.py#L47)、[`decision.py`](../caisen/decision.py#L24)、[`fixed_backtest.py`](../caisen/fixed_backtest.py#L97)、[`structure_boundary.py`](../caisen/structure_boundary.py#L21) 各写一遍取 `evidence` 的逻辑 | 将 [`caisen/schemas.py`](../caisen/schemas.py) 的 `Pattern` 升级为严格类型，为 `EvidenceItem`（按 `code` 区分的 `TypedDict` 联合体）及 `TradePlan`、`DecisionResult`、`SignalPayload` 建立 `TypedDict`，并提供单一 `evidence_map(pattern)` 读取入口。 |
| **API 请求体无 Schema 校验**，靠函数体手写 `isinstance` 与字典 key 检查 | [`caisen/api.py`](../caisen/api.py#L754-L795) `start_scan(params: dict)`（手写校验并直接 mutate `params`）、[`api.py`](../caisen/api.py#L842) `start_data_refresh(params: dict)`、[`api.py`](../caisen/api.py#L977) `start_daily_backtest(params: dict)` | 用 Pydantic `BaseModel`（FastAPI 自带依赖）替代 `params: dict`：`ScanRequest`、`DataRefreshRequest`、`DailyBacktestRequest`；把 `timeframes`、`kinds`、`limit`、`date_from <= date_to`、`pattern_types` 与 `experiment` 互斥逻辑收拢进 Pydantic `validator`，自动生成精确 OpenAPI Schema。 |
| **局部窗口索引与全量历史索引混用风险** | [`caisen/daily_incremental.py`](../caisen/daily_incremental.py#L48) `coordinate_offset`、[`caisen/api.py`](../caisen/api.py#L567) `chart_offset` | 使用 `NewType("GlobalBarIndex", int)` 与 `NewType("WindowBarIndex", int)`，让类型检查器在静态阶段拦截错位索引运算。 |
| **实验配置与目录字典弱类型** | [`caisen/rules/catalog.py`](../caisen/rules/catalog.py#L30) `load_rule_catalog(...) -> dict[str, Any]`、[`caisen/research_config.py`](../caisen/research_config.py#L987) `recognition_context_snapshot()` | 为规则目录定义 `RuleCatalog` / `RuleDefinition` `TypedDict`；为 `RecognitionExperimentConfig` 增加编译期校验，减少字符串名在 `resolve_named_experiment` 与 `api.py` 之间手写重复。 |

**渐进式静态检查策略（配合 `pyproject.toml`）**：
- `caisen/` 中存在多个 2,000–3,500 行算法模块（`pole_patterns.py`、`main_bottoms.py`、`daily_incremental.py`、`pure_neckline.py`、`daily_research.py`），一步全局开启严格类型检查阻力过大。
- 建议采用**分区严格（per-module overrides）**：第一批立即对 `schemas.py`、`research_config.py`、`rules/catalog.py`、`migration.py`、`plans.py`、`decision.py`、`api.py`、`data_refresh.py`、`runtime_identity.py` 启用 `pyright`/`mypy` strict checks；其余重计算模块保持 baseline，逐模块消除未标注函数。

---

### 2.2 Lint 与自定义静态 / AST 检查（`ruff` + 架构边界守卫）

1. **引入 `ruff`（统一配置到 `pyproject.toml`，`target-version = "py39"`）**：
   - 启用规则集：`E`、`F`、`W`、`I`（import 排序）、`B`（flake8-bugbear，捕获可变默认参数、循环变量闭包绑定等）、`UP`（Python 3.9 现代化）、`SIM`（简化冗余条件）、`PLC0415`（禁止隐蔽的函数内 import；当前 [`caisen/api.py`](../caisen/api.py#L983) 与 [`caisen/daily_incremental.py`](../caisen/daily_incremental.py#L30,L54,L88,L102) 存在多处局部 import）。
2. **自定义 AST / 结构守卫测试（`tests/test_architecture.py`，运行时间 < 0.2s）**：
   - **冻结基线隔离守卫**：[`caisen/v16_baseline/BASELINE.md`](../caisen/v16_baseline/BASELINE.md) 要求基线包只作对比参考。AST 检查 `caisen/`（排除 `caisen/v16_baseline/`）不得出现任何 `caisen.v16_baseline` 导入。
   - **离线扫描/回测红线（`CONSTRAINTS.md:12`）**：AST 检查除 [`caisen/data_refresh.py`](../caisen/data_refresh.py) 外，任何 `caisen/` 模块不得导入 `akshare`、`urllib.request`、`requests`、`httpx`。
   - **模块依赖分层 DAG**：禁止底层域模型（`schemas.py`、`indicators.py`、`pivots.py`、`rules/catalog.py`、`market.py`）反向导入 `api.py`、`store.py`、`daily_research.py`；禁止 `decision.py` / `plans.py` 访问 `store.py` 或 `api.py`。
   - **全局路由与签名退役守卫**：扩展 [`tests/test_retired_features.py`](../tests/test_retired_features.py#L26-L35)，对 `caisen/` 所有公开函数与 `@app.*` 路由做 AST 参数扫描，禁止新增函数出现 `asof` / `as_of` / `cutoff_replay` 类参数。
   - **过时路径字面量清零**：禁止非归档目录（`caisen/`、`CONSTRAINTS.md`、`README.md`）出现 `"caisen-system"` 字面量（立刻拦截 [`caisen/market.py`](../caisen/market.py#L65,L266,L337) 与 [`README.md`](../README.md#L73) 残留）。
   - **严格 JSON 序列化检查**：[`tests/js/http-client.test.cjs`](../tests/js/http-client.test.cjs) 拒绝非标准 `NaN` JSON；目前仅 [`caisen/api.py`](../caisen/api.py#L139) `_persist_job` 显式传 `allow_nan=False`，应确保 FastAPI 响应也使用严格 `allow_nan=False` 的 JSON 序列化。

---

### 2.3 测试体系补强（契约测试、属性测试、文档同步）

| 现有自然语言要求 | 来源文档 | 可执行的测试转换方案 |
|---|---|---|
| **前后端状态/形态/实验名一致** | `GLOSSARY.md`、`README.md`、`caisen/static/*.js` | **跨语言契约测试（Python + Node）**：在测试中导出后端真源（`PRODUCTION_SCAN_PATTERN_TYPES`、`TERMINAL_PATTERN_STATES`、`_ACTION_ORDER`、`UNIFIED_BULL_FLAG_EXPERIMENTS`、`BOOK_PATTERNS`），通过 `node -e` 读取 `app.js` / `scan-filters.js` / `scan-results.js` / `fixed-backtest-report.js` 校验集合相等（直接消灭 `scan-filters.js:6` 漏掉 `'expired'` 的同类 Bug）；长期应由 `/api/v1/health` 单点下发清单。 |
| **多处形态白名单同步** | `caisen/rules/patterns.v2.json`、`research_config.py:879`、`plans.py:10`、`migration.py:6`、`patterns.py:29` | **注册表一致性测试**：合并为单一权威定义或新增 `tests/test_pattern_registry_consistency.py`，断言各注册表与 `patterns.v2.json` 的集合不变量。 |
| **前缀因果性（禁止未来数据泄露）** | [`CONSTRAINTS.md`](../CONSTRAINTS.md#L10)、[`docs/data-and-validation.md`](data-and-validation.md#L11) | **全形态参数化因果属性测试**：补齐对**全部** `PRODUCTION_SCAN_PATTERN_TYPES` 的统一参数化测试：对截断前缀 `bars[:k]`，验证 (1) 已确认信号核心字段与全量 `bars[:N]` 在 `<= k` 窗口内逐字段一致；(2) `DailyRecognitionSession.append_bar` 增量流与 `recognize_daily_history` 批处理结果等价；(3) 末尾追加极端脉冲 K 线不改写先前已冻结历史事件。 |
| **文档/命令/ADR 与代码一致** | [`AGENTS.md`](../AGENTS.md)、[`CONSTRAINTS.md`](../CONSTRAINTS.md)、[`README.md`](../README.md)、[`docs/adr/*.md`](adr/) | **Doc-Code 同步测试**：校验 `README.md` / `CONSTRAINTS.md` 中的脚本路径真实存在；检查 `GLOSSARY.md` / ADR 状态与默认实验开关一致（例如确认 `triangle_top` 术语标注为已合并历史概念）。 |

---

### 2.4 统一校验入口与 CI / Hooks 收口

目前 [`scripts/check_tests.sh`](../scripts/check_tests.sh) 与 [`.github/workflows/tests.yml`](../.github/workflows/tests.yml) 已建立统一测试入口，但还缺少 Lint、类型检查和全量 JS 语法检查：

1. **统一 `pyproject.toml`**（替代 `pytest.ini`）：
   - 集中配置 `[tool.pytest.ini_options]`（`markers = ["slow: ...", "perf: ..."]`）、`[tool.ruff]`、`[tool.pyright]` / `[tool.mypy]`。
2. **增强 [`scripts/check_tests.sh`](../scripts/check_tests.sh)（支持 `--fast` / 默认全量）**：
   - 增加 `ruff check caisen scripts tests`
   - 增加分区类型检查（`pyright` / `mypy`）
   - 对 `caisen/static/*.js`（排除 `vendor/`）**全量**执行 `node --check`
   - 保留现有 `pytest`（`--fast` 时可 `-m "not slow"`）与 `node --test tests/js/*.test.cjs`
3. **补齐 `.pre-commit-config.yaml`**（本地提交前自动跑 `--fast` 静态门禁，不触网、不读 `/research/`）。

---

## 三、哪些内容必须保留为自然语言，以及如何文档瘦身

### 3.1 必须保留在自然语言中的 5 类信息
1. **思维方法与工程取舍原则**：`AGENTS.md` 中的第一性原理分析、[`docs/agents/domain.md`](agents/domain.md) 领域建模工作法、[`docs/agents/issue-tracker.md`](agents/issue-tracker.md) `.scratch/` 议题协作约定。
2. **产品边界与合规免责声明**：[`CAPABILITY-MAP.md`](../CAPABILITY-MAP.md) 与 [`README.md`](../README.md) 中“不连接券商、不自动下单、`SELL_IF_HELD`、不输出未校准上涨概率”。
3. **原书规则出处与工程阈值归因**：[`docs/rule-source-audit.md`](rule-source-audit.md) 与 [`docs/rule-cards.md`](rule-cards.md) 中区分原书出处与工程经验初值。
4. **架构决策原因与已否决备选方案**：[`docs/adr/*.md`](adr/) 中的 `Considered Options`。
5. **需要人工判断的历史例外授权**：[`CONSTRAINTS.md`](../CONSTRAINTS.md#L32-L50) 中经过用户明确批准的历史基线变更原因与不可测边界说明。

### 3.2 剩余文档瘦身点
- [`CONSTRAINTS.md`](../CONSTRAINTS.md#L20) 第 20 行零散的 `node --check <changed-file.js>` 在收口进 `scripts/check_tests.sh` 后，可统一归入 `scripts/check_tests.sh` 单一入口。
- [`CONSTRAINTS.md`](../CONSTRAINTS.md#L9)“禁止无理由删/跳测试”可由 CI 对比基准测试数或 `ruff` 禁止无 `reason=` 的 `@pytest.mark.skip` 辅助守卫。

---

## 四、分阶段落地优先级路线图（基于 `e031b1204`）

### Phase 1：Quick Wins（1–2 天，零行为变更，高性价比）
1. **修正已暴露的剩余漂移**：
   - 补齐 [`caisen/static/scan-filters.js`](../caisen/static/scan-filters.js#L6) 的 `'expired'`。
   - 清理 [`caisen/market.py`](../caisen/market.py#L65,L266,L337) 与 [`README.md`](../README.md#L73) 中残留的 `caisen-system` 路径。
   - 核实 [`caisen/fixed_backtest.py`](../caisen/fixed_backtest.py#L408) 的 `position_already_open` 与 [`GLOSSARY.md`](../GLOSSARY.md#L83-L89) 的 `triangle_top` 状态标注。
2. **建立 `pyproject.toml` 与 `ruff` 基线**：
   - 将 `pytest.ini` 迁入 `pyproject.toml`，在 `requirements-dev.txt`（或 `pyproject.toml` `[project.optional-dependencies]`）声明 `ruff`、`pyright`/`mypy`；先开启 `ruff`（`E,F,W,I,B`）。
3. **增强 `scripts/check_tests.sh` + 新增 `tests/test_architecture.py`**：
   - 在 `scripts/check_tests.sh` 加入全部 7 个 `caisen/static/*.js` 的 `node --check` 与 `ruff check`。
   - `tests/test_architecture.py` 覆盖：Python↔JS 关键枚举集合对拍、`v16_baseline` 零生产引用、非 `data_refresh.py` 零网络库引用、全局 `asof`/`as_of` 禁止、非归档目录零 `"caisen-system"` 字面量、文档脚本路径可达性。

### Phase 2：Medium-Term（1–2 周，消除静态契约盲区）
1. **引入 Pydantic 请求模型与核心模块静态类型检查**：
   - 在 [`caisen/schemas.py`](../caisen/schemas.py) 定义集中式 `PatternType`、`PatternState`、`ActionCode`、`Timeframe`、`InstrumentKind` 枚举和核心 `TypedDict`；
   - 将 [`caisen/api.py`](../caisen/api.py#L754,L842,L977) 的 `params: dict` 改为 Pydantic `BaseModel`；
   - 在 `schemas.py`、`api.py`、`plans.py`、`decision.py`、`rules/catalog.py`、`research_config.py`、`data_refresh.py`、`runtime_identity.py` 上实现 100% 类型注解并接入 CI。
2. **全形态参数化因果测试**：
   - 覆盖全部 `PRODUCTION_SCAN_PATTERN_TYPES` 的通用前缀因果性 + 批流一致属性测试。

### Phase 3：Structural（中长期，彻底消除多端重复）
1. **前后端单真源清单化**：由 `/api/v1/health` 直接下发完整形态名映射、状态终态集合与行动标签，使 JS 不再手工复制后端枚举。
2. **强类型化 `evidence` 与 `lifecycle` 结构**：统一 `plans.py`、`decision.py`、`fixed_backtest.py`、`structure_boundary.py` 的多次重复解包逻辑。
3. **重计算模块类型补全与索引域隔离**：逐步将类型检查推进到 `daily_incremental.py`、`main_bottoms.py`、`pure_neckline.py`、`pole_patterns.py`、`support_spring.py`，并启用 `GlobalBarIndex` / `WindowBarIndex` `NewType`。
