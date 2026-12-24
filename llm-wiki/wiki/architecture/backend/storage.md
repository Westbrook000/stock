---
title: 存储层（caisen/storage）
type: module
updated: 2026-12-24
sources:
  - caisen/storage/repository.py
  - caisen/storage/__init__.py
  - caisen/storage/postgres.py
  - caisen/storage/memory.py
  - caisen/storage/models.py
  - caisen/store.py
  - docs/adr/0007-postgresql-state-and-columnar-market-files.md
---

# 存储层（`caisen/storage/`）

## 一句话摘要

所有应用状态（形态、生命周期事件、扫描任务与结果、后台任务、回测报告）通过 `StorageRepository` 缝持久化到本机 PostgreSQL；行情 OHLCV 仍保存在本地列式文件（CSV + Parquet 缓存），不写入数据库（ADR 0007）。

## 接缝与实现

- `caisen/storage/repository.py:StorageRepository`：`@runtime_checkable Protocol`，按领域方法组织（`save_pattern(s)`、`get_lifecycle_events`、`create_scan_run`、`save_scan_result`、`query_scan_results`、`save_job`、`save_backtest` 等），不暴露裸 SQL。
- 生产实现：`caisen/storage/postgres.py:PostgresStorageRepository`（默认 `create_engine(url, pool_pre_ping=True)`）。
- 测试实现：`caisen/storage/memory.py:InMemoryStorageRepository`，行为与 Postgres 对齐，测试 autouse fixture 默认使用。
- 选择与兼容门面：`caisen/storage/__init__.py:resolve_repository()` 读取 `CAISEN_DATABASE_URL`（默认 `postgresql+psycopg://localhost:5432/caisen`）并缓存；`caisen/store.py` 是薄 typed facade，调用方经它访问。

## 表结构（`models.py`）

| 表 | 作用 |
|---|---|
| `patterns` | 最新形态 payload（JSONB） |
| `pattern_snapshots` | `(pattern_id, data_version)` 形态快照 |
| `pattern_lifecycle_events` | append-only 生命周期事件，PK `(analysis_batch_id, instance_id, event_sequence)` |
| `pattern_lifecycle_event_aliases` | 事件与 pattern_id 别名关联 |
| `jobs` | 通用任务状态与 payload（GIN 索引） |
| `backtests` | 历史回测记录 |
| `scan_runs` | 扫描运行、参数、进度、inventory、规则版本 |
| `scan_results` | 扫描结果行，PK `(run_id, ordinal)`，外键级联到 `scan_runs` |
| `migration_runs` | 一次性迁移标记 |

迁移由 Alembic 管理：`alembic.ini` 指向 `caisen/storage/migrations`（初始版本 `versions/0001_initial_schema.py`）；env 读取 `sqlalchemy.url` → `CAISEN_DATABASE_URL` → 默认 URL，并归一化为 `postgresql+psycopg://`。

## 关键行为与不变量

- 生命周期事件只追加、不可变：`extract_lifecycle_event_rows` 从形态 evidence 的 `joint_lifecycle` 拆分事件并做批内校验；写入时若与已有同主键事件不可变字段冲突，抛出 `LifecycleEventConflict`。
- `normalize_scan_result_row` 调用 `scan_summary` 生成精简结果行；查询过滤/排序在数据库侧完成（搜索 code/name、action/category/kind、pattern/timeframe JSONB、watch label kinds）。
- `save_scan_result` upsert + `rank_saved_scan_results` 重排 ordinal；`interrupt_active_scan_runs` 把重启前未完成任务标为 interrupted。
- 时间统一北京时区（`BEIJING_TZ`、`beijing_now_*`）；`canonical_json` 禁止 NaN。

## 现状与差异

- `pattern_lifecycle_events`/`pattern_snapshots` 在数据库和 `InMemoryStorageRepository` 中已有实现，但 API 当前主要读写 `scan_runs`、`scan_results`、`jobs`；形态证据以扫描结果/分析响应为主。
- `caisen/migration.py` 与 `docs/adr/0007` 提到的一次性 SQLite 历史迁移入口需要单独运行，服务启动的 `_import_legacy_scan_jobs` 是把旧 `jobs` 表中的 legacy 扫描导入 `scan_runs`。
- README 提到的 `caisen_test` 集成测试库由 `tests/test_storage_postgres.py` 使用；缺库时按 conftest 约定不会静默替换为内存实现。

## 测试与出处

- 单元与集成：`tests/test_storage_unit.py`、`tests/test_storage_postgres.py`、`tests/test_store.py`、`tests/test_scan_summary_storage.py`、`tests/test_migration.py`。
- 迁移：`alembic.ini`、`caisen/storage/migrations/`。
