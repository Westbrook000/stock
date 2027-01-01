---
title: 存储层（caisen/storage）
type: module
updated: 2026-12-31
sources:
  - caisen/storage/repository.py
  - caisen/storage/__init__.py
  - caisen/storage/postgres.py
  - caisen/storage/memory.py
  - caisen/storage/models.py
  - caisen/store.py
  - caisen/storage/migrations/versions/0001_initial_schema.py
  - caisen/storage/migrations/versions/0002_neckline_alert_pool.py
  - docs/adr/0007-postgresql-state-and-columnar-market-files.md
  - docs/adr/0012-scan-quality-filters-and-action-pattern-linkage.md
  - docs/adr/0013-intraday-alert-pool-and-stock-monitor-integration.md
---

# 存储层（`caisen/storage/`）

## 一句话摘要

所有应用状态（形态、生命周期事件、扫描任务与结果、颈线快照、提醒池、飞书状态、后台任务、回测报告）通过 `StorageRepository` 接缝持久化到本机 PostgreSQL；行情 OHLCV 保存在本地列式文件（CSV + Parquet 缓存）。

## 接缝与实现

- `caisen/storage/repository.py`：
  - `StorageRepository` Protocol 覆盖形态/生命周期、扫描、任务/回测、颈线快照、提醒池、配置、飞书状态、去重与回调事件等方法；
  - 共享质量筛选辅助：`SMALL_SAMPLE_TOTAL_THRESHOLD=10`、`is_small_sample_scan_run`、`filter_matching_patterns`、`pattern_matches_quality`、`quality_sort_key`、`row_quality_sort_value`；常量 `ACTIVE_QUALITY_PATTERN_TYPES`、`QUALITY_SORT_KEYS`、`LINKED_ACTION_TYPES`；
  - 生命周期事件拆分与校验（`extract_lifecycle_event_rows`、`validate_lifecycle_event_batch`、`LifecycleEventConflict`）、扫描行规范化（`normalize_scan_result_row`）与扫描行 watch label 逻辑。
- 生产实现：`caisen/storage/postgres.py:PostgresStorageRepository`（SQLAlchemy 2.0 + psycopg v3，默认 URL `postgresql+psycopg://localhost:5432/caisen`）。
- 内存实现：`caisen/storage/memory.py:InMemoryStorageRepository`，与 Postgres 语义对齐，用于无库测试。
- 选择与门面：`caisen/storage/__init__.py:resolve_repository()` 读取 `CAISEN_DATABASE_URL` 并缓存；`caisen/store.py` 薄 typed facade。

## 表结构（16 张业务表 + Alembic 版本表）

迁移：`alembic.ini` → `caisen/storage/migrations`；`versions/0001_initial_schema.py` 与 `versions/0002_neckline_alert_pool.py`。

### 0001 初始表（9）

| 表 | 作用 |
|---|---|
| `patterns` | 最新形态 payload（JSONB） |
| `pattern_snapshots` | `(pattern_id, data_version)` 形态快照 |
| `pattern_lifecycle_events` | append-only 生命周期事件，PK `(analysis_batch_id, instance_id, event_sequence)` |
| `pattern_lifecycle_event_aliases` | 事件与 pattern_id 别名关联 |
| `jobs` | 通用任务状态与 payload |
| `backtests` | 历史回测记录 |
| `scan_runs` | 扫描运行、参数、进度、inventory、规则版本 |
| `scan_results` | 扫描结果行，PK `(run_id, ordinal)`，FK 级联；JSONB patterns/payload 与质量/过滤查询 |
| `migration_runs` | 一次性迁移标记 |

### 0002 颈线提醒池表（6）

| 表 | 作用 / 关键列 |
|---|---|
| `neckline_snapshots` | PK `(run_id, code)`，FK `scan_runs.run_id ON DELETE CASCADE`；`action`、`mode`、`pattern_id`、`latest_date`、价格字段（entry/stop/structure_exit/measured_target/reward_risk/frozen_neckline/required_close/pullback_upper_edge/distance_atr）、`quality_json`、`geometry_json`、`watch_labels_json`；写入 `ON CONFLICT DO NOTHING` 不可变；索引 `(run_id, mode)` |
| `alert_pool_entries` | PK `code`；`mode`、`source_run_id`、`enrolled_at/trading_date/via`、`sync_status`、`status`、`removal_reason`、`conflict_detail`、`upper_price`、`lower_price`、`note` 等；索引 `status` |
| `alert_pool_config` | PK `config_key`，`config_json` JSONB |
| `feishu_delivery_state` | PK `state_key`，`main_message_id`、`last_run_id`、`meta_json` |
| `alert_dedup_ledger` | PK `(signal_key, trading_date, alert_kind)`，`message_id` |
| `feishu_callback_events` | PK `event_id`，`action_kind`、`operator_id`、`result_json` |

## 仓储方法要点

- 扫描：`create_scan_run`、`update_scan_run`、`list_scan_runs(include_small=False)`、`delete_scan_run`、`save_scan_result`、`rank_saved_scan_results`、`interrupt_active_scan_runs`、`import_legacy_scan_jobs`、`compact_completed_scan_job`。
- 扫描查询：`query_scan_results(...)` 接受 `quality_filters`、`sort` 等；action 为 `CONSIDER_BUY`/`WATCH` 且存在 pattern_types/timeframes/质量条件时要求同一形态 `decision_pattern=true`（Action-Shape Linkage）；支持 7 个质量排序键（缺失值最后）；排序键非法抛 `ValueError("invalid scan result sort")`。
- 提醒池/飞书：`query_neckline_1d_candidates`、`save_neckline_snapshots`、`list/get_neckline_snapshot`、`list/get/upsert/mark_removed alert_pool_entry`、`get/save_alert_pool_config`、`get/save_feishu_delivery_state`、`has/record_alert_dedup`、`record_callback_event_if_new`。
- 形态/生命周期：`save_patterns` 事务内写 snapshots/patterns 与 append-only 事件，不可变字段冲突抛 `LifecycleEventConflict`。

## 测试与出处

- `tests/test_storage_unit.py`、`tests/test_storage_postgres.py`、`tests/test_store.py`、`tests/test_scan_summary_storage.py`、`tests/test_scan_quality_filters_api.py`、`tests/test_neckline_storage.py`、`tests/test_migration.py`。
