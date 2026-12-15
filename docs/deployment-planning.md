# Deployment and Containerization Planning

Local development runs natively on macOS without mandatory container orchestration. All application state is isolated behind `caisen.storage.StorageRepository` and configured via environment variables so future containerized or cloud deployments require no code changes.

## Environment Variables

| Variable | Default (Local Native) | Purpose |
|---|---|---|
| `CAISEN_DATABASE_URL` | `postgresql+psycopg://localhost:5432/caisen` | Primary PostgreSQL 17 connection string (`psycopg` v3 driver). |
| `CAISEN_TEST_DATABASE_URL` | `postgresql+psycopg://localhost:5432/caisen_test` | Isolated PostgreSQL 17 test database used by integration tests. |
| `CAISEN_DB` | `state/caisen.sqlite3` | Legacy SQLite fallback path used only by backward-compatibility tests and one-time migration (`scripts/migrate_sqlite_to_postgres.py`). |
| `CAISEN_MARKET_ROOT` | Repository `data/` root | Directory containing local OHLCV CSV/Parquet market data and frozen research snapshot manifests. |

## Target Production Topology (Docker Compose / Cloud)

```
+-----------------------+       CAISEN_DATABASE_URL       +-------------------------+
|  caisen-api           | ------------------------------> |  postgres (PG 17)       |
|  (FastAPI + static    |                                 |  volume: pgdata         |
|   frontend build)     |                                 +-------------------------+
+-----------------------+                                              ^
        | (ro)                                                         |
        v                                                              |
+-----------------------+       (rw)                      +-------------------------+
|  market-data volume   | <------------------------------ |  caisen-refresh-worker  |
|  (CSV / Parquet)      |                                 |  (Cron / AkShare sync)  |
+-----------------------+                                 +-------------------------+
```

1. **Application Service (`caisen-api`)**:
   - Single image running `uvicorn caisen.api:app` and serving the pre-built `frontend/dist` static bundle.
   - Runs `alembic upgrade head` on release/startup before serving traffic.
   - Mounts the market data volume read-only (`:ro`) and connects to PostgreSQL via `CAISEN_DATABASE_URL`.
2. **State Database (`postgres`)**:
   - PostgreSQL 17 with a persistent volume (`pgdata`) and automated logical backups (`pg_dump`).
   - Stores `patterns`, `pattern_snapshots`, `pattern_lifecycle_events`, `pattern_lifecycle_event_aliases`, `jobs`, `backtests`, `scan_runs`, `scan_results`, and `migration_runs`.
3. **Scheduled Refresh Worker (`caisen-refresh-worker`)**:
   - Cron-triggered container sharing the same image and `CAISEN_MARKET_ROOT` volume (`:rw`) to perform incremental AkShare OHLCV refreshes and Parquet cache updates without blocking API request workers.

## One-Time Historical Migration

Before switching a native or containerized deployment from SQLite to PostgreSQL:

```sh
alembic upgrade head
python scripts/migrate_sqlite_to_postgres.py \
  --source state/caisen.sqlite3 \
  --target "$CAISEN_DATABASE_URL"
```

The migration script is idempotent (`ON CONFLICT DO NOTHING`) and verifies table row counts, **Consumed Boundary Phase** lifecycle event sequences, and per-run SHA-256 scan result digests before exiting.
