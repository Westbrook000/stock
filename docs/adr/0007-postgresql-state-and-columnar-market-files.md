# PostgreSQL State Storage and Columnar Market Files

We are replacing SQLite with local native PostgreSQL (`psycopg` v3, SQLAlchemy 2.0, and Alembic) for all application state, scan runs and results, pattern lifecycle events, background jobs, and backtest reports, while keeping historical OHLCV market bars in local columnar files (CSV transitioning to Parquet cache). This eliminates SQLite multi-process write lock contention and enables relational/JSONB queries across scan results without paying row-deserialization overhead when loading 1,000+ instruments into NumPy arrays.

## Considered Options

- **Keep SQLite + add Parquet**: Rejected because concurrent scan/backtest workers and API jobs still contend on SQLite write locks and lack structured JSONB indexing for rich scan/report queries.
- **Put OHLCV bars inside PostgreSQL (or TimescaleDB)**: Rejected for now because pattern scanning reads full multi-year price matrices into contiguous NumPy arrays, where local columnar files are simpler and faster than row-oriented SQL reads.
- **Mandate Docker Compose locally**: Rejected for local development to keep day-to-day startup native and lightweight; connection configuration uses `CAISEN_DATABASE_URL` so containerized/cloud deployment can be layered on cleanly later.

## Consequences

- Local development requires a native PostgreSQL instance (e.g., Homebrew `postgresql@17`) and an isolated `caisen_test` database for integration tests.
- All persistence callers must cross a `StorageRepository` seam rather than issuing raw `sqlite3` queries, and a one-time migration script is required to import existing `state/caisen.sqlite3` history.
