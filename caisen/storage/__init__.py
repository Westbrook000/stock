"""Deep storage module providing StorageRepository, InMemoryStorageRepository, and PostgresStorageRepository."""

from __future__ import annotations

import os
from collections.abc import Generator
from contextlib import contextmanager

from .memory import InMemoryStorageRepository
from .models import (
    AlertDedupRow,
    AlertPoolConfigRow,
    AlertPoolEntryRow,
    BacktestRow,
    Base,
    CallbackEventRow,
    FeishuDeliveryStateRow,
    JobRow,
    MigrationRunRow,
    NecklineSnapshotRow,
    PatternLifecycleEventAliasRow,
    PatternLifecycleEventRow,
    PatternRow,
    PatternSnapshotRow,
    ScanResultRow,
    ScanRunRow,
)
from .postgres import PostgresStorageRepository, normalize_postgres_url
from .repository import (
    BEIJING_TZ,
    DEFAULT_DATABASE_URL,
    UNSET,
    LifecycleEventConflict,
    StorageRepository,
    beijing_now,
    beijing_now_iso,
    beijing_now_str,
)

_explicit_repository: StorageRepository | None = None
_postgres_cache: dict[str, PostgresStorageRepository] = {}


def set_repository(repo: StorageRepository | None) -> None:
    """Override the process-wide StorageRepository (pass None to restore env-based routing)."""
    global _explicit_repository
    _explicit_repository = repo


@contextmanager
def use_repository(repo: StorageRepository) -> Generator[StorageRepository, None, None]:
    """Temporarily bind a StorageRepository for the duration of a context block."""
    global _explicit_repository
    previous = _explicit_repository
    _explicit_repository = repo
    try:
        yield repo
    finally:
        _explicit_repository = previous


def clear_repository_cache() -> None:
    """Dispose and clear cached PostgresStorageRepository instances."""
    for repo in _postgres_cache.values():
        repo.dispose()
    _postgres_cache.clear()


def resolve_repository() -> StorageRepository:
    """Return the active StorageRepository (explicit override or PostgreSQL)."""
    if _explicit_repository is not None:
        return _explicit_repository
    db_url = (os.environ.get("CAISEN_DATABASE_URL") or "").strip()
    normalized = normalize_postgres_url(db_url or DEFAULT_DATABASE_URL)
    repo = _postgres_cache.get(normalized)
    if repo is None:
        repo = PostgresStorageRepository(normalized)
        _postgres_cache[normalized] = repo
    return repo


__all__ = [
    "AlertDedupRow",
    "AlertPoolConfigRow",
    "AlertPoolEntryRow",
    "BEIJING_TZ",
    "BacktestRow",
    "Base",
    "CallbackEventRow",
    "DEFAULT_DATABASE_URL",
    "FeishuDeliveryStateRow",
    "InMemoryStorageRepository",
    "JobRow",
    "LifecycleEventConflict",
    "MigrationRunRow",
    "NecklineSnapshotRow",
    "PatternLifecycleEventAliasRow",
    "PatternLifecycleEventRow",
    "PatternRow",
    "PatternSnapshotRow",
    "PostgresStorageRepository",
    "ScanResultRow",
    "ScanRunRow",
    "StorageRepository",
    "UNSET",
    "beijing_now",
    "beijing_now_iso",
    "beijing_now_str",
    "clear_repository_cache",
    "normalize_postgres_url",
    "resolve_repository",
    "set_repository",
    "use_repository",
]
