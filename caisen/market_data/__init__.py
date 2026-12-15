"""Cohesive market data domain module: discovery, calendar, Parquet-cached bars, refresh, and snapshots."""

from __future__ import annotations

from .bars import (
    ALIASES,
    PARQUET_CACHE_VERSION,
    MarketDataResult,
    audit_market_inventory,
    invalidate_parquet_cache,
    load_daily_bars,
    load_local_history,
    normalize_bars,
)
from .calendar import (
    ChinaXSHGCalendar,
    ObservedFridayCalendar,
    aggregate_weekly,
    default_china_calendar,
)
from .instruments import (
    TICK_RULE_VERSION,
    TICK_SIZE_SOURCE_URLS,
    InstrumentFile,
    discover_instruments,
    resolve_instrument_tick,
)
from .refresh import (
    PROVIDER_RETRY_ATTEMPTS,
    PROVIDER_RETRY_BASE_SECONDS,
    SOURCE_NAME,
    ProviderRetriesExhausted,
    fetch_history,
    refresh_one,
)
from .snapshot import (
    FOLDERS,
    MANIFEST,
    PROJECT,
    REGISTRY,
    SNAPSHOT_DATE,
    SNAPSHOT_ID,
    UNIVERSE,
    capture_snapshot,
    default_snapshot_root,
    verify_snapshot,
)

__all__ = [
    "ALIASES",
    "ChinaXSHGCalendar",
    "FOLDERS",
    "InstrumentFile",
    "MANIFEST",
    "MarketDataResult",
    "ObservedFridayCalendar",
    "PARQUET_CACHE_VERSION",
    "PROJECT",
    "PROVIDER_RETRY_ATTEMPTS",
    "PROVIDER_RETRY_BASE_SECONDS",
    "ProviderRetriesExhausted",
    "REGISTRY",
    "SNAPSHOT_DATE",
    "SNAPSHOT_ID",
    "SOURCE_NAME",
    "TICK_RULE_VERSION",
    "TICK_SIZE_SOURCE_URLS",
    "UNIVERSE",
    "aggregate_weekly",
    "audit_market_inventory",
    "capture_snapshot",
    "default_china_calendar",
    "default_snapshot_root",
    "discover_instruments",
    "fetch_history",
    "invalidate_parquet_cache",
    "load_daily_bars",
    "load_local_history",
    "normalize_bars",
    "refresh_one",
    "resolve_instrument_tick",
    "verify_snapshot",
]
