"""Backward-compatible re-exports for ``caisen.market_data``."""

from __future__ import annotations

from caisen.market_data.bars import (
    ALIASES,
    MarketDataResult,
    _instrument_metadata,
    _normalize_code,
    audit_market_inventory,
    load_daily_bars,
    load_local_history,
    normalize_bars,
)
from caisen.market_data.calendar import (
    ChinaXSHGCalendar,
    ObservedFridayCalendar,
    _frame_hash,
    _weekly_result,
    aggregate_weekly,
    default_china_calendar,
)
from caisen.market_data.instruments import (
    TICK_RULE_VERSION,
    TICK_SIZE_SOURCE_URLS,
    InstrumentFile,
    _instruments_registry_path,
    discover_instruments,
    resolve_instrument_tick,
)

__all__ = [
    "ALIASES",
    "ChinaXSHGCalendar",
    "InstrumentFile",
    "MarketDataResult",
    "ObservedFridayCalendar",
    "TICK_RULE_VERSION",
    "TICK_SIZE_SOURCE_URLS",
    "_frame_hash",
    "_instrument_metadata",
    "_instruments_registry_path",
    "_normalize_code",
    "_weekly_result",
    "aggregate_weekly",
    "audit_market_inventory",
    "default_china_calendar",
    "discover_instruments",
    "load_daily_bars",
    "load_local_history",
    "normalize_bars",
    "resolve_instrument_tick",
]
