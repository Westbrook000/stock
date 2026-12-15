"""Typed adapters over legacy grandfathered modules for strict pyright compliance."""
# pyright: reportUnknownVariableType=false, reportPrivateUsage=false, reportMissingTypeStubs=false

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, cast

import numpy as _np
import pandas as _pd

from caisen import RULE_VERSION, __version__  # pyright: ignore[reportUnknownVariableType]
from caisen.market_data.refresh import refresh_one as _raw_refresh_one  # pyright: ignore[reportUnknownVariableType]
from caisen.pattern_engine.session import (  # pyright: ignore[reportUnknownVariableType]
    ENGINE_VERSION as _RAW_DAILY_ENGINE_VERSION,
    SOURCE_RULE_VERSION as _RAW_DAILY_SOURCE_RULE_VERSION,
    recognize_daily_history as _raw_recognize_daily_history,
    recognize_weekly_history as _raw_recognize_weekly_history,
)
from caisen.decision import (  # pyright: ignore[reportUnknownVariableType]
    _label as _raw_pattern_display_label,
    rank_scan_results as _raw_rank_scan_results,
    synthesize_decision as _raw_synthesize_decision,
)
from caisen.backtest import (  # pyright: ignore[reportUnknownVariableType]
    STRATEGY_VERSION as _RAW_FIXED_STRATEGY_VERSION,
    TARGET_METHOD as _RAW_FIXED_TARGET_METHOD,
    _signal_pattern_payloads as _raw_signal_pattern_payloads,
)
from caisen.market_data import (  # pyright: ignore[reportUnknownVariableType]
    TICK_RULE_VERSION as _RAW_TICK_RULE_VERSION,
    InstrumentFile as _RawInstrumentFile,
    aggregate_weekly as _raw_aggregate_weekly,
    default_china_calendar as _raw_default_china_calendar,
    discover_instruments as _raw_discover_instruments,
    load_daily_bars as _raw_load_daily_bars,
)
from caisen.migration import (  # pyright: ignore[reportUnknownVariableType]
    SUPPORTED_NEW_PATH_TYPES as _RAW_SUPPORTED_NEW_PATH_TYPES,
    migration_status as _raw_migration_status,
)
from caisen.pattern_engine.patterns import (  # pyright: ignore[reportUnknownVariableType]
    BOOK_PATTERNS as _RAW_BOOK_PATTERNS,
    current_pattern_snapshot as _raw_current_pattern_snapshot,
    detect_patterns as _raw_detect_patterns,
)
from caisen.plans import (  # pyright: ignore[reportUnknownVariableType]
    BUY_CANDIDATE_PATTERN_TYPES as _RAW_BUY_CANDIDATE_PATTERN_TYPES,
    build_trade_plan as _raw_build_trade_plan,
)
from caisen.research_config import (  # pyright: ignore[reportUnknownVariableType]
    MARKET_RECOGNITION_EXPERIMENT as _RAW_MARKET_RECOGNITION_EXPERIMENT,
    PRODUCTION_SCAN_PATTERN_TYPES as _RAW_PRODUCTION_SCAN_PATTERN_TYPES,
    UNIFIED_BULL_FLAG_EXPERIMENTS as _RAW_UNIFIED_BULL_FLAG_EXPERIMENTS,
    recognition_experiment as _raw_recognition_experiment,
    resolve_named_experiment as _raw_resolve_named_experiment,
)
from caisen.market_data.snapshot import (  # pyright: ignore[reportUnknownVariableType]
    SNAPSHOT_DATE as _RAW_SNAPSHOT_DATE,
    SNAPSHOT_ID as _RAW_SNAPSHOT_ID,
    default_snapshot_root as _raw_default_snapshot_root,
)
from caisen.runtime_identity import (  # pyright: ignore[reportUnknownVariableType]
    LOADED_SOURCE_IDENTITY as _RAW_LOADED_SOURCE_IDENTITY,
)
from caisen.scan_summary import (  # pyright: ignore[reportUnknownVariableType]
    pattern_thumbnail as _raw_pattern_thumbnail,
    representative_patterns as _raw_representative_patterns,
    scan_summary as _raw_scan_summary,
)
from caisen.store import (  # pyright: ignore[reportUnknownVariableType]
    beijing_now_iso as _raw_beijing_now_iso,
    beijing_now_str as _raw_beijing_now_str,
    connect as _raw_connect,
    create_scan_run as _raw_create_scan_run,
    get_job as _raw_get_job,
    get_scan_run as _raw_get_scan_run,
    import_legacy_scan_jobs as _raw_import_legacy_scan_jobs,
    interrupt_active_scan_runs as _raw_interrupt_active_scan_runs,
    list_jobs as _raw_list_jobs,
    list_scan_runs as _raw_list_scan_runs,
    query_scan_results as _raw_query_scan_results,
    rank_saved_scan_results as _raw_rank_saved_scan_results,
    save_job as _raw_save_job,
    save_scan_result as _raw_save_scan_result,
    scan_result_count as _raw_scan_result_count,
    update_scan_run as _raw_update_scan_run,
)
from caisen.pattern_engine.structure_boundary import (  # pyright: ignore[reportUnknownVariableType]
    JOINT_LIFECYCLE_SCHEMA_VERSION as _RAW_JOINT_LIFECYCLE_SCHEMA_VERSION,
)

np: Any = _np
pd: Any = _pd

APP_RULE_VERSION: str = RULE_VERSION
APP_VERSION: str = __version__
DAILY_ENGINE_VERSION: str = cast(str, _RAW_DAILY_ENGINE_VERSION)
DAILY_SOURCE_RULE_VERSION: str = _RAW_DAILY_SOURCE_RULE_VERSION
TICK_RULE_VERSION: str = cast(str, _RAW_TICK_RULE_VERSION)
FIXED_STRATEGY_VERSION: str = cast(str, _RAW_FIXED_STRATEGY_VERSION)
FIXED_TARGET_METHOD: str = cast(str, _RAW_FIXED_TARGET_METHOD)
JOINT_LIFECYCLE_SCHEMA_VERSION: str = cast(str, _RAW_JOINT_LIFECYCLE_SCHEMA_VERSION)
SNAPSHOT_DATE: str = cast(str, _RAW_SNAPSHOT_DATE)
SNAPSHOT_ID: str = cast(str, _RAW_SNAPSHOT_ID)
LOADED_SOURCE_IDENTITY: Dict[str, Any] = cast(Dict[str, Any], _RAW_LOADED_SOURCE_IDENTITY)
BOOK_PATTERNS: Dict[str, Any] = cast(Dict[str, Any], _RAW_BOOK_PATTERNS)
SUPPORTED_NEW_PATH_TYPES: Tuple[str, ...] = tuple(cast(Iterable[str], _RAW_SUPPORTED_NEW_PATH_TYPES))
BUY_CANDIDATE_PATTERN_TYPES: Tuple[str, ...] = tuple(cast(Iterable[str], _RAW_BUY_CANDIDATE_PATTERN_TYPES))
MARKET_RECOGNITION_EXPERIMENT: str = cast(str, _RAW_MARKET_RECOGNITION_EXPERIMENT)
PRODUCTION_SCAN_PATTERN_TYPES: Tuple[str, ...] = tuple(cast(Iterable[str], _RAW_PRODUCTION_SCAN_PATTERN_TYPES))
UNIFIED_BULL_FLAG_EXPERIMENTS: Tuple[str, ...] = tuple(cast(Iterable[str], _RAW_UNIFIED_BULL_FLAG_EXPERIMENTS))

InstrumentFile: Any = _RawInstrumentFile
aggregate_weekly: Callable[..., Any] = cast(Callable[..., Any], _raw_aggregate_weekly)
default_china_calendar: Callable[[], Any] = cast(Callable[[], Any], _raw_default_china_calendar)
discover_instruments: Callable[[str], List[Any]] = cast(Callable[[str], List[Any]], _raw_discover_instruments)
load_daily_bars: Callable[..., Any] = cast(Callable[..., Any], _raw_load_daily_bars)
recognize_daily_history: Callable[..., Dict[str, Any]] = cast(
    Callable[..., Dict[str, Any]], _raw_recognize_daily_history
)
recognize_weekly_history: Callable[..., Dict[str, Any]] = cast(
    Callable[..., Dict[str, Any]], _raw_recognize_weekly_history
)
current_pattern_snapshot: Callable[[List[Any]], List[Any]] = cast(
    Callable[[List[Any]], List[Any]], _raw_current_pattern_snapshot
)
detect_patterns: Callable[..., List[Any]] = cast(Callable[..., List[Any]], _raw_detect_patterns)
migration_status: Callable[[], Dict[str, Any]] = cast(Callable[[], Dict[str, Any]], _raw_migration_status)
pattern_display_label: Callable[[Any], str] = cast(Callable[[Any], str], _raw_pattern_display_label)
rank_scan_results: Callable[[List[Dict[str, Any]]], List[Dict[str, Any]]] = cast(
    Callable[[List[Dict[str, Any]]], List[Dict[str, Any]]], _raw_rank_scan_results
)
synthesize_decision: Callable[..., Dict[str, Any]] = cast(Callable[..., Dict[str, Any]], _raw_synthesize_decision)
signal_pattern_payloads: Callable[[Dict[str, Any]], List[Tuple[Optional[str], Any]]] = cast(
    Callable[[Dict[str, Any]], List[Tuple[Optional[str], Any]]], _raw_signal_pattern_payloads
)
build_trade_plan: Callable[..., Dict[str, Any]] = cast(Callable[..., Dict[str, Any]], _raw_build_trade_plan)
recognition_experiment: Callable[[Any], Any] = cast(Callable[[Any], Any], _raw_recognition_experiment)
resolve_named_experiment: Callable[[Optional[str]], Any] = cast(
    Callable[[Optional[str]], Any], _raw_resolve_named_experiment
)
default_snapshot_root: Callable[[], Any] = cast(Callable[[], Any], _raw_default_snapshot_root)
pattern_thumbnail: Callable[..., Optional[Dict[str, Any]]] = cast(
    Callable[..., Optional[Dict[str, Any]]], _raw_pattern_thumbnail
)
representative_patterns: Callable[..., List[Dict[str, Any]]] = cast(
    Callable[..., List[Dict[str, Any]]], _raw_representative_patterns
)
scan_summary: Callable[[Dict[str, Any]], Dict[str, Any]] = cast(
    Callable[[Dict[str, Any]], Dict[str, Any]], _raw_scan_summary
)
refresh_one: Callable[[str, str, str], Dict[str, Any]] = cast(
    Callable[[str, str, str], Dict[str, Any]], _raw_refresh_one
)

beijing_now_iso: Callable[[], str] = _raw_beijing_now_iso
beijing_now_str: Callable[[], str] = _raw_beijing_now_str
connect: Callable[..., Any] = cast(Callable[..., Any], _raw_connect)
create_scan_run: Callable[..., Any] = cast(Callable[..., Any], _raw_create_scan_run)
store_get_job: Callable[[str], Optional[Dict[str, Any]]] = cast(
    Callable[[str], Optional[Dict[str, Any]]], _raw_get_job
)
get_scan_run: Callable[[str], Optional[Dict[str, Any]]] = cast(
    Callable[[str], Optional[Dict[str, Any]]], _raw_get_scan_run
)
import_legacy_scan_jobs: Callable[[], Any] = cast(Callable[[], Any], _raw_import_legacy_scan_jobs)
interrupt_active_scan_runs: Callable[[], Any] = cast(Callable[[], Any], _raw_interrupt_active_scan_runs)
list_jobs: Callable[..., Tuple[List[Dict[str, Any]], int]] = cast(
    Callable[..., Tuple[List[Dict[str, Any]], int]], _raw_list_jobs
)
list_scan_runs: Callable[..., Tuple[List[Dict[str, Any]], int]] = cast(
    Callable[..., Tuple[List[Dict[str, Any]], int]], _raw_list_scan_runs
)
query_scan_results: Callable[..., Tuple[List[Dict[str, Any]], int]] = cast(
    Callable[..., Tuple[List[Dict[str, Any]], int]], _raw_query_scan_results
)
rank_saved_scan_results: Callable[[str, Sequence[int]], Any] = cast(
    Callable[[str, Sequence[int]], Any], _raw_rank_saved_scan_results
)
save_job: Callable[[str, Dict[str, Any]], Any] = cast(Callable[[str, Dict[str, Any]], Any], _raw_save_job)
save_scan_result: Callable[[str, int, Dict[str, Any]], Any] = cast(
    Callable[[str, int, Dict[str, Any]], Any], _raw_save_scan_result
)
scan_result_count: Callable[[str], int] = cast(Callable[[str], int], _raw_scan_result_count)
update_scan_run: Callable[..., Any] = cast(Callable[..., Any], _raw_update_scan_run)


def get_run_daily_research() -> Callable[..., Dict[str, Any]]:
    from caisen.backtest import run_daily_research as _raw_run_daily_research

    return cast(Callable[..., Dict[str, Any]], _raw_run_daily_research)


def get_resolve_daily_research_config() -> Callable[..., Dict[str, Any]]:
    from caisen.backtest import (
        resolve_daily_research_config as _raw_resolve_daily_research_config,
    )

    return cast(Callable[..., Dict[str, Any]], _raw_resolve_daily_research_config)
