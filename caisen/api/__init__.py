"""Modular FastAPI package for the Caisen research workbench."""
# pyright: reportPrivateUsage=false

from __future__ import annotations

from .app import _lifespan, app, create_app, home
from .routers.analysis import analysis, pattern_detail
from .routers.backtest import (
    daily_backtest_account,
    daily_backtest_report,
    fixed_backtest_report,
    get_daily_backtest,
    get_fixed_backtest_job,
    list_daily_backtests,
    list_fixed_backtests,
    start_daily_backtest,
    start_fixed_backtest,
)
from .routers.health import health
from .routers.jobs import get_job
from .routers.market_data import start_data_refresh
from .routers.scan import list_scans, scan_results, start_scan
from .runtime import (
    PROJECT_ROOT,
    ROOT,
    ApiRuntimeContext,
    get_runtime,
    set_runtime,
    use_runtime,
)
from .services.backtest import (
    _daily_backtest_worker,
    _recover_daily_backtests,
    _recover_fixed_backtests,
)
from .services.market_data import _refresh_worker
from .services.recognition import (
    DEFAULT_MARKET_RECOGNITION_EXPERIMENT,
    DISPLAY_DERIVATION_VERSION,
    LIFECYCLE_SCHEMA_VERSION,
    MARKET_SCAN_PATTERN_TYPES,
    _bars,
    _decision_patterns_by_timeframe,
    _market_data,
    _recognition_window,
    _resolve_recognition_config,
    _same_day_signal_ids,
    _scan_version_metadata,
    _supported_main_patterns,
)
from .services.scan import (
    _analyze_scan_instrument,
    _create_scan_executor,
    _scan_progress,
    _scan_worker,
)
from .services.state import _load_job_payload, _persist_job, _stop_scan_executors

__all__ = [
    "ApiRuntimeContext",
    "DEFAULT_MARKET_RECOGNITION_EXPERIMENT",
    "DISPLAY_DERIVATION_VERSION",
    "LIFECYCLE_SCHEMA_VERSION",
    "MARKET_SCAN_PATTERN_TYPES",
    "PROJECT_ROOT",
    "ROOT",
    "_analyze_scan_instrument",
    "_bars",
    "_create_scan_executor",
    "_daily_backtest_worker",
    "_decision_patterns_by_timeframe",
    "_lifespan",
    "_load_job_payload",
    "_market_data",
    "_persist_job",
    "_recognition_window",
    "_recover_daily_backtests",
    "_recover_fixed_backtests",
    "_refresh_worker",
    "_resolve_recognition_config",
    "_same_day_signal_ids",
    "_scan_progress",
    "_scan_version_metadata",
    "_scan_worker",
    "_stop_scan_executors",
    "_supported_main_patterns",
    "analysis",
    "app",
    "create_app",
    "daily_backtest_account",
    "daily_backtest_report",
    "fixed_backtest_report",
    "get_daily_backtest",
    "get_fixed_backtest_job",
    "get_job",
    "get_runtime",
    "health",
    "home",
    "list_daily_backtests",
    "list_fixed_backtests",
    "list_scans",
    "pattern_detail",
    "scan_results",
    "set_runtime",
    "start_daily_backtest",
    "start_data_refresh",
    "start_fixed_backtest",
    "start_scan",
    "use_runtime",
]
