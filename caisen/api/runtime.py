"""Runtime dependency container and context management for the Caisen API."""
# pyright: reportUnknownVariableType=false, reportPrivateUsage=false, reportMissingTypeStubs=false

from __future__ import annotations

import os
import threading
import time
from collections.abc import Generator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, cast

from caisen.backtest import (  # pyright: ignore[reportUnknownVariableType]
    resolve_daily_research_config as _raw_resolve_daily_research_config,
    run_daily_research as _raw_run_daily_research,
)
from caisen.decision import (  # pyright: ignore[reportUnknownVariableType]
    synthesize_decision as _raw_synthesize_decision,
)
from caisen.market_data import (  # pyright: ignore[reportUnknownVariableType]
    aggregate_weekly as _raw_aggregate_weekly,
    default_china_calendar as _raw_default_china_calendar,
    discover_instruments as _raw_discover_instruments,
    load_daily_bars as _raw_load_daily_bars,
)
from caisen.market_data.names import update_symbol_names as _raw_update_symbol_names
from caisen.market_data.refresh import (  # pyright: ignore[reportUnknownVariableType]
    refresh_one as _raw_refresh_one,
)
from caisen.market_data.snapshot import (  # pyright: ignore[reportUnknownVariableType]
    default_snapshot_root as _raw_default_snapshot_root,
)
from caisen.pattern_engine.patterns import (  # pyright: ignore[reportUnknownVariableType]
    current_pattern_snapshot as _raw_current_pattern_snapshot,
    detect_patterns as _raw_detect_patterns,
)
from caisen.pattern_engine.session import (  # pyright: ignore[reportUnknownVariableType]
    recognize_daily_history as _raw_recognize_daily_history,
    recognize_weekly_history as _raw_recognize_weekly_history,
)
from caisen.research_config import (  # pyright: ignore[reportUnknownVariableType]
    recognition_experiment as _raw_recognition_experiment,
    resolve_named_experiment as _raw_resolve_named_experiment,
)
from caisen.runtime_identity import (  # pyright: ignore[reportUnknownVariableType]
    LOADED_SOURCE_IDENTITY as _RAW_LOADED_SOURCE_IDENTITY,
)
from caisen.store import (  # pyright: ignore[reportUnknownVariableType]
    create_scan_run as _raw_create_scan_run,
    save_job as _raw_save_job,
    update_scan_run as _raw_update_scan_run,
)

ROOT: str = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


@dataclass
class ApiRuntimeContext:
    """Configurable runtime dependencies and mutable job state for the Caisen API."""

    root: str = field(default_factory=lambda: ROOT)
    project_root: Path = field(default_factory=lambda: PROJECT_ROOT)
    jobs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    fixed_backtest_jobs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    daily_backtest_jobs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    jobs_lock: threading.Lock = field(default_factory=threading.Lock)
    active_scan_executors: Dict[ProcessPoolExecutor, threading.Event] = field(default_factory=dict)
    scan_executors_lock: threading.Lock = field(default_factory=threading.Lock)

    loaded_source_identity: Dict[str, Any] = field(
        default_factory=lambda: dict(cast(Dict[str, Any], _RAW_LOADED_SOURCE_IDENTITY))
    )

    # Market data & calendar
    discover_instruments: Callable[[str], List[Any]] = cast(
        Callable[[str], List[Any]], _raw_discover_instruments
    )
    load_daily_bars: Callable[..., Any] = cast(Callable[..., Any], _raw_load_daily_bars)
    aggregate_weekly: Callable[..., Any] = cast(Callable[..., Any], _raw_aggregate_weekly)
    default_china_calendar: Callable[[], Any] = cast(Callable[[], Any], _raw_default_china_calendar)
    market_data: Optional[Callable[[str, str], Any]] = None
    refresh_one: Callable[[str, str, str], Dict[str, Any]] = cast(
        Callable[[str, str, str], Dict[str, Any]], _raw_refresh_one
    )
    update_symbol_names: Callable[[str], Dict[str, Any]] = cast(
        Callable[[str], Dict[str, Any]], _raw_update_symbol_names
    )
    default_snapshot_root: Callable[[], Path] = _raw_default_snapshot_root

    # Pattern recognition & decision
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
    synthesize_decision: Callable[..., Dict[str, Any]] = cast(
        Callable[..., Dict[str, Any]], _raw_synthesize_decision
    )
    resolve_named_experiment: Callable[[Optional[str]], Any] = cast(
        Callable[[Optional[str]], Any], _raw_resolve_named_experiment
    )
    recognition_experiment: Callable[[Any], Any] = cast(
        Callable[[Any], Any], _raw_recognition_experiment
    )

    # Scan & analysis hooks
    resolve_recognition_config: Optional[Callable[[Optional[str]], Any]] = None
    scan_version_metadata: Optional[Callable[[Optional[str]], Dict[str, Any]]] = None
    analyze_scan_instrument: Optional[Callable[..., Tuple[Dict[str, Any], bool]]] = None
    analyze_instrument: Optional[Callable[..., Dict[str, Any]]] = None
    executor_factory: Optional[Callable[..., ProcessPoolExecutor]] = None
    scan_progress: Optional[Callable[[str, int, int, bool], None]] = None
    scan_worker: Optional[Callable[..., None]] = None
    refresh_worker: Optional[Callable[[str, Dict[str, Any]], None]] = None

    # Persistence & job hooks
    create_scan_run: Callable[..., Any] = cast(Callable[..., Any], _raw_create_scan_run)
    update_scan_run: Callable[..., Any] = cast(Callable[..., Any], _raw_update_scan_run)
    persist_job: Callable[[str, Dict[str, Any]], Any] = cast(
        Callable[[str, Dict[str, Any]], Any], _raw_save_job
    )
    load_job_payload: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None

    # Daily backtest hooks
    run_daily_research: Callable[..., Dict[str, Any]] = cast(
        Callable[..., Dict[str, Any]], _raw_run_daily_research
    )
    resolve_daily_research_config: Callable[..., Dict[str, Any]] = cast(
        Callable[..., Dict[str, Any]], _raw_resolve_daily_research_config
    )
    daily_backtest_worker: Optional[Callable[[str, Dict[str, Any]], None]] = None

    # Concurrency & time hooks
    thread_factory: Callable[..., Any] = threading.Thread
    sleep: Callable[[float], None] = time.sleep


_default_runtime: Optional[ApiRuntimeContext] = None
_explicit_runtime: Optional[ApiRuntimeContext] = None


def get_runtime() -> ApiRuntimeContext:
    """Return the active ApiRuntimeContext (explicit override or process default)."""
    global _default_runtime
    if _explicit_runtime is not None:
        return _explicit_runtime
    if _default_runtime is None:
        _default_runtime = ApiRuntimeContext()
    return _default_runtime


def set_runtime(runtime: Optional[ApiRuntimeContext]) -> None:
    """Override the process-wide ApiRuntimeContext (pass None to restore default)."""
    global _explicit_runtime
    _explicit_runtime = runtime


@contextmanager
def use_runtime(runtime: ApiRuntimeContext) -> Generator[ApiRuntimeContext, None, None]:
    """Temporarily bind an ApiRuntimeContext for the duration of a context block."""
    global _explicit_runtime
    previous = _explicit_runtime
    _explicit_runtime = runtime
    try:
        yield runtime
    finally:
        _explicit_runtime = previous


__all__ = [
    "ApiRuntimeContext",
    "PROJECT_ROOT",
    "ROOT",
    "get_runtime",
    "set_runtime",
    "use_runtime",
]
