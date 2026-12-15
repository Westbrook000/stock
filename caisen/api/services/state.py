"""Shared runtime state and facade helpers for the modular API package."""
# pyright: reportUnusedFunction=false

from __future__ import annotations

import os
import sys
import threading
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from ._legacy import save_job, store_get_job

ROOT: str = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
WEB: str = os.path.join(os.path.dirname(__file__), "..", "..", "static")

_jobs: Dict[str, Dict[str, Any]] = {}
_fixed_backtest_jobs: Dict[str, Dict[str, Any]] = {}
_daily_backtest_jobs: Dict[str, Dict[str, Any]] = {}
_active_scan_executors: Dict[ProcessPoolExecutor, threading.Event] = {}
_scan_executors_lock: threading.Lock = threading.Lock()


def api_facade() -> Any:
    """Return the caisen.api package module so test monkeypatches on api.* take effect."""
    return sys.modules["caisen.api"]


def _persist_job(job_id: str, payload: Dict[str, Any]) -> None:
    save_job(job_id, payload)


def _load_job_payload(job_id: str) -> Optional[Dict[str, Any]]:
    jobs: Dict[str, Dict[str, Any]] = getattr(api_facade(), "_jobs", _jobs)
    if job_id in jobs:
        return jobs[job_id]
    return store_get_job(job_id)


def _stop_scan_executors() -> None:
    with _scan_executors_lock:
        executors: Tuple[Tuple[ProcessPoolExecutor, threading.Event], ...] = tuple(
            _active_scan_executors.items()
        )
    for executor, stop_event in executors:
        stop_event.set()
        executor.shutdown(wait=False, cancel_futures=True)
