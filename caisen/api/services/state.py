"""Shared runtime state helpers for the modular API package."""
# pyright: reportUnusedFunction=false, reportUnknownVariableType=false, reportPrivateUsage=false

from __future__ import annotations

import threading
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, Optional, Tuple, cast

from caisen.store import get_job as _raw_store_get_job  # pyright: ignore[reportUnknownVariableType]

from ..runtime import PROJECT_ROOT, ROOT, get_runtime

_store_get_job = cast(Any, _raw_store_get_job)


def _persist_job(job_id: str, payload: Dict[str, Any]) -> None:
    get_runtime().persist_job(job_id, payload)


def _load_job_payload(job_id: str) -> Optional[Dict[str, Any]]:
    runtime = get_runtime()
    if runtime.load_job_payload is not None:
        return runtime.load_job_payload(job_id)
    if job_id in runtime.jobs:
        return runtime.jobs[job_id]
    return cast(Optional[Dict[str, Any]], _store_get_job(job_id))


def _stop_scan_executors() -> None:
    runtime = get_runtime()
    with runtime.scan_executors_lock:
        executors: Tuple[Tuple[ProcessPoolExecutor, threading.Event], ...] = tuple(
            runtime.active_scan_executors.items()
        )
    for executor, stop_event in executors:
        stop_event.set()
        executor.shutdown(wait=False, cancel_futures=True)


__all__ = [
    "PROJECT_ROOT",
    "ROOT",
    "_load_job_payload",
    "_persist_job",
    "_stop_scan_executors",
]
