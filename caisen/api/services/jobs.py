"""Background job status lookup service."""
# pyright: reportPrivateUsage=false

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, cast

from fastapi import HTTPException

from ._legacy import get_scan_run, scan_result_count
from .state import _load_job_payload, api_facade


def get_job_service(job_id: str) -> Dict[str, Any]:
    scan_run = get_scan_run(job_id)
    if scan_run is not None:
        return {
            "job_type": "scan",
            "job_id": job_id,
            "status": scan_run["status"],
            "progress": scan_run["progress"],
            "scanned": scan_run["scanned"],
            "total": scan_run["total"],
            "result_count": scan_result_count(job_id),
            "rule_version": scan_run["rule_version"],
            "versions": scan_run["versions"],
            "inventory": scan_run["inventory"],
            "error": scan_run["error"],
            "pattern_types": scan_run["params"].get("pattern_types"),
        }
    load_fn = cast(
        Callable[[str], Optional[Dict[str, Any]]],
        getattr(api_facade(), "_load_job_payload", _load_job_payload),
    )
    payload = load_fn(job_id)
    if payload is None:
        raise HTTPException(404, "job not found")
    return payload
