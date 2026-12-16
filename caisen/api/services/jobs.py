"""Background job status lookup service."""
# pyright: reportPrivateUsage=false, reportUnknownVariableType=false

from __future__ import annotations

from typing import Any, Dict, cast

from fastapi import HTTPException

from caisen.store import (  # pyright: ignore[reportUnknownVariableType]
    get_scan_run as _raw_get_scan_run,
    scan_result_count as _raw_scan_result_count,
)

from .state import _load_job_payload

_get_scan_run = cast(Any, _raw_get_scan_run)
_scan_result_count = cast(Any, _raw_scan_result_count)


def get_job_service(job_id: str) -> Dict[str, Any]:
    scan_run = _get_scan_run(job_id)
    if scan_run is not None:
        return {
            "job_type": "scan",
            "job_id": job_id,
            "status": scan_run["status"],
            "progress": scan_run["progress"],
            "scanned": scan_run["scanned"],
            "total": scan_run["total"],
            "result_count": int(_scan_result_count(job_id)),
            "rule_version": scan_run["rule_version"],
            "versions": scan_run["versions"],
            "inventory": scan_run["inventory"],
            "error": scan_run["error"],
            "pattern_types": scan_run["params"].get("pattern_types"),
        }
    payload = _load_job_payload(job_id)
    if payload is None:
        raise HTTPException(404, "job not found")
    return payload
