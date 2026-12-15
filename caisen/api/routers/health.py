"""Health check router."""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, Optional, cast

from fastapi import APIRouter

from ..schemas import HealthResponse
from ..services._legacy import APP_RULE_VERSION, APP_VERSION, SNAPSHOT_DATE
from ..services.recognition import MARKET_SCAN_PATTERN_TYPES, _scan_version_metadata  # pyright: ignore[reportPrivateUsage]
from ..services.state import api_facade

router = APIRouter(tags=["health"])


@router.get("/api/v1/health", response_model=HealthResponse)
def health() -> Dict[str, Any]:
    facade = api_facade()
    version_meta_fn = cast(
        Callable[[Optional[str]], Dict[str, Any]],
        getattr(facade, "_scan_version_metadata", _scan_version_metadata),
    )
    versions = version_meta_fn(None)
    payload: Dict[str, Any] = {
        "status": "ok",
        "system": "caisen-volume-price",
        "rule_version": APP_RULE_VERSION,
        "app_version": APP_VERSION,
        "broker_orders": False,
        "scan_pattern_types": list(MARKET_SCAN_PATTERN_TYPES),
        "recognition_experiment": versions["recognition_experiment"],
        "recognition_config": versions["recognition_config"],
        "source_identity": versions["source_identity"],
        "pid": os.getpid(),
        "research_snapshot_date": SNAPSHOT_DATE,
    }
    return HealthResponse.model_validate(payload).model_dump(by_alias=True, exclude_unset=True)
