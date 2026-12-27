"""Health check router."""
# pyright: reportPrivateUsage=false, reportUnknownVariableType=false

from __future__ import annotations

import os
from typing import Any, Dict, cast

from fastapi import APIRouter

from caisen import (  # pyright: ignore[reportUnknownVariableType]
    RULE_VERSION as APP_RULE_VERSION,
    __version__ as APP_VERSION,
)
from caisen.market_data.snapshot import (  # pyright: ignore[reportUnknownVariableType]
    SNAPSHOT_DATE as _RAW_SNAPSHOT_DATE,
    SNAPSHOT_ID as _RAW_SNAPSHOT_ID,
)

from ..schemas import HealthResponse
from ..services.recognition import MARKET_SCAN_PATTERN_TYPES, _scan_version_metadata

SNAPSHOT_DATE: str = cast(str, _RAW_SNAPSHOT_DATE)
SNAPSHOT_ID: str = cast(str, _RAW_SNAPSHOT_ID)
router = APIRouter(tags=["health"])


@router.get("/api/v1/health", response_model=HealthResponse)
def health() -> Dict[str, Any]:
    versions = _scan_version_metadata(None)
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
        "research_snapshot_id": SNAPSHOT_ID,
    }
    return HealthResponse.model_validate(payload).model_dump(by_alias=True, exclude_unset=True)
