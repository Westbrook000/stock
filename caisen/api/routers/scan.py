"""Market scan router."""

from __future__ import annotations

from typing import Any, Dict, Optional, cast

from fastapi import APIRouter
from pydantic import BaseModel

from ..schemas import (
    ScanCreateRequest,
    ScanCreateResponse,
    ScanListResponse,
    ScanResultsResponse,
)
from ..services.scan import list_scans_service, scan_results_service, start_scan_service

router = APIRouter(tags=["scan"])


@router.post("/api/v1/scans", status_code=202, response_model=ScanCreateResponse)
def start_scan(params: ScanCreateRequest) -> Dict[str, Any]:
    raw_any = cast(Any, params)
    raw_params: Dict[str, Any] = (
        raw_any.model_dump(exclude_unset=True) if isinstance(raw_any, BaseModel) else dict(raw_any)
    )
    result = start_scan_service(raw_params)
    return ScanCreateResponse.model_validate(result).model_dump(by_alias=True, exclude_unset=True)


@router.get("/api/v1/scans", response_model=ScanListResponse)
def list_scans(page: int = 1) -> Dict[str, Any]:
    result = list_scans_service(page=page)
    return ScanListResponse.model_validate(result).model_dump(by_alias=True, exclude_unset=True)


@router.get("/api/v1/scans/{scan_id}/results", response_model=ScanResultsResponse)
def scan_results(
    scan_id: str,
    q: Optional[str] = None,
    kind: Optional[str] = None,
    category: Optional[str] = None,
    action: Optional[str] = None,
    pattern_types: Optional[str] = None,
    timeframes: Optional[str] = None,
    watch_label_kinds: Optional[str] = None,
    page: int = 1,
    sort: str = "rank",
    order: str = "asc",
) -> Dict[str, Any]:
    result = scan_results_service(
        scan_id=scan_id,
        q=q,
        kind=kind,
        category=category,
        action=action,
        pattern_types=pattern_types,
        timeframes=timeframes,
        watch_label_kinds=watch_label_kinds,
        page=page,
        sort=sort,
        order=order,
    )
    return ScanResultsResponse.model_validate(result).model_dump(by_alias=True, exclude_unset=True)
