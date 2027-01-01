"""Market scan router."""

from __future__ import annotations

from typing import Any, Dict, Optional, cast

from fastapi import APIRouter
from pydantic import BaseModel

from ..schemas import (
    ScanCreateRequest,
    ScanCreateResponse,
    ScanDeleteResponse,
    ScanListResponse,
    ScanResultsResponse,
)
from ..services.scan import (
    delete_scan_service,
    list_scans_service,
    scan_results_service,
    start_scan_service,
)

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
def list_scans(page: int = 1, include_small: bool = False) -> Dict[str, Any]:
    result = list_scans_service(page=page, include_small=include_small)
    return ScanListResponse.model_validate(result).model_dump(by_alias=True, exclude_unset=True)


@router.delete("/api/v1/scans/{scan_id}", response_model=ScanDeleteResponse)
def delete_scan(scan_id: str) -> Dict[str, Any]:
    result = delete_scan_service(scan_id)
    return ScanDeleteResponse.model_validate(result).model_dump(by_alias=True, exclude_unset=True)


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
    min_formation_days: Optional[int] = None,
    min_bottom_formation_days: Optional[int] = None,
    min_annualized_slope: Optional[float] = None,
    max_bottom_position_ratio: Optional[float] = None,
    min_prepattern_drawdown: Optional[float] = None,
    min_bottom_touch_count: Optional[int] = None,
    max_touch_gap_ratio: Optional[float] = None,
    max_spring_position_ratio: Optional[float] = None,
    min_spring_touch_count: Optional[int] = None,
    min_spring_formation_days: Optional[int] = None,
    min_volume_ratio: Optional[float] = None,
    max_correction_ratio: Optional[float] = None,
    max_correction_ratio_exclusive: bool = False,
    max_channel_width_ratio: Optional[float] = None,
    min_pole_gain_pct: Optional[float] = None,
    min_pole_er: Optional[float] = None,
    prior_high_cleared: Optional[bool] = None,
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
        min_formation_days=min_formation_days,
        min_bottom_formation_days=min_bottom_formation_days,
        min_annualized_slope=min_annualized_slope,
        max_bottom_position_ratio=max_bottom_position_ratio,
        min_prepattern_drawdown=min_prepattern_drawdown,
        min_bottom_touch_count=min_bottom_touch_count,
        max_touch_gap_ratio=max_touch_gap_ratio,
        max_spring_position_ratio=max_spring_position_ratio,
        min_spring_touch_count=min_spring_touch_count,
        min_spring_formation_days=min_spring_formation_days,
        min_volume_ratio=min_volume_ratio,
        max_correction_ratio=max_correction_ratio,
        max_correction_ratio_exclusive=max_correction_ratio_exclusive,
        max_channel_width_ratio=max_channel_width_ratio,
        min_pole_gain_pct=min_pole_gain_pct,
        min_pole_er=min_pole_er,
        prior_high_cleared=prior_high_cleared,
        page=page,
        sort=sort,
        order=order,
    )
    return ScanResultsResponse.model_validate(result).model_dump(by_alias=True, exclude_unset=True)
