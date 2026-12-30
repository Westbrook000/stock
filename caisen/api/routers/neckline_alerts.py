"""FastAPI routes for 1d pure_neckline_bottom recommendations, alert pool, config, and Feishu hook."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from caisen.services.neckline_alerts import NecklineAlertService
from caisen.storage import resolve_repository

router = APIRouter(tags=["neckline-alerts"])


class EnrollRequest(BaseModel):
    code: str
    run_id: Optional[str] = None
    enrolled_via: str = Field(default="web")
    dry_run: bool = False


class EnrollBatchRequest(BaseModel):
    run_id: Optional[str] = None
    enrolled_via: str = Field(default="web")
    dry_run: bool = False


class ConfigUpdateRequest(BaseModel):
    confirmed_use_curated_filter: Optional[bool] = None
    watch_use_curated_filter: Optional[bool] = None
    watch_max_distance_atr: Optional[float] = None
    buffer_pct: Optional[float] = None
    expire_trading_days: Optional[int] = None
    min_bottom_formation_days: Optional[int] = None
    min_annualized_slope: Optional[float] = None
    max_bottom_position_ratio: Optional[float] = None
    min_bottom_touch_count: Optional[int] = None
    max_touch_gap_ratio: Optional[float] = None


class MonitorEnabledRequest(BaseModel):
    enabled: bool
    dry_run: bool = False


class MonitorSymbolRequest(BaseModel):
    name: Optional[str] = None
    upper: Optional[float] = None
    lower: Optional[float] = None
    enabled: bool = True
    note: str = ""
    dry_run: bool = False


def _get_service() -> NecklineAlertService:
    return NecklineAlertService(resolve_repository())


@router.get("/api/v1/neckline-alerts/recommendations")
def get_neckline_recommendations(
    run_id: Optional[str] = Query(default=None),
    strict: Optional[bool] = Query(default=None),
) -> dict[str, Any]:
    return _get_service().get_recommendations(run_id=run_id, strict=strict)


@router.get("/api/v1/neckline-alerts/snapshots/{run_id}/{code}")
def get_neckline_snapshot(run_id: str, code: str) -> dict[str, Any]:
    snap = _get_service().get_snapshot(run_id, code)
    if snap is None:
        raise HTTPException(status_code=404, detail="未找到该标的的不可变快照")
    return snap


@router.get("/api/v1/neckline-alerts/pool")
def list_alert_pool(status: Optional[str] = Query(default=None)) -> dict[str, Any]:
    items = _get_service().list_pool(status=status)
    return {"items": items, "total": len(items)}


@router.post("/api/v1/neckline-alerts/pool/enroll")
def enroll_alert_pool_symbol(body: EnrollRequest) -> dict[str, Any]:
    try:
        return _get_service().enroll_symbol(
            body.code,
            run_id=body.run_id,
            enrolled_via=body.enrolled_via,
            dry_run=body.dry_run,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/v1/neckline-alerts/pool/enroll-batch")
def enroll_alert_pool_batch(body: EnrollBatchRequest) -> dict[str, Any]:
    return _get_service().enroll_batch(
        run_id=body.run_id,
        enrolled_via=body.enrolled_via,
        dry_run=body.dry_run,
    )


@router.delete("/api/v1/neckline-alerts/pool/{code}")
def remove_alert_pool_symbol(
    code: str,
    reason: str = Query(default="manual"),
    dry_run: bool = Query(default=False),
) -> dict[str, Any]:
    return _get_service().remove_symbol(code, reason=reason, dry_run=dry_run)


@router.get("/api/v1/neckline-alerts/config")
def get_alert_pool_config() -> dict[str, Any]:
    return _get_service().get_config()


@router.get("/api/v1/neckline-alerts/monitor")
def get_unified_monitor_pool() -> dict[str, Any]:
    return _get_service().get_unified_monitor_pool()


@router.put("/api/v1/neckline-alerts/monitor/enabled")
def set_monitor_enabled(body: MonitorEnabledRequest) -> dict[str, Any]:
    return _get_service().set_monitor_enabled(body.enabled, dry_run=body.dry_run)


@router.put("/api/v1/neckline-alerts/monitor/symbols/{code}")
def save_monitor_symbol(code: str, body: MonitorSymbolRequest) -> dict[str, Any]:
    try:
        return _get_service().save_monitor_symbol(
            code,
            body.model_dump(exclude={"dry_run"}),
            dry_run=body.dry_run,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/api/v1/neckline-alerts/monitor/symbols/{code}")
def delete_monitor_symbol(
    code: str,
    dry_run: bool = Query(default=False),
) -> dict[str, Any]:
    return _get_service().delete_monitor_symbol(code, dry_run=dry_run)


@router.put("/api/v1/neckline-alerts/config")
def update_alert_pool_config(body: ConfigUpdateRequest) -> dict[str, Any]:
    updates = {k: v for k, v in body.model_dump().items() if v is not None}
    try:
        return _get_service().update_config(updates)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/v1/mobile-hooks/feishu")
async def receive_feishu_callback(request: Request) -> Response:
    raw_body = await request.body()
    ts = request.headers.get("X-Caisen-Timestamp")
    sig = request.headers.get("X-Caisen-Signature")
    status_code, payload = _get_service().handle_feishu_callback(
        raw_body,
        timestamp=ts,
        signature=sig,
    )
    return JSONResponse(status_code=status_code, content=payload)
