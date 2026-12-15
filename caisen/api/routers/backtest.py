"""Daily backtest and retired fixed-backtest router."""

from __future__ import annotations

from typing import Any, Dict, cast

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from ..schemas import (
    DailyBacktestCreateRequest,
    DailyBacktestCreateResponse,
    DailyBacktestDetailResponse,
    DailyBacktestListResponse,
    FixedBacktestCreateRequest,
    FixedBacktestDetailResponse,
    FixedBacktestListResponse,
)
from ..services.backtest import (
    daily_backtest_account_service,
    daily_backtest_report_service,
    fixed_backtest_report_service,
    get_daily_backtest_service,
    get_fixed_backtest_job_service,
    list_daily_backtests_service,
    list_fixed_backtests_service,
    start_daily_backtest_service,
)

router = APIRouter(tags=["backtest"])


@router.post("/api/v1/backtests", status_code=202, response_model=DailyBacktestCreateResponse)
def start_daily_backtest(params: DailyBacktestCreateRequest) -> Dict[str, Any]:
    raw_any = cast(Any, params)
    raw_params: Dict[str, Any] = (
        raw_any.model_dump(exclude_unset=True) if isinstance(raw_any, BaseModel) else dict(raw_any)
    )
    result = start_daily_backtest_service(raw_params)
    return DailyBacktestCreateResponse.model_validate(result).model_dump(
        by_alias=True, exclude_unset=True
    )


@router.get("/api/v1/backtests", response_model=DailyBacktestListResponse)
def list_daily_backtests(page: int = 1) -> Dict[str, Any]:
    result = list_daily_backtests_service(page=page)
    return DailyBacktestListResponse.model_validate(result).model_dump(
        by_alias=True, exclude_unset=True
    )


@router.get("/api/v1/backtests/{job_id}", response_model=DailyBacktestDetailResponse)
def get_daily_backtest(job_id: str) -> Dict[str, Any]:
    result = get_daily_backtest_service(job_id)
    return DailyBacktestDetailResponse.model_validate(result).model_dump(
        by_alias=True, exclude_unset=True
    )


@router.get("/api/v1/backtests/{job_id}/accounts/{filename}")
def daily_backtest_account(job_id: str, filename: str) -> FileResponse:
    return daily_backtest_account_service(job_id, filename)


@router.get("/api/v1/backtests/{job_id}/report")
def daily_backtest_report(job_id: str) -> HTMLResponse:
    return daily_backtest_report_service(job_id)


@router.post("/api/v1/fixed-backtests", status_code=410)
def start_fixed_backtest(_params: FixedBacktestCreateRequest) -> None:
    raise HTTPException(410, "fixed backtest submissions are retired; use /api/v1/backtests")


@router.get("/api/v1/fixed-backtests", response_model=FixedBacktestListResponse)
def list_fixed_backtests(page: int = 1) -> Dict[str, Any]:
    result = list_fixed_backtests_service(page=page)
    return FixedBacktestListResponse.model_validate(result).model_dump(
        by_alias=True, exclude_unset=True
    )


@router.get("/api/v1/fixed-backtests/{job_id}", response_model=FixedBacktestDetailResponse)
def get_fixed_backtest_job(job_id: str) -> Dict[str, Any]:
    result = get_fixed_backtest_job_service(job_id)
    return FixedBacktestDetailResponse.model_validate(result).model_dump(
        by_alias=True, exclude_unset=True
    )


@router.get("/api/v1/fixed-backtests/{job_id}/report")
def fixed_backtest_report(job_id: str) -> HTMLResponse:
    return fixed_backtest_report_service(job_id)
