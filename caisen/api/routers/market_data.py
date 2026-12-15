"""Market data refresh router."""

from __future__ import annotations

from typing import Any, Dict, cast

from fastapi import APIRouter
from pydantic import BaseModel

from ..schemas import DataRefreshRequest, DataRefreshResponse
from ..services.market_data import start_data_refresh_service

router = APIRouter(tags=["market-data"])


@router.post("/api/v1/data/refresh", status_code=202, response_model=DataRefreshResponse)
def start_data_refresh(params: DataRefreshRequest) -> Dict[str, Any]:
    raw_any = cast(Any, params)
    raw_params: Dict[str, Any] = (
        raw_any.model_dump(exclude_unset=True) if isinstance(raw_any, BaseModel) else dict(raw_any)
    )
    result = start_data_refresh_service(raw_params)
    return DataRefreshResponse.model_validate(result).model_dump(by_alias=True, exclude_unset=True)
