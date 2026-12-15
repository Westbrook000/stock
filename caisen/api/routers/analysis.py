"""Single-instrument analysis and retired pattern-detail router."""

from __future__ import annotations

from typing import Any, Dict, Optional, cast

from fastapi import APIRouter, HTTPException, Request

from ..schemas import AnalysisResponse
from ..services.analysis import analyze_instrument_service

router = APIRouter(tags=["analysis"])


@router.get("/api/v1/analysis", response_model=AnalysisResponse)
def analysis(
    code: str,
    kind: str = "stock",
    timeframe: str = "1d",
    experiment: Optional[str] = None,
    request: Request = cast(Request, None),
) -> Dict[str, Any]:
    result = analyze_instrument_service(
        code=code,
        kind=kind,
        timeframe=timeframe,
        experiment=experiment,
        request=request,
    )
    return AnalysisResponse.model_validate(result).model_dump(by_alias=True, exclude_unset=True)


@router.get("/api/v1/patterns/{pattern_id}")
def pattern_detail(pattern_id: str) -> None:
    _ = pattern_id
    raise HTTPException(410, "历史形态证据不再保存；请打开标的详情，使用最新行情重新分析。")
