"""Background job status router."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter

from ..schemas import JobStatusResponse
from ..services.jobs import get_job_service

router = APIRouter(tags=["jobs"])


@router.get("/api/v1/jobs/{job_id}", response_model=JobStatusResponse)
def get_job(job_id: str) -> Dict[str, Any]:
    result = get_job_service(job_id)
    return JobStatusResponse.model_validate(result).model_dump(by_alias=True, exclude_unset=True)
