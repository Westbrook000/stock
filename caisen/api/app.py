"""FastAPI application factory and lifespan management."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .routers import (
    analysis_router,
    backtest_router,
    health_router,
    jobs_router,
    market_data_router,
    scan_router,
)
from .services._legacy import (
    APP_VERSION,
    import_legacy_scan_jobs,
    interrupt_active_scan_runs,
)
from .services.backtest import _recover_daily_backtests, _recover_fixed_backtests  # pyright: ignore[reportPrivateUsage]
from .services.state import WEB, _stop_scan_executors  # pyright: ignore[reportPrivateUsage]


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    import_legacy_scan_jobs()
    interrupt_active_scan_runs()
    _recover_fixed_backtests()
    _recover_daily_backtests()
    try:
        yield
    finally:
        _stop_scan_executors()


def home() -> FileResponse:
    return FileResponse(os.path.join(WEB, "index.html"))


def create_app() -> FastAPI:
    """Create and configure the Caisen FastAPI application."""
    application = FastAPI(
        title="蔡森量价结构研究系统",
        version=APP_VERSION,
        description="市场扫描、形态图表和模拟，不提供券商下单。",
        lifespan=_lifespan,
    )
    application.mount("/static", StaticFiles(directory=WEB), name="static")
    application.add_api_route("/", home, methods=["GET"])
    application.include_router(health_router)
    application.include_router(analysis_router)
    application.include_router(scan_router)
    application.include_router(market_data_router)
    application.include_router(jobs_router)
    application.include_router(backtest_router)
    return application


app: FastAPI = create_app()
