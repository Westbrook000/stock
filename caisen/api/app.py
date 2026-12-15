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
from .services.state import PROJECT_ROOT, WEB, _stop_scan_executors  # pyright: ignore[reportPrivateUsage]

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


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


def _resolve_index_html() -> str:
    built_index = FRONTEND_DIST / "index.html"
    if built_index.is_file():
        return str(built_index)
    return os.path.join(WEB, "index.html")


def home() -> FileResponse:
    return FileResponse(_resolve_index_html())


def create_app() -> FastAPI:
    """Create and configure the Caisen FastAPI application."""
    application = FastAPI(
        title="蔡森量价结构研究系统",
        version=APP_VERSION,
        description="市场扫描、形态图表和模拟，不提供券商下单。",
        lifespan=_lifespan,
    )
    application.mount("/static", StaticFiles(directory=WEB), name="static")
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.is_dir():
        application.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")
    application.add_api_route("/", home, methods=["GET"])
    for spa_path in ("/scan", "/detail", "/daily-backtest"):
        application.add_api_route(spa_path, home, methods=["GET"], include_in_schema=False)
    application.include_router(health_router)
    application.include_router(analysis_router)
    application.include_router(scan_router)
    application.include_router(market_data_router)
    application.include_router(jobs_router)
    application.include_router(backtest_router)
    return application


app: FastAPI = create_app()
