"""Domain routers for the Caisen API."""

from __future__ import annotations

from .analysis import router as analysis_router
from .backtest import router as backtest_router
from .health import router as health_router
from .jobs import router as jobs_router
from .market_data import router as market_data_router
from .neckline_alerts import router as neckline_alerts_router
from .scan import router as scan_router

__all__ = [
    "analysis_router",
    "backtest_router",
    "health_router",
    "jobs_router",
    "market_data_router",
    "neckline_alerts_router",
    "scan_router",
]
