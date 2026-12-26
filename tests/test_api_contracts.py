"""API contract and OpenAPI schema tests for the modular caisen.api package."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlencode

import pandas as pd

from caisen import api
from caisen.api.schemas import AnalysisResponse, HealthResponse
from caisen.market_data import InstrumentFile, MarketDataResult


class _AsgiResponse:
    def __init__(self, status_code: int, body: bytes) -> None:
        self.status_code = status_code
        self._body = body

    def json(self) -> Any:
        return json.loads(self._body.decode("utf-8"))


class _AsgiClient:
    def __init__(self, asgi_app: Any) -> None:
        self._app = asgi_app

    def request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Dict[str, str]] = None,
        json_body: Optional[Dict[str, Any]] = None,
    ) -> _AsgiResponse:
        async def _run() -> _AsgiResponse:
            body_bytes = json.dumps(json_body).encode("utf-8") if json_body is not None else b""
            headers: List[Tuple[bytes, bytes]] = []
            if json_body is not None:
                headers.append((b"content-type", b"application/json"))
            query_string = urlencode(params or {}).encode("ascii")
            scope: Dict[str, Any] = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": method.upper(),
                "scheme": "http",
                "path": path,
                "raw_path": path.encode("ascii"),
                "query_string": query_string,
                "headers": headers,
                "client": ("127.0.0.1", 0),
                "server": ("127.0.0.1", 80),
            }
            sent = False
            status_code = 500
            chunks: List[bytes] = []

            async def receive() -> Dict[str, Any]:
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": body_bytes, "more_body": False}
                return {"type": "http.disconnect"}

            async def send(message: Dict[str, Any]) -> None:
                nonlocal status_code
                if message["type"] == "http.response.start":
                    status_code = int(message["status"])
                elif message["type"] == "http.response.body":
                    chunks.append(bytes(message.get("body", b"")))

            await self._app(scope, receive, send)
            return _AsgiResponse(status_code, b"".join(chunks))

        return asyncio.run(_run())

    def get(self, path: str, *, params: Optional[Dict[str, str]] = None) -> _AsgiResponse:
        return self.request("GET", path, params=params)

    def post(self, path: str, *, json: Optional[Dict[str, Any]] = None) -> _AsgiResponse:
        return self.request("POST", path, json_body=json)


def _sample_daily_bars() -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-01", periods=30)
    frame = pd.DataFrame(
        {
            "date": dates,
            "open": [10.0 + i * 0.05 for i in range(30)],
            "high": [10.2 + i * 0.05 for i in range(30)],
            "low": [9.8 + i * 0.05 for i in range(30)],
            "close": [10.1 + i * 0.05 for i in range(30)],
            "volume": [1000.0 for _ in range(30)],
        }
    )
    frame.attrs["quality"] = {
        "volume_unit_verified": True,
        "corporate_actions_verified": True,
        "trading_rules_verified": True,
        "tick_size": 0.01,
        "lot_size": 100,
    }
    return frame


def test_openapi_schema_exposes_all_v1_routes_and_pydantic_models() -> None:
    schema: Dict[str, Any] = api.app.openapi()
    paths: Dict[str, Any] = schema["paths"]

    expected_routes: Set[Tuple[str, str]] = {
        ("/api/v1/health", "get"),
        ("/api/v1/analysis", "get"),
        ("/api/v1/patterns/{pattern_id}", "get"),
        ("/api/v1/scans", "post"),
        ("/api/v1/scans", "get"),
        ("/api/v1/scans/{scan_id}/results", "get"),
        ("/api/v1/data/refresh", "post"),
        ("/api/v1/jobs/{job_id}", "get"),
        ("/api/v1/backtests", "post"),
        ("/api/v1/backtests", "get"),
        ("/api/v1/backtests/{job_id}", "get"),
        ("/api/v1/backtests/{job_id}/accounts/{filename}", "get"),
        ("/api/v1/backtests/{job_id}/report", "get"),
        ("/api/v1/fixed-backtests", "post"),
        ("/api/v1/fixed-backtests", "get"),
        ("/api/v1/fixed-backtests/{job_id}", "get"),
        ("/api/v1/fixed-backtests/{job_id}/report", "get"),
    }
    for path, method in expected_routes:
        assert path in paths, f"Missing OpenAPI path: {path}"
        assert method in paths[path], f"Missing OpenAPI method {method.upper()} on {path}"

    components: Dict[str, Any] = schema["components"]["schemas"]
    for model_name in (
        "HealthResponse",
        "ScanCreateRequest",
        "ScanCreateResponse",
        "ScanListResponse",
        "ScanResultsResponse",
        "DataRefreshRequest",
        "DataRefreshResponse",
        "JobStatusResponse",
        "AnalysisResponse",
        "DecisionPayload",
        "AnalysisPattern",
        "TradePlan",
        "DailyBacktestCreateRequest",
        "DailyBacktestCreateResponse",
        "DailyBacktestListResponse",
        "DailyBacktestDetailResponse",
        "DailyBacktestSummary",
        "ShapePerformanceMetrics",
        "FixedBacktestListResponse",
        "FixedBacktestDetailResponse",
    ):
        assert model_name in components, f"Missing OpenAPI component schema: {model_name}"

    assert "pattern_types" in components["ScanCreateRequest"]["properties"]
    assert set(components["DecisionPayload"]["properties"]["action"]["enum"]) == {
        "CONSIDER_BUY",
        "WATCH",
        "SELL_IF_HELD",
        "WAIT",
        "INSUFFICIENT_DATA",
    }
    summary_props = components["DailyBacktestSummary"]["properties"]
    for metric in ("avg_return_pct", "avg_r_multiple", "take_profit_rate", "stop_loss_rate", "by_shape"):
        assert metric in summary_props
    analysis_props = components["AnalysisResponse"]["properties"]
    assert "_bars" in analysis_props
    assert "_chart_offset" in analysis_props
    for model_name in ("ScanPatternSummary", "AnalysisPattern"):
        pattern_props = components[model_name]["properties"]
        assert "parent_id" not in pattern_props
        assert "execution_suppressed" not in pattern_props
    assert "breakout_attempt" in components["ScanPatternSummary"]["properties"]
    attempt_props = components["ScanBreakoutAttempt"]["properties"]
    for field in (
        "state",
        "started_at",
        "boundary",
        "atr14_previous",
        "required_close",
        "confirmed_at",
        "events",
    ):
        assert field in attempt_props
    assert "nested_in_main_bottom" not in components["TradePlan"]["properties"].get(
        "reason_codes", {}
    ).get("items", {}).get("enum", [])
    assert "main_structure_not_selected_primary" not in str(schema)
    health_props = components["HealthResponse"]["properties"]
    assert "research_snapshot_id" in health_props

def test_http_contract_health_retired_410_and_404_routes() -> None:
    client = _AsgiClient(api.app)

    health_resp = client.get("/api/v1/health")
    assert health_resp.status_code == 200
    parsed_health = HealthResponse.model_validate(health_resp.json())
    assert parsed_health.status == "ok"
    assert parsed_health.broker_orders is False
    assert "bull_flag" in parsed_health.scan_pattern_types

    retired_fixed = client.post("/api/v1/fixed-backtests", json={})
    assert retired_fixed.status_code == 410

    retired_pattern = client.get("/api/v1/patterns/legacy-pattern-1")
    assert retired_pattern.status_code == 410

    missing_job = client.get("/api/v1/jobs/nonexistent-job-id")
    assert missing_job.status_code == 404

    missing_scan = client.get("/api/v1/scans/nonexistent-scan-id/results")
    assert missing_scan.status_code == 404


def test_http_contract_scan_shape_scope_and_analysis() -> None:
    class _DeferredThread:
        def __init__(self, target: Any, args: Any = (), daemon: bool = False) -> None:
            self.target = target
            self.args = args

        def start(self) -> None:
            return None

    daily_bars = _sample_daily_bars()
    instrument = InstrumentFile("000001", "stock", "000001.csv")
    runtime = api.ApiRuntimeContext(
        discover_instruments=lambda root: [],
        thread_factory=_DeferredThread,
        market_data=lambda code, kind: MarketDataResult(instrument, bars=daily_bars, quality_status="usable"),
        aggregate_weekly=lambda result, calendar=None: MarketDataResult(
            instrument, bars=pd.DataFrame(columns=daily_bars.columns), quality_status="insufficient"
        ),
        recognize_daily_history=lambda *args, **kwargs: {"patterns": [], "signals": [], "latest_bar": None},
    )
    with api.use_runtime(runtime):
        client = _AsgiClient(api.create_app(runtime))

        bad_scope = client.post("/api/v1/scans", json={"pattern_types": ["triangle_top"]})
        assert bad_scope.status_code == 400

        ok_scan = client.post(
            "/api/v1/scans",
            json={"timeframes": ["1d"], "kinds": ["stock"], "pattern_types": ["pure_neckline_bottom", "bull_flag"]},
        )
        assert ok_scan.status_code == 202
        scan_data = ok_scan.json()
        assert scan_data["status"] == "queued"
        assert scan_data["job_id"]

        asof_resp = client.get("/api/v1/analysis", params={"code": "000001", "asof": "2025-01-15"})
        assert asof_resp.status_code == 422

        analysis_resp = client.get("/api/v1/analysis", params={"code": "000001", "kind": "stock", "timeframe": "1d"})
        assert analysis_resp.status_code == 200
        payload = analysis_resp.json()
        assert "_bars" in payload
        assert "_chart_offset" in payload
        parsed_analysis = AnalysisResponse.model_validate(payload)
        assert parsed_analysis.code == "000001"
        assert parsed_analysis.decision.action in {
            "CONSIDER_BUY",
            "WATCH",
            "SELL_IF_HELD",
            "WAIT",
            "INSUFFICIENT_DATA",
        }


def test_frontend_openapi_schema_matches_app_openapi() -> None:
    schema_path = Path(__file__).resolve().parents[1] / "frontend" / "openapi.json"
    expected = json.loads(schema_path.read_text(encoding="utf-8"))
    assert expected == api.app.openapi()
