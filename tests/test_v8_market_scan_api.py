"""End-to-end API and market scan tests for Bull Flag V2 and Bi-Directional Triangle Top (Ticket 04)."""

from __future__ import annotations

import asyncio
from concurrent.futures import Executor, Future
from datetime import timedelta
import json
from pathlib import Path
import time
from urllib.parse import urlencode
import pandas as pd
import pytest

from caisen import api
from caisen.market_data import default_china_calendar
from tests.test_triangle_top import _make_triangle_top_bars


class _AsgiResponse:
    def __init__(self, status_code: int, body: bytes):
        self.status_code = status_code
        self.body = body

    def json(self):
        return json.loads(self.body.decode("utf-8"))


class _AsgiClient:
    """Minimal dependency-free ASGI client exercising FastAPI routing, query/body parsing, and JSON serialization."""

    def __init__(self, app):
        self.app = app

    def request(self, method: str, path: str, *, params: dict | None = None, json_body=None) -> _AsgiResponse:
        query_string = urlencode([(k, v) for k, v in (params or {}).items() if v is not None]).encode("utf-8")
        raw_body = b""
        headers = []
        if json_body is not None:
            raw_body = json.dumps(json_body).encode("utf-8")
            headers.append((b"content-type", b"application/json"))
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method.upper(),
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": query_string,
            "headers": headers,
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8301),
        }

        async def _run():
            sent_body = False
            status_code = 500
            chunks = []

            async def receive():
                nonlocal sent_body
                if not sent_body:
                    sent_body = True
                    return {"type": "http.request", "body": raw_body, "more_body": False}
                return {"type": "http.disconnect"}

            async def send(message):
                nonlocal status_code
                if message["type"] == "http.response.start":
                    status_code = int(message["status"])
                elif message["type"] == "http.response.body":
                    chunks.append(message.get("body", b""))

            await self.app(scope, receive, send)
            return _AsgiResponse(status_code, b"".join(chunks))

        return asyncio.run(_run())

    def get(self, path: str, *, params: dict | None = None) -> _AsgiResponse:
        return self.request("GET", path, params=params)

    def post(self, path: str, *, json: dict | None = None) -> _AsgiResponse:
        return self.request("POST", path, json_body=json)


def _write_csv_instrument(root: Path, code: str, kind: str, bars: pd.DataFrame) -> Path:
    folder = "stocks" if kind == "stock" else "etfs"
    dest = root / "data" / folder / f"{code}.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(bars["date"]).dt.strftime("%Y-%m-%d"),
            "code": code,
            "name": f"样本{code}",
            "open": bars["open"].astype(float),
            "high": bars["high"].astype(float),
            "low": bars["low"].astype(float),
            "close": bars["close"].astype(float),
            "volume": bars.get("volume", pd.Series([1000.0] * len(bars))).astype(float),
        }
    )
    out.to_csv(dest, index=False)
    return dest


class _InlineExecutor(Executor):
    """Run scan worker tasks synchronously in-process without spawning threads or subprocesses."""

    def submit(self, fn, /, *args, **kwargs):
        future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as exc:
            future.set_exception(exc)
        return future


def _wait_for_job(client: _AsgiClient, job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        payload = client.get(f"/api/v1/jobs/{job_id}").json()
        if payload.get("status") in {"completed", "partial_failed", "failed", "interrupted"}:
            return payload
        time.sleep(0.01)
    raise AssertionError(f"scan job {job_id} did not finish within {timeout}s")


@pytest.fixture
def scan_env(tmp_path, monkeypatch):
    """Isolated temp CSV root, SQLite DB, inline scan executor, and ASGI client."""
    db_path = tmp_path / "caisen.sqlite3"
    monkeypatch.setenv("CAISEN_DB", str(db_path))
    monkeypatch.setattr(api, "ROOT", str(tmp_path))
    monkeypatch.setattr(api, "_jobs", {})
    monkeypatch.setattr(api, "_create_scan_executor", lambda max_workers: _InlineExecutor())
    return tmp_path, _AsgiClient(api.app)


def _expand_weekly_bars_to_daily(weekly_bars: pd.DataFrame, start_monday: str = "2024-01-08") -> pd.DataFrame:
    """Expand synthetic weekly bars into verified XSHG daily bars whose aggregate_weekly matches OHLC."""
    cal = default_china_calendar()
    assert cal is not None
    monday = pd.Timestamp(start_monday)
    daily_rows = []
    for row in weekly_bars.itertuples():
        sessions = None
        while not sessions:
            sessions = cal.sessions_of_week(monday)
            monday = monday + timedelta(days=7)
        o, h, lo, c = float(row.open), float(row.high), float(row.low), float(row.close)
        vol = float(getattr(row, "volume", 1_000_000.0))
        mid = 0.5 * (o + c)
        per_vol = vol / len(sessions)
        if len(sessions) == 1:
            daily_rows.append({"date": sessions[0], "open": o, "high": h, "low": lo, "close": c, "volume": vol})
            continue
        for idx, dt in enumerate(sessions):
            if idx == 0:
                daily_rows.append({"date": dt, "open": o, "high": h, "low": lo, "close": mid, "volume": per_vol})
            elif idx == len(sessions) - 1:
                daily_rows.append({
                    "date": dt,
                    "open": mid,
                    "high": max(mid, c),
                    "low": min(mid, c),
                    "close": c,
                    "volume": per_vol,
                })
            else:
                daily_rows.append({"date": dt, "open": mid, "high": mid, "low": mid, "close": mid, "volume": per_vol})
    return pd.DataFrame(daily_rows)


def test_api_triangle_top_1d_and_1w_watch_buy_and_silent_downward_invalidation(scan_env):
    root, client = scan_env
    # 1. 1d WATCH forming triangle_top near upper rail (bar 46 is end of wedge)
    tri_up_full = _make_triangle_top_bars(breakout_mode="up", total_days=70)
    watch_1d = tri_up_full.iloc[:47].copy()
    watch_1d.iloc[-1, watch_1d.columns.get_loc("close")] = float(watch_1d.iloc[-1]["high"])
    _write_csv_instrument(root, "000020", "stock", watch_1d)

    # 2. 1d confirmed bullish triangle_top (breakout at bar 47)
    buy_1d = tri_up_full.iloc[:48].copy()
    _write_csv_instrument(root, "000021", "stock", buy_1d)

    # 3. 1d downward breakdown triangle_top -> retires silently, NO SELL_IF_HELD or risk warning
    tri_down_1d = _make_triangle_top_bars(breakout_mode="down", total_days=70).iloc[:48].copy()
    _write_csv_instrument(root, "000022", "stock", tri_down_1d)

    # 4. 1w confirmed bullish triangle_top
    daily_tri_1w = _expand_weekly_bars_to_daily(tri_up_full.iloc[:48].copy())
    _write_csv_instrument(root, "000023", "stock", daily_tri_1w)

    # 5. 1w WATCH forming triangle_top near upper rail
    watch_1w_bars = tri_up_full.iloc[:47].copy()
    watch_1w_bars.iloc[-1, watch_1w_bars.columns.get_loc("close")] = float(watch_1w_bars.iloc[-1]["high"])
    _write_csv_instrument(root, "000024", "stock", _expand_weekly_bars_to_daily(watch_1w_bars))

    scan = client.post(
        "/api/v1/scans",
        json={"timeframes": ["1d", "1w"], "kinds": ["stock"], "experiment": "v8_triangle_top_only"},
    )
    assert scan.status_code == 202
    job_id = scan.json()["job_id"]
    job = _wait_for_job(client, job_id)
    assert job["status"] == "completed"

    items = {item["code"]: item for item in client.get(f"/api/v1/scans/{job_id}/results").json()["items"]}

    assert items["000020"]["action"] == "WATCH"
    assert "forming_near_frozen_boundary" in items["000020"]["reason_codes"]
    assert items["000020"]["watch"][0]["pattern_type"] == "triangle_top"
    assert items["000020"]["patterns"][0]["direction"] == "bullish"

    assert items["000021"]["action"] == "CONSIDER_BUY"
    assert items["000021"]["selected_plan"]["timeframe"] == "1d"
    assert items["000021"]["patterns"][0]["pattern_type"] == "triangle_top"
    assert items["000021"]["patterns"][0]["direction"] == "bullish"

    assert items["000022"]["action"] != "SELL_IF_HELD"
    assert "confirmed_bearish_structure_sell_warning_if_held" not in items["000022"].get("reason_codes", [])
    assert not any(p["pattern_type"] == "triangle_top" for p in items["000022"].get("patterns", []))

    assert items["000023"]["action"] == "CONSIDER_BUY"
    assert items["000023"]["selected_plan"]["timeframe"] == "1w"

    assert items["000024"]["action"] == "WATCH"
    assert items["000024"]["watch"][0]["timeframe"] == "1w"
    assert items["000024"]["watch"][0]["pattern_type"] == "triangle_top"
    assert "forming_near_frozen_boundary" in items["000024"]["reason_codes"]

    # Combined V8 + pure_neckline profile also admits bullish triangle_top cleanly
    full_v8_detail = client.get(
        "/api/v1/analysis",
        params={"code": "000021", "kind": "stock", "timeframe": "1d", "experiment": "pure_neckline_bottom_v8_pole_patterns"},
    ).json()
    assert full_v8_detail["recognition_experiment"] == "pure_neckline_bottom_v8_pole_patterns"
    assert full_v8_detail["decision"]["action"] == "CONSIDER_BUY"

    # Detail API checks Chinese display label ("收敛三角形", not "收敛三角形头部") and valid trade_plan
    detail_up = client.get(
        "/api/v1/analysis",
        params={"code": "000021", "kind": "stock", "timeframe": "1d", "experiment": "v8_triangle_top_only"},
    ).json()
    assert detail_up["decision"]["action"] == "CONSIDER_BUY"
    tri_pat = detail_up["patterns"][0]
    assert tri_pat["display_label"].startswith("收敛三角形，")
    assert "头部" not in tri_pat["display_label"]
    assert tri_pat["trade_plan"]["decision"] == "CONSIDER_BUY"
    assert "ambiguous_structure" not in tri_pat.get("flags", [])

    detail_down = client.get(
        "/api/v1/analysis",
        params={"code": "000022", "kind": "stock", "timeframe": "1d", "experiment": "v8_triangle_top_only"},
    ).json()
    assert detail_down["decision"]["action"] != "SELL_IF_HELD"
    assert detail_down["patterns"] == []
