"""End-to-end API and market scan tests for Bull Flag V2 and Bi-Directional Triangle Top (Ticket 04)."""

from __future__ import annotations

import asyncio
from concurrent.futures import Executor, Future
from datetime import timedelta
import json
import math
from pathlib import Path
import time
from urllib.parse import urlencode
import pandas as pd
import pytest

from caisen import api
from caisen.market import default_china_calendar
from caisen.research_config import production_default_recognition_config
from tests.test_bull_flag_v2 import _make_bull_flag_v2_bars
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


def test_api_experiment_param_validation_and_v8_default(scan_env):
    root, client = scan_env
    bars = _make_bull_flag_v2_bars(breakout_above_hi0=True, clear_hi0_offset=None, total_days=55).iloc[:37].copy()
    _write_csv_instrument(root, "000001", "stock", bars)

    # 1. Unknown non-empty experiment returns HTTP 400 on both /api/v1/analysis and /api/v1/scans.
    bad_analysis = client.get("/api/v1/analysis", params={"code": "000001", "kind": "stock", "experiment": "no_such_exp"})
    assert bad_analysis.status_code == 400

    bad_scan = client.post("/api/v1/scans", json={"timeframes": ["1d"], "kinds": ["stock"], "experiment": "no_such_exp"})
    assert bad_scan.status_code == 400

    # 2. Omitted or empty experiment defaults to the full V8 production profile.
    default_analysis = client.get("/api/v1/analysis", params={"code": "000001", "kind": "stock"})
    assert default_analysis.status_code == 200
    default_payload = default_analysis.json()
    assert default_payload["recognition_experiment"] == production_default_recognition_config().experiment_id
    assert default_payload["recognition_experiment"] == "pure_neckline_bottom_v8_pole_patterns"

    default_scan = client.post("/api/v1/scans", json={"timeframes": ["1d"], "kinds": ["stock"]})
    assert default_scan.status_code == 202
    default_job = _wait_for_job(client, default_scan.json()["job_id"])
    assert default_job["status"] == "completed"
    assert default_job["versions"]["recognition_experiment"] == production_default_recognition_config().experiment_id

    # 3. Explicit V8 experiment activates Bull Flag V2 and records metadata in scan job.
    v8_analysis = client.get(
        "/api/v1/analysis",
        params={"code": "000001", "kind": "stock", "experiment": "v8_pole_patterns_only"},
    )
    assert v8_analysis.status_code == 200
    v8_payload = v8_analysis.json()
    assert v8_payload["recognition_experiment"] == "v8_pole_patterns_only"
    assert v8_payload["decision"]["action"] == "CONSIDER_BUY"
    assert v8_payload["decision"]["selected_plan"]["decision"] == "CONSIDER_BUY"
    assert "bull_flag_prior_high_cleared" in v8_payload["decision"]["reason_codes"]
    assert all("ambiguous_structure" not in p.get("flags", []) for p in v8_payload["patterns"])

    v8_scan = client.post(
        "/api/v1/scans",
        json={"timeframes": ["1d"], "kinds": ["stock"], "experiment": "v8_pole_patterns_only"},
    )
    assert v8_scan.status_code == 202
    v8_job_id = v8_scan.json()["job_id"]
    v8_job = _wait_for_job(client, v8_job_id)
    assert v8_job["status"] == "completed"
    assert v8_job["versions"]["recognition_experiment"] == "v8_pole_patterns_only"
    results = client.get(f"/api/v1/scans/{v8_job_id}/results").json()
    assert results["total"] == 1
    row = results["items"][0]
    assert row["action"] == "CONSIDER_BUY"
    assert "bull_flag_prior_high_cleared" in row["reason_codes"]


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


def test_api_bull_flag_v2_1d_and_1w_watch_locked_and_prior_high_cleared(scan_env):
    root, client = scan_env
    # 1. 1d WATCH near frozen upper rail (bar 35 is last consolidation bar before breakout at 36)
    bars_locked_full = _make_bull_flag_v2_bars(breakout_above_hi0=False, clear_hi0_offset=3, total_days=55)
    watch_1d = bars_locked_full.iloc[:36].copy()
    # Nudge last close inside 2 ATR below upper rail so forming_near_frozen_boundary triggers cleanly
    watch_1d.iloc[-1, watch_1d.columns.get_loc("close")] = float(watch_1d.iloc[-1]["high"])
    _write_csv_instrument(root, "000010", "stock", watch_1d)

    # 2. 1d breakout below hi0 -> CONSIDER_BUY + bull_flag_target_locked + pending_prior_high
    buy_locked_1d = bars_locked_full.iloc[:37].copy()
    buy_locked_1d.loc[36, "close"] = 11.70
    buy_locked_1d.loc[36, "open"] = 11.65
    buy_locked_1d.loc[36, "high"] = 11.75
    buy_locked_1d.loc[36, "low"] = 11.60
    _write_csv_instrument(root, "000011", "stock", buy_locked_1d)

    # 3. 1d follow-through clearing hi0 -> bull_flag_prior_high_cleared + unlocked target
    cleared_1d = bars_locked_full.iloc[:40].copy()
    _write_csv_instrument(root, "000012", "stock", cleared_1d)

    # 4. 1w Bull Flag V2 breakout clearing hi0 -> CONSIDER_BUY on 1w scan & analysis
    weekly_flag = _make_bull_flag_v2_bars(breakout_above_hi0=True, clear_hi0_offset=None, total_days=55).iloc[:37].copy()
    daily_from_weekly = _expand_weekly_bars_to_daily(weekly_flag)
    _write_csv_instrument(root, "000013", "stock", daily_from_weekly)

    scan = client.post(
        "/api/v1/scans",
        json={"timeframes": ["1d", "1w"], "kinds": ["stock"], "experiment": "v8_bull_flag_v2_only"},
    )
    assert scan.status_code == 202
    job_id = scan.json()["job_id"]
    job = _wait_for_job(client, job_id)
    assert job["status"] == "completed"
    assert job["versions"]["recognition_experiment"] == "v8_bull_flag_v2_only"

    items = {item["code"]: item for item in client.get(f"/api/v1/scans/{job_id}/results").json()["items"]}

    assert items["000010"]["action"] == "WATCH"
    assert "forming_near_frozen_boundary" in items["000010"]["reason_codes"]
    assert items["000010"]["watch"][0]["pattern_type"] == "bull_flag"

    assert items["000011"]["action"] == "CONSIDER_BUY"
    scanned_flag = next(pattern for pattern in items["000011"]["patterns"]
                        if pattern["pattern_type"] == "bull_flag" and pattern["timeframe"] == "1d")
    assert scanned_flag["breakout_attempt"]["state"] == "confirmed"
    assert scanned_flag["breakout_attempt"]["required_close"] > 0
    assert "bull_flag_target_locked" in items["000011"]["reason_codes"]
    assert items["000011"]["selected_plan"]["measured_target_status"] == "pending_prior_high"

    assert "bull_flag_prior_high_cleared" in items["000012"]["reason_codes"]
    assert items["000012"]["action"] == "WAIT"
    detail_cleared = client.get(
        "/api/v1/analysis",
        params={"code": "000012", "kind": "stock", "timeframe": "1d", "experiment": "v8_bull_flag_v2_only"},
    ).json()
    pat_12 = detail_cleared["patterns"][0]
    fb_12 = {item["code"]: item["value"] for item in pat_12["evidence"]}["flag_breakout"]
    assert fb_12["flag_breakout_stage"] == "prior_high_cleared"
    assert fb_12["measured_target_locked"] is False
    assert len(pat_12["targets"]) == 1
    assert "bull_flag_prior_high_cleared" in detail_cleared["decision"]["reason_codes"]

    assert items["000013"]["action"] == "CONSIDER_BUY"
    assert items["000013"]["selected_plan"]["timeframe"] == "1w"
    assert items["000013"]["selected_plan"]["measured_target_status"] == "active"
    assert "bull_flag_prior_high_cleared" in items["000013"]["reason_codes"]

    # Single-symbol 1w analysis returns trade_plan, chart bars, and flag_geometry
    detail_1w = client.get(
        "/api/v1/analysis",
        params={"code": "000013", "kind": "stock", "timeframe": "1w", "experiment": "v8_bull_flag_v2_only"},
    )
    assert detail_1w.status_code == 200
    payload_1w = detail_1w.json()
    assert payload_1w["decision"]["action"] == "CONSIDER_BUY"
    assert payload_1w["patterns"][0]["pattern_type"] == "bull_flag"
    assert payload_1w["patterns"][0]["trade_plan"]["decision"] == "CONSIDER_BUY"
    assert payload_1w["patterns"][0]["trade_plan"]["measured_target_status"] == "active"
    assert "bull_flag_prior_high_cleared" in payload_1w["decision"]["reason_codes"]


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


def _prepend_calm_history(bars: pd.DataFrame, extra_bars: int = 1400, base_price: float = 10.0) -> pd.DataFrame:
    """Prepend calm trading sessions spanning >5 calendar years so _recognition_window yields chart_offset > 0."""
    first_date = pd.Timestamp(bars["date"].iloc[0])
    prior_dates = pd.bdate_range(end=first_date - timedelta(days=1), periods=extra_bars)
    prior_rows = []
    for idx, dt in enumerate(prior_dates):
        c = base_price + (0.04 if idx % 2 == 0 else -0.04)
        o = c - 0.01
        prior_rows.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "open": o,
                "high": max(o, c) + 0.03,
                "low": min(o, c) - 0.03,
                "close": c,
                "volume": 1_000_000.0,
            }
        )
    return pd.concat([pd.DataFrame(prior_rows), bars], ignore_index=True)


def test_api_v8_watch_with_positive_chart_offset_over_five_years(scan_env):
    root, client = scan_env

    # 1. Forming Bull Flag V2 over >5y daily history (len > 1300 => chart_offset > 0)
    flag_tail = _make_bull_flag_v2_bars(breakout_above_hi0=False, clear_hi0_offset=3, total_days=55).iloc[:36].copy()
    flag_tail.iloc[-1, flag_tail.columns.get_loc("close")] = float(flag_tail.iloc[-1]["high"])
    long_flag = _prepend_calm_history(flag_tail, extra_bars=1400, base_price=10.0)
    assert len(long_flag) > 1300
    _write_csv_instrument(root, "000030", "stock", long_flag)

    # 2. Forming bullish Triangle Top over >5y daily history (len > 1300 => chart_offset > 0)
    tri_tail = _make_triangle_top_bars(breakout_mode="up", total_days=70).iloc[:47].copy()
    tri_tail.iloc[-1, tri_tail.columns.get_loc("close")] = float(tri_tail.iloc[-1]["high"])
    long_tri = _prepend_calm_history(tri_tail, extra_bars=1400, base_price=10.0)
    assert len(long_tri) > 1300
    _write_csv_instrument(root, "000031", "stock", long_tri)

    expected = {
        "000030": ("bull_flag", len(long_flag) - 1),
        "000031": ("triangle_top", len(long_tri) - 1),
    }

    expected_boundaries = {}
    for code, (ptype, global_last_idx) in expected.items():
        resp = client.get(
            "/api/v1/analysis",
            params={"code": code, "kind": "stock", "timeframe": "1d", "experiment": "v8_pole_patterns_only"},
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["_chart_offset"] > 0
        assert payload["decision"]["action"] == "WATCH"
        assert "forming_near_frozen_boundary" in payload["decision"]["reason_codes"]
        watch_list = payload["decision"]["watch"]
        assert len(watch_list) >= 1
        watch_entry = next(item for item in watch_list if item["pattern_type"] == ptype)
        boundary = watch_entry["boundary"]
        assert math.isfinite(boundary) and boundary > 0.0
        assert 0.0 < watch_entry["distance_atr"] <= 2.0 + 1e-12

        pattern = next(p for p in payload["patterns"] if p["pattern_type"] == ptype and p["state"] == "forming")
        upper_line = pattern["neckline"]
        expected_upper = float(upper_line["slope"]) * global_last_idx + float(upper_line["intercept"])
        assert boundary == pytest.approx(expected_upper, rel=1e-9, abs=1e-9)
        assert 0.0 < expected_upper - watch_entry["close"] <= 2.0 * watch_entry["previous_atr"] + 1e-12
        expected_boundaries[code] = expected_upper

    scan = client.post(
        "/api/v1/scans",
        json={"timeframes": ["1d"], "kinds": ["stock"], "experiment": "v8_pole_patterns_only"},
    )
    assert scan.status_code == 202
    job_id = scan.json()["job_id"]
    job = _wait_for_job(client, job_id)
    assert job["status"] == "completed"
    items = {item["code"]: item for item in client.get(f"/api/v1/scans/{job_id}/results").json()["items"]}

    for code, (ptype, _global_last_idx) in expected.items():
        row = items[code]
        assert row["action"] == "WATCH"
        assert "forming_near_frozen_boundary" in row["reason_codes"]
        watch_entry = next(item for item in row["watch"] if item["pattern_type"] == ptype)
        boundary = watch_entry["boundary"]
        assert math.isfinite(boundary) and boundary > 0.0
        assert boundary == pytest.approx(expected_boundaries[code], rel=1e-9, abs=1e-9)
        assert 0.0 < watch_entry["distance_atr"] <= 2.0 + 1e-12
        assert boundary > row["latest_close"]
