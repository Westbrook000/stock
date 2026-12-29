"""API, callback security, and CLI tests for 1d pure_neckline_bottom alert pool."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest

from caisen.api.app import create_app
from caisen.cli import main as cli_main
from caisen.services.neckline_alerts import sign_feishu_callback
from caisen.storage import InMemoryStorageRepository, use_repository


def _asgi_call(
    app: Any,
    method: str,
    path: str,
    *,
    query: str = "",
    body: bytes = b"",
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    raw_headers = [
        (k.lower().encode("latin-1"), v.encode("latin-1"))
        for k, v in (headers or {}).items()
    ]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query.encode("utf-8"),
        "headers": raw_headers,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8301),
    }

    async def _run() -> tuple[int, bytes]:
        sent = False
        status_code = 500
        chunks: list[bytes] = []

        async def receive() -> dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return {"type": "http.disconnect"}

        async def send(msg: dict[str, Any]) -> None:
            nonlocal status_code
            if msg["type"] == "http.response.start":
                status_code = int(msg["status"])
            elif msg["type"] == "http.response.body":
                chunks.append(bytes(msg.get("body") or b""))

        await app(scope, receive, send)
        return status_code, b"".join(chunks)

    code, payload = asyncio.run(_run())
    return code, json.loads(payload.decode("utf-8") or "{}")


def _seed(repo: InMemoryStorageRepository, run_id: str = "api_run_1") -> None:
    repo.create_scan_run(run_id, {"pattern_types": ["pure_neckline_bottom"]}, total=50)
    repo.update_scan_run(run_id, status="completed")
    repo.save_neckline_snapshots(
        run_id,
        [
            {
                "run_id": run_id,
                "code": "605080",
                "kind": "stock",
                "name": "浙江自然",
                "action": "CONSIDER_BUY",
                "mode": "confirmed_pullback",
                "pattern_id": "605080:pnb",
                "latest_date": "2026-12-24",
                "entry_price": 24.0,
                "stop_price": 22.08,
                "structure_exit_price": 20.4,
                "measured_target_price": 30.0,
                "reward_risk": 3.125,
                "frozen_neckline_price": 23.0,
                "pullback_upper_edge": 23.45,
                "quality": {"formation_days": 582, "annualized_slope": -0.169, "position_ratio": 0.25, "touch_count": 5},
            }
        ],
    )


def test_api_recommendations_snapshot_config_and_callback_security(monkeypatch: pytest.MonkeyPatch) -> None:
    repo = InMemoryStorageRepository()
    _seed(repo)
    secret = "api_secret"
    monkeypatch.setenv("CAISEN_FEISHU_WEBHOOK_SECRET", secret)
    monkeypatch.setenv("CAISEN_FEISHU_OWNER_OPEN_ID", "ou_owner")
    monkeypatch.setenv("CAISEN_FEISHU_CHAT_ID", "oc_owner")

    with use_repository(repo):
        app = create_app()

        st, body = _asgi_call(app, "GET", "/api/v1/neckline-alerts/recommendations", query="run_id=api_run_1")
        assert st == 200
        assert [x["code"] for x in body["confirmed_pullback"]] == ["605080"]

        st, body = _asgi_call(app, "GET", "/api/v1/neckline-alerts/snapshots/api_run_1/605080")
        assert st == 200
        assert body["entry_price"] == pytest.approx(24.0)

        st, _ = _asgi_call(app, "GET", "/api/v1/neckline-alerts/snapshots/api_run_1/999999")
        assert st == 404

        st, body = _asgi_call(
            app,
            "PUT",
            "/api/v1/neckline-alerts/config",
            body=json.dumps({"buffer_pct": 0.01, "expire_trading_days": 15}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st == 200
        assert body["buffer_pct"] == pytest.approx(0.01)
        assert body["expire_trading_days"] == 15

        # Forged HMAC -> 401
        raw = json.dumps({"event_id": "e1", "operator_id": "ou_owner", "chat_id": "oc_owner", "action_value": {"kind": "caisen.enroll", "run_id": "api_run_1", "code": "605080"}}).encode("utf-8")
        ts = str(int(time.time()))
        st, _ = _asgi_call(
            app,
            "POST",
            "/api/v1/mobile-hooks/feishu",
            body=raw,
            headers={"Content-Type": "application/json", "X-Caisen-Timestamp": ts, "X-Caisen-Signature": "forged"},
        )
        assert st == 401

        # Wrong operator -> 403
        bad_op_raw = json.dumps({"event_id": "e2", "operator_id": "ou_bad", "chat_id": "oc_owner", "action_value": {"kind": "caisen.enroll", "run_id": "api_run_1", "code": "605080"}}).encode("utf-8")
        st, _ = _asgi_call(
            app,
            "POST",
            "/api/v1/mobile-hooks/feishu",
            body=bad_op_raw,
            headers={"Content-Type": "application/json", "X-Caisen-Timestamp": ts, "X-Caisen-Signature": sign_feishu_callback(secret, ts, bad_op_raw)},
        )
        assert st == 403

        # Valid dry-run enroll via REST
        st, body = _asgi_call(
            app,
            "POST",
            "/api/v1/neckline-alerts/pool/enroll",
            body=json.dumps({"code": "605080", "run_id": "api_run_1", "dry_run": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st == 200
        assert body["code"] == "605080"


def test_cli_candidates_card_preview_config_and_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = InMemoryStorageRepository()
    _seed(repo)

    with use_repository(repo):
        assert cli_main(["candidates", "--run-id", "api_run_1", "--json"]) == 0
        cand = json.loads(capsys.readouterr().out)
        assert [x["code"] for x in cand["confirmed_pullback"]] == ["605080"]

        out_file = tmp_path / "cards.json"
        assert cli_main(["card-preview", "--run-id", "api_run_1", "--out", str(out_file), "--json"]) == 0
        capsys.readouterr()
        assert out_file.is_file()
        bundle: dict[str, Any] = json.loads(out_file.read_text(encoding="utf-8"))
        assert "main_card" in bundle and "alert_card" in bundle

        assert cli_main(["config", "set", "buffer_pct", "0.01", "--json"]) == 0
        cfg = json.loads(capsys.readouterr().out)
        assert cfg["buffer_pct"] == pytest.approx(0.01)

        assert cli_main(["snapshot", "--run-id", "api_run_1", "--code", "missing", "--json"]) == 1
        capsys.readouterr()

        assert cli_main(["pool", "enroll", "605080", "--run-id", "api_run_1", "--dry-run", "--json"]) == 0
        enr = json.loads(capsys.readouterr().out)
        assert enr["code"] == "605080"
        assert repo.list_alert_pool_entries() == []  # dry-run leaves DB untouched


def test_unified_monitor_api_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    repo = InMemoryStorageRepository()
    _seed(repo)
    store: dict[str, dict[str, Any]] = {
        "515450": {"name": "红利低波ETF", "upper": None, "lower": 1.488, "enabled": True, "note": "手动"},
    }
    state = {"enabled": False}

    class _FakeAdapter:
        def get_symbols(self) -> dict[str, dict[str, Any]]:
            return dict(store)

        def upsert_symbol(self, code: str, entry: dict[str, Any], *, dry_run: bool = False) -> dict[str, Any]:
            if not dry_run:
                store[code] = dict(entry)
            return {"ok": True, "status": "synced"}

        def remove_symbol(self, code: str, *, dry_run: bool = False) -> dict[str, Any]:
            if not dry_run:
                store.pop(code, None)
            return {"ok": True, "status": "removed"}

        def get_monitor_status(self) -> dict[str, Any]:
            return {
                "reachable": True,
                "error": None,
                "enabled": state["enabled"],
                "schedule_summary": "每 60 秒",
                "data_source": "auto",
                "symbols": dict(store),
                "state_symbols": {},
            }

        def set_monitor_enabled(self, enabled: bool, *, dry_run: bool = False) -> dict[str, Any]:
            if not dry_run:
                state["enabled"] = enabled
            return {"ok": True, "enabled": enabled}

        def save_monitor_symbol(self, code: str, entry: dict[str, Any], *, dry_run: bool = False) -> dict[str, Any]:
            if not dry_run:
                store[code] = dict(entry)
            return {"ok": True, "code": code, "entry": dict(entry)}

        def delete_monitor_symbol(self, code: str, *, dry_run: bool = False) -> dict[str, Any]:
            if not dry_run:
                store.pop(code, None)
            return {"ok": True, "code": code, "status": "deleted"}

    fake_adapter = _FakeAdapter()
    monkeypatch.setattr(
        "caisen.api.routers.neckline_alerts._get_service",
        lambda: __import__("caisen.services.neckline_alerts", fromlist=["NecklineAlertService"]).NecklineAlertService(
            repo, sync_adapter=fake_adapter
        ),
    )

    with use_repository(repo):
        app = create_app()
        st, body = _asgi_call(app, "GET", "/api/v1/neckline-alerts/monitor")
        assert st == 200
        assert body["total"] == 1
        assert body["items"][0]["code"] == "515450"
        assert body["items"][0]["source"] == "manual"

        st, body = _asgi_call(
            app,
            "PUT",
            "/api/v1/neckline-alerts/monitor/enabled",
            body=json.dumps({"enabled": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st == 200 and body["enabled"] is True

        st, _ = _asgi_call(
            app,
            "PUT",
            "/api/v1/neckline-alerts/monitor/symbols/600519",
            body=json.dumps({"name": "贵州茅台", "upper": 1600, "lower": 1450, "enabled": True, "note": "手动添加"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st == 200
        assert "600519" in store

        # Reject invalid bounds (upper <= lower)
        st, _ = _asgi_call(
            app,
            "PUT",
            "/api/v1/neckline-alerts/monitor/symbols/600519",
            body=json.dumps({"upper": 1400, "lower": 1500}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st == 400

        st, _ = _asgi_call(app, "DELETE", "/api/v1/neckline-alerts/monitor/symbols/600519")
        assert st == 200
        assert "600519" not in store
