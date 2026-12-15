"""Tests for FastAPI serving of built React frontend with legacy fallback."""

from __future__ import annotations

import asyncio
import importlib
from pathlib import Path
from typing import Any, Dict, List

import pytest


def _get_app_sync(asgi_app: Any, path: str) -> tuple[int, str]:
    async def _run() -> tuple[int, str]:
        scope: Dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 0),
            "server": ("127.0.0.1", 80),
        }
        status_code = 500
        chunks: List[bytes] = []

        async def receive() -> Dict[str, Any]:
            return {"type": "http.disconnect"}

        async def send(message: Dict[str, Any]) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
            elif message["type"] == "http.response.body":
                chunks.append(bytes(message.get("body", b"")))

        await asgi_app(scope, receive, send)
        return status_code, b"".join(chunks).decode("utf-8")

    return asyncio.run(_run())


def test_home_falls_back_to_legacy_static_when_frontend_dist_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_module = importlib.import_module("caisen.api.app")
    monkeypatch.setattr(app_module, "FRONTEND_DIST", tmp_path / "missing-dist")
    application = app_module.create_app()
    status, body = _get_app_sync(application, "/")
    assert status == 200
    assert "/static/app.css" in body


def test_home_serves_built_react_app_when_frontend_dist_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_module = importlib.import_module("caisen.api.app")
    dist_dir = tmp_path / "dist"
    assets_dir = dist_dir / "assets"
    assets_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text(
        '<!doctype html><html><body><div id="root"></div><script src="/assets/app.js"></script></body></html>',
        encoding="utf-8",
    )
    (assets_dir / "app.js").write_text("console.log('react');", encoding="utf-8")

    monkeypatch.setattr(app_module, "FRONTEND_DIST", dist_dir)
    application = app_module.create_app()

    status_root, body_root = _get_app_sync(application, "/")
    assert status_root == 200
    assert '<div id="root"></div>' in body_root

    status_spa, body_spa = _get_app_sync(application, "/scan")
    assert status_spa == 200
    assert '<div id="root"></div>' in body_spa

    status_asset, body_asset = _get_app_sync(application, "/assets/app.js")
    assert status_asset == 200
    assert "console.log('react');" in body_asset
