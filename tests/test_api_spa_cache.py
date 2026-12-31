from __future__ import annotations

import importlib
from pathlib import Path

from fastapi.routing import APIRoute


def test_spa_index_html_disables_browser_caching(tmp_path: Path, monkeypatch) -> None:
    api_app = importlib.import_module("caisen.api.app")
    index_html = tmp_path / "index.html"
    index_html.write_text("<!doctype html><html><body>caisen</body></html>", encoding="utf-8")
    monkeypatch.setattr(api_app, "_resolve_index_html", lambda: str(index_html))

    resp = api_app.home()
    assert resp.headers.get("cache-control") == "no-cache"
    assert Path(resp.path) == index_html

    app = api_app.create_app()
    spa_routes = {
        route.path: route.endpoint
        for route in app.routes
        if isinstance(route, APIRoute) and route.path in ("/", "/detail")
    }
    assert spa_routes == {"/": api_app.home, "/detail": api_app.home}
