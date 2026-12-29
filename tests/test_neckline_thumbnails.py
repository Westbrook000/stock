"""Tests for deterministic structural thumbnail PNG renderer, anchor summary, and img_key cache."""

from __future__ import annotations

import json
from typing import Any

from caisen.services.neckline_alerts import NecklineAlertService, build_main_card
from caisen.services.thumbnail_renderer import (
    format_neckline_drawing_summary,
    render_thumbnail_png,
)
from caisen.storage import InMemoryStorageRepository

SAMPLE_THUMBNAIL: dict[str, Any] = {
    "close": [[0, 150], [50, 75], [100, 125], [150, 60], [200, 140], [255, 195]],
    "anchors": [[25, 165], [115, 148], [190, 132]],
    "lines": [[[25, 165], [255, 122]]],
    "events": [[235, 180]],
}


class _FakeMonitor:
    def get_symbols(self) -> dict[str, dict[str, Any]]:
        return {}

    def upsert_symbol(self, code: str, entry: dict[str, Any], *, dry_run: bool = False) -> dict[str, Any]:
        return {"ok": True, "status": "synced"}

    def remove_symbol(self, code: str, *, dry_run: bool = False) -> dict[str, Any]:
        return {"ok": True, "status": "removed"}

    def get_monitor_status(self) -> dict[str, Any]:
        return {"reachable": True, "enabled": False, "symbols": {}, "state_symbols": {}}

    def set_monitor_enabled(self, enabled: bool, *, dry_run: bool = False) -> dict[str, Any]:
        return {"ok": True, "enabled": enabled}

    def save_monitor_symbol(self, code: str, entry: dict[str, Any], *, dry_run: bool = False) -> dict[str, Any]:
        return {"ok": True, "code": code}

    def delete_monitor_symbol(self, code: str, *, dry_run: bool = False) -> dict[str, Any]:
        return {"ok": True, "code": code}


class _FakeFeishuWithImages:
    def __init__(self) -> None:
        self.uploads: int = 0
        self.sent_cards: list[dict[str, Any]] = []
        self.patched_cards: list[tuple[str, dict[str, Any]]] = []

    def send_card(self, card: dict[str, Any], *, idempotency_key: str | None = None, dry_run: bool = False) -> str:
        self.sent_cards.append(card)
        return f"om_card_{len(self.sent_cards)}"

    def patch_card(self, message_id: str, card: dict[str, Any], *, dry_run: bool = False) -> bool:
        self.patched_cards.append((message_id, card))
        return True

    def send_text(self, text: str, *, idempotency_key: str | None = None, dry_run: bool = False) -> str:
        return "om_txt"

    def upload_image(self, png_bytes: bytes, *, dry_run: bool = False) -> str | None:
        if dry_run:
            return None
        self.uploads += 1
        return f"img_key_{self.uploads}"


def test_render_thumbnail_png_is_deterministic_valid_png() -> None:
    png1 = render_thumbnail_png(SAMPLE_THUMBNAIL)
    png2 = render_thumbnail_png(SAMPLE_THUMBNAIL)
    assert png1.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png1) > 1000
    assert png1 == png2


def test_format_neckline_drawing_summary() -> None:
    geom = {
        "neckline_anchors": [
            {"date": "2025-03-10", "price": 12.4},
            {"date": "2026-01-15", "price": 12.1},
            {"date": "2026-11-18", "price": 11.8},
        ],
        "structure_bottom_price": 9.8,
    }
    assert format_neckline_drawing_summary(geom) == "颈线：25-03-10(12.40) → 26-11-18(11.80) · 底 9.800"
    assert format_neckline_drawing_summary({}) is None


def test_main_card_embeds_thumbnail_img_and_caches_img_key_by_sha256() -> None:
    repo = InMemoryStorageRepository()
    repo.create_scan_run("r_img", {"pattern_types": ["pure_neckline_bottom"]}, total=100)
    repo.save_neckline_snapshots(
        "r_img",
        [
            {
                "run_id": "r_img",
                "code": "605080",
                "kind": "stock",
                "name": "浙江自然",
                "action": "CONSIDER_BUY",
                "mode": "confirmed_pullback",
                "latest_date": "2026-12-29",
                "entry_price": 24.0,
                "measured_target_price": 30.0,
                "reward_risk": 3.1,
                "pullback_upper_edge": 23.45,
                "quality": {"formation_days": 582, "annualized_slope": -0.169, "touch_count": 5, "position_ratio": 0.25},
                "geometry": {
                    "thumbnail": SAMPLE_THUMBNAIL,
                    "neckline_anchors": [
                        {"date": "2025-03-10", "price": 26.2},
                        {"date": "2026-11-18", "price": 23.4},
                    ],
                    "structure_bottom_price": 18.5,
                },
            }
        ],
    )
    feishu = _FakeFeishuWithImages()
    svc = NecklineAlertService(repo, sync_adapter=_FakeMonitor(), feishu_client=feishu)

    out1 = svc.publish_close_cards("r_img", trading_date="2026-12-29")
    assert feishu.uploads == 1
    card_json = json.dumps(out1["main_card"], ensure_ascii=False)
    assert '"tag": "img"' in card_json
    assert '"img_key": "img_key_1"' in card_json
    assert "颈线：25-03-10(26.20) → 26-11-18(23.40) · 底 18.50" in card_json

    # Second publish reuses sha256 cached img_key with 0 additional uploads
    svc.publish_close_cards("r_img", trading_date="2026-12-29")
    assert feishu.uploads == 1

    # Direct pure card builder without img_keys still renders anchor summary cleanly
    recs = svc.get_recommendations("r_img")
    plain_card = build_main_card(recs, pool_count=0, run_id="r_img")
    assert "颈线：25-03-10(26.20) → 26-11-18(23.40) · 底 18.50" in json.dumps(plain_card, ensure_ascii=False)
