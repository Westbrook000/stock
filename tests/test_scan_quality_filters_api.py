"""API & storage contract tests for Action-Shape Linkage, quality filters/sort, and run management."""

from __future__ import annotations

from caisen import api
from caisen.storage import InMemoryStorageRepository, use_repository
from caisen.store import (
    create_scan_run,
    query_scan_results,
    save_scan_result,
    update_scan_run,
)
from tests.test_v8_market_scan_api import _AsgiClient


def _seed_quality_run() -> str:
    run_id = "manual-full-run"
    create_scan_run(run_id, {"timeframes": ["1d", "1w"], "kinds": ["stock", "etf"]}, total=200)
    update_scan_run(run_id, status="completed", scanned=200)

    # 002675 regression: CONSIDER_BUY comes from bull_flag, while pure_neckline_bottom is forming
    save_scan_result(
        run_id,
        0,
        {
            "summary_version": 2,
            "code": "002675",
            "kind": "stock",
            "name": "东诚药业",
            "category": "stock",
            "action": "CONSIDER_BUY",
            "selected_plan": {"timeframe": "1d", "planned_risk_pct": 0.08, "reward_risk": 2.5},
            "patterns": [
                {
                    "pattern_id": "flg-2675",
                    "pattern_type": "bull_flag",
                    "direction": "bullish",
                    "timeframe": "1d",
                    "state": "confirmed",
                    "formed_at": "2026-10-01",
                    "confirmation_date": "2026-11-01",
                    "decision_pattern": True,
                    "quality": {
                        "formation_days": 25,
                        "correction_ratio": 0.22,
                        "channel_width_ratio": 0.20,
                        "pole_gain_pct": 0.30,
                        "pole_er": 0.80,
                        "prior_high_cleared": True,
                        "volume_ratio": 1.7,
                    },
                },
                {
                    "pattern_id": "pnb-2675",
                    "pattern_type": "pure_neckline_bottom",
                    "direction": "bullish",
                    "timeframe": "1d",
                    "state": "forming",
                    "formed_at": "2025-01-01",
                    "decision_pattern": False,
                    "quality": {
                        "formation_days": 400,
                        "annualized_slope": -0.05,
                        "touch_count": 3,
                        "position_ratio": 0.20,
                        "prepattern_drawdown": 0.45,
                    },
                },
            ],
        },
    )

    # High-quality 1-year pure_neckline_bottom (CONSIDER_BUY)
    save_scan_result(
        run_id,
        1,
        {
            "summary_version": 2,
            "code": "000001",
            "kind": "stock",
            "name": "高质量主底",
            "category": "stock",
            "action": "CONSIDER_BUY",
            "patterns": [
                {
                    "pattern_id": "pnb-good",
                    "pattern_type": "pure_neckline_bottom",
                    "direction": "bullish",
                    "timeframe": "1d",
                    "state": "confirmed",
                    "formed_at": "2025-01-01",
                    "confirmation_date": "2026-02-01",
                    "decision_pattern": True,
                    "quality": {
                        "formation_days": 365,
                        "annualized_slope": -0.10,
                        "touch_count": 3,
                        "position_ratio": 0.35,
                        "prepattern_drawdown": 0.40,
                        "volume_ratio": 1.2,
                    },
                }
            ],
        },
    )

    # Low-position short-duration support_spring (must pass preset with no duration requirement)
    save_scan_result(
        run_id,
        2,
        {
            "summary_version": 2,
            "code": "000002",
            "kind": "stock",
            "name": "低位破底翻",
            "category": "stock",
            "action": "CONSIDER_BUY",
            "patterns": [
                {
                    "pattern_id": "spr-good",
                    "pattern_type": "support_spring",
                    "direction": "bullish",
                    "timeframe": "1d",
                    "state": "confirmed",
                    "formed_at": "2026-10-15",
                    "confirmation_date": "2026-11-20",
                    "decision_pattern": True,
                    "quality": {
                        "formation_days": 35,
                        "touch_count": 2,
                        "position_ratio": 0.25,
                        "volume_ratio": 1.1,
                    },
                }
            ],
        },
    )

    # bull_flag at exact 0.25 retracement (must fail strict < 0.25 preset) + WATCH linkage test
    save_scan_result(
        run_id,
        3,
        {
            "summary_version": 2,
            "code": "000003",
            "kind": "stock",
            "name": "边界旗形",
            "category": "stock",
            "action": "WATCH",
            "patterns": [
                {
                    "pattern_id": "flg-edge",
                    "pattern_type": "bull_flag",
                    "direction": "bullish",
                    "timeframe": "1d",
                    "state": "confirmed",
                    "formed_at": "2026-10-01",
                    "confirmation_date": "2026-11-01",
                    "decision_pattern": False,
                    "quality": {
                        "formation_days": 20,
                        "correction_ratio": 0.25,
                        "channel_width_ratio": 0.20,
                        "pole_gain_pct": 0.22,
                        "pole_er": 0.70,
                        "prior_high_cleared": False,
                    },
                },
                {
                    "pattern_id": "pnb-watch",
                    "pattern_type": "pure_neckline_bottom",
                    "direction": "bullish",
                    "timeframe": "1d",
                    "state": "forming",
                    "formed_at": "2025-06-01",
                    "decision_pattern": True,
                    "quality": {
                        "formation_days": 200,
                        "annualized_slope": -0.02,
                        "touch_count": 4,
                        "position_ratio": 0.15,
                    },
                },
            ],
        },
    )
    return run_id


def test_action_shape_linkage_excludes_unconfirmed_other_pattern() -> None:
    repo = InMemoryStorageRepository()
    with use_repository(repo):
        run_id = _seed_quality_run()
        client = _AsgiClient(api.app)

        # 002675 must NOT appear for CONSIDER_BUY + pure_neckline_bottom
        resp = client.get(
            f"/api/v1/scans/{run_id}/results",
            params={"action": "CONSIDER_BUY", "pattern_types": "pure_neckline_bottom"},
        )
        assert resp.status_code == 200
        codes = [row["code"] for row in resp.json()["items"]]
        assert "002675" not in codes
        assert codes == ["000001"]

        # 002675 MUST appear for CONSIDER_BUY + bull_flag
        resp_flag = client.get(
            f"/api/v1/scans/{run_id}/results",
            params={"action": "CONSIDER_BUY", "pattern_types": "bull_flag"},
        )
        assert [row["code"] for row in resp_flag.json()["items"]] == ["002675"]

        # Without action filter, pure_neckline_bottom still matches 002675
        resp_any = client.get(
            f"/api/v1/scans/{run_id}/results",
            params={"pattern_types": "pure_neckline_bottom"},
        )
        assert "002675" in [row["code"] for row in resp_any.json()["items"]]

        # WATCH + bull_flag must NOT match 000003 whose WATCH is driven by pure_neckline_bottom
        resp_watch_flag = client.get(
            f"/api/v1/scans/{run_id}/results",
            params={"action": "WATCH", "pattern_types": "bull_flag"},
        )
        assert resp_watch_flag.json()["items"] == []

        resp_watch_pnb = client.get(
            f"/api/v1/scans/{run_id}/results",
            params={"action": "WATCH", "pattern_types": "pure_neckline_bottom"},
        )
        assert [row["code"] for row in resp_watch_pnb.json()["items"]] == ["000003"]


def test_quality_filters_preset_boundaries_and_sort_missing_last() -> None:
    repo = InMemoryStorageRepository()
    with use_repository(repo):
        run_id = _seed_quality_run()
        client = _AsgiClient(api.app)

        # Curated preset parameters across all 4 patterns
        resp = client.get(
            f"/api/v1/scans/{run_id}/results",
            params={
                "min_bottom_formation_days": 365,
                "min_annualized_slope": -0.10,
                "max_bottom_position_ratio": 0.35,
                "min_bottom_touch_count": 3,
                "max_spring_position_ratio": 0.25,
                "min_spring_touch_count": 2,
                "max_correction_ratio": 0.25,
                "max_correction_ratio_exclusive": "true",
                "max_channel_width_ratio": 0.25,
            },
        )
        assert resp.status_code == 200
        codes = {row["code"] for row in resp.json()["items"]}
        # 002675 matches via bull_flag (<0.25) and pnb-2675 (400d, -0.05, 0.20, 3)
        # 000001 matches exact boundary (365d, -0.10, 0.35, 3)
        # 000002 matches support_spring (0.25, 2 touches, only 35d!)
        # 000003 fails: flg-edge has correction_ratio==0.25 (strict <), pnb-watch has 200d (<365)
        assert codes == {"002675", "000001", "000002"}

        # Sort by volume_ratio desc: missing value (000003) MUST be last
        sorted_resp = client.get(
            f"/api/v1/scans/{run_id}/results",
            params={"sort": "volume_ratio", "order": "desc"},
        )
        assert sorted_resp.status_code == 200
        assert [row["code"] for row in sorted_resp.json()["items"]] == [
            "002675",
            "000001",
            "000002",
            "000003",
        ]

        # Sort by position_ratio asc: 000003 (0.15), 002675 (0.20), 000002 (0.25), 000001 (0.35)
        pos_resp = client.get(
            f"/api/v1/scans/{run_id}/results",
            params={"sort": "position_ratio", "order": "asc"},
        )
        assert [row["code"] for row in pos_resp.json()["items"]] == [
            "000003",
            "002675",
            "000002",
            "000001",
        ]


def test_small_sample_scan_runs_hidden_by_default_and_delete_api() -> None:
    repo = InMemoryStorageRepository()
    with use_repository(repo):
        full_id = _seed_quality_run()
        create_scan_run("tiny-run", {"timeframes": ["1d"]}, total=1)
        update_scan_run("tiny-run", status="completed", scanned=1)
        create_scan_run("limit-run", {"timeframes": ["1d"], "limit": 50}, total=50)
        update_scan_run("limit-run", status="completed", scanned=50)
        create_scan_run("active-run", {"timeframes": ["1d"]}, total=200)
        update_scan_run("active-run", status="running", scanned=10)

        client = _AsgiClient(api.app)

        default_list = client.get("/api/v1/scans")
        assert default_list.status_code == 200
        default_ids = {item["run_id"] for item in default_list.json()["items"]}
        assert default_ids == {full_id, "active-run"}

        all_list = client.get("/api/v1/scans", params={"include_small": "true"})
        assert all_list.status_code == 200
        all_ids = {item["run_id"] for item in all_list.json()["items"]}
        assert all_ids == {full_id, "tiny-run", "limit-run", "active-run"}

        assert client.request("DELETE", "/api/v1/scans/does-not-exist").status_code == 404
        assert client.request("DELETE", "/api/v1/scans/active-run").status_code == 409

        del_resp = client.request("DELETE", f"/api/v1/scans/{full_id}")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True
        assert query_scan_results(full_id)[1] == 0
        after_ids = {item["run_id"] for item in client.get("/api/v1/scans").json()["items"]}
        assert full_id not in after_ids


def test_max_touch_gap_ratio_filter_sort_and_projection() -> None:
    repo = InMemoryStorageRepository()
    with use_repository(repo):
        run_id = "gap-ratio-run"
        create_scan_run(run_id, {"timeframes": ["1d"], "kinds": ["stock"]}, total=30)
        update_scan_run(run_id, status="completed", scanned=30)
        save_scan_result(
            run_id,
            0,
            {
                "summary_version": 2,
                "code": "000010",
                "kind": "stock",
                "name": "均匀颈线",
                "category": "stock",
                "action": "CONSIDER_BUY",
                "patterns": [
                    {
                        "pattern_id": "pnb-even",
                        "pattern_type": "pure_neckline_bottom",
                        "direction": "bullish",
                        "timeframe": "1d",
                        "state": "confirmed",
                        "formed_at": "2025-01-01",
                        "confirmation_date": "2026-02-01",
                        "decision_pattern": True,
                        "quality": {
                            "formation_days": 400,
                            "annualized_slope": -0.05,
                            "touch_count": 4,
                            "max_touch_gap_ratio": 0.45,
                            "position_ratio": 0.25,
                        },
                    }
                ],
            },
        )
        save_scan_result(
            run_id,
            1,
            {
                "summary_version": 2,
                "code": "000011",
                "kind": "stock",
                "name": "偏扎堆颈线",
                "category": "stock",
                "action": "CONSIDER_BUY",
                "patterns": [
                    {
                        "pattern_id": "pnb-cluster",
                        "pattern_type": "pure_neckline_bottom",
                        "direction": "bullish",
                        "timeframe": "1d",
                        "state": "confirmed",
                        "formed_at": "2025-01-01",
                        "confirmation_date": "2026-02-01",
                        "decision_pattern": True,
                        "quality": {
                            "formation_days": 400,
                            "annualized_slope": -0.05,
                            "touch_count": 4,
                            "max_touch_gap_ratio": 0.78,
                            "position_ratio": 0.25,
                        },
                    }
                ],
            },
        )
        save_scan_result(
            run_id,
            2,
            {
                "summary_version": 2,
                "code": "000012",
                "kind": "stock",
                "name": "收敛三角不误杀",
                "category": "stock",
                "action": "CONSIDER_BUY",
                "patterns": [
                    {
                        "pattern_id": "tri-ok",
                        "pattern_type": "triangle_bottom",
                        "direction": "bullish",
                        "timeframe": "1d",
                        "state": "confirmed",
                        "formed_at": "2025-01-01",
                        "confirmation_date": "2026-02-01",
                        "decision_pattern": True,
                        "quality": {
                            "formation_days": 400,
                            "annualized_slope": -0.08,
                            "touch_count": 3,
                            "position_ratio": 0.25,
                        },
                    }
                ],
            },
        )

        client = _AsgiClient(api.app)
        filt = client.get(
            f"/api/v1/scans/{run_id}/results",
            params={
                "action": "CONSIDER_BUY",
                "pattern_types": "pure_neckline_bottom,triangle_bottom",
                "max_touch_gap_ratio": "0.72",
            },
        )
        assert filt.status_code == 200
        assert [row["code"] for row in filt.json()["items"]] == ["000010", "000012"]

        sorted_resp = client.get(
            f"/api/v1/scans/{run_id}/results",
            params={
                "pattern_types": "pure_neckline_bottom",
                "sort": "max_touch_gap_ratio",
                "order": "asc",
            },
        )
        assert sorted_resp.status_code == 200
        assert [row["code"] for row in sorted_resp.json()["items"]] == ["000010", "000011"]
