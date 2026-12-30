"""Tests for NecklineAlertService, dual-mode thresholds, conflict protection, cleanup, and callbacks."""

from __future__ import annotations

import json
import time
from typing import Any

import pytest

from caisen.services.neckline_alerts import (
    DEFAULT_ALERT_CONFIG,
    NecklineAlertService,
    build_main_card,
    build_recommendation_alert_card,
    sign_feishu_callback,
)
from caisen.storage import InMemoryStorageRepository


class FakeStockMonitorAdapter:
    """In-memory fake matching ScheduleTask stock-monitor config semantics."""

    def __init__(self, initial_symbols: dict[str, dict[str, Any]] | None = None) -> None:
        self.symbols: dict[str, dict[str, Any]] = {
            k: dict(v) for k, v in (initial_symbols or {}).items()
        }
        self.enabled: bool = False
        self.write_calls: int = 0

    def get_symbols(self) -> dict[str, dict[str, Any]]:
        return {k: dict(v) for k, v in self.symbols.items()}

    def upsert_symbol(
        self,
        code: str,
        entry: dict[str, Any],
        *,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        existing = self.symbols.get(code)
        if existing is not None:
            note = str(existing.get("note") or "")
            if not note.startswith("[Caisen "):
                return {
                    "ok": False,
                    "status": "conflict",
                    "detail": f"stock-monitor 已存在手动条目 {code}",
                }
        if not dry_run:
            self.symbols[code] = dict(entry)
            self.enabled = True
            self.write_calls += 1
        return {"ok": True, "status": "synced", "detail": None}

    def remove_symbol(
        self,
        code: str,
        *,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        existing = self.symbols.get(code)
        if existing is None:
            return {"ok": True, "status": "not_found"}
        note = str(existing.get("note") or "")
        if not note.startswith("[Caisen "):
            return {"ok": False, "status": "skipped_manual"}
        if not dry_run:
            del self.symbols[code]
            self.write_calls += 1
        return {"ok": True, "status": "removed"}

    def get_monitor_status(self) -> dict[str, Any]:
        return {
            "reachable": True,
            "error": None,
            "enabled": self.enabled,
            "schedule_summary": "每 60 秒",
            "data_source": "auto",
            "symbols": self.get_symbols(),
            "state_symbols": {},
        }

    def set_monitor_enabled(self, enabled: bool, *, dry_run: bool = False) -> dict[str, Any]:
        if not dry_run:
            self.enabled = enabled
        return {"ok": True, "enabled": enabled}

    def save_monitor_symbol(
        self,
        code: str,
        entry: dict[str, Any],
        *,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        if not dry_run:
            self.symbols[code] = dict(entry)
            self.write_calls += 1
        return {"ok": True, "code": code, "entry": dict(entry)}

    def delete_monitor_symbol(self, code: str, *, dry_run: bool = False) -> dict[str, Any]:
        if not dry_run:
            self.symbols.pop(code, None)
            self.write_calls += 1
        return {"ok": True, "code": code, "status": "deleted"}


class FakeFeishuClient:
    """In-memory fake capturing sends and patches."""

    def __init__(self) -> None:
        self.sent_cards: list[dict[str, Any]] = []
        self.patched_cards: list[tuple[str, dict[str, Any]]] = []
        self.sent_texts: list[str] = []

    def send_card(
        self,
        card: dict[str, Any],
        *,
        idempotency_key: str | None = None,
        dry_run: bool = False,
    ) -> str:
        msg_id = f"om_sent_{len(self.sent_cards) + 1}"
        if not dry_run:
            self.sent_cards.append({"message_id": msg_id, "card": card, "key": idempotency_key})
        return msg_id

    def patch_card(
        self,
        message_id: str,
        card: dict[str, Any],
        *,
        dry_run: bool = False,
    ) -> bool:
        if not dry_run:
            self.patched_cards.append((message_id, card))
        return True

    def send_text(
        self,
        text: str,
        *,
        idempotency_key: str | None = None,
        dry_run: bool = False,
    ) -> str:
        if not dry_run:
            self.sent_texts.append(text)
        return f"om_txt_{len(self.sent_texts)}"


def _seed_snapshots(repo: InMemoryStorageRepository, run_id: str = "run_1") -> None:
    repo.create_scan_run(run_id, {"pattern_types": ["pure_neckline_bottom"]}, total=100)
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
                "pattern_id": "605080:pure_neckline_bottom:10-200:250",
                "latest_date": "2026-12-24",
                "data_lag_days": 0,
                "quality_status": "usable",
                "data_warnings": [],
                "entry_price": 24.0,
                "stop_price": 22.08,
                "structure_exit_price": 20.40,
                "measured_target_price": 30.0,
                "reward_risk": 3.125,
                "frozen_neckline_price": 23.0,
                "required_close": None,
                "pullback_upper_edge": 23.45,
                "distance_atr": None,
                "watch_labels": [],
                "quality": {
                    "formation_days": 582,
                    "annualized_slope": -0.169,
                    "position_ratio": 0.25,
                    "touch_count": 5,
                },
                "geometry": {"formation_days": 582},
            },
            {
                "run_id": run_id,
                "code": "000100",
                "kind": "stock",
                "name": "优质待突破",
                "action": "WATCH",
                "mode": "pre_breakout_watch",
                "pattern_id": "000100:pure_neckline_bottom:10-380:forming",
                "latest_date": "2026-12-24",
                "data_lag_days": 0,
                "quality_status": "usable",
                "data_warnings": [],
                "entry_price": None,
                "stop_price": None,
                "structure_exit_price": None,
                "measured_target_price": None,
                "reward_risk": None,
                "frozen_neckline_price": 9.80,
                "required_close": 10.00,
                "pullback_upper_edge": None,
                "distance_atr": 0.65,
                "watch_labels": ["below_boundary_proximity"],
                "quality": {
                    "formation_days": 400,
                    "annualized_slope": -0.05,
                    "position_ratio": 0.20,
                    "touch_count": 4,
                    "max_touch_gap_ratio": 0.55,
                },
                "geometry": {"formation_days": 400},
            },
            {
                "run_id": run_id,
                "code": "000200",
                "kind": "stock",
                "name": "低质量待突破",
                "action": "WATCH",
                "mode": "pre_breakout_watch",
                "pattern_id": "000200:pure_neckline_bottom:10-120:forming",
                "latest_date": "2026-12-24",
                "data_lag_days": 0,
                "quality_status": "usable",
                "data_warnings": [],
                "entry_price": None,
                "stop_price": None,
                "structure_exit_price": None,
                "measured_target_price": None,
                "reward_risk": None,
                "frozen_neckline_price": 4.90,
                "required_close": 5.00,
                "pullback_upper_edge": None,
                "distance_atr": 1.2,
                "watch_labels": ["below_boundary_proximity"],
                "quality": {
                    "formation_days": 120,
                    "annualized_slope": -0.22,
                    "position_ratio": 0.60,
                    "touch_count": 2,
                    "max_touch_gap_ratio": 0.90,
                },
                "geometry": {"formation_days": 120},
            },
        ],
    )


def test_default_config_matches_calibrated_experiment_defaults() -> None:
    assert DEFAULT_ALERT_CONFIG["confirmed_use_curated_filter"] is False
    assert DEFAULT_ALERT_CONFIG["watch_use_curated_filter"] is True
    assert DEFAULT_ALERT_CONFIG["buffer_pct"] == pytest.approx(0.005)
    assert DEFAULT_ALERT_CONFIG["expire_trading_days"] == 10


def test_dual_mode_recommendations_and_enrollment_sync_to_stock_monitor() -> None:
    repo = InMemoryStorageRepository()
    _seed_snapshots(repo)
    monitor = FakeStockMonitorAdapter()
    feishu = FakeFeishuClient()
    svc = NecklineAlertService(repo, sync_adapter=monitor, feishu_client=feishu)

    recs = svc.get_recommendations("run_1")
    assert [r["code"] for r in recs["confirmed_pullback"]] == ["605080"]
    assert [r["code"] for r in recs["pre_breakout_watch"]] == ["000100"]

    # Enroll confirmed pullback -> lower only, upper None
    res_cb = svc.enroll_symbol("605080", run_id="run_1", enrolled_via="web")
    assert res_cb["sync_status"] == "synced"
    m_cb = monitor.symbols["605080"]
    assert m_cb["lower"] == pytest.approx(23.45)
    assert m_cb["upper"] is None
    assert "[Caisen 已确认回踩]" in m_cb["note"]

    # Enroll pre-breakout watch -> upper = required_close * (1 + 0.005), lower None, no stop/target
    res_w = svc.enroll_symbol("000100", run_id="run_1", enrolled_via="web")
    assert res_w["sync_status"] == "synced"
    m_w = monitor.symbols["000100"]
    assert m_w["upper"] == pytest.approx(10.05)
    assert m_w["lower"] is None
    assert "[Caisen 待突破·非收盘确认]" in m_w["note"]
    assert "止损" not in m_w["note"]
    assert "目标" not in m_w["note"]


def test_conflict_protection_never_overwrites_or_removes_manual_stock_monitor_entry() -> None:
    repo = InMemoryStorageRepository()
    _seed_snapshots(repo)
    monitor = FakeStockMonitorAdapter(
        initial_symbols={
            "605080": {
                "name": "浙江自然",
                "upper": 30.0,
                "lower": 20.0,
                "enabled": True,
                "note": "我手动加的观察",
            }
        }
    )
    svc = NecklineAlertService(repo, sync_adapter=monitor, feishu_client=FakeFeishuClient())

    res = svc.enroll_symbol("605080", run_id="run_1", enrolled_via="web")
    assert res["sync_status"] == "conflict"
    # Manual entry completely untouched
    assert monitor.symbols["605080"]["note"] == "我手动加的观察"
    assert monitor.symbols["605080"]["lower"] == pytest.approx(20.0)
    assert monitor.symbols["605080"]["upper"] == pytest.approx(30.0)

    # Removing must not touch manual entry either
    svc.remove_symbol("605080", reason="manual")
    assert "605080" in monitor.symbols
    assert monitor.symbols["605080"]["note"] == "我手动加的观察"


def test_zero_curated_picks_updates_main_card_without_push_notification() -> None:
    repo = InMemoryStorageRepository()
    repo.create_scan_run("run_zero", {"pattern_types": ["pure_neckline_bottom"]}, total=100)
    repo.save_neckline_snapshots(
        "run_zero",
        [
            {
                "run_id": "run_zero",
                "code": "000200",
                "kind": "stock",
                "name": "低质量待突破",
                "action": "WATCH",
                "mode": "pre_breakout_watch",
                "pattern_id": "000200:pnb",
                "latest_date": "2026-12-24",
                "frozen_neckline_price": 4.9,
                "required_close": 5.0,
                "distance_atr": 1.2,
                "watch_labels": ["below_boundary_proximity"],
                "quality": {"formation_days": 120, "annualized_slope": -0.22, "position_ratio": 0.6, "touch_count": 2},
            }
        ],
    )
    feishu = FakeFeishuClient()
    svc = NecklineAlertService(repo, sync_adapter=FakeStockMonitorAdapter(), feishu_client=feishu)
    # Seed an existing main card message_id
    repo.save_feishu_delivery_state("main", main_message_id="om_main", last_run_id="old")

    outcome = svc.publish_close_cards("run_zero", trading_date="2026-12-24")
    assert outcome["pushed"] is False
    assert len(feishu.sent_cards) == 0
    assert len(feishu.patched_cards) == 1
    assert feishu.patched_cards[0][0] == "om_main"


def test_post_close_cleanup_keeps_confirmed_pullback_while_active_in_scan_results() -> None:
    repo = InMemoryStorageRepository()
    _seed_snapshots(repo, run_id="run_day0")
    monitor = FakeStockMonitorAdapter()
    svc = NecklineAlertService(repo, sync_adapter=monitor, feishu_client=FakeFeishuClient())

    svc.enroll_symbol("605080", run_id="run_day0", enrolled_via="web")

    # Day 1: 605080 transitions to WAIT (no snapshot row), but its 1d pure_neckline_bottom is still confirmed/active
    repo.create_scan_run("run_day1", {"pattern_types": ["pure_neckline_bottom"]}, total=100)
    repo.save_scan_result(
        "run_day1",
        0,
        {
            "summary_version": 2,
            "code": "605080",
            "kind": "stock",
            "name": "浙江自然",
            "category": "main",
            "action": "WAIT",
            "latest_date": "2026-12-25",
            "patterns": [
                {
                    "pattern_id": "605080:pure_neckline_bottom:10-200:250",
                    "pattern_type": "pure_neckline_bottom",
                    "timeframe": "1d",
                    "state": "confirmed",
                    "direction": "bullish",
                    "decision_pattern": False,
                }
            ],
        },
    )
    report1 = svc.run_post_close_cleanup("run_day1", current_trading_date="2026-12-25")
    assert "605080" not in report1["removed"]
    assert "605080" in monitor.symbols

    # Day 2: 605080 is WAIT and has NO active 1d pure_neckline_bottom (invalidated)
    repo.create_scan_run("run_day2", {"pattern_types": ["pure_neckline_bottom"]}, total=100)
    repo.save_scan_result(
        "run_day2",
        0,
        {
            "summary_version": 2,
            "code": "605080",
            "kind": "stock",
            "name": "浙江自然",
            "category": "main",
            "action": "WAIT",
            "latest_date": "2026-12-26",
            "patterns": [],
        },
    )
    report2 = svc.run_post_close_cleanup("run_day2", current_trading_date="2026-12-26")
    assert "605080" in report2["removed"]
    assert repo.get_alert_pool_entry("605080")["removal_reason"] == "invalidated"  # type: ignore[index]
    assert "605080" not in monitor.symbols


def test_post_close_cleanup_removes_expired_invalidated_and_prompts_breakout_transition() -> None:
    repo = InMemoryStorageRepository()
    _seed_snapshots(repo, run_id="run_prev")
    monitor = FakeStockMonitorAdapter()
    svc = NecklineAlertService(repo, sync_adapter=monitor, feishu_client=FakeFeishuClient())

    svc.enroll_symbol("000100", run_id="run_prev", enrolled_via="web")
    svc.enroll_symbol("605080", run_id="run_prev", enrolled_via="web")
    svc.enroll_symbol("000200", run_id="run_prev", enrolled_via="web")

    # run_new:
    # - 000100 confirmed breakout -> breakout_confirmed_prompts
    # - 605080 missing from run_new -> invalidated immediately even on day 1
    # - 000200 still WATCH on day 12 (> 10) -> expired_10d
    repo.create_scan_run("run_new", {"pattern_types": ["pure_neckline_bottom"]}, total=100)
    repo.save_neckline_snapshots(
        "run_new",
        [
            {
                "run_id": "run_new",
                "code": "000100",
                "kind": "stock",
                "name": "优质待突破",
                "action": "CONSIDER_BUY",
                "mode": "confirmed_pullback",
                "pattern_id": "000100:pure_neckline_bottom:10-380:395",
                "latest_date": "2027-01-12",
                "entry_price": 10.5,
                "stop_price": 9.66,
                "structure_exit_price": 8.93,
                "measured_target_price": 13.0,
                "reward_risk": 2.97,
                "frozen_neckline_price": 9.8,
                "pullback_upper_edge": 10.0,
                "quality": {"formation_days": 400, "annualized_slope": -0.05, "position_ratio": 0.2, "touch_count": 4},
            },
            {
                "run_id": "run_new",
                "code": "000200",
                "kind": "stock",
                "name": "低质量待突破",
                "action": "WATCH",
                "mode": "pre_breakout_watch",
                "pattern_id": "000200:pure_neckline_bottom:10-120:forming",
                "latest_date": "2027-01-12",
                "frozen_neckline_price": 4.90,
                "required_close": 5.00,
                "distance_atr": 1.2,
                "watch_labels": ["below_boundary_proximity"],
                "quality": {"formation_days": 120, "annualized_slope": -0.22, "position_ratio": 0.60, "touch_count": 2},
            },
        ],
    )

    report = svc.run_post_close_cleanup("run_new", current_trading_date="2027-01-12")
    assert set(report["removed"]) == {"000100", "605080", "000200"}
    assert report["breakout_confirmed_prompts"] == ["000100"]
    assert repo.get_alert_pool_entry("605080")["removal_reason"] == "invalidated"  # type: ignore[index]
    assert repo.get_alert_pool_entry("000200")["removal_reason"] == "expired_10d"  # type: ignore[index]
    assert monitor.symbols == {}


def test_cards_render_reference_dates_and_opaque_callback_values() -> None:
    repo = InMemoryStorageRepository()
    _seed_snapshots(repo)
    svc = NecklineAlertService(repo, sync_adapter=FakeStockMonitorAdapter(), feishu_client=FakeFeishuClient())
    recs = svc.get_recommendations("run_1")

    main_card = build_main_card(recs, pool_count=0, run_id="run_1")
    main_json = json.dumps(main_card, ensure_ascii=False)
    assert "参考（截至 2026-12-24 收盘）" in main_json
    assert "盘中触价·非收盘确认" in main_json
    assert "纳入后盯：跌回 23.45 提醒" in main_json
    assert "纳入后盯：涨破 10.05 提醒" in main_json
    assert "低位25%" in main_json
    assert "批量纳入推荐（2只）" in main_json
    assert "回踩下限" not in main_json
    assert "结构退出" not in main_json
    # Ensure no price fields appear in callback button payloads
    assert '"entry_price"' not in main_json
    assert '"upper_price"' not in main_json
    assert '"lower_price"' not in main_json

    alert_card = build_recommendation_alert_card(recs, run_id="run_1")
    alert_json = json.dumps(alert_card, ensure_ascii=False)
    assert "批量纳入推荐（2只）" in alert_json

    # Cap at 5 per group with overflow hint
    many_watch = [
        {
            "code": f"00030{i}",
            "name": f"样本{i}",
            "mode": "pre_breakout_watch",
            "trigger_upper_price": 10.0 + i,
            "distance_atr": 0.5,
            "quality": {"formation_days": 400, "annualized_slope": -0.05, "touch_count": 4, "position_ratio": 0.2},
        }
        for i in range(7)
    ]
    capped_card = build_main_card(
        {"latest_date": "2026-12-24", "confirmed_pullback": [], "pre_breakout_watch": many_watch},
        pool_count=0,
        run_id="run_cap",
    )
    capped_json = json.dumps(capped_card, ensure_ascii=False)
    assert "000304" in capped_json
    assert "000305" not in capped_json
    assert "其余 2 只请在电脑端「颈线提醒池」看图确认" in capped_json


def test_feishu_callback_hmac_replay_and_whitelist_security() -> None:
    repo = InMemoryStorageRepository()
    _seed_snapshots(repo)
    monitor = FakeStockMonitorAdapter()
    feishu = FakeFeishuClient()
    secret = "test_secret_key"
    svc = NecklineAlertService(
        repo,
        sync_adapter=monitor,
        feishu_client=feishu,
        webhook_secret=secret,
        owner_open_id="ou_owner",
        allowed_chat_id="oc_owner",
    )

    payload = {
        "event_id": "evt_enroll_1",
        "operator_id": "ou_owner",
        "chat_id": "oc_owner",
        "message_id": "om_main",
        "action_value": {
            "source": "external_task",
            "task_id": "caisen-neckline",
            "kind": "caisen.enroll",
            "run_id": "run_1",
            "code": "000100",
            # Attacker tries to inject fake price -> must be ignored!
            "upper_price": 0.01,
        },
    }
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    ts = str(int(time.time()))
    sig = sign_feishu_callback(secret, ts, body)

    # Bad signature -> 401
    status, _ = svc.handle_feishu_callback(body, timestamp=ts, signature="bad")
    assert status == 401

    # Expired timestamp -> 401
    old_ts = str(int(time.time()) - 600)
    old_sig = sign_feishu_callback(secret, old_ts, body)
    status, _ = svc.handle_feishu_callback(body, timestamp=old_ts, signature=old_sig)
    assert status == 401

    # Unauthorized operator -> 403
    bad_op = dict(payload, operator_id="ou_intruder")
    bad_body = json.dumps(bad_op, separators=(",", ":")).encode("utf-8")
    status, _ = svc.handle_feishu_callback(bad_body, timestamp=ts, signature=sign_feishu_callback(secret, ts, bad_body))
    assert status == 403

    # Valid call -> 200, uses DB snapshot price (10.05), NOT injected 0.01, and patches main card
    repo.save_feishu_delivery_state("main", main_message_id="om_main", last_run_id="run_1")
    status, res = svc.handle_feishu_callback(body, timestamp=ts, signature=sig)
    assert status == 200
    assert res["ok"] is True
    assert monitor.symbols["000100"]["upper"] == pytest.approx(10.05)
    assert len(feishu.patched_cards) == 1
    assert feishu.patched_cards[0][0] == "om_main"

    # Fail-closed when whitelist env vars are missing
    open_svc = NecklineAlertService(repo, sync_adapter=monitor, feishu_client=feishu, webhook_secret=secret, owner_open_id="", allowed_chat_id="")
    status, _ = open_svc.handle_feishu_callback(body, timestamp=ts, signature=sig)
    assert status == 403

    # Replay same event_id -> 200 duplicate, no extra write
    writes_before = monitor.write_calls
    status, res = svc.handle_feishu_callback(body, timestamp=ts, signature=sig)
    assert status == 200
    assert res["duplicate"] is True
    assert monitor.write_calls == writes_before


def test_lark_cli_send_text_compacts_idem_key_and_raises_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    from caisen.services.neckline_alerts import LarkCliFeishuClient

    captured: dict[str, Any] = {}

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        return subprocess.CompletedProcess(
            cmd,
            returncode=0,
            stdout=json.dumps({"data": {"message_id": "om_txt_1"}}),
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", _fake_run)
    client = LarkCliFeishuClient(chat_id="oc_test")
    long_key = "caisen_failure_" + "x" * 60
    mid = client.send_text("hello", idempotency_key=long_key)
    assert mid == "om_txt_1"
    idx = captured["cmd"].index("--idempotency-key")
    used_key = captured["cmd"][idx + 1]
    assert len(used_key) <= 48

    def _fake_fail(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, returncode=2, stdout="", stderr="bad request")

    monkeypatch.setattr(subprocess, "run", _fake_fail)
    with pytest.raises(RuntimeError, match="bad request"):
        client.send_text("hello", idempotency_key="short_key")


def test_close_pipeline_dedup_and_failure_safety() -> None:
    repo = InMemoryStorageRepository()
    _seed_snapshots(repo)
    feishu = FakeFeishuClient()
    svc = NecklineAlertService(repo, sync_adapter=FakeStockMonitorAdapter(), feishu_client=feishu)

    # First push sends ONE full interactive main card (per-stock enroll + batch enroll)
    first = svc.publish_close_cards("run_1", trading_date="2026-12-24")
    assert first["pushed"] is True
    assert first["alert_message_id"] == first["main_message_id"]
    assert len(feishu.sent_cards) == 1
    sent_json = json.dumps(feishu.sent_cards[0]["card"], ensure_ascii=False)
    assert "caisen.enroll" in sent_json
    assert "caisen.enroll_batch" in sent_json
    assert repo.get_feishu_delivery_state("main")["main_message_id"] == first["main_message_id"]  # type: ignore[index]

    # Second call on same trading_date patches in place without sending a new card
    second = svc.publish_close_cards("run_1", trading_date="2026-12-24")
    assert second["pushed"] is False
    assert second["alert_message_id"] is None
    assert len(feishu.sent_cards) == 1
    assert len(feishu.patched_cards) == 1
    assert feishu.patched_cards[0][0] == first["main_message_id"]

    # Failure alert never says "今日无精选"
    svc.send_failure_warning("刷新失败率 80%", trading_date="2026-12-24")
    assert any("数据不完整" in t or "刷新失败" in t for t in feishu.sent_texts)
    assert not any("今日无精选" in t for t in feishu.sent_texts)


def test_default_config_includes_max_touch_gap_ratio() -> None:
    assert DEFAULT_ALERT_CONFIG["max_touch_gap_ratio"] == pytest.approx(0.72)


def test_alert_service_filters_by_editable_max_touch_gap_ratio() -> None:
    repo = InMemoryStorageRepository()
    _seed_snapshots(repo)
    svc = NecklineAlertService(repo, sync_adapter=FakeStockMonitorAdapter(), feishu_client=FakeFeishuClient())

    # Default 0.72 keeps 000100 (gap_ratio=0.55)
    assert [r["code"] for r in svc.get_recommendations("run_1")["pre_breakout_watch"]] == ["000100"]

    # Tightening to 0.50 excludes 000100 (0.55 > 0.50)
    svc.update_config({"max_touch_gap_ratio": 0.50})
    assert svc.get_recommendations("run_1")["pre_breakout_watch"] == []

    # Relaxing to 0.60 includes 000100 again
    svc.update_config({"max_touch_gap_ratio": 0.60})
    assert [r["code"] for r in svc.get_recommendations("run_1")["pre_breakout_watch"]] == ["000100"]
