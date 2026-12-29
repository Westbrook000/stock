"""TDD tests for concurrent market-data refresh and post-close pipeline orchestration."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import pytest

from caisen import api
from caisen.cli import main as cli_main
from caisen.market_data import InstrumentFile
from caisen.market_data.refresh import refresh_one
from caisen.services.neckline_alerts import NecklineAlertService
from caisen.storage import InMemoryStorageRepository


def _seed_stock_csv(root: Path, code: str) -> Path:
    dest = root / "data" / "stocks" / f"{code}.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    frame = _provider_frame(3)
    frame.assign(code=code, name=code)[
        ["date", "code", "name", "open", "high", "low", "close", "volume"]
    ].to_csv(dest, index=False, encoding="utf-8-sig")
    return dest


def _provider_frame(rows: int = 5) -> pd.DataFrame:
    dates = pd.bdate_range("2026-12-18", periods=rows)
    return pd.DataFrame(
        {
            "date": dates,
            "open": [10.0 + i for i in range(rows)],
            "high": [10.5 + i for i in range(rows)],
            "low": [9.5 + i for i in range(rows)],
            "close": [10.2 + i for i in range(rows)],
            "volume": [1000 + i * 10 for i in range(rows)],
        }
    )


def test_refresh_one_allows_concurrent_provider_fetches_while_serializing_basis_writes(
    tmp_path: Path,
) -> None:
    codes = ["000001", "000002", "000003", "000004"]
    paths = [_seed_stock_csv(tmp_path, code) for code in codes]
    barrier = threading.Barrier(4, timeout=3.0)

    def provider(code: str, kind: str) -> pd.DataFrame:
        # All 4 fetches must enter provider concurrently to pass this barrier.
        barrier.wait()
        return _provider_frame(6)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(refresh_one, tmp_path, code, "stock", provider) for code in codes]
        results = [f.result(timeout=5.0) for f in futures]

    assert len(results) == 4
    assert all(r["rows"] == 6 for r in results)
    for path in paths:
        df = pd.read_csv(path, encoding="utf-8-sig", dtype={"code": str})
        assert len(df) == 6
    basis_path = tmp_path / "data" / "market_data_current" / ".market-data-basis.json"
    basis = json.loads(basis_path.read_text(encoding="utf-8"))
    assert basis["adjustment_by_kind"]["stock"] == "qfq"
    assert basis["source_apis"]["stock"] == "akshare.stock_zh_a_daily"


def test_refresh_worker_runs_concurrently_and_reports_partial_failures() -> None:
    instruments = [
        InstrumentFile("000001", "stock", "1.csv"),
        InstrumentFile("000002", "stock", "2.csv"),
        InstrumentFile("000003", "stock", "3.csv"),
        InstrumentFile("510300", "etf", "4.csv"),
    ]
    barrier = threading.Barrier(4, timeout=3.0)

    def refresh(root: str, code: str, kind: str) -> Dict[str, Any]:
        barrier.wait()
        if code == "510300":
            raise RuntimeError("provider throttled")
        return {"code": code, "kind": kind, "rows": 100}

    runtime = api.ApiRuntimeContext(
        discover_instruments=lambda root: instruments,
        refresh_one=refresh,
        update_symbol_names=lambda root: {
            "updated_at": "2026-12-29T00:00:00+00:00",
            "updated_kinds": ["stock", "etf"],
            "stock_count": 3,
            "etf_count": 1,
        },
        sleep=lambda duration: None,
    )
    with api.use_runtime(runtime):
        api._refresh_worker("refresh-concurrent", {"scope": "all", "workers": 4})

    result = runtime.jobs["refresh-concurrent"]
    assert result["status"] == "completed"
    assert result["total"] == 4
    assert result["success_count"] == 3
    assert result["failure_count"] == 1
    assert result["failures"][0]["code"] == "510300"


# ---------------------------------------------------------------------------
# Vertical Slice 2 & 3 helpers
# ---------------------------------------------------------------------------


class FakeFeishuClient:
    def __init__(self) -> None:
        self.sent_cards: List[Dict[str, Any]] = []
        self.patched_cards: List[tuple[str, Dict[str, Any]]] = []
        self.sent_texts: List[str] = []

    def send_card(
        self,
        card: Dict[str, Any],
        *,
        idempotency_key: Optional[str] = None,
        dry_run: bool = False,
    ) -> str:
        if not dry_run:
            self.sent_cards.append({"card": card, "key": idempotency_key})
        return f"om_card_{len(self.sent_cards)}"

    def patch_card(
        self,
        message_id: str,
        card: Dict[str, Any],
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
        idempotency_key: Optional[str] = None,
        dry_run: bool = False,
    ) -> str:
        if not dry_run:
            self.sent_texts.append(text)
        return f"om_txt_{len(self.sent_texts)}"


class FakeMonitorAdapter:
    def __init__(self) -> None:
        self.symbols: Dict[str, Dict[str, Any]] = {}

    def get_symbols(self) -> Dict[str, Dict[str, Any]]:
        return dict(self.symbols)

    def upsert_symbol(self, code: str, entry: Dict[str, Any], *, dry_run: bool = False) -> Dict[str, Any]:
        if not dry_run:
            self.symbols[code] = dict(entry)
        return {"ok": True, "status": "synced", "detail": None}

    def remove_symbol(self, code: str, *, dry_run: bool = False) -> Dict[str, Any]:
        if not dry_run:
            self.symbols.pop(code, None)
        return {"ok": True, "status": "removed"}

    def get_monitor_status(self) -> Dict[str, Any]:
        return {"reachable": True, "error": None, "enabled": False, "schedule_summary": None, "data_source": "auto", "symbols": dict(self.symbols), "state_symbols": {}}

    def set_monitor_enabled(self, enabled: bool, *, dry_run: bool = False) -> Dict[str, Any]:
        return {"ok": True, "enabled": enabled}

    def save_monitor_symbol(self, code: str, entry: Dict[str, Any], *, dry_run: bool = False) -> Dict[str, Any]:
        if not dry_run:
            self.symbols[code] = dict(entry)
        return {"ok": True, "code": code}

    def delete_monitor_symbol(self, code: str, *, dry_run: bool = False) -> Dict[str, Any]:
        if not dry_run:
            self.symbols.pop(code, None)
        return {"ok": True, "code": code}


class FakeCaisenApiClient:
    def __init__(self, jobs: Optional[Dict[str, List[Dict[str, Any]]]] = None) -> None:
        self.refresh_calls: List[Dict[str, Any]] = []
        self.scan_calls: List[Dict[str, Any]] = []
        self.job_polls: List[str] = []
        self._jobs: Dict[str, List[Dict[str, Any]]] = jobs or {}

    def start_refresh(self, *, workers: int = 4) -> Dict[str, Any]:
        self.refresh_calls.append({"scope": "all", "workers": workers})
        job_id = "refresh_job_1"
        if job_id not in self._jobs:
            self._jobs[job_id] = [
                {"job_id": job_id, "status": "running", "total": 100, "completed": 50, "success_count": 50, "failure_count": 0},
                {"job_id": job_id, "status": "completed", "total": 100, "completed": 100, "success_count": 98, "failure_count": 2},
            ]
        return {"job_id": job_id, "status": "queued", "scope": "all"}

    def start_scan(self) -> Dict[str, Any]:
        self.scan_calls.append({})
        job_id = "scan_job_1"
        if job_id not in self._jobs:
            self._jobs[job_id] = [
                {"job_id": job_id, "status": "running", "total": 100, "scanned": 40},
                {"job_id": job_id, "status": "completed", "total": 100, "scanned": 100},
            ]
        return {"job_id": job_id, "status": "queued"}

    def get_job(self, job_id: str) -> Dict[str, Any]:
        self.job_polls.append(job_id)
        states = self._jobs.get(job_id) or []
        if len(states) > 1:
            return states.pop(0)
        return states[0]


def _seed_snapshot(repo: InMemoryStorageRepository, run_id: str, latest_date: str) -> None:
    repo.create_scan_run(run_id, {"pattern_types": ["pure_neckline_bottom"]}, total=100)
    repo.update_scan_run(run_id, status="completed", scanned=100)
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
                "latest_date": latest_date,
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


def test_close_pipeline_skips_non_trading_day(tmp_path: Path) -> None:
    from caisen.services.close_pipeline import run_close_pipeline

    repo = InMemoryStorageRepository()
    feishu = FakeFeishuClient()
    api_client = FakeCaisenApiClient()
    svc = NecklineAlertService(repo, sync_adapter=FakeMonitorAdapter(), feishu_client=feishu)

    res = run_close_pipeline(
        svc,
        api_client=api_client,
        target_date="2026-12-27",  # Sunday
        lock_path=tmp_path / "scan.lock",
        sleep_fn=lambda _: None,
    )
    assert res["ok"] is True
    assert res["skipped"] is True
    assert api_client.refresh_calls == []
    assert api_client.scan_calls == []
    assert feishu.sent_cards == []


def test_close_pipeline_reuses_completed_scan_for_target_date(tmp_path: Path) -> None:
    from caisen.services.close_pipeline import run_close_pipeline

    repo = InMemoryStorageRepository()
    _seed_snapshot(repo, "existing_today", "2026-12-29")
    feishu = FakeFeishuClient()
    api_client = FakeCaisenApiClient()
    svc = NecklineAlertService(repo, sync_adapter=FakeMonitorAdapter(), feishu_client=feishu)

    res = run_close_pipeline(
        svc,
        api_client=api_client,
        target_date="2026-12-29",
        lock_path=tmp_path / "scan.lock",
        sleep_fn=lambda _: None,
    )
    assert res["ok"] is True
    assert res["reused_scan"] is True
    assert res["run_id"] == "existing_today"
    assert api_client.refresh_calls == []
    assert api_client.scan_calls == []
    assert res["published"]["pushed"] is True


def test_close_pipeline_waits_for_active_scan_without_starting_duplicate(tmp_path: Path) -> None:
    from caisen.services.close_pipeline import run_close_pipeline

    repo = InMemoryStorageRepository()
    repo.create_scan_run("active_scan_1", {"pattern_types": ["pure_neckline_bottom"]}, total=100)
    repo.update_scan_run("active_scan_1", status="running", scanned=30)
    feishu = FakeFeishuClient()
    api_client = FakeCaisenApiClient(
        jobs={
            "active_scan_1": [
                {"job_id": "active_scan_1", "status": "running", "total": 100, "scanned": 60},
                {"job_id": "active_scan_1", "status": "completed", "total": 100, "scanned": 100},
            ]
        }
    )

    def _finish_job_get(job_id: str) -> Dict[str, Any]:
        api_client.job_polls.append(job_id)
        states = api_client._jobs[job_id]
        state = states.pop(0) if len(states) > 1 else states[0]
        if state["status"] == "completed":
            repo.update_scan_run(job_id, status="completed", scanned=100)
            repo.save_neckline_snapshots(
                job_id,
                [
                    {
                        "run_id": job_id,
                        "code": "605080",
                        "kind": "stock",
                        "name": "浙江自然",
                        "action": "CONSIDER_BUY",
                        "mode": "confirmed_pullback",
                        "latest_date": "2026-12-29",
                        "entry_price": 24.0,
                        "stop_price": 22.08,
                        "pullback_upper_edge": 23.45,
                    }
                ],
            )
        return state

    api_client.get_job = _finish_job_get  # type: ignore[method-assign]
    svc = NecklineAlertService(repo, sync_adapter=FakeMonitorAdapter(), feishu_client=feishu)

    res = run_close_pipeline(
        svc,
        api_client=api_client,
        target_date="2026-12-29",
        lock_path=tmp_path / "scan.lock",
        sleep_fn=lambda _: None,
    )
    assert res["ok"] is True
    assert res["run_id"] == "active_scan_1"
    assert api_client.refresh_calls == []
    assert api_client.scan_calls == []
    assert "active_scan_1" in api_client.job_polls


def test_close_pipeline_runs_refresh_then_scan_and_publishes(tmp_path: Path) -> None:
    from caisen.services.close_pipeline import run_close_pipeline

    repo = InMemoryStorageRepository()
    feishu = FakeFeishuClient()
    api_client = FakeCaisenApiClient()

    orig_get_job = api_client.get_job

    def _get_job_and_seed(job_id: str) -> Dict[str, Any]:
        state = orig_get_job(job_id)
        if job_id == "scan_job_1" and state["status"] == "completed":
            _seed_snapshot(repo, "scan_job_1", "2026-12-29")
        return state

    api_client.get_job = _get_job_and_seed  # type: ignore[method-assign]
    svc = NecklineAlertService(repo, sync_adapter=FakeMonitorAdapter(), feishu_client=feishu)

    res = run_close_pipeline(
        svc,
        api_client=api_client,
        target_date="2026-12-29",
        lock_path=tmp_path / "scan.lock",
        refresh_workers=4,
        sleep_fn=lambda _: None,
    )
    assert res["ok"] is True
    assert api_client.refresh_calls == [{"scope": "all", "workers": 4}]
    assert len(api_client.scan_calls) == 1
    assert res["run_id"] == "scan_job_1"
    assert res["published"]["pushed"] is True


def test_close_pipeline_warns_on_broad_refresh_failure_without_publishing(tmp_path: Path) -> None:
    from caisen.services.close_pipeline import run_close_pipeline

    repo = InMemoryStorageRepository()
    feishu = FakeFeishuClient()
    api_client = FakeCaisenApiClient(
        jobs={
            "refresh_job_1": [
                {"job_id": "refresh_job_1", "status": "completed", "total": 100, "completed": 100, "success_count": 70, "failure_count": 30},
            ]
        }
    )
    svc = NecklineAlertService(repo, sync_adapter=FakeMonitorAdapter(), feishu_client=feishu)

    res = run_close_pipeline(
        svc,
        api_client=api_client,
        target_date="2026-12-29",
        lock_path=tmp_path / "scan.lock",
        sleep_fn=lambda _: None,
    )
    assert res["ok"] is False
    assert api_client.scan_calls == []
    assert feishu.sent_cards == []
    assert len(feishu.sent_texts) == 1
    assert "数据不完整" in feishu.sent_texts[0] or "刷新失败" in feishu.sent_texts[0]
    assert "今日无精选" not in feishu.sent_texts[0]


def test_close_pipeline_dry_run_never_triggers_refresh_or_scan(tmp_path: Path) -> None:
    from caisen.services.close_pipeline import run_close_pipeline

    repo = InMemoryStorageRepository()
    feishu = FakeFeishuClient()
    api_client = FakeCaisenApiClient()
    svc = NecklineAlertService(repo, sync_adapter=FakeMonitorAdapter(), feishu_client=feishu)

    res = run_close_pipeline(
        svc,
        api_client=api_client,
        target_date="2026-12-29",
        lock_path=tmp_path / "scan.lock",
        dry_run=True,
        sleep_fn=lambda _: None,
    )
    assert res["ok"] is True
    assert res["dry_run"] is True
    assert api_client.refresh_calls == []
    assert api_client.scan_calls == []
    assert res["planned_actions"] == ["refresh", "scan"]


def test_close_pipeline_reuses_completed_today_scan_with_zero_snapshots(tmp_path: Path) -> None:
    from caisen.services.close_pipeline import run_close_pipeline

    repo = InMemoryStorageRepository()
    repo.create_scan_run("zero_snap_today", {"pattern_types": ["pure_neckline_bottom"]}, total=100)
    repo.update_scan_run("zero_snap_today", status="completed", scanned=100)
    repo.save_scan_result(
        "zero_snap_today",
        0,
        {
            "summary_version": 2,
            "code": "000001",
            "kind": "stock",
            "name": "平安银行",
            "category": "main",
            "action": "WAIT",
            "latest_date": "2026-12-29",
            "patterns": [],
        },
    )
    feishu = FakeFeishuClient()
    api_client = FakeCaisenApiClient()
    svc = NecklineAlertService(repo, sync_adapter=FakeMonitorAdapter(), feishu_client=feishu)

    res = run_close_pipeline(
        svc,
        api_client=api_client,
        target_date="2026-12-29",
        lock_path=tmp_path / "scan.lock",
        sleep_fn=lambda _: None,
    )
    assert res["ok"] is True
    assert res["reused_scan"] is True
    assert res["run_id"] == "zero_snap_today"
    assert api_client.refresh_calls == []
    assert api_client.scan_calls == []


def test_data_refresh_job_status_accepts_list_inventory() -> None:
    from caisen.api.app import create_app
    from caisen.api.runtime import ApiRuntimeContext, set_runtime, get_runtime
    from tests.test_neckline_alerts_api_and_cli import _asgi_call

    prev = get_runtime()
    rt = ApiRuntimeContext(root=prev.root)
    rt.jobs["refresh_list_inv"] = {
        "job_id": "refresh_list_inv",
        "job_type": "data_refresh",
        "status": "completed",
        "progress": 1.0,
        "completed": 1,
        "total": 1,
        "scope": "single",
        "inventory": [{"code": "000001", "kind": "stock", "path": "/tmp/000001.csv"}],
        "results": [],
        "failures": [],
        "success_count": 1,
        "failure_count": 0,
    }
    set_runtime(rt)
    try:
        app = create_app(rt)
        st, body = _asgi_call(app, "GET", "/api/v1/jobs/refresh_list_inv")
        assert st == 200
        assert body["job_type"] == "data_refresh"
        assert isinstance(body["inventory"], list)
    finally:
        set_runtime(prev)


def test_cli_pipeline_close_passes_flags_and_returns_json(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: Dict[str, Any] = {}

    def _fake_run_close_pipeline(service: Any, **kwargs: Any) -> Dict[str, Any]:
        captured.update(kwargs)
        return {"ok": True, "skipped": True, "reason": "non_trading_day"}

    monkeypatch.setattr("caisen.cli.run_close_pipeline", _fake_run_close_pipeline)
    rc = cli_main(
        [
            "pipeline",
            "close",
            "--date",
            "2026-12-27",
            "--skip-refresh",
            "--dry-run",
            "--refresh-workers",
            "6",
            "--api-base-url",
            "http://127.0.0.1:8301",
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["skipped"] is True
    assert captured["target_date"] == "2026-12-27"
    assert captured["skip_refresh"] is True
    assert captured["dry_run"] is True
    assert captured["refresh_workers"] == 6
