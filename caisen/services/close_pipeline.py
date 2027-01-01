"""Post-close orchestration pipeline: trading-day gate, refresh, single-flight scan, cleanup, and publish."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Protocol

from caisen.services.neckline_alerts import (
    NecklineAlertService,
    full_scan_single_flight_lock,
)

MAX_REFRESH_FAILURE_RATIO = 0.10
MIN_SCAN_COVERAGE_RATIO = 0.90
DEFAULT_LOCK_PATH = Path("state/locks/full_market_scan.lock")


class CaisenApiClient(Protocol):
    """Port for triggering refresh/scan jobs against the live local Caisen API."""

    def start_refresh(self, *, workers: int = 4) -> Dict[str, Any]: ...

    def start_scan(self) -> Dict[str, Any]: ...

    def get_job(self, job_id: str) -> Dict[str, Any]: ...


class HttpCaisenApiClient:
    """Loopback HTTP client talking to the live Caisen release service (127.0.0.1:8301)."""

    def __init__(self, base_url: str = "http://127.0.0.1:8301", timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        data = (
            json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
            if payload is not None
            else None
        )
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers=headers,
            method=method,
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return dict(json.loads(resp.read().decode("utf-8") or "{}"))

    def start_refresh(self, *, workers: int = 4) -> Dict[str, Any]:
        return self._request_json(
            "POST",
            "/api/v1/data/refresh",
            {"scope": "all", "workers": workers},
        )

    def start_scan(self) -> Dict[str, Any]:
        # Omit pattern_types/timeframes to preserve production default Scan Shape Scope.
        return self._request_json("POST", "/api/v1/scans", {})

    def get_job(self, job_id: str) -> Dict[str, Any]:
        return self._request_json("GET", f"/api/v1/jobs/{job_id}")


def is_cn_trading_day(day_str: str) -> bool:
    """Return True if day_str (YYYY-MM-DD) is a CN trading day (uses chinese_calendar if installed)."""
    target = date.fromisoformat(day_str[:10])
    try:
        import chinese_calendar  # type: ignore[import-not-found]

        return bool(chinese_calendar.is_workday(target) and target.weekday() < 5)
    except Exception:
        return target.weekday() < 5


def _poll_job_until_terminal(
    api_client: CaisenApiClient,
    job_id: str,
    *,
    poll_interval: float,
    max_wait_seconds: float,
    sleep_fn: Callable[[float], None],
) -> Dict[str, Any]:
    deadline = time.monotonic() + max_wait_seconds
    while True:
        job = api_client.get_job(job_id)
        status = str(job.get("status") or "")
        if status in ("completed", "failed", "interrupted", "cancelled"):
            return job
        if time.monotonic() >= deadline:
            return {**job, "status": "timeout", "error": f"job {job_id} timed out after {max_wait_seconds}s"}
        sleep_fn(poll_interval)


def _find_reusable_today_scan(service: NecklineAlertService, target_date: str) -> Optional[str]:
    runs, _ = service.repo.list_scan_runs(limit=10, offset=0, include_small=False)
    for run in runs:
        if run.get("status") != "completed":
            continue
        if str(run.get("error") or "").strip():
            continue
        total = int(run.get("total") or 0)
        scanned = int(run.get("scanned") or 0)
        if total > 0 and scanned < total * MIN_SCAN_COVERAGE_RATIO:
            continue
        run_id = str(run["run_id"])
        snaps = service.repo.list_neckline_snapshots(run_id)
        dates = [str(s["latest_date"]) for s in snaps if s.get("latest_date")]
        if dates and max(dates) >= target_date:
            return run_id
        # A completed today scan may legitimately have zero 1d pure_neckline_bottom candidates.
        if not snaps:
            sample_rows, _ = service.repo.query_scan_results(run_id, limit=5)
            row_dates = [str(r["latest_date"]) for r in sample_rows if r.get("latest_date")]
            if row_dates and max(row_dates) >= target_date:
                return run_id
            if str(run.get("created_at") or "")[:10] >= target_date:
                return run_id
    return None


def _run_is_healthy(service: NecklineAlertService, run_id: str) -> tuple[bool, str]:
    meta = service.repo.get_scan_run(run_id) or {}
    total = int(meta.get("total") or 0)
    scanned = int(meta.get("scanned") or 0)
    err = str(meta.get("error") or "").strip()
    if meta.get("status") != "completed" or err:
        return False, f"批次 {run_id[:8]} 状态异常（{meta.get('status')} {err}）"
    if total > 0 and scanned < total * MIN_SCAN_COVERAGE_RATIO:
        return False, f"批次 {run_id[:8]} 覆盖率不足（{scanned}/{total}）"
    return True, ""


def run_close_pipeline(
    service: NecklineAlertService,
    *,
    api_client: CaisenApiClient,
    target_date: str,
    lock_path: Path = DEFAULT_LOCK_PATH,
    run_id: str = "latest",
    skip_refresh: bool = False,
    refresh_workers: int = 4,
    dry_run: bool = False,
    poll_interval: float = 5.0,
    max_wait_seconds: float = 7000.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Dict[str, Any]:
    """Orchestrate post-close refresh, single-flight full scan, cleanup, and Feishu publishing."""
    if run_id == "latest" and not is_cn_trading_day(target_date):
        return {
            "ok": True,
            "skipped": True,
            "reason": f"非交易日（{target_date}），跳过收盘刷新与扫描",
        }

    with full_scan_single_flight_lock(lock_path) as acquired:
        if not acquired:
            return {"ok": True, "skipped": True, "reason": "单飞锁已被占用"}

        reused_scan = False
        if run_id != "latest":
            target_run_id = run_id
            reused_scan = True
        else:
            existing_today = _find_reusable_today_scan(service, target_date)
            if existing_today is not None:
                target_run_id = existing_today
                reused_scan = True
            else:
                active_run_id = service.has_active_full_scan()
                if active_run_id is not None:
                    if dry_run:
                        return {
                            "ok": True,
                            "dry_run": True,
                            "planned_actions": ["wait_active_scan"],
                            "active_run_id": active_run_id,
                        }
                    try:
                        scan_job = _poll_job_until_terminal(
                            api_client,
                            active_run_id,
                            poll_interval=poll_interval,
                            max_wait_seconds=max_wait_seconds,
                            sleep_fn=sleep_fn,
                        )
                    except (urllib.error.URLError, OSError, ValueError) as exc:
                        warn = service.send_failure_warning(
                            f"等待运行中扫描 {active_run_id[:8]} 失败：{exc}",
                            trading_date=target_date,
                            dry_run=dry_run,
                        )
                        return {"ok": False, "warning": warn}
                    if scan_job.get("status") != "completed":
                        warn = service.send_failure_warning(
                            f"运行中扫描 {active_run_id[:8]} 未正常完成（{scan_job.get('status')}）",
                            trading_date=target_date,
                            dry_run=dry_run,
                        )
                        return {"ok": False, "warning": warn}
                    target_run_id = active_run_id
                    reused_scan = True
                else:
                    if dry_run:
                        planned = ["scan"] if skip_refresh else ["refresh", "scan"]
                        return {
                            "ok": True,
                            "dry_run": True,
                            "reused_scan": False,
                            "planned_actions": planned,
                            "run_id": None,
                        }
                    if not skip_refresh:
                        try:
                            refresh_start = api_client.start_refresh(workers=refresh_workers)
                            refresh_job_id = str(refresh_start["job_id"])
                            refresh_job = _poll_job_until_terminal(
                                api_client,
                                refresh_job_id,
                                poll_interval=poll_interval,
                                max_wait_seconds=max_wait_seconds,
                                sleep_fn=sleep_fn,
                            )
                        except (urllib.error.URLError, OSError, KeyError, ValueError) as exc:
                            warn = service.send_failure_warning(
                                f"行情刷新请求失败：{exc}",
                                trading_date=target_date,
                                dry_run=dry_run,
                            )
                            return {"ok": False, "warning": warn}

                        ref_total = int(refresh_job.get("total") or 0)
                        ref_fail = int(refresh_job.get("failure_count") or 0)
                        if refresh_job.get("status") != "completed" or (
                            ref_total > 0 and ref_fail / ref_total > MAX_REFRESH_FAILURE_RATIO
                        ):
                            detail = (
                                f"刷新失败率过高（失败 {ref_fail}/{ref_total}，"
                                f"status={refresh_job.get('status')}）"
                            )
                            warn = service.send_failure_warning(
                                detail,
                                trading_date=target_date,
                                dry_run=dry_run,
                            )
                            return {"ok": False, "warning": warn}

                    try:
                        scan_start = api_client.start_scan()
                        scan_job_id = str(scan_start["job_id"])
                        scan_job = _poll_job_until_terminal(
                            api_client,
                            scan_job_id,
                            poll_interval=poll_interval,
                            max_wait_seconds=max_wait_seconds,
                            sleep_fn=sleep_fn,
                        )
                    except (urllib.error.URLError, OSError, KeyError, ValueError) as exc:
                        warn = service.send_failure_warning(
                            f"全量扫描请求失败：{exc}",
                            trading_date=target_date,
                            dry_run=dry_run,
                        )
                        return {"ok": False, "warning": warn}

                    if scan_job.get("status") != "completed":
                        warn = service.send_failure_warning(
                            f"全量扫描 {scan_job_id[:8]} 未正常完成（{scan_job.get('status')}）",
                            trading_date=target_date,
                            dry_run=dry_run,
                        )
                        return {"ok": False, "warning": warn}
                    target_run_id = scan_job_id

        healthy, reason = _run_is_healthy(service, target_run_id)
        if not healthy:
            warn = service.send_failure_warning(reason, trading_date=target_date, dry_run=dry_run)
            return {"ok": False, "warning": warn}

        cleanup = service.run_post_close_cleanup(
            target_run_id,
            current_trading_date=target_date,
            dry_run=dry_run,
        )
        summary = (
            f"自动移出 {len(cleanup['removed'])} 只"
            + (
                f"（含突破确认转跟踪提示：{', '.join(cleanup['breakout_confirmed_prompts'])}）"
                if cleanup["breakout_confirmed_prompts"]
                else ""
            )
            if cleanup["removed"]
            else None
        )
        published = service.publish_close_cards(
            target_run_id,
            trading_date=target_date,
            cleanup_summary=summary,
            dry_run=dry_run,
        )
        return {
            "ok": True,
            "skipped": False,
            "reused_scan": reused_scan,
            "run_id": target_run_id,
            "dry_run": dry_run,
            "cleanup": cleanup,
            "published": {k: v for k, v in published.items() if k != "main_card"},
        }
