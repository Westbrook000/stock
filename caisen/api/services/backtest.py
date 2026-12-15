"""Daily backtest orchestration, recovery, and retired fixed-backtest read services."""
# pyright: reportUnusedFunction=false, reportPrivateUsage=false

from __future__ import annotations

import re
import sys
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, cast

from fastapi import HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from ._legacy import (
    SNAPSHOT_DATE,
    SNAPSHOT_ID,
    UNIFIED_BULL_FLAG_EXPERIMENTS,
    beijing_now_str,
    default_snapshot_root,
    get_resolve_daily_research_config,
    get_run_daily_research,
    list_jobs,
    resolve_named_experiment,
)
from .recognition import _resolve_recognition_config
from .state import (
    PROJECT_ROOT,
    _daily_backtest_jobs,
    _fixed_backtest_jobs,
    _load_job_payload,
    _persist_job,
    api_facade,
)


def _find_fixed_backtest_artifacts(output_dir: Optional[str]) -> Optional[Dict[str, str]]:
    if not output_dir:
        return None
    root = Path(output_dir)
    if not root.is_dir():
        return None
    html_paths = sorted(root.glob("fixed-backtest-*/fixed-backtest-report.html"))
    if not html_paths:
        return None
    directory = html_paths[-1].parent
    return {
        "html": str(html_paths[-1].resolve()),
        "json": str((directory / "fixed-backtest-results.json").resolve()),
        "javascript": str((directory / "fixed-backtest-report.js").resolve()),
    }


def _recover_fixed_backtests() -> None:
    facade = api_facade()
    fixed_jobs = cast(Dict[str, Dict[str, Any]], getattr(facade, "_fixed_backtest_jobs", _fixed_backtest_jobs))
    persist_fn = cast(Callable[[str, Dict[str, Any]], None], getattr(facade, "_persist_job", _persist_job))
    rows, _ = list_jobs(job_type="fixed_backtest", statuses=("queued", "running"), limit=1000, offset=0)
    for row in rows:
        job = dict(cast(Dict[str, Any], row["payload"]))
        job.update(
            status="interrupted",
            error="服务重启时任务仍在运行，已保留已完成账户，不自动续跑",
        )
        paths = _find_fixed_backtest_artifacts(cast(Optional[str], job.get("output_dir")))
        if paths:
            job["output"] = paths
        job_id = str(row["job_id"])
        fixed_jobs[job_id] = job
        persist_fn(job_id, job)


def _daily_backtest_worker(job_id: str, params: Dict[str, Any]) -> None:
    facade = api_facade()
    daily_jobs = cast(Dict[str, Dict[str, Any]], getattr(facade, "_daily_backtest_jobs", _daily_backtest_jobs))
    persist_fn = cast(Callable[[str, Dict[str, Any]], None], getattr(facade, "_persist_job", _persist_job))
    project_root = cast(Path, getattr(facade, "PROJECT_ROOT", PROJECT_ROOT))
    resolve_exp_fn = cast(
        Callable[[Optional[str]], Any],
        getattr(facade, "resolve_named_experiment", resolve_named_experiment),
    )

    job = daily_jobs[job_id]
    try:
        run_daily_research = get_run_daily_research()
        job.update(status="running", progress=0)
        persist_fn(job_id, job)
        output_dir = Path(str(params["output_dir"]))

        def on_progress(snapshot: Dict[str, Any]) -> None:
            total = max(int(snapshot.get("total", 0)), 1)
            completed = max(0, int(snapshot.get("completed", 0)))
            stage = snapshot.get("stage")
            progress = min(0.98, 0.05 + 0.9 * completed / total) if total else 0.05
            raw_active = cast(List[Any], snapshot.get("active_symbols", []))
            active = [dict(cast(Dict[str, Any], item)) for item in raw_active if isinstance(item, dict)]
            current: Dict[str, Any] = (
                dict(active[0], symbol=active[0].get("code"))
                if active
                else ({"symbol": snapshot.get("symbol")} if snapshot.get("symbol") else {})
            )
            job.update(
                status="running",
                progress=progress,
                stage=stage,
                completed=completed,
                total=int(snapshot.get("total", 0)),
                current=current,
                active_symbols=active,
                elapsed_seconds=snapshot.get("elapsed_seconds"),
            )
            persist_fn(job_id, job)

        result = run_daily_research(
            universe_path=project_root / "research" / "universes" / "daily_800_stock_200_etf_v1.json",
            output_dir=output_dir,
            date_to=params["date_to"],
            trade_start=params["trade_start"],
            workers=params["workers"],
            progress_callback=on_progress,
            recognizer=params["recognizer"],
            execution_mode=params["execution_mode"],
            signal_cache_dir=project_root / "state" / "signal_cache",
            recognition_config=resolve_exp_fn(cast(Optional[str], params["recognition_experiment"])),
            worker_source_override=params["worker_source"],
            snapshot_root=params["snapshot_root"],
        )
        for field in (
            "strategy_version",
            "recognizer_version",
            "engine_version",
            "source_rule_version",
            "versions",
        ):
            if result.get(field) != params.get(field):
                raise RuntimeError(f"effective backtest configuration changed before execution: {field}")
        artifacts = cast(Dict[str, Any], result.get("artifacts") or {})
        summary = cast(Dict[str, Any], result.get("summary", {}))
        universe = cast(Dict[str, Any], result.get("universe") or {})
        total = max(0, int(universe.get("selected_account_count", job.get("total", 0))))
        reported_completed = max(0, int(summary.get("account_count", job.get("completed", 0))))
        completed = min(reported_completed, total)
        status = {"complete": "completed"}.get(
            str(result.get("status")), str(result.get("status", "completed"))
        )
        if reported_completed != total and status == "completed":
            status = "partial_failed"
        job.update(
            status=status,
            progress=1,
            completed=completed,
            total=total,
            current={},
            active_symbols=[],
            universe=universe,
            parameters=result.get("parameters"),
            summary=summary,
            artifacts=artifacts,
            timings=result.get("timings", {}),
            run_id=result.get("run_id"),
            strategy_version=result.get("strategy_version"),
            recognizer_version=result.get("recognizer_version"),
            engine_version=result.get("engine_version"),
            source_rule_version=result.get("source_rule_version"),
            versions=result.get("versions"),
            recognition_rules=result.get("recognition_rules"),
            trading_rules=result.get("trading_rules"),
            input_snapshot=result.get("input_snapshot"),
            effective_parameters=result.get("parameters"),
            account_files=result.get("account_files", []),
        )
        persist_fn(job_id, job)
    except Exception as error:
        job.update(
            status="failed",
            progress=1,
            error=f"{type(error).__name__}: {error}",
            current={},
            active_symbols=[],
        )
        persist_fn(job_id, job)


def _recover_daily_backtests() -> None:
    facade = api_facade()
    daily_jobs = cast(Dict[str, Dict[str, Any]], getattr(facade, "_daily_backtest_jobs", _daily_backtest_jobs))
    persist_fn = cast(Callable[[str, Dict[str, Any]], None], getattr(facade, "_persist_job", _persist_job))
    rows, _ = list_jobs(job_type="daily_backtest", statuses=("queued", "running"), limit=1000, offset=0)
    for row in rows:
        job = dict(cast(Dict[str, Any], row["payload"]))
        job.update(
            status="interrupted",
            error="服务重启时任务仍在运行；已保留任务记录，需重新运行",
        )
        job_id = str(row["job_id"])
        daily_jobs[job_id] = job
        persist_fn(job_id, job)


def _daily_job_or_404(job_id: str) -> Dict[str, Any]:
    facade = api_facade()
    daily_jobs = cast(Dict[str, Dict[str, Any]], getattr(facade, "_daily_backtest_jobs", _daily_backtest_jobs))
    load_fn = cast(
        Callable[[str], Optional[Dict[str, Any]]],
        getattr(facade, "_load_job_payload", _load_job_payload),
    )
    job = daily_jobs.get(job_id)
    if job is None:
        try:
            job = load_fn(job_id)
        except (TypeError, ValueError):
            job = None
        if not isinstance(job, dict) or job.get("job_type") != "daily_backtest":
            job = None
        if job:
            daily_jobs[job_id] = job
    if job is None:
        raise HTTPException(404, "daily backtest task not found")
    return job


def start_daily_backtest_service(params: Dict[str, Any]) -> Dict[str, Any]:
    facade = api_facade()
    project_root = cast(Path, getattr(facade, "PROJECT_ROOT", PROJECT_ROOT))
    daily_jobs = cast(Dict[str, Dict[str, Any]], getattr(facade, "_daily_backtest_jobs", _daily_backtest_jobs))
    persist_fn = cast(Callable[[str, Dict[str, Any]], None], getattr(facade, "_persist_job", _persist_job))
    resolve_cfg_fn = cast(
        Callable[[Optional[str]], Any],
        getattr(facade, "_resolve_recognition_config", _resolve_recognition_config),
    )
    snapshot_root_fn = cast(Callable[[], Path], getattr(facade, "default_snapshot_root", default_snapshot_root))
    threading_mod = getattr(facade, "threading", threading)
    worker_fn = getattr(facade, "_daily_backtest_worker", _daily_backtest_worker)

    experiment = params.get("experiment")
    if params and (
        set(params.keys()) != {"experiment"}
        or not isinstance(experiment, str)
        or experiment not in UNIFIED_BULL_FLAG_EXPERIMENTS
    ):
        raise HTTPException(400, "daily backtest configuration is fixed")
    recognition_config = resolve_cfg_fn(cast(Optional[str], experiment))

    resolve_daily_research_config = get_resolve_daily_research_config()
    daily_research_mod = sys.modules.get("caisen.daily_research")
    try:
        effective = resolve_daily_research_config(execution_mode="spawn")
    except Exception as error:
        raise HTTPException(
            503,
            f"cannot resolve current daily research configuration: {type(error).__name__}: {error}",
        ) from error
    if (
        effective.get("workers") == 1
        and effective.get("worker_source") in ("default_no_benchmark", "default_ineligible_benchmark")
        and effective.get("execution_mode") == "spawn"
    ):
        fallback_fn = getattr(daily_research_mod, "default_multiprocess_workers", None)
        failed_fn = getattr(daily_research_mod, "_benchmark_explicitly_failed", None)
        if callable(fallback_fn) and not (callable(failed_fn) and bool(failed_fn())):
            fb_workers = int(cast(int, fallback_fn()))
            if fb_workers > 1:
                effective = {
                    **effective,
                    "workers": fb_workers,
                    "worker_source": "default_multiprocess_fallback",
                }
    job_id = uuid.uuid4().hex
    output_dir = project_root / "state" / "daily_backtests" / job_id
    snapshot_root = snapshot_root_fn().resolve()
    trading_rules = cast(Dict[str, Any], effective["trading_rules"])
    normalized: Dict[str, Any] = {
        "universe_id": "daily_800_stock_200_etf_v1",
        "date_to": SNAPSHOT_DATE,
        "snapshot_id": SNAPSHOT_ID,
        "snapshot_root": str(snapshot_root),
        "trade_start": None,
        "trade_start_policy": "all_history",
        **effective,
        "recognition_experiment": recognition_config.experiment_id,
        "recognition_config": list(recognition_config.cache_key()),
        "strategy": effective["strategy_version"],
        "initial_cash_per_symbol": trading_rules["initial_cash_per_symbol"],
        "stop_pct": trading_rules["stop_fraction"],
        "target_pct": trading_rules["target_fraction"],
        "target_method": trading_rules["target_method"],
        "commission": trading_rules["commission"],
        "slippage": trading_rules["slippage"],
        "max_hold": trading_rules["max_hold_sessions"],
        "end_close": trading_rules["end_of_period_close"],
        "output_dir": str(output_dir.resolve()),
    }
    job: Dict[str, Any] = {
        "job_id": job_id,
        "job_type": "daily_backtest",
        "status": "queued",
        "progress": 0,
        "completed": 0,
        "total": 1000,
        "params": normalized,
        "strategy_version": effective["strategy_version"],
        "recognizer_version": effective["recognizer_version"],
        "engine_version": effective["engine_version"],
        "source_rule_version": effective["source_rule_version"],
        "versions": effective["versions"],
        "recognition_rules": effective["recognition_rules"],
        "trading_rules": effective["trading_rules"],
        "created_at": beijing_now_str(),
    }
    daily_jobs[job_id] = job
    persist_fn(job_id, job)
    threading_mod.Thread(target=worker_fn, args=(job_id, normalized), daemon=True).start()
    return {
        "job_id": job_id,
        "status": "queued",
        "params": normalized,
        "strategy_version": effective["strategy_version"],
        "recognizer_version": effective["recognizer_version"],
        "engine_version": effective["engine_version"],
        "source_rule_version": effective["source_rule_version"],
        "versions": effective["versions"],
    }


def list_daily_backtests_service(page: int = 1) -> Dict[str, Any]:
    if page < 1:
        raise HTTPException(400, "page must be a positive integer")
    rows, total = list_jobs(job_type="daily_backtest", limit=50, offset=(page - 1) * 50)
    items: List[Dict[str, Any]] = []
    for row in rows:
        job = cast(Dict[str, Any], row["payload"])
        item: Dict[str, Any] = {
            key: job.get(key)
            for key in (
                "job_id",
                "status",
                "progress",
                "completed",
                "total",
                "params",
                "created_at",
                "universe",
                "summary",
                "error",
                "strategy_version",
                "recognizer_version",
                "engine_version",
                "source_rule_version",
                "recognition_rules",
                "trading_rules",
                "effective_parameters",
                "versions",
            )
        }
        item["created_at"] = item.get("created_at") or row["created_at"]
        artifacts = cast(Dict[str, Any], job.get("artifacts", {}))
        if artifacts.get("html_path"):
            item["report_url"] = f"/api/v1/backtests/{row['job_id']}/report"
        items.append(item)
    return {"items": items, "total": total, "page": page, "page_size": 50}


def get_daily_backtest_service(job_id: str) -> Dict[str, Any]:
    job = _daily_job_or_404(job_id)
    result = {key: value for key, value in job.items() if key != "job_type"}
    artifacts = cast(Dict[str, Any], job.get("artifacts", {}))
    if artifacts.get("html_path"):
        result["report_url"] = f"/api/v1/backtests/{job_id}/report"
    return result


def daily_backtest_account_service(job_id: str, filename: str) -> FileResponse:
    facade = api_facade()
    project_root = cast(Path, getattr(facade, "PROJECT_ROOT", PROJECT_ROOT))
    job = _daily_job_or_404(job_id)
    if not re.fullmatch(r"(?:stock|etf)-\d{6}\.json", filename):
        raise HTTPException(404, "daily backtest account not found")
    artifacts = cast(Dict[str, Any], job.get("artifacts") or {})
    account_directory = cast(Optional[str], artifacts.get("account_directory"))
    if not account_directory:
        raise HTTPException(404, "daily backtest account not found")
    expected_root = (project_root / "state" / "daily_backtests" / job_id / "accounts").resolve()
    try:
        root = Path(account_directory).resolve(strict=True)
    except OSError:
        raise HTTPException(404, "daily backtest account not found")
    if root != expected_root or not root.is_dir():
        raise HTTPException(404, "daily backtest account not found")
    path = root / filename
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        raise HTTPException(404, "daily backtest account not found")
    if resolved.parent != root or not resolved.is_file():
        raise HTTPException(404, "daily backtest account not found")
    if "account_files" in job:
        members: set[Path] = set()
        for item in cast(List[str], job.get("account_files") or []):
            member = Path(item)
            if not member.is_absolute():
                member = root / member
            try:
                members.add(member.resolve(strict=True))
            except OSError:
                continue
        if resolved not in members:
            raise HTTPException(404, "daily backtest account not found")
    return FileResponse(str(resolved), media_type="application/json")


def daily_backtest_report_service(job_id: str) -> HTMLResponse:
    job = _daily_job_or_404(job_id)
    artifacts = cast(Dict[str, Any], job.get("artifacts", {}))
    if job.get("status") not in ("completed", "partial_failed", "interrupted") or not artifacts.get(
        "html_path"
    ):
        raise HTTPException(409, "daily backtest report is not ready")
    try:
        return HTMLResponse(Path(str(artifacts["html_path"])).read_text(encoding="utf-8"))
    except OSError:
        raise HTTPException(404, "daily backtest report is unavailable")


def list_fixed_backtests_service(page: int = 1) -> Dict[str, Any]:
    if page < 1:
        raise HTTPException(400, "page must be a positive integer")
    rows, total = list_jobs(job_type="fixed_backtest", limit=50, offset=(page - 1) * 50)
    items: List[Dict[str, Any]] = []
    for row in rows:
        job = cast(Dict[str, Any], row["payload"])
        item: Dict[str, Any] = {
            key: job.get(key)
            for key in (
                "job_id",
                "status",
                "progress",
                "completed",
                "total",
                "params",
                "created_at",
                "error",
                "summary",
                "strategy_version",
                "development_cutoff",
                "failures",
            )
        }
        output = cast(Dict[str, Any], job.get("output", {}))
        if output.get("html"):
            item["report_url"] = f"/api/v1/fixed-backtests/{row['job_id']}/report"
        items.append(item)
    return {"items": items, "total": total, "page": page, "page_size": 50}


def _fixed_job_or_404(job_id: str) -> Dict[str, Any]:
    facade = api_facade()
    fixed_jobs = cast(Dict[str, Dict[str, Any]], getattr(facade, "_fixed_backtest_jobs", _fixed_backtest_jobs))
    load_fn = cast(
        Callable[[str], Optional[Dict[str, Any]]],
        getattr(facade, "_load_job_payload", _load_job_payload),
    )
    job = fixed_jobs.get(job_id)
    if job is None:
        try:
            job = load_fn(job_id)
        except (TypeError, ValueError):
            job = None
        if job and job.get("job_type") == "fixed_backtest":
            fixed_jobs[job_id] = job
        else:
            job = None
    if job is None:
        raise HTTPException(404, "fixed backtest task not found")
    return job


def get_fixed_backtest_job_service(job_id: str) -> Dict[str, Any]:
    job = _fixed_job_or_404(job_id)
    result = {key: value for key, value in job.items() if key not in ("output_dir",)}
    if job.get("output"):
        result["report_url"] = f"/api/v1/fixed-backtests/{job_id}/report"
    return result


def fixed_backtest_report_service(job_id: str) -> HTMLResponse:
    job = _fixed_job_or_404(job_id)
    output = cast(Dict[str, Any], job.get("output", {}))
    if job.get("status") not in ("completed", "partial_failed", "interrupted") or not output.get("html"):
        raise HTTPException(409, "fixed backtest report is not ready")
    path = Path(str(output["html"]))
    try:
        content = path.read_text(encoding="utf-8")
    except OSError:
        raise HTTPException(404, "fixed backtest report is unavailable")
    content = content.replace(
        'src="fixed-backtest-report.js"',
        'src="/static/fixed-backtest-report.js?v=20261029v3"',
    )
    return HTMLResponse(content)
