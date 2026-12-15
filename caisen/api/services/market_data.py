"""Market data refresh worker and service."""
# pyright: reportUnusedFunction=false, reportPrivateUsage=false

from __future__ import annotations

import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, cast

from fastapi import HTTPException

from ._legacy import InstrumentFile, discover_instruments, refresh_one
from .state import ROOT, _jobs, api_facade


def _refresh_worker(job_id: str, params: Dict[str, Any]) -> None:
    facade = api_facade()
    root: str = str(getattr(facade, "ROOT", ROOT))
    jobs = cast(Dict[str, Dict[str, Any]], getattr(facade, "_jobs", _jobs))
    discover_fn = cast(Callable[[str], List[Any]], getattr(facade, "discover_instruments", discover_instruments))
    refresh_fn = cast(Callable[[str, str, str], Dict[str, Any]], getattr(facade, "refresh_one", refresh_one))
    time_mod = getattr(facade, "time", time)

    payload: Dict[str, Any] = {
        **params,
        "job_type": "data_refresh",
        "status": "running",
        "progress": 0,
        "completed": 0,
        "success_count": 0,
        "failure_count": 0,
        "results": [],
        "failures": [],
    }
    jobs[job_id] = payload
    try:
        inventory = cast(Optional[List[Dict[str, Any]]], params.get("inventory"))
        if inventory is None:
            inventory = [
                {"code": item.code, "kind": item.kind, "path": str(item.path)}
                for item in discover_fn(root)
                if not params.get("code")
                or (item.code == params["code"] and item.kind == params["kind"])
            ]
        payload["total"] = len(inventory)
        results = cast(List[Dict[str, Any]], payload["results"])
        failures = cast(List[Dict[str, Any]], payload["failures"])
        for index, item in enumerate(inventory):
            try:
                results.append(refresh_fn(root, str(item["code"]), str(item["kind"])))
            except Exception as error:
                failures.append({"code": item["code"], "kind": item["kind"], "error": str(error)})
            payload.update(
                completed=index + 1,
                progress=(index + 1) / max(len(inventory), 1),
                success_count=len(results),
                failure_count=len(failures),
            )
            if params.get("scope") == "all" and index + 1 < len(inventory):
                time_mod.sleep(0.25)
        payload.update(status="completed", progress=1)
    except Exception as error:
        payload.update(status="failed", error=str(error))


def start_data_refresh_service(params: Dict[str, Any]) -> Dict[str, Any]:
    facade = api_facade()
    root: str = str(getattr(facade, "ROOT", ROOT))
    discover_fn = cast(Callable[[str], List[Any]], getattr(facade, "discover_instruments", discover_instruments))
    jobs = cast(Dict[str, Dict[str, Any]], getattr(facade, "_jobs", _jobs))
    threading_mod = getattr(facade, "threading", threading)
    worker_fn = getattr(facade, "_refresh_worker", _refresh_worker)

    code = params.get("code")
    kind = params.get("kind")
    if code is not None and (kind not in ("stock", "etf") or not re.fullmatch(r"\d{6}", str(code))):
        raise HTTPException(400, "单标的更新需要6位代码及 stock/etf 类型")
    if code is not None:
        folder = "stocks" if kind == "stock" else "etfs"
        if not (Path(root) / "data" / folder / f"{code}.csv").is_file():
            raise HTTPException(404, "本地行情目录中不存在该标的，无法更新")
    if code is None and params.get("scope") != "all":
        raise HTTPException(400, "请指定单个代码，或 scope=all 扫描全部本地标的")
    if code is not None:
        path = Path(root) / "data" / ("stocks" if kind == "stock" else "etfs") / f"{code}.csv"
        instruments = [InstrumentFile(str(code), kind, str(path))]
        scope = "single"
    else:
        instruments = discover_fn(root)
        scope = "all"
    inventory = [{"code": item.code, "kind": item.kind, "path": str(item.path)} for item in instruments]
    job_id = uuid.uuid4().hex
    job_payload: Dict[str, Any] = {
        "job_type": "data_refresh",
        "status": "queued",
        "progress": 0,
        "completed": 0,
        "total": len(inventory),
        "scope": scope,
        "inventory": inventory,
        "results": [],
        "failures": [],
        "success_count": 0,
        "failure_count": 0,
    }
    jobs[job_id] = job_payload
    threading_mod.Thread(target=worker_fn, args=(job_id, job_payload), daemon=True).start()
    return {"job_id": job_id, "status": "queued", "scope": scope}
