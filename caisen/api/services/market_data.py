"""Market data refresh worker and service."""
# pyright: reportUnusedFunction=false, reportPrivateUsage=false, reportUnknownVariableType=false

from __future__ import annotations

import re
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, cast

from fastapi import HTTPException

from caisen.market_data import InstrumentFile  # pyright: ignore[reportUnknownVariableType]
from caisen.market_data.names import load_symbol_names
from caisen.store import update_scan_result_names

from ..runtime import get_runtime


def _refresh_worker(job_id: str, params: Dict[str, Any]) -> None:
    runtime = get_runtime()
    root = str(runtime.root)
    jobs = runtime.jobs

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
        try:
            name_summary = runtime.update_symbol_names(root)
            raw_kinds = name_summary.get("updated_kinds")
            updated_kinds = (
                [str(kind) for kind in cast(List[Any], raw_kinds)]
                if isinstance(raw_kinds, list)
                else []
            )
            missing_kinds = [kind for kind in ("stock", "etf") if kind not in updated_kinds]
            payload["symbol_names_updated"] = bool(updated_kinds) and not missing_kinds
            payload["symbol_names_updated_kinds"] = updated_kinds
            payload["symbol_names_updated_at"] = name_summary.get("updated_at")
            if missing_kinds:
                payload["symbol_names_error"] = "未更新：" + "、".join(missing_kinds)
        except Exception as error:
            payload["symbol_names_updated"] = False
            payload["symbol_names_error"] = str(error)
        else:
            try:
                update_scan_result_names(load_symbol_names(root))
            except Exception:
                pass
        inventory = cast(Optional[List[Dict[str, Any]]], params.get("inventory"))
        if inventory is None:
            inventory = [
                {"code": item.code, "kind": item.kind, "path": str(item.path)}
                for item in runtime.discover_instruments(root)
                if not params.get("code")
                or (item.code == params["code"] and item.kind == params["kind"])
            ]
        payload["total"] = len(inventory)
        results = cast(List[Dict[str, Any]], payload["results"])
        failures = cast(List[Dict[str, Any]], payload["failures"])
        raw_workers = params.get("workers")
        workers = max(1, min(8, int(raw_workers) if raw_workers is not None else 1))
        if workers > 1 and len(inventory) > 1:
            refresh_fn = runtime.refresh_one
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_map = {
                    pool.submit(refresh_fn, root, str(item["code"]), str(item["kind"])): item
                    for item in inventory
                }
                for completed, future in enumerate(as_completed(future_map), start=1):
                    item = future_map[future]
                    try:
                        results.append(future.result())
                    except Exception as error:
                        failures.append(
                            {"code": item["code"], "kind": item["kind"], "error": str(error)}
                        )
                    payload.update(
                        completed=completed,
                        progress=completed / max(len(inventory), 1),
                        success_count=len(results),
                        failure_count=len(failures),
                    )
        else:
            for index, item in enumerate(inventory):
                try:
                    results.append(runtime.refresh_one(root, str(item["code"]), str(item["kind"])))
                except Exception as error:
                    failures.append(
                        {"code": item["code"], "kind": item["kind"], "error": str(error)}
                    )
                payload.update(
                    completed=index + 1,
                    progress=(index + 1) / max(len(inventory), 1),
                    success_count=len(results),
                    failure_count=len(failures),
                )
                if params.get("scope") == "all" and index + 1 < len(inventory):
                    runtime.sleep(0.25)
        payload.update(status="completed", progress=1)
    except Exception as error:
        payload.update(status="failed", error=str(error))


def start_data_refresh_service(params: Dict[str, Any]) -> Dict[str, Any]:
    runtime = get_runtime()
    root = str(runtime.root)
    worker_fn = runtime.refresh_worker or _refresh_worker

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
        instruments = [InstrumentFile(str(code), str(kind), str(path))]
        scope = "single"
    else:
        instruments = runtime.discover_instruments(root)
        scope = "all"
    inventory = [{"code": item.code, "kind": item.kind, "path": str(item.path)} for item in instruments]
    raw_workers = params.get("workers")
    workers = max(1, min(8, int(raw_workers) if raw_workers is not None else (4 if scope == "all" else 1)))
    job_id = uuid.uuid4().hex
    job_payload: Dict[str, Any] = {
        "job_type": "data_refresh",
        "status": "queued",
        "progress": 0,
        "completed": 0,
        "total": len(inventory),
        "scope": scope,
        "workers": workers,
        "inventory": inventory,
        "results": [],
        "failures": [],
        "success_count": 0,
        "failure_count": 0,
    }
    runtime.jobs[job_id] = job_payload
    runtime.thread_factory(target=worker_fn, args=(job_id, job_payload), daemon=True).start()
    return {"job_id": job_id, "status": "queued", "scope": scope}
