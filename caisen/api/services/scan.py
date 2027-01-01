"""Market scan orchestration, worker pool execution, and scan query services."""
# pyright: reportUnusedFunction=false, reportPrivateUsage=false, reportUnknownVariableType=false, reportMissingTypeStubs=false

from __future__ import annotations

import threading
import uuid
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import replace
from datetime import date
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, cast

import pandas as _pd
from fastapi import HTTPException

from caisen import (  # pyright: ignore[reportUnknownVariableType]
    RULE_VERSION as APP_RULE_VERSION,
    __version__ as APP_VERSION,
)
from caisen.decision import (  # pyright: ignore[reportUnknownVariableType]
    rank_scan_results as _raw_rank_scan_results,
)
from caisen.market_data.names import load_symbol_names, resolve_display_name
from caisen.research_config import (  # pyright: ignore[reportUnknownVariableType]
    MARKET_RECOGNITION_EXPERIMENT as _RAW_MARKET_RECOGNITION_EXPERIMENT,
    PRODUCTION_SCAN_PATTERN_TYPES as _RAW_PRODUCTION_SCAN_PATTERN_TYPES,
    UNIFIED_BULL_FLAG_EXPERIMENTS as _RAW_UNIFIED_BULL_FLAG_EXPERIMENTS,
)
from caisen.scan_summary import (  # pyright: ignore[reportUnknownVariableType]
    extract_pattern_quality,
    pattern_thumbnail as _raw_pattern_thumbnail,
    representative_patterns as _raw_representative_patterns,
    scan_summary as _raw_scan_summary,
    strip_legacy_suppression_metadata,
)
from caisen.storage import beijing_now_iso
from caisen.store import (  # pyright: ignore[reportUnknownVariableType]
    delete_scan_run as _raw_delete_scan_run,
    get_scan_run as _raw_get_scan_run,
    list_scan_runs as _raw_list_scan_runs,
    query_scan_results as _raw_query_scan_results,
    rank_saved_scan_results as _raw_rank_saved_scan_results,
    save_scan_result as _raw_save_scan_result,
    update_scan_result_names as _raw_update_scan_result_names,
)

from ..runtime import get_runtime
from .recognition import (
    MARKET_SCAN_PATTERN_TYPES,
    _decision_patterns_by_timeframe,
    _history_through,
    _recognition_window,
    _resolve_recognition_config,
    _same_day_signal_ids,
    _scan_version_metadata,
    _slice_scan_window,
    _supported_main_patterns,
)
from .state import _persist_job

pd: Any = _pd
MARKET_RECOGNITION_EXPERIMENT: str = cast(str, _RAW_MARKET_RECOGNITION_EXPERIMENT)
PRODUCTION_SCAN_PATTERN_TYPES: Tuple[str, ...] = tuple(cast(Iterable[str], _RAW_PRODUCTION_SCAN_PATTERN_TYPES))
UNIFIED_BULL_FLAG_EXPERIMENTS: Tuple[str, ...] = tuple(cast(Iterable[str], _RAW_UNIFIED_BULL_FLAG_EXPERIMENTS))
rank_scan_results = cast(Any, _raw_rank_scan_results)
pattern_thumbnail = cast(Any, _raw_pattern_thumbnail)
representative_patterns = cast(Any, _raw_representative_patterns)
scan_summary = cast(Any, _raw_scan_summary)
get_scan_run = cast(Any, _raw_get_scan_run)
delete_scan_run = cast(Any, _raw_delete_scan_run)
list_scan_runs = cast(Any, _raw_list_scan_runs)
query_scan_results = cast(Any, _raw_query_scan_results)
rank_saved_scan_results = cast(Any, _raw_rank_saved_scan_results)
save_scan_result = cast(Any, _raw_save_scan_result)
update_scan_result_names = cast(Any, _raw_update_scan_result_names)


def _scan_progress(
    job_id: str,
    count: int,
    total: int,
    persist_history: bool = False,
) -> None:
    runtime = get_runtime()
    if runtime.scan_progress is not None:
        runtime.scan_progress(job_id, count, total, persist_history)
        return
    jobs = runtime.jobs
    previous = jobs.get(job_id, {})
    jobs[job_id] = {
        "status": "running",
        "progress": (count + 1) / max(total, 1),
        "scanned": count + 1,
        "total": total,
        "rule_version": previous.get("rule_version", APP_RULE_VERSION),
        "versions": previous.get("versions", _scan_version_metadata(None)),
    }
    if persist_history:
        runtime.update_scan_run(
            job_id,
            status="running",
            progress=(count + 1) / max(total, 1),
            scanned=count + 1,
            total=total,
        )


def _analyze_scan_instrument(
    instrument: Any,
    params: Dict[str, Any],
    root: Optional[str] = None,
) -> Tuple[Dict[str, Any], bool]:
    """Analyze one instrument without writing shared scan state or SQLite."""
    runtime = get_runtime()
    resolved_root: str = str(runtime.root) if root is None else root
    recognition_cfg = _resolve_recognition_config(params.get("experiment"))
    selected_shapes = params.get("pattern_types")
    available_shapes = (
        MARKET_SCAN_PATTERN_TYPES
        if getattr(recognition_cfg, "unified_bull_flag", False)
        else PRODUCTION_SCAN_PATTERN_TYPES
    )
    scope: Dict[str, Any] = (
        {"scan_pattern_types": selected_shapes}
        if selected_shapes and set(selected_shapes) != set(available_shapes)
        else {}
    )
    kind: str = str(instrument.kind)
    code: str = str(instrument.code)
    failure_rank: Dict[str, Any] = {
        "action_priority": 5,
        "confirmed_timeframes": 0,
        "reward_risk": 0,
        "risk_pct": 1,
        "confirmation_ordinal": 0,
    }
    no_data: Dict[str, Any] = {
        "code": code,
        "kind": kind,
        "name": code,
        "category": "unclassified",
        "action": "INSUFFICIENT_DATA",
    }
    try:
        daily_result = runtime.load_daily_bars(instrument, root=resolved_root)
        daily_background: Any = _history_through(daily_result, params.get("date_to")).bars
        daily_result, _ = _slice_scan_window(daily_result, params)
        daily: Any = daily_result.bars
        if daily.empty:
            summary = scan_summary(
                {
                    **no_data,
                    "state": "no_rows_in_date_range",
                    "reason_codes": ["no_market_data_in_selected_date_range"],
                }
            )
            return {**summary, "rank": failure_rank}, False
        requested: List[str] = list(params.get("timeframes") or ["1d", "1w"])
        weekly_result = (
            runtime.aggregate_weekly(
                replace(daily_result, bars=daily_background),
                calendar=runtime.default_china_calendar(),
            )
            if "1w" in requested
            else None
        )
        weekly_background: Any = (
            weekly_result.bars if weekly_result is not None else pd.DataFrame()
        )
        weekly: Any = weekly_background
        date_from = params.get("date_from")
        if date_from and not weekly.empty:
            weekly = weekly.loc[pd.to_datetime(weekly["date"]) >= pd.Timestamp(str(date_from))]
        category: str = str(daily.attrs.get("quality", {}).get("category", "unclassified"))
        bars_by_tf: Dict[str, Any] = {"1d": daily, "1w": weekly}
        quality_by_tf: Dict[str, str] = {
            "1d": str(daily_result.quality_status),
            "1w": str(weekly_result.quality_status) if weekly_result is not None else "unavailable",
        }
        warnings_by_tf: Dict[str, List[Any]] = {
            "1d": list(daily_result.warnings),
            "1w": list(weekly_result.warnings) if weekly_result is not None else [],
        }
        prices: Dict[str, float] = {
            tf: float(frame["close"].iloc[-1])
            for tf, frame in bars_by_tf.items()
            if not frame.empty
        }
        main_patterns_by_tf: Dict[str, List[Any]] = {}
        recognition_by_tf: Dict[str, Dict[str, Any]] = {}
        pattern_bars_by_tf: Dict[str, Any] = {}
        start: Optional[str] = params.get("date_from")
        end: Optional[str] = params.get("date_to")
        tick_size = daily_background.attrs.get("quality", {}).get(
            "tick_size", 0.001 if kind == "etf" else 0.01
        )
        with runtime.recognition_experiment(recognition_cfg):
            for tf in requested:
                if tf == "1d" and not daily_background.empty:
                    window_bars = _recognition_window(daily_background, "1d")
                    pattern_bars_by_tf[tf] = window_bars
                    daily_recognition = runtime.recognize_daily_history(
                        window_bars, code, kind, tick_size=tick_size, **scope
                    )
                    recognition_by_tf[tf] = daily_recognition
                    daily_patterns = cast(List[Any], daily_recognition["patterns"])
                    main_patterns_by_tf[tf] = [
                        pattern
                        for pattern in daily_patterns
                        if (not start or (pattern.confirmation_date or pattern.formed_at) >= start)
                        and (not end or (pattern.confirmation_date or pattern.formed_at) <= end)
                    ]
                elif tf == "1w" and not weekly_background.empty:
                    window_bars = _recognition_window(weekly_background, "1w")
                    pattern_bars_by_tf[tf] = window_bars
                    weekly_recognition = runtime.recognize_weekly_history(
                        window_bars, code, kind, tick_size=tick_size, **scope
                    )
                    recognition_by_tf[tf] = weekly_recognition
                    weekly_patterns = cast(List[Any], weekly_recognition["patterns"])
                    main_patterns_by_tf[tf] = [
                        pattern
                        for pattern in weekly_patterns
                        if (not start or (pattern.confirmation_date or pattern.formed_at) >= start)
                        and (not end or (pattern.confirmation_date or pattern.formed_at) <= end)
                    ]
                else:
                    pattern_bars_by_tf[tf] = bars_by_tf.get(tf, pd.DataFrame())
                    main_patterns_by_tf[tf] = []
                    recognition_by_tf[tf] = {"patterns": [], "signals": []}

        patterns_by_tf: Dict[str, List[Any]] = {
            tf: runtime.current_pattern_snapshot(_supported_main_patterns(main_patterns_by_tf[tf]))
            for tf in requested
        }
        decision_patterns_by_tf = _decision_patterns_by_timeframe(patterns_by_tf)
        allowed_pattern_ids_by_tf: Dict[str, List[str]] = {
            tf: _same_day_signal_ids(
                recognition_by_tf.get(tf),
                str(pd.Timestamp(bars_by_tf[tf]["date"].iloc[-1]).date())
                if not bars_by_tf[tf].empty
                else None,
            )
            for tf in requested
        }
        decision = runtime.synthesize_decision(
            code,
            kind,
            decision_patterns_by_tf,
            {tf: prices[tf] for tf in requested if tf in prices},
            {tf: quality_by_tf[tf] for tf in requested},
            bars_by_timeframe={tf: pattern_bars_by_tf[tf] for tf in requested},
            warnings_by_timeframe={tf: warnings_by_tf[tf] for tf in requested},
            allowed_pattern_ids_by_timeframe=allowed_pattern_ids_by_tf,
            watch_by_timeframe={
                tf: recognition.get("latest_bar") for tf, recognition in recognition_by_tf.items()
            },
            watch_patterns_by_timeframe=patterns_by_tf,
        )
        all_patterns = [p for plist in patterns_by_tf.values() for p in plist]
        pattern_rows: List[Dict[str, Any]] = []
        for p in all_patterns:
            structure: Optional[Dict[str, Any]] = next(
                (
                    cast(Dict[str, Any], item.get("value"))
                    for item in p.evidence
                    if item.get("code") == "main_structure" and isinstance(item.get("value"), dict)
                ),
                None,
            )
            is_main = bool(structure and structure.get("role") == "main")
            selected_main = bool(
                is_main
                and next(
                    (
                        item.get("value", {}).get("selected")
                        for item in p.evidence
                        if item.get("code") == "main_selection"
                    ),
                    False,
                )
            )
            pattern_rows.append(
                {
                    "pattern_id": p.pattern_id,
                    "pattern_type": p.pattern_type,
                    "direction": p.direction,
                    "timeframe": p.timeframe,
                    "state": p.state,
                    "formed_at": p.formed_at,
                    "confirmation_date": p.confirmation_date,
                    "evidence": p.evidence,
                    "is_main_structure": is_main,
                    "selected_main": selected_main,
                }
            )
        bar_name = str(daily["name"].iloc[-1]) if "name" in daily and len(daily) else code
        row_name = resolve_display_name(resolved_root, kind, code, bar_name) or code
        row: Dict[str, Any] = {
            **decision,
            "patterns": pattern_rows,
            "category": category,
            "name": row_name,
            "latest_date": str(daily["date"].iloc[-1].date()) if len(daily) else None,
            "latest_close": float(daily["close"].iloc[-1]) if len(daily) else None,
        }
        representatives = list(representative_patterns(row, by_type=True))
        pattern_index = {pattern.pattern_id: pattern for pattern in all_patterns}
        dates_by_tf: Dict[str, Dict[str, int]] = {
            tf: {str(pd.Timestamp(day).date()): i for i, day in enumerate(frame["date"])}
            for tf, frame in pattern_bars_by_tf.items()
            if any(item["timeframe"] == tf for item in representatives)
        }
        for item in representatives:
            tf = str(item["timeframe"])
            geometry = pattern_thumbnail(
                pattern_index[item["pattern_id"]],
                pattern_bars_by_tf[tf],
                dates_by_tf[tf],
            )
            if geometry is not None:
                item["thumbnail"] = geometry
            quality = extract_pattern_quality(
                pattern_index[item["pattern_id"]],
                bars=pattern_bars_by_tf[tf],
                by_date=dates_by_tf[tf],
            )
            if quality is not None:
                item["quality"] = quality
        # Build neckline snapshot with full 1d pure_neckline_bottom quality, thumbnail, and
        # drawing anchors preserved even if 1w won the by_type=True representative slot.
        neckline_snapshot: Optional[Dict[str, Any]] = None
        try:
            import re as _re

            from caisen.services.neckline_alerts import build_snapshot_from_scan_row

            snap_patterns = list(representatives)
            existing_pids = {str(p.get("pattern_id") or "") for p in snap_patterns}
            if "1d" in pattern_bars_by_tf:
                dates_1d = dates_by_tf.get("1d") or {
                    str(pd.Timestamp(day).date()): i
                    for i, day in enumerate(pattern_bars_by_tf["1d"]["date"])
                }
                for pat in all_patterns:
                    if pat.pattern_type != "pure_neckline_bottom" or pat.timeframe != "1d":
                        continue
                    anchors_out: List[Dict[str, Any]] = []
                    kp: Dict[str, Any] = cast(Dict[str, Any], getattr(pat, "key_points", None) or {})
                    for k, val in kp.items():
                        if not _re.fullmatch(r"pivot_\d+_date", str(k)) or not val:
                            continue
                        base = str(k)[:-5]
                        price_raw: Any = kp.get(base)
                        if isinstance(price_raw, dict):
                            price_raw = cast(Dict[str, Any], price_raw).get("price")
                        if isinstance(price_raw, (int, float)):
                            anchors_out.append({"date": str(val)[:10], "price": float(price_raw)})
                    anchors_out.sort(key=lambda a: str(a["date"]))
                    raw_ev: Any = getattr(pat, "evidence", None) or []
                    ev_map: Dict[str, Any] = {}
                    for item in cast(List[Any], raw_ev):
                        if isinstance(item, dict):
                            ev_item = cast(Dict[str, Any], item)
                            ev_map[str(ev_item.get("code"))] = ev_item.get("value")
                    raw_ms: Any = ev_map.get("main_structure")
                    bottom_price: Any = (
                        cast(Dict[str, Any], raw_ms).get("support_lower")
                        if isinstance(raw_ms, dict)
                        else None
                    )
                    if pat.pattern_id in existing_pids:
                        for sp in snap_patterns:
                            if str(sp.get("pattern_id") or "") == pat.pattern_id:
                                sp["neckline_anchors"] = anchors_out
                                sp["structure_bottom_price"] = bottom_price
                                break
                    else:
                        extra_q = extract_pattern_quality(
                            pat,
                            bars=pattern_bars_by_tf["1d"],
                            by_date=dates_1d,
                        )
                        extra_geom = pattern_thumbnail(
                            pat,
                            pattern_bars_by_tf["1d"],
                            dates_1d,
                        )
                        snap_patterns.append(
                            {
                                "pattern_id": pat.pattern_id,
                                "pattern_type": pat.pattern_type,
                                "timeframe": pat.timeframe,
                                "quality": extra_q or {},
                                "thumbnail": extra_geom,
                                "neckline_anchors": anchors_out,
                                "structure_bottom_price": bottom_price,
                            }
                        )
            snap_row = dict(row)
            snap_row["patterns"] = snap_patterns
            neckline_snapshot = build_snapshot_from_scan_row("", snap_row)
        except Exception:
            neckline_snapshot = None
        row.update(summary_version=2, patterns=representatives)
        summary = scan_summary(row)
        result_row: Dict[str, Any] = {**summary, "rank": decision["rank"]}
        if neckline_snapshot is not None:
            result_row["_neckline_snapshot"] = neckline_snapshot
        return result_row, bool(daily_result.warnings)
    except Exception as exc:
        summary = scan_summary(
            {
                **no_data,
                "state": "data_error",
                "error": str(exc),
                "reason_codes": ["file_analysis_failed"],
            }
        )
        return {**summary, "rank": failure_rank}, False


def _create_scan_executor(max_workers: int) -> ProcessPoolExecutor:
    """Use spawn so scan workers do not inherit Uvicorn's threaded process state."""
    return ProcessPoolExecutor(max_workers=max_workers, mp_context=get_context("spawn"))


def _scan_worker(
    job_id: str,
    params: Dict[str, Any],
    root: Optional[str] = None,
    executor_factory: Optional[Callable[..., ProcessPoolExecutor]] = None,
    analysis_fn: Optional[Callable[[Any, Dict[str, Any], str], Tuple[Dict[str, Any], bool]]] = None,
) -> None:
    runtime = get_runtime()
    resolved_root: str = str(runtime.root) if root is None else root
    resolved_executor_factory = (
        executor_factory
        if executor_factory is not None
        else (runtime.executor_factory or _create_scan_executor)
    )
    resolved_analysis_fn = (
        analysis_fn
        if analysis_fn is not None
        else (runtime.analyze_scan_instrument or _analyze_scan_instrument)
    )
    jobs = runtime.jobs

    persist_history = False
    try:
        persist_history = get_scan_run(job_id) is not None
        if persist_history:
            runtime.update_scan_run(job_id, status="running")
        instruments = runtime.discover_instruments(resolved_root)
        selected_kinds = cast(List[str], params.get("kinds", ["stock", "etf"]))
        instruments = [item for item in instruments if item.kind in selected_kinds]
        limit = params.get("limit")
        if limit is not None:
            instruments = instruments[: int(limit)]
        records: List[Optional[Dict[str, Any]]] = [None] * len(instruments)
        completed = 0
        warning_count = 0
        max_workers = max(1, min(10, len(instruments)))
        executor: ProcessPoolExecutor = resolved_executor_factory(max_workers=max_workers)
        stop_event = threading.Event()
        with runtime.scan_executors_lock:
            runtime.active_scan_executors[executor] = stop_event
        try:
            with executor:
                instrument_iter = iter(enumerate(instruments))
                futures: Dict[Future[Tuple[Dict[str, Any], bool]], Tuple[int, Any]] = {}
                interrupted = False
                for _ in range(min(len(instruments), max_workers * 2)):
                    if stop_event.is_set():
                        interrupted = True
                        break
                    index, instrument = next(instrument_iter)
                    try:
                        futures[executor.submit(resolved_analysis_fn, instrument, params, resolved_root)] = (
                            index,
                            instrument,
                        )
                    except RuntimeError:
                        if not stop_event.is_set():
                            raise
                        interrupted = True
                        break
                while futures:
                    for future in tuple(futures):
                        if future.cancelled():
                            futures.pop(future)
                            interrupted = True
                    if not futures:
                        break
                    completed_futures, _ = wait(futures, timeout=0.2, return_when=FIRST_COMPLETED)
                    if not completed_futures:
                        continue
                    for future in sorted(completed_futures, key=lambda item: futures[item][0]):
                        index, _instrument = futures.pop(future)
                        if future.cancelled():
                            interrupted = True
                            continue
                        row, has_warnings = future.result()
                        neckline_snapshot = row.pop("_neckline_snapshot", None)
                        warning_count += int(has_warnings is True)
                        summary = scan_summary(row)
                        records[index] = {
                            **summary,
                            "rank": row.get("rank", {}),
                            "_source_ordinal": index,
                        }
                        if persist_history:
                            save_scan_result(job_id, index, summary)
                            if isinstance(neckline_snapshot, dict):
                                snap_dict = cast(Dict[str, Any], neckline_snapshot)
                                try:
                                    from caisen.storage import resolve_repository

                                    snap_dict["run_id"] = job_id
                                    resolve_repository().save_neckline_snapshots(job_id, [snap_dict])
                                except Exception as snap_exc:
                                    import logging

                                    logging.getLogger(__name__).warning(
                                        "Failed to persist neckline snapshot for %s/%s: %s",
                                        job_id,
                                        snap_dict.get("code"),
                                        snap_exc,
                                    )
                        completed += 1
                        _scan_progress(job_id, completed - 1, len(instruments), persist_history)
                        if interrupted or stop_event.is_set():
                            interrupted = True
                            continue
                        try:
                            next_index, next_instrument = next(instrument_iter)
                        except StopIteration:
                            continue
                        try:
                            futures[
                                executor.submit(resolved_analysis_fn, next_instrument, params, resolved_root)
                            ] = (next_index, next_instrument)
                        except RuntimeError:
                            if not stop_event.is_set():
                                raise
                            interrupted = True
                    if stop_event.is_set():
                        interrupted = True
                if interrupted:
                    partial_records = [row for row in records if row is not None]
                    progress = completed / max(len(instruments), 1)
                    interrupted_payload: Dict[str, Any] = {
                        "job_type": "scan",
                        "status": "interrupted",
                        "progress": progress,
                        "scanned": completed,
                        "total": len(instruments),
                        "result_count": completed,
                        "rule_version": APP_RULE_VERSION,
                        "versions": params.get("versions", _scan_version_metadata(None)),
                    }
                    if not persist_history:
                        interrupted_payload["results"] = partial_records
                    jobs[job_id] = interrupted_payload
                    _persist_job(job_id, jobs[job_id])
                    if persist_history:
                        runtime.update_scan_run(
                            job_id,
                            status="interrupted",
                            progress=progress,
                            scanned=completed,
                            total=len(instruments),
                        )
                    return
        finally:
            with runtime.scan_executors_lock:
                runtime.active_scan_executors.pop(executor, None)
        completed_records: List[Dict[str, Any]] = [row for row in records if row is not None]
        ranked_records = rank_scan_results(completed_records)
        if persist_history:
            rank_saved_scan_results(job_id, [int(row["_source_ordinal"]) for row in ranked_records])
        failed_count = sum(row.get("state") == "data_error" for row in ranked_records)
        run_status = (
            "failed"
            if ranked_records and failed_count == len(ranked_records)
            else ("partial_failed" if failed_count else "completed")
        )
        scan_payload: Dict[str, Any] = {
            "job_type": "scan",
            "status": run_status,
            "progress": 1,
            "scanned": len(instruments),
            "total": len(instruments),
            "result_count": len(ranked_records),
            "rule_version": APP_RULE_VERSION,
            "versions": params.get("versions", _scan_version_metadata(None)),
            "inventory": {
                "inventory_at": beijing_now_iso(),
                "stock_count": sum(str(item.kind) == "stock" for item in instruments),
                "etf_count": sum(str(item.kind) == "etf" for item in instruments),
                "source": "local_csv",
                "requested_window": {
                    "from": params.get("date_from"),
                    "to": params.get("date_to"),
                },
                "warning_count": warning_count,
                "failed_count": failed_count,
            },
            "limitations": [
                "当前本地存续标的分析，不代表完整市场历史成分",
                "量能/企业行动信息未验证；候选仅供观察",
                "无交易日历时周线只作预览，数据不足不参与信号",
            ],
        }
        if not persist_history:
            scan_payload["results"] = ranked_records
        jobs[job_id] = scan_payload
        _persist_job(job_id, jobs[job_id])
        if persist_history:
            runtime.update_scan_run(
                job_id,
                status=run_status,
                progress=1,
                scanned=len(instruments),
                total=len(instruments),
                inventory=jobs[job_id]["inventory"],
            )
    except Exception as exc:
        jobs[job_id] = {
            "status": "failed",
            "error": str(exc),
            "rule_version": APP_RULE_VERSION,
            "versions": params.get("versions", _scan_version_metadata(None)),
        }
        _persist_job(job_id, jobs[job_id])
        if persist_history:
            runtime.update_scan_run(job_id, status="failed", error=str(exc))


def start_scan_service(raw_params: Dict[str, Any]) -> Dict[str, Any]:
    """Validate Scan Shape Scope and parameters, persist run metadata, and launch scan worker."""
    runtime = get_runtime()
    params: Dict[str, Any] = dict(raw_params)
    if not params.get("timeframes"):
        params["timeframes"] = ["1d", "1w"]
    if any(tf not in ("1d", "1w") for tf in params["timeframes"]):
        raise HTTPException(400, "timeframes may contain only 1d and 1w")
    kinds = params.get("kinds", ["stock", "etf"])
    if not isinstance(kinds, list):
        raise HTTPException(400, "kinds must contain stock and/or etf")
    kind_list = cast(List[Any], kinds)
    if not kind_list or any(kind not in ("stock", "etf") for kind in kind_list):
        raise HTTPException(400, "kinds must contain stock and/or etf")
    params["kinds"] = list(dict.fromkeys(cast(List[str], kind_list)))
    limit = params.get("limit")
    if limit is not None and (
        not isinstance(limit, int) or isinstance(limit, bool) or limit < 1 or limit > 10000
    ):
        raise HTTPException(400, "limit must be an integer from 1 to 10000")
    for key in ("date_from", "date_to"):
        value = params.get(key)
        if value:
            try:
                date.fromisoformat(str(value))
            except (TypeError, ValueError):
                raise HTTPException(400, "date_from/date_to must use YYYY-MM-DD")
    if params.get("date_from") and params.get("date_to") and str(params["date_from"]) > str(params["date_to"]):
        raise HTTPException(400, "date_from must not be later than date_to")
    shape_types = params.get("pattern_types")
    if "pattern_types" in params and params["pattern_types"] is not None:
        shape_list = cast(List[Any], shape_types)
        if (
            not isinstance(shape_types, list)
            or not shape_list
            or any(shape not in PRODUCTION_SCAN_PATTERN_TYPES for shape in shape_list)
        ):
            raise HTTPException(400, "请选择至少一种当前启用的形态")
        requested_experiment = params.get("experiment")
        if requested_experiment is not None and not isinstance(requested_experiment, str):
            raise HTTPException(400, "experiment must be a string")
        experiment = requested_experiment.strip().lower() if requested_experiment else requested_experiment
        if experiment not in UNIFIED_BULL_FLAG_EXPERIMENTS and experiment not in (
            None,
            "",
            "pole_rails_flag_fit_lower_gap2",
            "v8",
            "pure_neckline_bottom_v8_pole_patterns",
        ):
            raise HTTPException(400, "当前识别配置不支持限定扫描形态")
        if (experiment or MARKET_RECOGNITION_EXPERIMENT) in UNIFIED_BULL_FLAG_EXPERIMENTS and "triangle_top" in shape_types:
            raise HTTPException(400, "统一下飘旗形实验请使用 bull_flag 扫描整理中继形态")
        params["pattern_types"] = list(dict.fromkeys(cast(List[str], shape_types)))
    elif not params.get("experiment"):
        params["pattern_types"] = list(MARKET_SCAN_PATTERN_TYPES)
    try:
        version_metadata = _scan_version_metadata(params.get("experiment"))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    params["versions"] = version_metadata
    job_id = uuid.uuid4().hex
    jobs = runtime.jobs
    jobs[job_id] = {
        "status": "queued",
        "progress": 0,
        "rule_version": APP_RULE_VERSION,
        "versions": version_metadata,
    }
    root = str(runtime.root)
    all_instruments = runtime.discover_instruments(root)
    selected_kinds = params["kinds"]
    total = sum(item.kind in selected_kinds for item in all_instruments)
    if params.get("limit") is not None:
        total = min(total, int(params["limit"]))
    runtime.create_scan_run(job_id, dict(params), total=total, rule_version=APP_RULE_VERSION, app_version=APP_VERSION)
    _persist_job(job_id, jobs[job_id])
    worker_fn = runtime.scan_worker or _scan_worker
    runtime.thread_factory(target=worker_fn, args=(job_id, params), daemon=True).start()
    return {"job_id": job_id, "status": "queued"}


def list_scans_service(page: int = 1, include_small: bool = False) -> Dict[str, Any]:
    if page < 1:
        raise HTTPException(400, "page must be a positive integer")
    items, total = list_scan_runs(limit=50, offset=(page - 1) * 50, include_small=include_small)
    return {"items": items, "total": total, "page": page, "page_size": 50}


def delete_scan_service(run_id: str) -> Dict[str, Any]:
    run = get_scan_run(run_id)
    if run is None:
        raise HTTPException(404, "scan not found")
    if str(run.get("status") or "") in ("queued", "running"):
        raise HTTPException(409, "cannot delete an active scan run")
    deleted = bool(delete_scan_run(run_id))
    if not deleted:
        raise HTTPException(404, "scan not found")
    return {"run_id": run_id, "deleted": True}


def _strip_legacy_pattern_fields(item: Dict[str, Any]) -> Dict[str, Any]:
    """Silently ignore suppressed parent/child fields left in historical scan rows."""
    cleaned = strip_legacy_suppression_metadata(dict(item))
    return cast(Dict[str, Any], cleaned)


def sync_scan_result_names(root: str | Path) -> int:
    """Copy the latest local symbol names into persisted scan result rows."""
    return int(update_scan_result_names(load_symbol_names(root)))


def _apply_symbol_name(root: str, item: Dict[str, Any]) -> Dict[str, Any]:
    resolved = resolve_display_name(root, str(item.get("kind") or ""), str(item.get("code") or ""), item.get("name"))
    if resolved and resolved != item.get("name"):
        return {**item, "name": resolved}
    return item


def scan_results_service(
    scan_id: str,
    q: Optional[str] = None,
    kind: Optional[str] = None,
    category: Optional[str] = None,
    action: Optional[str] = None,
    pattern_types: Optional[str] = None,
    timeframes: Optional[str] = None,
    watch_label_kinds: Optional[str] = None,
    min_formation_days: Optional[int] = None,
    min_bottom_formation_days: Optional[int] = None,
    min_annualized_slope: Optional[float] = None,
    max_bottom_position_ratio: Optional[float] = None,
    min_prepattern_drawdown: Optional[float] = None,
    min_bottom_touch_count: Optional[int] = None,
    max_touch_gap_ratio: Optional[float] = None,
    max_spring_position_ratio: Optional[float] = None,
    min_spring_touch_count: Optional[int] = None,
    min_spring_formation_days: Optional[int] = None,
    min_volume_ratio: Optional[float] = None,
    max_correction_ratio: Optional[float] = None,
    max_correction_ratio_exclusive: bool = False,
    max_channel_width_ratio: Optional[float] = None,
    min_pole_gain_pct: Optional[float] = None,
    min_pole_er: Optional[float] = None,
    prior_high_cleared: Optional[bool] = None,
    page: int = 1,
    sort: str = "rank",
    order: str = "asc",
) -> Dict[str, Any]:
    if page < 1:
        raise HTTPException(400, "page must be a positive integer")
    if kind and kind not in ("stock", "etf"):
        raise HTTPException(400, "kind must be stock or etf")
    if get_scan_run(scan_id) is None:
        raise HTTPException(404, "scan not found")
    patterns = [value for value in (pattern_types or "").split(",") if value]
    periods = [value for value in (timeframes or "").split(",") if value]
    if any(value not in ("1d", "1w") for value in periods):
        raise HTTPException(400, "timeframes may contain only 1d and 1w")
    labels = [value for value in (watch_label_kinds or "").split(",") if value]
    quality_filters: Dict[str, Any] = {
        "min_formation_days": min_formation_days,
        "min_bottom_formation_days": min_bottom_formation_days,
        "min_annualized_slope": min_annualized_slope,
        "max_bottom_position_ratio": max_bottom_position_ratio,
        "min_prepattern_drawdown": min_prepattern_drawdown,
        "min_bottom_touch_count": min_bottom_touch_count,
        "max_touch_gap_ratio": max_touch_gap_ratio,
        "max_spring_position_ratio": max_spring_position_ratio,
        "min_spring_touch_count": min_spring_touch_count,
        "min_spring_formation_days": min_spring_formation_days,
        "min_volume_ratio": min_volume_ratio,
        "max_correction_ratio": max_correction_ratio,
        "max_correction_ratio_exclusive": bool(max_correction_ratio_exclusive),
        "max_channel_width_ratio": max_channel_width_ratio,
        "min_pole_gain_pct": min_pole_gain_pct,
        "min_pole_er": min_pole_er,
        "prior_high_cleared": prior_high_cleared,
    }
    try:
        items, total = query_scan_results(
            scan_id,
            search=q,
            kind=kind,
            category=category,
            action=action,
            pattern_types=patterns,
            timeframes=periods,
            watch_label_kinds=labels,
            quality_filters=quality_filters,
            sort_by=sort,
            sort_order=order,
            limit=50,
            offset=(page - 1) * 50,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    root = str(get_runtime().root)
    return {
        "items": [
            _apply_symbol_name(root, _strip_legacy_pattern_fields(item)) for item in items
        ],
        "total": total,
        "page": page,
        "page_size": 50,
        "detail_notice": "以下是任务运行时保存的结果；打开标的详情会加载最新行情。",
    }
