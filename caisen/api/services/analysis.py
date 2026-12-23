"""Single-instrument analysis service."""
# pyright: reportPrivateUsage=false, reportUnknownVariableType=false, reportMissingTypeStubs=false

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple, cast

import pandas as _pd
from fastapi import HTTPException, Request

from caisen.backtest import (  # pyright: ignore[reportUnknownVariableType]
    STRATEGY_VERSION as _RAW_FIXED_STRATEGY_VERSION,
    TARGET_METHOD as _RAW_FIXED_TARGET_METHOD,
)
from caisen.decision import (  # pyright: ignore[reportUnknownVariableType]
    _label as _raw_pattern_display_label,
)
from caisen.migration import migration_status as _raw_migration_status  # pyright: ignore[reportUnknownVariableType]
from caisen.pattern_engine.patterns import BOOK_PATTERNS as _RAW_BOOK_PATTERNS  # pyright: ignore[reportUnknownVariableType]
from caisen.plans import (  # pyright: ignore[reportUnknownVariableType]
    BUY_CANDIDATE_PATTERN_TYPES as _RAW_BUY_CANDIDATE_PATTERN_TYPES,
    build_trade_plan as _raw_build_trade_plan,
)

from caisen.market_data.names import resolve_display_name

from ..runtime import get_runtime
from .recognition import (
    DISPLAY_DERIVATION_VERSION,
    _compact_strategy_event,
    _decision_patterns_by_timeframe,
    _gate_detail_plan_to_primary_signal,
    _market_data,
    _recognition_window,
    _resolve_recognition_config,
    _same_day_signal_ids,
    _supported_main_patterns,
)

pd: Any = _pd
FIXED_STRATEGY_VERSION: str = cast(str, _RAW_FIXED_STRATEGY_VERSION)
FIXED_TARGET_METHOD: str = cast(str, _RAW_FIXED_TARGET_METHOD)
BOOK_PATTERNS: Dict[str, Any] = cast(Dict[str, Any], _RAW_BOOK_PATTERNS)
BUY_CANDIDATE_PATTERN_TYPES: Tuple[str, ...] = tuple(cast(Iterable[str], _RAW_BUY_CANDIDATE_PATTERN_TYPES))
pattern_display_label = cast(Any, _raw_pattern_display_label)
build_trade_plan = cast(Any, _raw_build_trade_plan)
migration_status = cast(Any, _raw_migration_status)


def _record(value: Any) -> Dict[str, Any]:
    return cast(Dict[str, Any], value) if isinstance(value, dict) else {}


def _evidence_record(evidence: List[Any], code: str) -> Dict[str, Any]:
    for item in evidence:
        record = _record(item)
        if record.get("code") == code:
            return _record(record.get("value"))
    return {}


def _date_text(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and value else None


def _formation_span_fields(
    payload: Dict[str, Any], bar_dates: List[str]
) -> Dict[str, Any]:
    """Resolve canonical Formation Span dates and inclusive bar count."""
    pattern_type = str(payload.get("pattern_type") or "")
    evidence = cast(List[Any], payload.get("evidence") or [])
    key_points = _record(payload.get("key_points"))
    start: Optional[str] = None
    end: Optional[str] = None

    if pattern_type == "bull_flag":
        geometry = _evidence_record(evidence, "flag_geometry")
        lifecycle = _evidence_record(evidence, "flag_lifecycle")
        start = _date_text(geometry.get("pole_lo0_date")) or _date_text(payload.get("formed_at"))
        end = (
            _date_text(geometry.get("known_at"))
            or _date_text(lifecycle.get("known_at"))
            or _date_text(key_points.get("latest_anchor_date"))
        )
    elif pattern_type == "support_spring":
        floor = _evidence_record(evidence, "support_floor")
        touches = floor.get("touches")
        first_touch: Dict[str, Any] = {}
        if isinstance(touches, list):
            for item in cast(List[Any], touches):
                if isinstance(item, dict):
                    first_touch = cast(Dict[str, Any], item)
                    break
        start = (
            _date_text(first_touch.get("date"))
            or _date_text(key_points.get("first_trough_date"))
            or _date_text(payload.get("formed_at"))
        )
        spring = _evidence_record(evidence, "spring_reclaim") or _evidence_record(
            evidence, "spring_breakdown"
        )
        end = _date_text(spring.get("breakdown_start_date"))
    elif pattern_type in ("pure_neckline_bottom", "triangle_bottom"):
        main = _evidence_record(evidence, "main_structure")
        selection = _evidence_record(evidence, "neckline_selection")
        coverage = _record(selection.get("coverage"))
        start = (
            _date_text(main.get("first_trough_date"))
            or _date_text(selection.get("effective_start_date"))
            or _date_text(key_points.get("first_trough_date"))
            or _date_text(payload.get("formed_at"))
        )
        end = (
            _date_text(main.get("frozen_at"))
            or _date_text(selection.get("line_frozen_at"))
            or _date_text(selection.get("freeze_date"))
            or _date_text(coverage.get("end_date"))
        )

    positions = {date_text: index for index, date_text in enumerate(bar_dates)}
    formation_bars: Optional[int] = None
    if start is not None and end is not None:
        start_index = positions.get(start)
        end_index = positions.get(end)
        if start_index is not None and end_index is not None and end_index >= start_index:
            formation_bars = end_index - start_index + 1
    return {
        "formation_start": start,
        "formation_end": end,
        "formation_bars": formation_bars,
    }


def analyze_instrument_service(
    code: str,
    kind: str = "stock",
    timeframe: str = "1d",
    experiment: Optional[str] = None,
    request: Optional[Request] = None,
) -> Dict[str, Any]:
    if request is not None and any(key in request.query_params for key in ("asof", "as_of")):
        raise HTTPException(422, "历史截止日期分析已移除，请查看当前分析中的历史形态")
    if kind not in ("stock", "etf") or timeframe not in ("1d", "1w"):
        raise HTTPException(400, "kind must be stock/etf and timeframe must be 1d/1w")

    runtime = get_runtime()
    if runtime.analyze_instrument is not None:
        result = dict(
            runtime.analyze_instrument(
                code=code,
                kind=kind,
                timeframe=timeframe,
                experiment=experiment,
                request=request,
            )
        )
        result["name"] = resolve_display_name(
            runtime.root,
            kind,
            code,
            result.get("name"),
        )
        return result
    try:
        recognition_cfg = _resolve_recognition_config(experiment)
    except ValueError as exc:
        raise HTTPException(400, str(exc))

    daily_result = _market_data(code, kind)
    daily: Any = daily_result.bars
    weekly_result = runtime.aggregate_weekly(daily_result, calendar=runtime.default_china_calendar())
    weekly: Any = weekly_result.bars
    bars_by_tf: Dict[str, Any] = {"1d": daily, "1w": weekly}
    pattern_bars_by_tf: Dict[str, Any] = {
        tf: _recognition_window(bars, tf) for tf, bars in bars_by_tf.items()
    }
    quality_by_tf: Dict[str, str] = {
        "1d": str(daily_result.quality_status),
        "1w": str(weekly_result.quality_status),
    }
    warnings_by_tf: Dict[str, List[Any]] = {
        "1d": list(daily_result.warnings),
        "1w": list(weekly_result.warnings),
    }
    price_by_tf: Dict[str, float] = {
        tf: float(frame["close"].iloc[-1])
        for tf, frame in bars_by_tf.items()
        if not frame.empty
    }
    main_patterns_by_tf: Dict[str, List[Any]] = {}
    recognition_by_tf: Dict[str, Dict[str, Any]] = {}
    tick_size = daily.attrs.get("quality", {}).get("tick_size", 0.001 if kind == "etf" else 0.01)
    with runtime.recognition_experiment(recognition_cfg):
        for tf, frame in pattern_bars_by_tf.items():
            if tf == "1d" and not daily.empty:
                recognition_by_tf[tf] = runtime.recognize_daily_history(frame, code, kind, tick_size=tick_size)
                main_patterns_by_tf[tf] = cast(List[Any], recognition_by_tf[tf]["patterns"])
            elif tf == "1w" and not weekly.empty:
                recognition_by_tf[tf] = runtime.recognize_weekly_history(frame, code, kind, tick_size=tick_size)
                main_patterns_by_tf[tf] = cast(List[Any], recognition_by_tf[tf]["patterns"])
            else:
                main_patterns_by_tf[tf] = []
                recognition_by_tf[tf] = {"patterns": [], "signals": []}

    patterns_by_tf: Dict[str, List[Any]] = {
        tf: runtime.current_pattern_snapshot(_supported_main_patterns(main_patterns_by_tf[tf]))
        for tf in main_patterns_by_tf
    }
    decision_patterns_by_tf = _decision_patterns_by_timeframe(patterns_by_tf)
    allowed_pattern_ids_by_tf: Dict[str, List[str]] = {
        tf: _same_day_signal_ids(
            recognition_by_tf.get(tf),
            str(pd.Timestamp(bars_by_tf[tf]["date"].iloc[-1]).date())
            if not bars_by_tf[tf].empty
            else None,
        )
        for tf in bars_by_tf
    }
    latest_daily_date = str(daily["date"].iloc[-1].date()) if not daily.empty else None
    chart_offsets: Dict[str, int] = {
        str(pattern.pattern_id): int(pattern_bars_by_tf[tf].attrs.get("chart_offset", 0))
        for tf, patterns in patterns_by_tf.items()
        for pattern in patterns
    }
    patterns = patterns_by_tf[timeframe]
    bars = bars_by_tf[timeframe]
    bar_dates_by_tf: Dict[str, List[str]] = {
        tf: [str(pd.Timestamp(value).date()) for value in frame["date"]]
        for tf, frame in bars_by_tf.items()
    }
    results: List[Dict[str, Any]] = []
    for pattern in patterns:
        payload = cast(Dict[str, Any], pattern.to_dict())
        payload["chart_offset"] = chart_offsets.get(pattern.pattern_id, 0)
        payload["display_label"] = pattern_display_label(pattern)
        payload.update(_formation_span_fields(payload, bar_dates_by_tf.get(timeframe, [])))
        if (
            pattern.pattern_type in BUY_CANDIDATE_PATTERN_TYPES
            and pattern.direction == "bullish"
            and pattern.state == "confirmed"
            and "ambiguous_structure" not in pattern.flags
        ):
            trade_plan = build_trade_plan(
                pattern,
                float(bars["close"].iloc[-1]),
                bars=bars,
                tick_size=bars.attrs.get("quality", {}).get(
                    "tick_size", 0.001 if kind == "etf" else 0.01
                ),
                lot_size=bars.attrs.get("quality", {}).get("lot_size", 100),
            )
            payload["trade_plan"] = _gate_detail_plan_to_primary_signal(
                trade_plan,
                pattern,
                timeframe,
                latest_daily_date,
                allowed_pattern_ids_by_tf,
            )
        results.append(payload)

    chart_is_preview = False
    chart_frame = bars
    if timeframe == "1w" and bars.empty and not weekly_result.provisional_bars.empty:
        chart_frame = weekly_result.provisional_bars
        chart_is_preview = True
    chart_offset = (
        max(0, len(bars) - len(pattern_bars_by_tf[timeframe])) if not chart_is_preview else 0
    )
    chart_bars = [
        {
            "date": str(getattr(row, "date").date()),
            "open": float(getattr(row, "open")),
            "high": float(getattr(row, "high")),
            "low": float(getattr(row, "low")),
            "close": float(getattr(row, "close")),
            "volume": float(getattr(row, "volume")),
        }
        for row in chart_frame.itertuples()
    ]
    other_tf = "1w" if timeframe == "1d" else "1d"
    other_patterns = decision_patterns_by_tf[other_tf]
    symbol_bar_name = str(daily["name"].iloc[-1]) if "name" in daily and len(daily) else None
    symbol_name = resolve_display_name(runtime.root, kind, code, symbol_bar_name)
    directions = {p.direction for p in decision_patterns_by_tf[timeframe] if p.state == "confirmed"}
    other_directions = {p.direction for p in other_patterns if p.state == "confirmed"}
    decision = runtime.synthesize_decision(
        code,
        kind,
        decision_patterns_by_tf,
        price_by_tf,
        quality_by_tf,
        bars_by_timeframe=pattern_bars_by_tf,
        warnings_by_timeframe=warnings_by_tf,
        allowed_pattern_ids_by_timeframe=allowed_pattern_ids_by_tf,
        watch_by_timeframe={
            tf: recognition.get("latest_bar") for tf, recognition in recognition_by_tf.items()
        },
        watch_patterns_by_timeframe=patterns_by_tf,
    )
    decision_patterns: List[Dict[str, Any]] = []
    for tf in ("1d", "1w"):
        for pattern in patterns_by_tf.get(tf, []):
            item = {
                **cast(Dict[str, Any], pattern.to_dict()),
                "display_label": pattern_display_label(pattern),
                "chart_offset": chart_offsets.get(pattern.pattern_id, 0),
            }
            item.update(_formation_span_fields(item, bar_dates_by_tf.get(tf, [])))
            decision_patterns.append(item)
    decision["patterns"] = decision_patterns
    return {
        "code": code,
        "kind": kind,
        "name": symbol_name,
        "timeframe": timeframe,
        "latest_date": latest_daily_date,
        "_bars": chart_bars,
        "_chart_offset": chart_offset,
        "chart_is_preview": chart_is_preview,
        "bar_count": len(bars),
        "data_provenance": daily.attrs.get("provenance", {}),
        "strategy_version": FIXED_STRATEGY_VERSION,
        "target_method": FIXED_TARGET_METHOD,
        "display_derivation_version": DISPLAY_DERIVATION_VERSION,
        "recognition_experiment": (
            recognition_cfg.experiment_id if recognition_cfg is not None else "baseline"
        ),
        "strategy_events": [
            _compact_strategy_event(event, "1d")
            for event in cast(List[Dict[str, Any]], recognition_by_tf.get("1d", {}).get("signals", []))
            if str(event.get("signal_date")) == latest_daily_date
        ],
        "data_quality": bars.attrs.get("quality", {}),
        "patterns": results,
        "decision": decision,
        "pattern_migration": migration_status(),
        "book_pattern_catalog": BOOK_PATTERNS,
        "timeframe_comparison": {
            "requested": timeframe,
            "other_timeframe": other_tf,
            "other_confirmed_patterns": [
                {
                    "pattern_type": p.pattern_type,
                    "state": p.state,
                    "direction": p.direction,
                    "confirmed_at": p.confirmed_at,
                }
                for p in other_patterns
                if p.state == "confirmed"
            ],
            "conflict": bool(
                directions and other_directions and directions.isdisjoint(other_directions)
            ),
        },
    }
