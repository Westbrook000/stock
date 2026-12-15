"""Single-instrument analysis service."""
# pyright: reportPrivateUsage=false

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, cast

from fastapi import HTTPException, Request

from ._legacy import (
    BOOK_PATTERNS,
    BUY_CANDIDATE_PATTERN_TYPES,
    FIXED_STRATEGY_VERSION,
    FIXED_TARGET_METHOD,
    aggregate_weekly,
    build_trade_plan,
    current_pattern_snapshot,
    default_china_calendar,
    migration_status,
    pd,
    pattern_display_label,
    recognition_experiment,
    recognize_daily_history,
    recognize_weekly_history,
    synthesize_decision,
)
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
from .state import api_facade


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

    facade = api_facade()
    resolve_cfg_fn = cast(
        Callable[[Optional[str]], Any],
        getattr(facade, "_resolve_recognition_config", _resolve_recognition_config),
    )
    try:
        recognition_cfg = resolve_cfg_fn(experiment)
    except ValueError as exc:
        raise HTTPException(400, str(exc))

    market_data_fn = cast(Callable[[str, str], Any], getattr(facade, "_market_data", _market_data))
    agg_fn = cast(Callable[..., Any], getattr(facade, "aggregate_weekly", aggregate_weekly))
    rec_daily_fn = cast(
        Callable[..., Dict[str, Any]],
        getattr(facade, "recognize_daily_history", recognize_daily_history),
    )
    rec_weekly_fn = cast(
        Callable[..., Dict[str, Any]],
        getattr(facade, "recognize_weekly_history", recognize_weekly_history),
    )
    snapshot_fn = cast(
        Callable[[List[Any]], List[Any]],
        getattr(facade, "current_pattern_snapshot", current_pattern_snapshot),
    )
    synth_fn = cast(
        Callable[..., Dict[str, Any]],
        getattr(facade, "synthesize_decision", synthesize_decision),
    )

    daily_result = market_data_fn(code, kind)
    daily: Any = daily_result.bars
    weekly_result = agg_fn(daily_result, calendar=default_china_calendar())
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
    with recognition_experiment(recognition_cfg):
        for tf, frame in pattern_bars_by_tf.items():
            if tf == "1d" and not daily.empty:
                recognition_by_tf[tf] = rec_daily_fn(frame, code, kind, tick_size=tick_size)
                main_patterns_by_tf[tf] = cast(List[Any], recognition_by_tf[tf]["patterns"])
            elif tf == "1w" and not weekly.empty:
                recognition_by_tf[tf] = rec_weekly_fn(frame, code, kind, tick_size=tick_size)
                main_patterns_by_tf[tf] = cast(List[Any], recognition_by_tf[tf]["patterns"])
            else:
                main_patterns_by_tf[tf] = []
                recognition_by_tf[tf] = {"patterns": [], "signals": []}

    patterns_by_tf: Dict[str, List[Any]] = {
        tf: snapshot_fn(_supported_main_patterns(main_patterns_by_tf[tf]))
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
    results: List[Dict[str, Any]] = []
    for pattern in patterns:
        payload = cast(Dict[str, Any], pattern.to_dict())
        payload["chart_offset"] = chart_offsets.get(pattern.pattern_id, 0)
        payload["display_label"] = pattern_display_label(pattern)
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
    directions = {p.direction for p in decision_patterns_by_tf[timeframe] if p.state == "confirmed"}
    other_directions = {p.direction for p in other_patterns if p.state == "confirmed"}
    decision = synth_fn(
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
    decision["patterns"] = [
        {
            **cast(Dict[str, Any], pattern.to_dict()),
            "display_label": pattern_display_label(pattern),
            "chart_offset": chart_offsets.get(pattern.pattern_id, 0),
        }
        for tf in ("1d", "1w")
        for pattern in patterns_by_tf.get(tf, [])
    ]
    return {
        "code": code,
        "kind": kind,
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
