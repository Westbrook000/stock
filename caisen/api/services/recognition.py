"""Recognition configuration, market-data loading, windowing, and pattern selection helpers."""
# pyright: reportUnusedFunction=false, reportUnknownVariableType=false, reportPrivateUsage=false, reportMissingTypeStubs=false

from __future__ import annotations

import re
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, cast

import numpy as _np
import pandas as _pd
from fastapi import HTTPException

from caisen import RULE_VERSION as APP_RULE_VERSION  # pyright: ignore[reportUnknownVariableType]
from caisen.backtest import (  # pyright: ignore[reportUnknownVariableType]
    STRATEGY_VERSION as _RAW_FIXED_STRATEGY_VERSION,
    TARGET_METHOD as _RAW_FIXED_TARGET_METHOD,
    _signal_pattern_payloads as _raw_signal_pattern_payloads,
)
from caisen.market_data import (  # pyright: ignore[reportUnknownVariableType]
    TICK_RULE_VERSION as _RAW_TICK_RULE_VERSION,
    InstrumentFile,
)
from caisen.migration import (  # pyright: ignore[reportUnknownVariableType]
    SUPPORTED_NEW_PATH_TYPES as _RAW_SUPPORTED_NEW_PATH_TYPES,
)
from caisen.pattern_engine.session import (  # pyright: ignore[reportUnknownVariableType]
    ENGINE_VERSION as _RAW_DAILY_ENGINE_VERSION,
    SOURCE_RULE_VERSION as DAILY_SOURCE_RULE_VERSION,
)
from caisen.pattern_engine.structure_boundary import (  # pyright: ignore[reportUnknownVariableType]
    JOINT_LIFECYCLE_SCHEMA_VERSION as _RAW_JOINT_LIFECYCLE_SCHEMA_VERSION,
)
from caisen.plans import (  # pyright: ignore[reportUnknownVariableType]
    BUY_CANDIDATE_PATTERN_TYPES as _RAW_BUY_CANDIDATE_PATTERN_TYPES,
)
from caisen.research_config import (  # pyright: ignore[reportUnknownVariableType]
    MARKET_RECOGNITION_EXPERIMENT as _RAW_MARKET_RECOGNITION_EXPERIMENT,
    PRODUCTION_SCAN_PATTERN_TYPES as _RAW_PRODUCTION_SCAN_PATTERN_TYPES,
)

from ..runtime import get_runtime

np: Any = _np
pd: Any = _pd

DAILY_ENGINE_VERSION: str = cast(str, _RAW_DAILY_ENGINE_VERSION)
TICK_RULE_VERSION: str = cast(str, _RAW_TICK_RULE_VERSION)
FIXED_STRATEGY_VERSION: str = cast(str, _RAW_FIXED_STRATEGY_VERSION)
FIXED_TARGET_METHOD: str = cast(str, _RAW_FIXED_TARGET_METHOD)
JOINT_LIFECYCLE_SCHEMA_VERSION: str = cast(str, _RAW_JOINT_LIFECYCLE_SCHEMA_VERSION)
SUPPORTED_NEW_PATH_TYPES: Tuple[str, ...] = tuple(cast(Iterable[str], _RAW_SUPPORTED_NEW_PATH_TYPES))
BUY_CANDIDATE_PATTERN_TYPES: Tuple[str, ...] = tuple(cast(Iterable[str], _RAW_BUY_CANDIDATE_PATTERN_TYPES))
MARKET_RECOGNITION_EXPERIMENT: str = cast(str, _RAW_MARKET_RECOGNITION_EXPERIMENT)
PRODUCTION_SCAN_PATTERN_TYPES: Tuple[str, ...] = tuple(cast(Iterable[str], _RAW_PRODUCTION_SCAN_PATTERN_TYPES))
signal_pattern_payloads = cast(Any, _raw_signal_pattern_payloads)

LIFECYCLE_SCHEMA_VERSION: str = JOINT_LIFECYCLE_SCHEMA_VERSION
DISPLAY_DERIVATION_VERSION: str = "scan_decision_v4_watch_2atr"
DEFAULT_MARKET_RECOGNITION_EXPERIMENT: str = MARKET_RECOGNITION_EXPERIMENT
MARKET_SCAN_PATTERN_TYPES: Tuple[str, ...] = tuple(
    shape for shape in PRODUCTION_SCAN_PATTERN_TYPES if shape != "triangle_top"
)
_STANDALONE_NEW_PATH_TYPES: frozenset[str] = frozenset({"bull_flag", "support_spring", "triangle_top"})


def _resolve_recognition_config(experiment: Optional[str] = None) -> Any:
    """Use the market recognition profile for scans and instrument detail."""
    if experiment is not None and not isinstance(experiment, str):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError("experiment must be a string")
    runtime = get_runtime()
    if runtime.resolve_recognition_config is not None:
        return runtime.resolve_recognition_config(experiment)
    return runtime.resolve_named_experiment((experiment or "").strip() or DEFAULT_MARKET_RECOGNITION_EXPERIMENT)


def _scan_version_metadata(experiment: Optional[str] = None) -> Dict[str, Any]:
    """Version tags for new scans; RULE_VERSION remains the legacy app label."""
    runtime = get_runtime()
    if runtime.scan_version_metadata is not None:
        return runtime.scan_version_metadata(experiment)
    cfg = _resolve_recognition_config(experiment)
    return {
        "application_rule_version": APP_RULE_VERSION,
        "source_identity": dict(runtime.loaded_source_identity),
        "engine_version": DAILY_ENGINE_VERSION,
        "source_rule_version": DAILY_SOURCE_RULE_VERSION,
        "lifecycle_schema_version": LIFECYCLE_SCHEMA_VERSION,
        "tick_rule_version": TICK_RULE_VERSION,
        "strategy_version": FIXED_STRATEGY_VERSION,
        "target_method": FIXED_TARGET_METHOD,
        "display_derivation_version": DISPLAY_DERIVATION_VERSION,
        "recognition_experiment": cfg.experiment_id if cfg is not None else "baseline",
        "recognition_config": list(cfg.cache_key()) if cfg is not None else None,
        "scan_storage_version": 2,
    }


def _same_day_signal_ids(recognition: Optional[Dict[str, Any]], observed_date: Optional[str]) -> List[str]:
    """Every pattern snapshot emitted by signals on the observed date."""
    signals = cast(List[Dict[str, Any]], (recognition or {}).get("signals", []))
    ids: set[str] = set()
    for signal in signals:
        if str(signal.get("signal_date", "")) != str(observed_date or ""):
            continue
        signal_ids: set[str] = set()
        raw_ids = signal.get("pattern_ids")
        if isinstance(raw_ids, list):
            signal_ids.update(str(value) for value in cast(List[Any], raw_ids) if value)
        for key in ("patterns", "pattern"):
            raw = signal.get(key)
            entries = cast(List[Any], raw) if isinstance(raw, list) else [raw]
            for entry in entries:
                if isinstance(entry, dict):
                    pattern_id = cast(Dict[str, Any], entry).get("pattern_id")
                    if pattern_id:
                        signal_ids.add(str(pattern_id))
        if not signal_ids:
            signal_ids.update(
                pattern_id for pattern_id, _ in signal_pattern_payloads(signal) if pattern_id)
        ids.update(signal_ids)
    return sorted(ids)


def _compact_strategy_event(signal: Dict[str, Any], timeframe: str) -> Dict[str, Any]:
    """Keep event identity in scan rows without duplicating full pattern evidence."""
    primary = next((pattern_id for pattern_id, _ in signal_pattern_payloads(signal)), None)
    raw_ids = cast(List[Any], signal.get("pattern_ids", []))
    return {
        "timeframe": timeframe,
        "signal_date": signal.get("signal_date"),
        "entry_date": signal.get("entry_date"),
        "primary_pattern_id": primary,
        "pattern_ids": [str(value) for value in raw_ids if value],
    }


def _gate_detail_plan_to_primary_signal(
    plan: Dict[str, Any],
    pattern: Any,
    timeframe: str,
    latest_daily_date: Optional[str],
    allowed_pattern_ids_by_tf: Mapping[str, Sequence[str]],
) -> Dict[str, Any]:
    if (
        timeframe == "1d"
        and getattr(pattern, "pattern_type", None) in BUY_CANDIDATE_PATTERN_TYPES
        and getattr(pattern, "confirmation_date", None) == latest_daily_date
        and getattr(pattern, "pattern_id", None) not in allowed_pattern_ids_by_tf.get("1d", [])
    ):
        plan["decision"] = "WAIT"
        existing_reasons = cast(List[str], plan.get("reason_codes") or [])
        plan["reason_codes"] = list(dict.fromkeys(existing_reasons + ["not_backtest_primary_event"]))
    return plan


def _bars(code: str, kind: str, timeframe: str) -> Any:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,16}", str(code)):
        raise HTTPException(400, "invalid instrument code")
    runtime = get_runtime()
    root = str(runtime.root)
    folder = "stocks" if kind == "stock" else "etfs"
    path = Path(root) / "data" / folder / f"{code}.csv"
    if not path.is_file():
        raise HTTPException(404, "本地历史文件不存在")
    result = runtime.load_daily_bars(InstrumentFile(code, kind, str(path)), root=root)
    if timeframe == "1w":
        weekly = runtime.aggregate_weekly(result, calendar=runtime.default_china_calendar())
        return weekly.bars
    return result.bars


def _market_data(code: str, kind: str) -> Any:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,16}", str(code)) or kind not in ("stock", "etf"):
        raise HTTPException(400, "invalid instrument code or kind")
    runtime = get_runtime()
    if runtime.market_data is not None:
        return runtime.market_data(code, kind)
    root = str(runtime.root)
    folder = "stocks" if kind == "stock" else "etfs"
    path = Path(root) / "data" / folder / f"{code}.csv"
    if not path.is_file():
        raise HTTPException(404, "本地历史文件不存在")
    return runtime.load_daily_bars(InstrumentFile(code, kind, str(path)), root=root)


def _quality_status(bars: Optional[Any]) -> str:
    if bars is None or bars.empty:
        return "insufficient"
    quality = cast(Dict[str, Any], bars.attrs.get("quality", {}))
    verified = bool(
        quality.get("volume_unit_verified")
        and quality.get("corporate_actions_verified")
        and quality.get("trading_rules_verified")
    )
    return "usable" if verified else "usable_with_warnings"


def _mini_bars(bars: Optional[Any], size: int = 24) -> List[Dict[str, float]]:
    if bars is None or bars.empty:
        return []
    return [
        {
            "open": float(getattr(row, "open")),
            "high": float(getattr(row, "high")),
            "low": float(getattr(row, "low")),
            "close": float(getattr(row, "close")),
        }
        for row in bars.tail(size).itertuples()
    ]


def _main_bottom_chart_offset(bars: Optional[Any], timeframe: str) -> int:
    if bars is None or bars.empty:
        return 0
    years = 10 if timeframe == "1w" else 5
    dates = pd.to_datetime(bars["date"])
    cutoff = dates.max() - pd.DateOffset(years=years)
    eligible = [index for index, value in enumerate(dates) if value >= cutoff]
    return eligible[0] if eligible else 0


def _pattern_evidence(pattern: Any) -> List[Dict[str, Any]]:
    if isinstance(pattern, dict):
        raw = cast(Dict[str, Any], pattern).get("evidence", [])
    else:
        raw = getattr(pattern, "evidence", [])
    return cast(List[Dict[str, Any]], raw)


def _is_main_bottom(pattern: Any) -> bool:
    pattern_type = (cast(Dict[str, Any], pattern).get("pattern_type")
                    if isinstance(pattern, dict)
                    else getattr(pattern, "pattern_type", None))
    if pattern_type not in {"pure_neckline_bottom", "triangle_bottom"}:
        return False
    evidence = _pattern_evidence(pattern)
    return any(
        item.get("code") == "main_structure"
        and isinstance(item.get("value"), dict)
        and cast(Dict[str, Any], item["value"]).get("role") == "main"
        for item in evidence
    )


def _decision_patterns_by_timeframe(patterns_by_timeframe: Dict[str, List[Any]]) -> Dict[str, List[Any]]:
    """Use every active causal pattern, including co-confirmed main structures."""
    terminal = {"expired", "invalidated", "target_reached", "followthrough_confirmed"}
    selected: Dict[str, List[Any]] = {}
    for timeframe, patterns in patterns_by_timeframe.items():
        selected[timeframe] = [
            pattern
            for pattern in patterns
            if getattr(pattern, "pattern_type", None) in SUPPORTED_NEW_PATH_TYPES
            and (
                getattr(pattern, "pattern_type", None) in _STANDALONE_NEW_PATH_TYPES
                or _is_main_bottom(pattern)
            )
            and getattr(pattern, "state", None) not in terminal
        ]
    return selected


def _supported_main_patterns(patterns: Sequence[Any]) -> List[Any]:
    return [
        pattern
        for pattern in patterns
        if getattr(pattern, "pattern_type", None) in SUPPORTED_NEW_PATH_TYPES
        and (_is_main_bottom(pattern) or getattr(pattern, "pattern_type", None) in _STANDALONE_NEW_PATH_TYPES)
    ]


def _main_bottom_windows(
    daily_bars: Optional[Any],
    weekly_bars: Optional[Any],
) -> Tuple[Any, Any]:
    """Limit main-bottom structure search to five daily or ten weekly years."""

    def trailing(frame: Optional[Any], years: int) -> Any:
        if frame is None or frame.empty:
            return frame.copy() if frame is not None else pd.DataFrame()
        dates = pd.to_datetime(frame["date"])
        cutoff = dates.max() - pd.DateOffset(years=years)
        return frame.loc[dates >= cutoff].copy()

    return trailing(daily_bars, 5), trailing(weekly_bars, 10)


def _recognition_window(bars: Any, timeframe: str) -> Any:
    """Send only the current structure window to the session, with causal price summaries."""
    if bars.empty:
        return bars
    dates = pd.DatetimeIndex(pd.to_datetime(bars["date"]))
    cutoff = dates[-1] - pd.DateOffset(years=5 if timeframe == "1d" else 10)
    first = int(dates.searchsorted(cutoff))
    frame = bars.iloc[first:].copy()
    frame.attrs["chart_offset"] = first
    frame.attrs["online_history_scope"] = {
        "from": dates[first].date().isoformat(),
        "to": dates[-1].date().isoformat(),
        "bars": len(frame),
    }
    if first:
        prior = bars.iloc[:first]
        # A suffix maximum lets each early structure use its own two-year lookback.
        highs = pd.to_numeric(prior["high"], errors="coerce").fillna(float("-inf")).to_numpy(dtype=float)
        suffix = np.maximum.accumulate(highs[::-1])[::-1]
        years_before = dates[first:] - pd.DateOffset(years=2)
        starts = dates[:first].searchsorted(years_before)
        frame.attrs["prior_price_context"] = {
            "low": float(prior["low"].min()),
            "high": float(prior["high"].max()),
            "two_year_high": {
                day.date().isoformat(): float(suffix[i])
                for day, i in zip(dates[first:], starts)
                if i < first and np.isfinite(suffix[i])
            },
        }
    return frame


def _slice_scan_window(result: Any, params: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
    """Apply the requested date window before pattern detection and weekly aggregation."""
    bars: Any = result.bars.copy()
    if bars.empty:
        return result, {
            "requested_from": params.get("date_from"),
            "requested_to": params.get("date_to"),
            "from": None,
            "to": None,
            "latest_available": None,
            "historical": False,
        }
    bars["date"] = pd.to_datetime(bars["date"])
    latest = pd.Timestamp(bars["date"].max()).date().isoformat()
    date_from = params.get("date_from")
    date_to = params.get("date_to")
    if date_from:
        bars = bars.loc[bars["date"].dt.date >= date.fromisoformat(str(date_from))].copy()
    if date_to:
        bars = bars.loc[bars["date"].dt.date <= date.fromisoformat(str(date_to))].copy()
    bars.attrs.update(result.bars.attrs)
    start = str(bars["date"].min().date()) if not bars.empty else None
    end = str(bars["date"].max().date()) if not bars.empty else None
    window: Dict[str, Any] = {
        "requested_from": date_from,
        "requested_to": date_to,
        "from": start,
        "to": end,
        "latest_available": latest,
        "historical": bool(end and end < latest),
    }
    sliced = replace(result, bars=bars, first_date=start, last_date=end)
    return sliced, window


def _history_through(result: Any, cutoff: Optional[str]) -> Any:
    """Keep all historical context through the observation date, excluding future bars."""
    bars: Any = result.bars.copy()
    if cutoff:
        bars["date"] = pd.to_datetime(bars["date"])
        bars = bars.loc[bars["date"].dt.date <= date.fromisoformat(cutoff)].copy()
    bars.attrs.update(result.bars.attrs)
    return replace(result, bars=bars)
