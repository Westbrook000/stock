"""Fixed-risk daily backtest orchestration and research experiment runners."""
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any, Callable, Mapping, Sequence

import pandas as pd

from ..market_data import default_china_calendar
from ..migration import migration_status
from ..pattern_engine.contracts import resolve_legacy_hook
from ..pattern_engine.patterns import PATTERN_LABELS
from .adapter import (
    LOT_SIZE,
    MAIN_BOTTOM_TYPES,
    PATTERN_TYPES,
    TARGET_METHOD,
    ExecutionAdapter,
    ExecutionResult,
    iso_date,
    simulate_flag_reentry,
    simulate_independent_trades,
)
from .backtrader_adapter import BacktraderExecutionAdapter
from .metrics import STARTING_CASH, STOP_FRACTION, calculate_metrics

STRATEGY_VERSION_V1 = "pattern_fixed_8_20_v1"
STRATEGY_VERSION_V2 = "pattern_fixed_8_20_main_parent_v2"
STRATEGY_VERSION = "daily_four_patterns_measured_target_v2"
SUPPORTED_STRATEGY_VERSIONS = frozenset({STRATEGY_VERSION})
TARGET_FRACTION = None
EXPERIMENT_BASELINE = "baseline_four_type_v1"
EXPERIMENT_OPEN_ADMISSION = "open_admission_four_tags_v1"
EXPERIMENT_NECKLINE_MIN3 = "neckline_min3_v1"
EXPERIMENT_NECKLINE_SPAN_FIRST = "neckline_span_first_v1"
EXPERIMENT_PATTERN_TYPES = frozenset(PATTERN_TYPES)


def _iso(value: Any) -> str:
    return iso_date(value)


def simulate_fixed_trades(
    bars: pd.DataFrame | None,
    signals: Sequence[Mapping[str, Any]],
    cash: float = STARTING_CASH,
    lot_size: int = LOT_SIZE,
    *,
    adapter: ExecutionAdapter | None = None,
) -> ExecutionResult:
    """Execute independent fixed-notional trades through the configured ExecutionAdapter."""
    return simulate_independent_trades(
        bars,
        signals,
        adapter=adapter or BacktraderExecutionAdapter(),
        cash=cash,
        lot_size=lot_size,
    )


def simulate_flag_reentry_history(
    bars: pd.DataFrame,
    code: str,
    kind: str,
    *,
    trade_start: Any = None,
    recognizer: str = "boundary_first",
    cash: float = STARTING_CASH,
    recognition_config: Any = None,
    include_pattern_history: bool = False,
    split_date: str | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    adapter: ExecutionAdapter | None = None,
) -> dict[str, Any]:
    """Replay recognition on each close so only completed exits rearm a flagpole."""
    return simulate_flag_reentry(
        bars,
        code,
        kind,
        adapter=adapter or BacktraderExecutionAdapter(),
        trade_start=trade_start,
        recognizer=recognizer,
        cash=cash,
        recognition_config=recognition_config,
        include_pattern_history=include_pattern_history,
        split_date=split_date,
        progress_callback=progress_callback,
    )


def _quality_pass(pattern: Any) -> bool:  # pyright: ignore[reportUnusedFunction]
    if pattern.pattern_type == "bull_flag":
        return True
    for item in pattern.evidence:
        if item.get("code") == "pattern_quality_pass":
            return bool(item.get("value"))
        if item.get("code") == "structure_uncertainty":
            value = item.get("value") or {}
            if "pattern_quality_pass" in value:
                return bool(value["pattern_quality_pass"])
    return False


def _main_bottom_detector() -> Any:
    from ..pattern_engine import main_bottoms

    return main_bottoms


def _link_main_bottom_children(  # pyright: ignore[reportUnusedFunction]
    main_events: Any,
    legacy_patterns: Any,
    bars_by_timeframe: Any = None,
) -> Any:
    return _main_bottom_detector().link_main_bottom_children(
        main_events, legacy_patterns, bars_by_timeframe=bars_by_timeframe
    )


def _evidence_value(pattern: Any, code: str) -> Any:
    for item in getattr(pattern, "evidence", []) or []:
        if item.get("code") == code:
            return item.get("value")
    return None


def _execution_suppressed(pattern: Any) -> bool:
    value = _evidence_value(pattern, "execution_suppression") or {}
    return bool(value.get("suppressed"))


def _pattern_audit_tag(pattern: Any) -> dict[str, Any]:  # pyright: ignore[reportUnusedFunction]
    result: dict[str, Any] = {
        "pattern_id": pattern.pattern_id,
        "pattern_type": pattern.pattern_type,
        "label": PATTERN_LABELS.get(pattern.pattern_type, pattern.pattern_type),
        "parent_id": getattr(pattern, "parent_id", None),
        "state": getattr(pattern, "state", None),
        "confirmation_date": getattr(pattern, "confirmation_date", None),
        "main_structure": _evidence_value(pattern, "main_structure"),
        "main_selection": _evidence_value(pattern, "main_selection"),
        "neckline_breakout": _evidence_value(pattern, "neckline_breakout"),
        "weak_crossings": _evidence_value(pattern, "weak_crossings"),
        "execution_suppression": _evidence_value(pattern, "execution_suppression"),
    }
    selection = _evidence_value(pattern, "neckline_selection")
    if selection:
        result.update(
            {
                "pattern_rule_version": getattr(pattern, "rule_version", None),
                "source_rule_version": getattr(pattern, "source_rule_version", None),
                "neckline_selection": {
                    key: selection.get(key)
                    for key in (
                        "rule_version",
                        "selected_candidate_id",
                        "selected_rank",
                        "selected_line",
                        "effective_start_date",
                        "freeze_date",
                        "line_frozen_at",
                        "structure_known_at",
                        "coverage",
                        "score_order",
                    )
                },
                "neckline_tests": [
                    {
                        key: test.get(key)
                        for key in ("group_id", "pivot_date", "known_date", "level", "departure_atr", "valid")
                    }
                    for test in (_evidence_value(pattern, "neckline_tests") or [])
                ],
            }
        )
    return result


def _eligible_main_patterns(patterns: Sequence[Any], observed_date: str) -> list[Any]:  # pyright: ignore[reportUnusedFunction]
    """Only selected, signal-eligible main parents with a current price break buy."""
    eligible: list[Any] = []
    for pattern in patterns:
        if pattern.pattern_type not in MAIN_BOTTOM_TYPES or pattern.direction != "bullish":
            continue
        if getattr(pattern, "parent_id", None) or _execution_suppressed(pattern):
            continue
        structure = _evidence_value(pattern, "main_structure") or {}
        selection = _evidence_value(pattern, "main_selection") or {}
        breakout = _evidence_value(pattern, "neckline_breakout") or {}
        if (
            not structure
            or structure.get("role") != "main"
            or structure.get("signal_eligible") is not True
            or selection.get("selected") is not True
            or selection.get("decided_at") != observed_date
            or selection.get("primary_pattern_id") != pattern.pattern_id
            or pattern.state != "confirmed"
            or pattern.confirmation_date != observed_date
            or breakout.get("date") != observed_date
        ):
            continue
        eligible.append(pattern)
    return eligible


def _prefix_signals(
    daily: pd.DataFrame,
    timeframe: str,
    code: str,
    kind: str,
    calendar: Any = None,
    trade_start: Any = None,
    strategy_version: str = STRATEGY_VERSION,
) -> list[dict[str, Any]]:
    del calendar
    if strategy_version not in SUPPORTED_STRATEGY_VERSIONS:
        raise ValueError("unsupported strategy: %s" % strategy_version)
    if timeframe != "1d":
        raise ValueError("backtests are daily only")
    from ..pattern_engine.session import generate_daily_signals

    return list(generate_daily_signals(daily, code, kind, trade_start=trade_start))


def _experiment_spec(experiment_id: str) -> tuple[Any, str]:
    from ..research_config import RecognitionExperimentConfig

    if experiment_id == EXPERIMENT_BASELINE:
        return None, "none"
    if experiment_id == EXPERIMENT_OPEN_ADMISSION:
        return (
            RecognitionExperimentConfig(experiment_id, admission_types=EXPERIMENT_PATTERN_TYPES),
            "entry_open_within_projected_boundary_plus_3_signal_atr",
        )
    if experiment_id == EXPERIMENT_NECKLINE_SPAN_FIRST:
        return (
            RecognitionExperimentConfig(experiment_id, neckline_selection_order="span_first"),
            "none",
        )
    if experiment_id == EXPERIMENT_NECKLINE_MIN3:
        return (
            RecognitionExperimentConfig(
                experiment_id,
                minimum_neckline_tests=3,
                admission_types=EXPERIMENT_PATTERN_TYPES,
            ),
            "current_four_type_admission",
        )
    if experiment_id == "unified_bull_flag":
        from ..research_config import resolve_named_experiment

        return resolve_named_experiment(experiment_id), "none"
    raise ValueError("unsupported research experiment: %s" % experiment_id)


def _wilder_atr_by_index(bars: pd.DataFrame) -> list[float]:
    """Return causal Wilder ATR values using the daily recognizer recurrence."""
    values: list[float] = []
    previous_close: float | None = None
    atr: float | None = None
    for row in bars.to_dict("records"):
        high, low, close = float(row["high"]), float(row["low"]), float(row["close"])
        true_range = max(
            high - low,
            abs(high - previous_close) if previous_close is not None else 0.0,
            abs(low - previous_close) if previous_close is not None else 0.0,
        )
        atr = true_range if atr is None else atr + (true_range - atr) / 14.0
        values.append(float(atr))
        previous_close = close
    return values


def _pattern_evidence(pattern: Mapping[str, Any], code: str) -> Any:
    for item in pattern.get("evidence", []) or []:
        if item.get("code") == code:
            return item.get("value")
    return None


def _tag_admission_reason(
    pattern: Mapping[str, Any],
    tag: Mapping[str, Any],
    signal: Mapping[str, Any],
    bars: pd.DataFrame,
    date_to_index: Mapping[str, int],
    atr_values: Sequence[float],
) -> tuple[dict[str, Any] | None, str | None]:
    pattern_id = str(tag.get("pattern_id") or "")
    pattern_type = tag.get("pattern_type")
    signal_date = str(signal.get("signal_date"))
    entry_date = signal.get("entry_date")
    if pattern_type not in EXPERIMENT_PATTERN_TYPES:
        return None, "unsupported_pattern_type"
    if not pattern_id or pattern.get("pattern_id") != pattern_id:
        return None, "missing_or_mismatched_pattern_id"
    if pattern.get("pattern_type") != pattern_type or pattern.get("direction") != "bullish":
        return None, "pattern_type_or_direction_mismatch"
    if pattern.get("state") != "confirmed" or pattern.get("confirmation_date") != signal_date:
        return None, "not_confirmed_on_signal_date"
    evidence_code = "flag_breakout" if pattern_type == "bull_flag" else "neckline_breakout"
    breakout = _pattern_evidence(pattern, evidence_code) or {}
    if breakout.get("date") != signal_date:
        return None, "missing_signal_day_breakout_evidence"
    suppression = _pattern_evidence(pattern, "execution_suppression") or {}
    if suppression.get("suppressed"):
        return None, "execution_suppressed"
    if pattern.get("parent_id"):
        return None, "nested_child_not_admitted"
    if signal_date not in date_to_index:
        return None, "signal_date_missing_from_bars"
    if not entry_date or entry_date not in date_to_index:
        return None, "no_next_t1_session"
    signal_index, entry_index = date_to_index[signal_date], date_to_index[str(entry_date)]
    signal_atr = atr_values[signal_index]
    if not math.isfinite(signal_atr) or signal_atr <= 0:
        return None, "signal_day_atr_unavailable"
    boundary = breakout.get("frozen_neckline", breakout.get("frozen_boundary"))
    line = pattern.get("neckline")
    if boundary is None or not isinstance(line, dict) or line.get("slope") is None:
        return None, "frozen_boundary_evidence_missing"
    try:
        projected = float(boundary) + float(line["slope"]) * (entry_index - signal_index)
    except (TypeError, ValueError):
        return None, "frozen_boundary_projection_invalid"
    opening = float(bars.iloc[entry_index].open)
    upper = projected + 3.0 * signal_atr
    if opening < projected:
        return None, "entry_open_below_projected_boundary"
    if opening > upper:
        return None, "entry_open_above_three_signal_atr"
    return (
        {
            "reason": "entry_open_within_projected_boundary_and_three_signal_atr",
            "entry_open": opening,
            "projected_frozen_boundary": projected,
            "upper_open_limit": upper,
            "signal_day_atr14": signal_atr,
            "signal_date": signal_date,
            "entry_date": entry_date,
        },
        None,
    )


def _open_admission_gate(
    bars: pd.DataFrame,
    signals: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep only emitted tags whose actual T+1 open fits the causal price band."""
    date_to_index = {_iso(value): index for index, value in enumerate(bars.date)}
    atr_values = _wilder_atr_by_index(bars)
    accepted: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    for original in signals:
        signal = deepcopy(dict(original))
        snapshots = {item.get("pattern_id"): item for item in signal.get("patterns", []) if isinstance(item, dict)}
        kept_patterns: list[dict[str, Any]] = []
        kept_tags: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        for tag in signal.get("pattern_tags", []) or []:
            snapshot = snapshots.get(tag.get("pattern_id"))
            if snapshot is None:
                rejected.append(
                    {
                        "pattern_id": tag.get("pattern_id"),
                        "pattern_type": tag.get("pattern_type"),
                        "reason": "emitted_pattern_snapshot_missing",
                    }
                )
                continue
            details, reason = _tag_admission_reason(snapshot, tag, signal, bars, date_to_index, atr_values)
            if reason:
                rejected.append(
                    {
                        "pattern_id": tag.get("pattern_id"),
                        "pattern_type": tag.get("pattern_type"),
                        "reason": reason,
                    }
                )
                continue
            admitted_tag = deepcopy(tag)
            admitted_tag["admission"] = details
            kept_tags.append(admitted_tag)
            admitted_pattern = deepcopy(snapshot)
            admitted_pattern.setdefault("evidence", []).append(
                {"code": "entry_admission", "value": deepcopy(details)}
            )
            kept_patterns.append(admitted_pattern)
        decisions.append(
            {
                "signal_date": signal.get("signal_date"),
                "entry_date": signal.get("entry_date"),
                "admitted_pattern_ids": [p["pattern_id"] for p in kept_patterns],
                "rejected_tags": rejected,
            }
        )
        if not kept_patterns:
            continue
        signal["patterns"] = kept_patterns
        signal["pattern_tags"] = kept_tags
        signal["pattern_ids"] = [p["pattern_id"] for p in kept_patterns]
        signal["pattern_types"] = [p["pattern_type"] for p in kept_patterns]
        signal["pattern_labels"] = [
            PATTERN_LABELS.get(p["pattern_type"], p["pattern_type"]) for p in kept_patterns
        ]
        signal["pattern"] = deepcopy(kept_patterns[0])
        signal["admission_gate"] = "entry_open_within_projected_boundary_plus_3_signal_atr"
        accepted.append(signal)
    return accepted, decisions


def _normalize_evaluation_windows(evaluation_windows: Sequence[Any] | None) -> list[dict[str, str]]:
    windows: list[dict[str, str]] = []
    for index, item in enumerate(evaluation_windows or []):
        if not isinstance(item, Mapping) or not item.get("start") or not item.get("end"):
            raise ValueError("each evaluation window needs start and end")
        start, end = _iso(item["start"]), _iso(item["end"])
        if end < start:
            raise ValueError("evaluation window end precedes start")
        windows.append({"name": str(item.get("name") or "period_%d" % (index + 1)), "start": start, "end": end})
    if not windows:
        raise ValueError("at least one evaluation window is required")
    return windows


def run_strategy_experiment(
    bars: pd.DataFrame,
    code: str,
    kind: str,
    experiment_id: str,
    evaluation_windows: Sequence[Mapping[str, Any]],
    cash: float = STARTING_CASH,
    lot_size: int = LOT_SIZE,
    *,
    adapter: ExecutionAdapter | None = None,
) -> dict[str, Any]:
    """Run a research-only variant in fresh accounts for each date window.

    Recognition always sees the complete supplied history, so candidates can
    mature before a window opens. Broker replay sees only that window, and each
    window starts with an independent account and no carried position.
    """
    if not math.isclose(float(cash), STARTING_CASH, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("research replay requires exactly %.0f initial cash per account" % STARTING_CASH)
    frame = bars.copy().reset_index(drop=True)
    if frame.empty:
        raise ValueError("research replay needs non-empty bars")
    frame["date"] = pd.to_datetime(frame.date, errors="coerce")
    frame = frame.dropna(subset=["date"]).sort_values("date", kind="mergesort")
    frame = frame.drop_duplicates("date", keep="last").reset_index(drop=True)
    spec, admission_policy = _experiment_spec(experiment_id)
    from ..research_config import recognition_experiment

    with recognition_experiment(spec):
        signals = resolve_legacy_hook("caisen.backtest", "_prefix_signals", _prefix_signals)(
            frame, "1d", str(code), str(kind), trade_start=None, strategy_version=STRATEGY_VERSION
        )
    gate_decisions: list[dict[str, Any]] = []
    if experiment_id == EXPERIMENT_OPEN_ADMISSION:
        signals, gate_decisions = _open_admission_gate(frame, signals)
    windows = _normalize_evaluation_windows(evaluation_windows)
    periods: list[dict[str, Any]] = []
    exec_adapter = adapter or BacktraderExecutionAdapter()
    for window in windows:
        period_bars: pd.DataFrame = pd.DataFrame(
            frame[(frame.date.dt.date.astype(str) >= window["start"]) & (frame.date.dt.date.astype(str) <= window["end"])]
            .copy()
            .reset_index(drop=True)
        )
        period_signals = [
            deepcopy(signal)
            for signal in signals
            if signal.get("entry_date") is not None and window["start"] <= str(signal["entry_date"]) <= window["end"]
        ]
        sim_fn = resolve_legacy_hook("caisen.backtest", "simulate_fixed_trades", simulate_fixed_trades)
        if sim_fn is simulate_fixed_trades:
            simulation = sim_fn(period_bars, period_signals, cash=cash, lot_size=lot_size, adapter=exec_adapter)
        else:
            simulation = sim_fn(period_bars, period_signals, cash=cash, lot_size=lot_size)
        metrics = calculate_metrics(
            simulation["trades"], cash, simulation["ending_equity"], simulation["daily_equity"]
        )
        periods.append(
            {
                "name": window["name"],
                "start": window["start"],
                "end": window["end"],
                "data_sessions": len(period_bars),
                "starting_cash": float(cash),
                "ending_equity": simulation["ending_equity"],
                "signal_count": len(period_signals),
                "signals": period_signals,
                "trades": simulation["trades"],
                "rejections": simulation["rejections"],
                "order_events": simulation["order_events"],
                "metrics": metrics,
                "accounting_checks": simulation.get("accounting_checks", {}),
            }
        )
    return {
        "experiment_id": experiment_id,
        "code": str(code),
        "kind": str(kind),
        "strategy_version": STRATEGY_VERSION,
        "research_only": True,
        "recognition_config": (spec.cache_key() if spec is not None else None),
        "admission_policy": admission_policy,
        "evaluation_windows": windows,
        "gate_decisions": gate_decisions,
        "periods": periods,
    }


def run_strategy_experiment_suite(
    bars: pd.DataFrame,
    code: str,
    kind: str,
    evaluation_windows: Sequence[Mapping[str, Any]],
    experiments: Sequence[str] = (
        EXPERIMENT_BASELINE,
        EXPERIMENT_OPEN_ADMISSION,
        EXPERIMENT_NECKLINE_MIN3,
    ),
) -> dict[str, Any]:
    """Run requested research variants with the same frozen bars and windows."""
    return {
        "code": str(code),
        "kind": str(kind),
        "research_only": True,
        "variants": [
            run_strategy_experiment(bars, code, kind, experiment_id, evaluation_windows)
            for experiment_id in experiments
        ],
    }


def _default_split_date(bars: pd.DataFrame, development_cutoff: Any = None) -> str | None:
    if development_cutoff:
        return _iso(development_cutoff)
    dates = pd.to_datetime(bars.date).drop_duplicates().sort_values().reset_index(drop=True)
    if len(dates) < 2:
        return None
    return _iso(dates.iloc[min(len(dates) - 1, math.floor(len(dates) * 0.7))])


def run_fixed_backtest(
    bars: pd.DataFrame,
    code: str,
    kind: str,
    timeframe: str = "1d",
    cash: float = STARTING_CASH,
    calendar: Any = None,
    development_cutoff: Any = None,
    trade_start: Any = None,
    strategy_version: str = STRATEGY_VERSION,
    *,
    adapter: ExecutionAdapter | None = None,
) -> dict[str, Any]:
    """Run one isolated security/timeframe fixed-risk account."""
    if strategy_version not in SUPPORTED_STRATEGY_VERSIONS:
        raise ValueError("unsupported fixed strategy version: %s" % strategy_version)
    if not math.isclose(float(cash), STARTING_CASH, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("%s requires exactly %.0f initial cash per account" % (strategy_version, STARTING_CASH))
    if timeframe != "1d":
        raise ValueError("backtests are daily only")
    exec_adapter = adapter or BacktraderExecutionAdapter()
    daily = bars.copy().reset_index(drop=True)
    if daily.empty:
        sim_fn = resolve_legacy_hook("caisen.backtest", "simulate_fixed_trades", simulate_fixed_trades)
        if sim_fn is simulate_fixed_trades:
            sim = sim_fn(daily, [], cash=cash, adapter=exec_adapter)
        else:
            sim = sim_fn(daily, [], cash=cash)
        result = _result_payload(sim, code, kind, timeframe, cash, [], None, strategy_version)
        result.update(
            {
                "data_start": None,
                "trade_start": _iso(trade_start) if trade_start else None,
                "evaluation_start": None,
                "data_end": None,
            }
        )
        return result
    daily["date"] = pd.to_datetime(daily.date)
    daily = daily.sort_values("date", kind="mergesort").drop_duplicates("date", keep="last").reset_index(drop=True)
    data_start = _iso(daily.date.iloc[0])
    if trade_start:
        evaluation_index = int(pd.to_datetime(daily.date).searchsorted(pd.Timestamp(trade_start), side="left"))
        evaluation_daily = daily.iloc[evaluation_index:].reset_index(drop=True)
    else:
        evaluation_daily = daily.copy()
    evaluation_start = _iso(evaluation_daily.date.iloc[0]) if not evaluation_daily.empty else None
    split_date = _default_split_date(daily, development_cutoff)
    from ..research_config import current_recognition_experiment

    if getattr(current_recognition_experiment(), "flag_stop_reentry", False):
        reentry_sim = resolve_legacy_hook(
            "caisen.backtest", "simulate_flag_reentry_history", simulate_flag_reentry_history
        )(
            daily, code, kind, cash=cash, trade_start=trade_start, split_date=split_date, adapter=exec_adapter
        )
        signals = reentry_sim["signals"]
        sim_payload: Mapping[str, Any] = reentry_sim
    else:
        signals = resolve_legacy_hook("caisen.backtest", "_prefix_signals", _prefix_signals)(
            daily,
            timeframe,
            code,
            kind,
            calendar if calendar is not None else default_china_calendar(),
            trade_start=trade_start,
            strategy_version=strategy_version,
        )
        for signal in signals:
            signal["split"] = (
                "development" if split_date is None or signal["signal_date"] < split_date else "historical_holdout_exposed"
            )
        sim_fn = resolve_legacy_hook("caisen.backtest", "simulate_fixed_trades", simulate_fixed_trades)
        if sim_fn is simulate_fixed_trades:
            sim_payload = sim_fn(evaluation_daily, signals, cash=cash, adapter=exec_adapter)
        else:
            sim_payload = sim_fn(evaluation_daily, signals, cash=cash)
    result = _result_payload(sim_payload, code, kind, timeframe, cash, signals, split_date, strategy_version)
    result["data_start"] = data_start
    result["trade_start"] = _iso(trade_start) if trade_start else data_start
    result["evaluation_start"] = evaluation_start
    result["data_end"] = _iso(daily.date.iloc[-1])
    return result


def _result_payload(
    sim: Mapping[str, Any],
    code: str,
    kind: str,
    timeframe: str,
    starting_cash: float,
    signals: Sequence[Mapping[str, Any]],
    split_date: str | None,
    strategy_version: str = STRATEGY_VERSION,
) -> dict[str, Any]:
    metrics = calculate_metrics(sim["trades"], starting_cash, sim["ending_equity"], sim["daily_equity"])
    by_split: dict[str, dict[str, Any]] = {}
    for label in ("development", "historical_holdout_exposed"):
        selected = [trade for trade in sim["trades"] if trade.get("split") == label]
        # Isolated account equity is reported only at whole-series level. Split
        # return is normalized to the account's initial cash without pretending
        # the slices were separately compounded accounts.
        net = sum(float(trade["pnl"]) for trade in selected)
        by_split[label] = {
            "trade_count": len(selected),
            "net_pnl": net,
            "return_on_initial_cash": net / float(starting_cash),
        }
    assumptions: dict[str, Any] = {
        "initial_cash_per_security_timeframe": float(starting_cash),
        "commission": 0.0,
        "slippage": 0.0,
        "lot_size": LOT_SIZE,
        "stop_fraction": STOP_FRACTION,
        "target_fraction": None,
        "target_method": TARGET_METHOD,
        "stop_from_actual_entry": True,
        "measured_target_from_signal_pattern": True,
        "target_unlock_rule": "bull_flag_close_above_frozen_first_wave_high",
        "t_plus_one": True,
        "weekly_requires_completed_bars": True,
        "annualization": "CAGR over observed trade period; less than one year remains labeled in metrics",
        "capital_returns_are_independent_and_must_not_be_summed": True,
    }
    if strategy_version == STRATEGY_VERSION:
        assumptions.update(
            {
                "bottom_signal_source": "causal_selected_main_parent",
                "bottom_signal_gates": [
                    "selected_main_parent",
                    "six_calendar_month_structure_gate",
                    "close_above_frozen_neckline_by_max_two_ticks_or_previous_atr14",
                ],
                "legacy_detector_fallback": False,
                "supported_pattern_types": sorted(PATTERN_TYPES),
            }
        )
    return {
        "strategy_version": strategy_version,
        "engine": sim.get("engine", "backtrader_broker"),
        "code": str(code),
        "kind": str(kind),
        "timeframe": str(timeframe),
        "starting_cash": float(starting_cash),
        "ending_equity": float(sim["ending_equity"]),
        "signal_count": len(signals),
        "signals": list(signals),
        "trades": list(sim["trades"]),
        "rejections": list(sim["rejections"]),
        "order_events": list(sim.get("order_events", [])),
        "daily_equity": list(sim["daily_equity"]),
        "metrics": metrics,
        "pattern_migration": migration_status(),
        "split": {
            "development_cutoff": split_date,
            "method": "chronological_70_30_frozen_cutoff",
            "holdout_status": "historical_development_analysis; not an independent untouched holdout",
            "groups": by_split,
        },
        "assumptions": assumptions,
    }
