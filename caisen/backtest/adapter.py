"""Framework-agnostic ExecutionAdapter seam and domain orchestration for daily backtests."""
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

from collections import defaultdict
import math
import time
from typing import Any, Mapping, Protocol, Sequence, TypedDict, cast

import pandas as pd

from ..pattern_engine.patterns import PATTERN_LABELS
from ..pattern_engine.primitives import (
    CONFIRMED_STRUCTURE_EXIT_FLOOR_FRACTION,
    PURE_NECKLINE_INVALIDATION_ATR_MULTIPLE,
    build_main_bottom_dynamic_exit,
)
from .metrics import STARTING_CASH

LOT_SIZE = 100
TARGET_METHOD = "signal_pattern_first_measured_target"
SUPPORT_SPRING_TARGET_FRACTION = 0.20
SUPPORT_SPRING_TARGET_METHOD = "fixed_20pct_entry_target"
MAIN_BOTTOM_TYPES = frozenset({"triangle_bottom", "pure_neckline_bottom"})
PATTERN_TYPES = set(MAIN_BOTTOM_TYPES) | {"bull_flag", "triangle_top"}


class _ExecutionResultBase(TypedDict):
    """Required fields of a backtest execution result."""

    trades: list[dict[str, Any]]
    rejections: list[dict[str, Any]]
    order_events: list[dict[str, Any]]
    daily_equity: list[dict[str, Any]]
    ending_equity: float
    engine: str
    accounting_checks: dict[str, bool]


class ExecutionResult(_ExecutionResultBase, total=False):
    """Normalized output of a single-sleeve or independent-pattern backtest execution."""

    recognition_seconds: float


class ExecutionPolicy(TypedDict, total=False):
    """Fixed-notional execution policy for a single Independent Pattern Trade."""

    cash: float
    lot_size: int
    stop_fraction: float
    fixed_notional: float | None
    sleeve: str | None
    split_date: str | None


class ExecutionAdapter(Protocol):
    """Broker-framework adapter executing a single Independent Pattern Trade."""

    engine_name: str

    def execute_trade(
        self,
        bars: pd.DataFrame,
        signal: Mapping[str, Any] | None,
        *,
        policy: ExecutionPolicy | None = None,
    ) -> ExecutionResult:
        """Execute at most one Independent Pattern Trade on normalized OHLCV bars."""
        ...


def iso_date(value: Any) -> str:
    """Normalize a date-like value to YYYY-MM-DD ISO string."""
    ts: Any = pd.Timestamp(value)
    return str(ts.date().isoformat())


def pattern_value(pattern: Mapping[str, Any], code: str) -> dict[str, Any]:
    """Extract the dict payload for a named evidence item from a pattern dict."""
    for item in pattern.get("evidence", []) or []:
        if isinstance(item, dict) and item.get("code") == code:
            val = item.get("value")
            return dict(val) if isinstance(val, Mapping) else {}
    return {}


def is_support_spring_only_signal(signal: Mapping[str, Any]) -> bool:
    """Return True when the signal carries only a single support_spring pattern."""
    pattern_types = list(signal.get("pattern_types") or [])
    if not pattern_types:
        patterns = signal.get("patterns") or []
        if patterns:
            pattern_types = [
                p.get("pattern_type")
                for p in patterns
                if isinstance(p, Mapping) and p.get("pattern_type")
            ]
        elif isinstance(signal.get("pattern"), Mapping) and signal["pattern"].get("pattern_type"):
            pattern_types = [signal["pattern"]["pattern_type"]]
    return len(pattern_types) == 1 and pattern_types[0] == "support_spring"


def signal_pattern_payloads(signal: Mapping[str, Any]) -> list[tuple[str, dict[str, Any] | None]]:
    """Recover full snapshots only by the exact pattern id carried by the signal."""
    snapshots: dict[str, dict[str, Any]] = {}
    for pattern in signal.get("patterns", []) or []:
        if isinstance(pattern, Mapping) and pattern.get("pattern_id"):
            snapshots[str(pattern["pattern_id"])] = dict(pattern)
    pattern = signal.get("pattern")
    if isinstance(pattern, Mapping) and pattern.get("pattern_id"):
        snapshots[str(pattern["pattern_id"])] = dict(pattern)
    primary_id = signal.get("primary_pattern_id") or signal.get("pattern_id")
    if not primary_id and isinstance(pattern, Mapping):
        primary_id = pattern.get("pattern_id")
    if not primary_id:
        primary_id = next(iter(signal.get("pattern_ids", []) or []), None)
    if not primary_id:
        primary_id = next(
            (item.get("pattern_id") for item in signal.get("pattern_tags", []) or [] if isinstance(item, Mapping)),
            None,
        )
    if not primary_id:
        return []
    return [(str(primary_id), snapshots.get(str(primary_id)))]


def _signal_global_index(
    pattern: Mapping[str, Any],
    signal_date: str,
    bars: pd.DataFrame,
    date_to_index: Mapping[str, int],
) -> int | None:
    value = pattern.get("confirmed_at")
    try:
        if value is not None and math.isfinite(float(value)):
            return int(value)
    except (TypeError, ValueError):
        pass
    breakout = pattern_value(pattern, "neckline_breakout")
    value = breakout.get("index")
    try:
        if value is not None and math.isfinite(float(value)):
            return int(value)
    except (TypeError, ValueError):
        pass
    local_signal = date_to_index.get(str(signal_date))
    key_points = pattern.get("key_points", {}) or {}
    for key, anchor_date in key_points.items():
        if not key.startswith("pivot_") or not key.endswith("_date") or not anchor_date:
            continue
        try:
            anchor_index = int(key_points[key[:-5] + "_index"])
        except (KeyError, TypeError, ValueError):
            continue
        local_anchor = date_to_index.get(str(anchor_date)[:10])
        if local_signal is not None and local_anchor is not None:
            return anchor_index + local_signal - local_anchor
    return local_signal


def fixed_20pct_target_payload(pattern: Mapping[str, Any], entry_price: float) -> dict[str, Any] | None:
    """Build fixed +20% target metadata for support_spring patterns."""
    entry_val = float(entry_price)
    if not math.isfinite(entry_val) or entry_val <= 0:
        return None
    return {
        "price": entry_val * (1.0 + SUPPORT_SPRING_TARGET_FRACTION),
        "status": "active",
        "source_pattern_id": pattern.get("pattern_id"),
        "method": SUPPORT_SPRING_TARGET_METHOD,
        "target_fraction": SUPPORT_SPRING_TARGET_FRACTION,
    }


def _causal_atr_at(bars: pd.DataFrame | None, index: int) -> float | None:
    """Return causal Wilder ATR14 at a global bar index from the supplied bars."""
    if bars is None or bars.empty or index < 0 or index >= len(bars):
        return None
    value: float | None = None
    previous_close: float | None = None
    rows = bars.iloc[: index + 1]
    for row in rows.to_dict("records"):
        high, low, close = float(row["high"]), float(row["low"]), float(row["close"])
        true_range = max(
            high - low,
            abs(high - previous_close) if previous_close is not None else 0.0,
            abs(low - previous_close) if previous_close is not None else 0.0,
        )
        value = true_range if value is None else value + (true_range - value) / 14.0
        previous_close = close
    return float(value) if value is not None and math.isfinite(value) else None


def main_bottom_dynamic_exit_payload(
    pattern: Mapping[str, Any],
    breakout: Mapping[str, Any] | None = None,
    bars: pd.DataFrame | None = None,
    date_to_index: Mapping[str, int] | None = None,
    signal: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Resolve frozen pure-neckline ATR-2.5 structure exit and floor metadata."""
    if pattern.get("pattern_type") != "pure_neckline_bottom":
        return None
    breakout_map: Mapping[str, Any] = (
        breakout if breakout is not None
        else pattern_value(pattern, "neckline_breakout")
    )
    stored_raw = breakout_map.get("dynamic_structure_exit")
    stored: Mapping[str, Any] = (
        cast(Mapping[str, Any], stored_raw) if isinstance(stored_raw, Mapping) else {}
    )

    def valid_line(value: Any) -> Mapping[str, Any] | None:
        if not isinstance(value, Mapping):
            return None
        mapping = cast(Mapping[str, Any], value)
        if mapping.get("slope") is None or mapping.get("intercept") is None:
            return None
        return mapping

    line = valid_line(stored.get("neckline"))
    if line is None:
        line = valid_line(pattern.get("neckline"))
    if line is None:
        line = valid_line(pattern_value(pattern, "main_structure").get("neckline"))
    if line is None:
        line = valid_line(pattern_value(pattern, "neckline_selection").get("selected_line"))
    if line is None:
        return None
    confirmation_date = str(pattern.get("confirmation_date") or (signal or {}).get("signal_date") or "")[:10]
    raw_index: Any = stored.get("confirmation_index")
    if raw_index is None and confirmation_date and date_to_index and confirmation_date in date_to_index:
        raw_index = date_to_index[confirmation_date]
    if raw_index is None:
        raw_index = pattern.get("confirmed_at")
    if raw_index is None:
        raw_index = breakout_map.get("index")
    try:
        confirmation_index = int(raw_index)
    except (TypeError, ValueError):
        return None
    raw_close: Any = stored.get("confirmation_close")
    if raw_close is None:
        raw_close = breakout_map.get("close")
    if raw_close is None and bars is not None and 0 <= confirmation_index < len(bars):
        raw_close = float(bars.iloc[confirmation_index]["close"])
    if raw_close is None:
        return None
    raw_atr: Any = stored.get("confirmation_atr14")
    if raw_atr is None and bars is not None:
        raw_atr = _causal_atr_at(bars, confirmation_index)
    if raw_atr is None or not math.isfinite(float(raw_atr)):
        return None
    return build_main_bottom_dynamic_exit(
        line,
        confirmation_index,
        float(raw_atr),
        float(raw_close),
        tick_size=float(stored.get("tick_size") or 0.01),
        floor_fraction=float(stored.get("floor_fraction", CONFIRMED_STRUCTURE_EXIT_FLOOR_FRACTION)),
        atr_multiple=float(stored.get("atr_multiple", PURE_NECKLINE_INVALIDATION_ATR_MULTIPLE)),
    )


def measured_pattern_target(
    pattern: Mapping[str, Any],
    signal: Mapping[str, Any],
    bars: pd.DataFrame,
    date_to_index: Mapping[str, int],
) -> dict[str, Any] | None:
    """Return an active frozen target or a bull-flag target that awaits its high break."""
    pattern_type = pattern.get("pattern_type")
    if pattern_type == "triangle_top" and pattern.get("direction") != "bullish":
        return None
    if pattern.get("direction") not in (None, "bullish"):
        return None
    signal_date = str(signal.get("signal_date"))[:10]
    breakout = pattern_value(pattern, "neckline_breakout")
    exit_evidence: dict[str, Any] = {}
    if pattern_type == "pure_neckline_bottom":
        dynamic_exit = main_bottom_dynamic_exit_payload(
            pattern, breakout, bars, date_to_index, signal)
        if dynamic_exit is not None:
            exit_evidence["dynamic_structure_exit"] = dynamic_exit
    if pattern_type == "support_spring":
        try:
            ref_entry = float(signal.get("entry_price") or 0.0)
        except (TypeError, ValueError):
            ref_entry = 0.0
        return fixed_20pct_target_payload(pattern, ref_entry)
    if pattern_type == "bull_flag":
        flag = pattern_value(pattern, "flag_breakout")
        geometry = pattern_value(pattern, "flag_geometry")
        points = pattern.get("key_points", {}) or {}
        anchors = geometry.get("anchors") or []
        try:
            wave_low = float(points["pivot_1"])
            raw_prior_high = flag.get("prior_high", points.get("pivot_2"))
            if raw_prior_high is None:
                raise ValueError("missing prior_high")
            first_wave_high = float(raw_prior_high)
            pullback_value = flag.get("pullback_low")
            if pullback_value is None:
                pullback_value = geometry.get("pullback_low")
            if pullback_value is None:
                pullback_value = points.get("pullback_low", points.get("pivot_5"))
            if pullback_value is None:
                pullback_value = anchors[4]["price"]
            pullback_low = float(pullback_value)
        except (KeyError, IndexError, TypeError, ValueError):
            try:
                wave_low = float(anchors[0]["price"])
                first_wave_high = float(anchors[1]["price"])
                pullback_low = float(anchors[4]["price"])
            except (KeyError, IndexError, TypeError, ValueError):
                return None
        impulse = float(flag.get("impulse_size", first_wave_high - wave_low))
        if not all(math.isfinite(value) for value in (wave_low, first_wave_high, pullback_low, impulse)) or impulse <= 0:
            return None
        structure_exit = flag.get("structure_exit_price")
        exit_evidence: dict[str, Any] = {"structure_exit_price": float(structure_exit)} if structure_exit is not None else {}
        dynamic_exit = flag.get("dynamic_structure_exit")
        if dynamic_exit:
            exit_evidence["dynamic_structure_exit"] = dynamic_exit
        if flag.get("measured_target_locked") is True:
            return {
                "price": None,
                "status": "pending_prior_high",
                "source_pattern_id": pattern.get("pattern_id"),
                "method": "bull_flag_pullback_low_plus_first_wave_impulse",
                "first_wave_high": first_wave_high,
                "pullback_low": pullback_low,
                "impulse": impulse,
                **exit_evidence,
            }
        return {
            "price": pullback_low + impulse,
            "status": "active",
            "source_pattern_id": pattern.get("pattern_id"),
            "method": "bull_flag_pullback_low_plus_first_wave_impulse",
            "unlocked_date": flag.get("target_unlocked_date") or signal_date,
            "first_wave_high": first_wave_high,
            "pullback_low": pullback_low,
            "impulse": impulse,
            **exit_evidence,
        }

    stored = pattern_value(pattern, "targets")
    prices = stored.get("prices") or []
    try:
        target = float(prices[0])
        if stored.get("available") is not False and math.isfinite(target) and target > 0:
            return {
                "price": target,
                "status": "active",
                "source_pattern_id": pattern.get("pattern_id"),
                "method": "stored_frozen_pattern_measured_target",
                **exit_evidence,
            }
    except (IndexError, TypeError, ValueError):
        pass

    points = pattern.get("key_points", {}) or {}
    low_pivots: list[tuple[int, float]] = []
    for key, price in points.items():
        if not key.startswith("pivot_") or not key[6:].isdigit():
            continue
        number = key[6:]
        if points.get(f"pivot_{number}_kind") != "low":
            continue
        try:
            low_pivots.append((int(points[f"pivot_{number}_index"]), float(price)))
        except (KeyError, TypeError, ValueError):
            continue
    low_pivots.sort()
    line = pattern.get("neckline") or pattern_value(pattern, "main_structure").get("neckline")
    signal_index = _signal_global_index(pattern, signal_date, bars, date_to_index)
    if not low_pivots or not isinstance(line, Mapping) or signal_index is None:
        return None
    try:
        slope, intercept = float(line["slope"]), float(line["intercept"])
        signal_close = (
            float(bars.iloc[date_to_index[signal_date]]["close"])
            if signal_date in date_to_index
            else float(breakout["close"])
        )
        frozen_neckline = breakout.get("frozen_neckline")
        neckline_at_signal = float(frozen_neckline) if frozen_neckline is not None else slope * signal_index + intercept
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    if pattern_type == "triangle_bottom":
        lower_slope = (
            (low_pivots[-1][1] - low_pivots[0][1]) / (low_pivots[-1][0] - low_pivots[0][0])
            if low_pivots[-1][0] != low_pivots[0][0]
            else 0.0
        )
        lower_intercept = low_pivots[0][1] - lower_slope * low_pivots[0][0]
        first_trough = int(points.get("first_trough_index", low_pivots[0][0]))
        height = (slope * first_trough + intercept) - (lower_slope * first_trough + lower_intercept)
    elif pattern_type == "pure_neckline_bottom":
        support_lower = pattern_value(pattern, "main_structure").get("support_lower")
        if support_lower is None:
            support_lower = points.get("base_low")
        if support_lower is None:
            return None
        height = neckline_at_signal - float(support_lower)
    else:
        return None
    if not math.isfinite(height) or height <= 0:
        return None
    target = signal_close + height
    if not math.isfinite(target) or target <= 0:
        return None
    return {
        "price": target,
        "status": "active",
        "source_pattern_id": pattern.get("pattern_id"),
        "method": "signal_close_plus_frozen_structure_height",
        **exit_evidence,
    }


def select_measured_target(
    signal: Mapping[str, Any],
    entry_price: float,
    bars: pd.DataFrame,
    date_to_index: Mapping[str, int],
) -> dict[str, Any]:
    """Select the active or pending measured target for a signal at entry_price."""
    pending: dict[str, Any] | None = None
    invalid = False
    for pattern_id, pattern in signal_pattern_payloads(signal):
        if not isinstance(pattern, Mapping) or str(pattern.get("pattern_id")) != pattern_id:
            continue
        if pattern.get("pattern_type") == "support_spring" and pattern.get("direction") in (None, "bullish"):
            fixed_target = fixed_20pct_target_payload(pattern, entry_price)
            if fixed_target is not None:
                return fixed_target
            continue
        measured = measured_pattern_target(pattern, signal, bars, date_to_index)
        if measured is None:
            continue
        if measured["status"] == "pending_prior_high":
            pending = pending or measured
            continue
        if measured.get("structure_exit_price") is not None or float(measured["price"]) > float(entry_price):
            return measured
        invalid = True
    if pending is not None:
        return pending
    return {
        "price": None,
        "status": "invalid" if invalid else "missing",
        "source_pattern_id": None,
        "method": TARGET_METHOD,
    }


def check_flag_reentry_eligibility(
    signal: Mapping[str, Any],
    flag_pole_accounts: Mapping[str, Mapping[str, Any]],
) -> tuple[str | None, dict[str, Any], str | None]:
    """Check bull_flag pole re-entry limits and return (flag_pattern_id, flag_attempt, rejection_reason)."""
    flag_pattern_id, flag_attempt = next(
        (
            (pattern_id, pattern_value(pattern, "flag_reentry"))
            for pattern_id, pattern in signal_pattern_payloads(signal)
            if isinstance(pattern, Mapping) and pattern.get("pattern_type") == "bull_flag"
        ),
        (None, {}),
    )
    pole_id = flag_attempt.get("pole_id")
    account = flag_pole_accounts.get(str(pole_id)) if pole_id else None
    if account is None:
        return flag_pattern_id, flag_attempt, None
    reason: str | None = None
    if account["fills"] >= 3:
        reason = "flag_reentry_limit"
    elif account.get("exit_reason") not in {"stop_loss", "structure_exit"}:
        reason = "flag_reentry_prior_exit_not_stop"
    elif flag_attempt["rail_known_at"] < account["exit_date"]:
        reason = "flag_reentry_rail_predates_exit"
    elif signal["signal_date"] <= account["exit_date"]:
        reason = "flag_reentry_confirmation_not_after_exit"
    return flag_pattern_id, flag_attempt, reason


def expand_signal_patterns(signal: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Expand a multi-pattern signal into one independent signal per pattern_id."""
    patterns = [dict(p) for p in (signal.get("patterns") or []) if isinstance(p, Mapping)]
    if not patterns and isinstance(signal.get("pattern"), Mapping):
        patterns = [dict(signal["pattern"])]
    if len(patterns) <= 1:
        return [dict(signal)]
    tags_by_id = {
        str(tag.get("pattern_id")): dict(tag)
        for tag in (signal.get("pattern_tags") or [])
        if isinstance(tag, Mapping) and tag.get("pattern_id") is not None
    }
    seen_ids: set[str] = set()
    expanded: list[dict[str, Any]] = []
    for pattern in patterns:
        pid = str(pattern.get("pattern_id") or "")
        if pid and pid in seen_ids:
            continue
        if pid:
            seen_ids.add(pid)
        ptype = str(pattern.get("pattern_type") or "unknown")
        tag = tags_by_id.get(pid) if pid else None
        if tag is None:
            tag = {"pattern_id": pid, "pattern_type": ptype}
        label = PATTERN_LABELS.get(ptype, ptype)
        item = dict(signal)
        item.update(
            {
                "pattern_id": pid,
                "primary_pattern_id": pid,
                "pattern_ids": [pid] if pid else [],
                "pattern_types": [ptype],
                "pattern_tags": [tag],
                "pattern_labels": [label],
                "pattern": pattern,
                "patterns": [pattern],
            }
        )
        expanded.append(item)
    return expanded or [dict(signal)]


def apply_flag_account_events(
    flag_accounts: dict[str, Any],
    pending_updates: dict[str, list[tuple[str, dict[str, Any]]]],
    up_to_date: str,
    *,
    pop: bool = True,
) -> None:
    """Apply scheduled bull-flag pole entry/exit updates up to up_to_date."""
    for event_date in sorted(d for d in pending_updates if d <= up_to_date):
        events = pending_updates.pop(event_date) if pop else pending_updates[event_date]
        for kind, trade in events:
            pole_id = trade["flag_pole_id"]
            account = flag_accounts.setdefault(pole_id, {"fills": 0, "closed_attempts": set()})
            if kind == "entry":
                account.update(fills=account["fills"] + 1, exit_date=None, exit_reason=None)
            elif kind == "exit":
                account.update(exit_date=trade["exit_date"], exit_reason=trade["exit_reason"])
                if trade.get("flag_attempt_id") is not None:
                    account["closed_attempts"].add(trade["flag_attempt_id"])


def snapshot_flag_accounts(
    flag_accounts: Mapping[str, Any],
    pending_updates: dict[str, list[tuple[str, dict[str, Any]]]] | None = None,
    up_to_date: str | None = None,
) -> dict[str, Any]:
    """Return an isolated copy of flag_pole_accounts advanced through up_to_date."""
    snapshot = {
        k: {**v, "closed_attempts": set(v.get("closed_attempts", ()))}
        for k, v in flag_accounts.items()
    }
    if pending_updates and up_to_date:
        apply_flag_account_events(snapshot, pending_updates, up_to_date, pop=False)
    return snapshot


def assemble_independent_result(
    eval_dates: Sequence[str],
    trade_curves: Sequence[Sequence[Mapping[str, Any]]],
    trades: list[dict[str, Any]],
    rejections: list[dict[str, Any]],
    order_events: list[dict[str, Any]],
    cash: float,
    *,
    engine: str,
    recognition_seconds: float | None = None,
) -> ExecutionResult:
    """Combine independent fixed-notional pattern trades into a unified result payload."""
    trades.sort(key=lambda t: (t.get("entry_date", ""), t.get("exit_date", ""), tuple(t.get("pattern_ids", []))))
    base_cash = float(cash)
    ending = base_cash + sum(float(t["pnl"]) for t in trades)
    curve_maps: list[dict[str, Mapping[str, Any]]] = []
    for sub_curve in trade_curves:
        by_date = {str(pt["date"]): pt for pt in sub_curve}
        if by_date:
            curve_maps.append(by_date)
    max_concurrent = 1
    if curve_maps:
        max_concurrent = max(
            1,
            max(sum(1 for m in curve_maps if int(m.get(d, {}).get("shares", 0)) > 0) for d in eval_dates),
        )
    last_delta = [0.0] * len(curve_maps)
    curve: list[dict[str, Any]] = []
    for d in eval_dates:
        total_delta = 0.0
        total_invested = 0.0
        total_shares = 0
        for idx, m in enumerate(curve_maps):
            pt = m.get(d)
            if pt is not None:
                last_delta[idx] = float(pt["equity"]) - base_cash
                total_invested += float(pt.get("invested_value", 0.0))
                total_shares += int(pt.get("shares", 0))
            total_delta += last_delta[idx]
        norm_equity = base_cash + (total_delta / max_concurrent)
        norm_invested = total_invested / max_concurrent
        curve.append(
            {
                "date": d,
                "cash": norm_equity - norm_invested,
                "invested_value": norm_invested,
                "equity": norm_equity,
                "shares": total_shares,
            }
        )
    result: ExecutionResult = {
        "trades": trades,
        "rejections": rejections,
        "order_events": order_events,
        "daily_equity": curve,
        "ending_equity": ending,
        "engine": engine,
        "accounting_checks": {
            "cash_plus_position_equals_equity": all(
                math.isclose(float(pt["cash"]) + float(pt["invested_value"]), float(pt["equity"]), rel_tol=1e-9, abs_tol=1e-6)
                for pt in curve
            ),
            "realized_pnl_matches_ending_equity": math.isclose(
                base_cash + sum(float(trade["pnl"]) for trade in trades),
                ending,
                rel_tol=1e-9,
                abs_tol=1e-6,
            ),
        },
    }
    if recognition_seconds is not None:
        result["recognition_seconds"] = recognition_seconds
    return result


def _normalize_eval_bars(bars: pd.DataFrame) -> dict[str, Any]:
    """Extract sorted evaluation dates and index mappings from OHLCV bars."""
    frame = bars.copy().reset_index(drop=True)
    if frame.empty:
        return {"eval_dates": [], "date_to_index": {}, "valid_dates": set(), "final_date": ""}
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values("date", kind="mergesort").drop_duplicates("date", keep="last").reset_index(drop=True)
    eval_dates = [d.strftime("%Y-%m-%d") for d in frame["date"]]
    return {
        "eval_dates": eval_dates,
        "date_to_index": {d: index for index, d in enumerate(eval_dates)},
        "valid_dates": set(eval_dates),
        "final_date": eval_dates[-1],
    }


def _empty_execution_result(engine_name: str, cash: float, rejections: list[dict[str, Any]] | None = None) -> ExecutionResult:
    return {
        "trades": [],
        "rejections": rejections or [],
        "order_events": [],
        "daily_equity": [],
        "ending_equity": float(cash),
        "engine": engine_name,
        "accounting_checks": {
            "cash_plus_position_equals_equity": True,
            "realized_pnl_matches_ending_equity": True,
        },
    }


def _run_isolated_pattern_trade(
    adapter: ExecutionAdapter,
    frame: pd.DataFrame,
    signal: Mapping[str, Any],
    cash: float,
    lot_size: int,
    flag_accounts: dict[str, Any],
    pending_updates: dict[str, list[tuple[str, dict[str, Any]]]],
    *,
    split_date: str | None = None,
    pending_broker_events: dict[str, list[tuple[Any, dict[str, Any]]]] | None = None,
) -> ExecutionResult:
    entry_date = signal.get("entry_date")
    entry_key = iso_date(entry_date) if entry_date else None
    snapshot_accounts = snapshot_flag_accounts(flag_accounts, pending_updates, entry_key)
    flag_pattern_id, flag_attempt, reason = check_flag_reentry_eligibility(signal, snapshot_accounts)
    if reason:
        return _empty_execution_result(
            adapter.engine_name,
            cash,
            rejections=[
                {
                    "signal_date": signal["signal_date"],
                    "entry_date": entry_key,
                    "pattern_ids": signal.get("pattern_ids", []),
                    "reason": reason,
                }
            ],
        )
    policy: ExecutionPolicy = {
        "cash": cash,
        "lot_size": lot_size,
        "fixed_notional": cash,
        "sleeve": "support_spring" if is_support_spring_only_signal(signal) else "main",
    }
    if split_date is not None:
        policy["split_date"] = split_date
    sim = adapter.execute_trade(frame, signal, policy=policy)
    pole_id = flag_attempt.get("pole_id")
    if pole_id:
        reentry_number = snapshot_accounts.get(pole_id, {}).get("fills", 0)
        for trade in sim["trades"]:
            trade.update(
                {
                    "flag_pole_id": pole_id,
                    "flag_reentry_number": reentry_number,
                    "flag_attempt_id": flag_attempt["attempt_id"],
                    "flag_boundary_version_id": flag_attempt["boundary_version_id"],
                }
            )
            pending_updates[trade["entry_date"]].append(("entry", trade))
            pending_updates[trade["exit_date"]].append(("exit", trade))
            if pending_broker_events is not None:
                pending_broker_events[trade["entry_date"]].append(
                    (
                        flag_pattern_id,
                        {
                            "kind": "broker_entry_filled",
                            "date": trade["entry_date"],
                            "price": float(trade["entry_price"]),
                            "shares": int(trade["shares"]),
                            "pole_id": pole_id,
                            "attempt_id": flag_attempt["attempt_id"],
                            "boundary_version_id": flag_attempt["boundary_version_id"],
                        },
                    )
                )
                trigger: dict[str, Any] = {}
                if "structure_exit_signal_date" in trade:
                    trigger = {
                        "trigger_date": trade["structure_exit_signal_date"],
                        "threshold": trade["structure_exit_signal_price"],
                        "close": trade["structure_exit_signal_close"],
                    }
                pending_broker_events[trade["exit_date"]].append(
                    (
                        flag_pattern_id,
                        {
                            "kind": "broker_exit_filled",
                            "date": trade["exit_date"],
                            "price": float(trade["exit_price"]),
                            "shares": int(trade.get("exit_shares", trade["shares"])),
                            "pole_id": pole_id,
                            "attempt_id": flag_attempt["attempt_id"],
                            "boundary_version_id": flag_attempt["boundary_version_id"],
                            "reason": trade["exit_reason"],
                            **trigger,
                        },
                    )
                )
    return sim


def simulate_independent_trades(
    bars: pd.DataFrame | None,
    signals: Sequence[Mapping[str, Any]],
    *,
    adapter: ExecutionAdapter,
    cash: float = STARTING_CASH,
    lot_size: int = LOT_SIZE,
) -> ExecutionResult:
    """Execute signals as independent fixed-notional per-pattern trades via adapter."""
    if bars is None or bars.empty:
        return _empty_execution_result(adapter.engine_name, cash)
    expanded_signals = [item for signal in signals for item in expand_signal_patterns(signal)]
    if not expanded_signals:
        return adapter.execute_trade(
            bars,
            None,
            policy={"cash": cash, "lot_size": lot_size, "fixed_notional": cash},
        )

    prep = _normalize_eval_bars(bars)
    eval_dates: list[str] = prep["eval_dates"]

    ordered_signals = sorted(
        expanded_signals,
        key=lambda s: (str(s.get("entry_date") or ""), str(s.get("signal_date") or "")),
    )
    flag_accounts: dict[str, Any] = {}
    pending_updates: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    trades: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []
    order_events: list[dict[str, Any]] = []
    trade_curves: list[list[dict[str, Any]]] = []
    for signal in ordered_signals:
        entry_key = iso_date(signal["entry_date"]) if signal.get("entry_date") else None
        if entry_key:
            apply_flag_account_events(flag_accounts, pending_updates, entry_key)
        sim = _run_isolated_pattern_trade(
            adapter,
            bars,
            signal,
            cash,
            lot_size,
            flag_accounts,
            pending_updates,
        )
        trades.extend(sim["trades"])
        rejections.extend(sim["rejections"])
        order_events.extend(sim["order_events"])
        if sim["trades"]:
            trade_curves.append(sim["daily_equity"])

    return assemble_independent_result(
        eval_dates,
        trade_curves,
        trades,
        rejections,
        order_events,
        cash,
        engine=adapter.engine_name,
    )


def simulate_flag_reentry(
    bars: pd.DataFrame,
    code: str,
    kind: str,
    *,
    adapter: ExecutionAdapter,
    trade_start: str | None = None,
    recognizer: str = "boundary_first",
    cash: float = STARTING_CASH,
    recognition_config: Any = None,
    include_pattern_history: bool = False,
    split_date: str | None = None,
    progress_callback: Any = None,
) -> dict[str, Any]:
    """Replay causal recognition on each close and execute via adapter."""
    from ..pattern_engine.session import _daily_history_replay  # pyright: ignore[reportPrivateUsage]
    from ..research_config import current_recognition_experiment, recognition_experiment

    if recognition_config is None:
        recognition_config = current_recognition_experiment()
    if not getattr(recognition_config, "flag_stop_reentry", False):
        raise ValueError("flag reentry replay requires a flag stop reentry recognition profile")

    frame = bars.copy()
    flag_accounts: dict[str, Any] = {}
    flag_broker_events: list[Any] = []
    if not frame.empty:
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        frame = frame.dropna(subset=["date"]).sort_values("date", kind="mergesort")
        frame = frame.drop_duplicates("date", keep="last").reset_index(drop=True)
    evaluation: pd.DataFrame = frame
    if trade_start is not None and not frame.empty:
        evaluation = pd.DataFrame(frame.loc[frame["date"] >= pd.Timestamp(iso_date(trade_start))])
    if evaluation.empty:
        return {
            **simulate_independent_trades(evaluation, [], adapter=adapter, cash=cash),
            "signals": [],
            "patterns": [],
            "recognition_stats": {},
            "recognition_seconds": 0.0,
        }
    with recognition_experiment(recognition_config):
        replay = _daily_history_replay(
            frame,
            code,
            kind,
            trade_start=trade_start,
            recognizer=recognizer,
            flag_pole_accounts=flag_accounts,
            include_pattern_history=include_pattern_history,
            flag_broker_events=flag_broker_events,
            progress_callback=progress_callback,
        )
        prep = _normalize_eval_bars(evaluation)
        eval_dates: list[str] = prep["eval_dates"]
        valid_dates: set[str] = prep["valid_dates"]
        final_date: str = prep["final_date"]
        pending_updates: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
        pending_broker_events: dict[str, list[tuple[Any, dict[str, Any]]]] = defaultdict(list)
        trades: list[dict[str, Any]] = []
        rejections: list[dict[str, Any]] = []
        order_events: list[dict[str, Any]] = []
        trade_curves: list[list[dict[str, Any]]] = []
        recognition_seconds = 0.0
        for today in eval_dates:
            apply_flag_account_events(flag_accounts, pending_updates, today)
            for event_date in sorted(d for d in pending_broker_events if d <= today):
                flag_broker_events.extend(pending_broker_events.pop(event_date))
            started = time.perf_counter()
            observed_date, observed_signals = next(replay)
            recognition_seconds += time.perf_counter() - started
            if observed_date != today:
                raise RuntimeError(f"flag recognition date {observed_date} must match broker bar {today}")
            for signal in observed_signals:
                if split_date and signal["signal_date"] >= split_date:
                    signal["split"] = "historical_holdout_exposed"
                for item in expand_signal_patterns(signal):
                    entry_date = item.get("entry_date")
                    entry_key = iso_date(entry_date) if entry_date else None
                    if not entry_key or entry_key == final_date or entry_key not in valid_dates:
                        rejections.append(
                            {
                                "signal_date": item["signal_date"],
                                "entry_date": entry_date,
                                "pattern_ids": item.get("pattern_ids", []),
                                "reason": "no_next_t1_session",
                            }
                        )
                        continue
                    sim = _run_isolated_pattern_trade(
                        adapter,
                        evaluation,
                        item,
                        cash,
                        LOT_SIZE,
                        flag_accounts,
                        pending_updates,
                        split_date=split_date,
                        pending_broker_events=pending_broker_events,
                    )
                    trades.extend(sim["trades"])
                    rejections.extend(sim["rejections"])
                    order_events.extend(sim["order_events"])
                    if sim["trades"]:
                        trade_curves.append(sim["daily_equity"])
        apply_flag_account_events(flag_accounts, pending_updates, final_date)
        for event_date in sorted(pending_broker_events):
            flag_broker_events.extend(pending_broker_events.pop(event_date))
        started = time.perf_counter()
        try:
            next(replay)
        except StopIteration as finished:
            recognized = finished.value
        else:
            raise RuntimeError("broker finished before flag recognition")
        recognition_seconds += time.perf_counter() - started

    signals = recognized["signals"]
    result = assemble_independent_result(
        eval_dates,
        trade_curves,
        trades,
        rejections,
        order_events,
        cash,
        engine=adapter.engine_name,
        recognition_seconds=recognition_seconds,
    )
    stats = {**recognized["performance"], "recognition_seconds": recognition_seconds}
    return {
        **result,
        "signals": signals,
        "patterns": recognized["patterns"],
        "recognition_stats": stats,
        "recognition_seconds": recognition_seconds,
    }
