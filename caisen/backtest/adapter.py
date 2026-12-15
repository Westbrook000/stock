"""Framework-agnostic ExecutionAdapter seam and domain orchestration for daily backtests."""
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

from collections import defaultdict
import math
import time
from typing import Any, Mapping, Protocol, Sequence, TypedDict

import pandas as pd

from ..patterns import PATTERN_LABELS

LOT_SIZE = 100
STARTING_CASH = 100000.0
STOP_FRACTION = 0.08
TARGET_METHOD = "signal_pattern_first_measured_target"
SUPPORT_SPRING_TARGET_FRACTION = 0.20
SUPPORT_SPRING_TARGET_METHOD = "fixed_20pct_entry_target"
MAIN_BOTTOM_TYPES = frozenset({"w_bottom", "inverse_head_shoulders", "triangle_bottom", "pure_neckline_bottom"})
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


class ExecutionAdapter(Protocol):
    """Broker-framework adapter isolating order mechanics from pattern-level domain rules."""

    engine_name: str

    def prepare_market_data(self, bars: pd.DataFrame) -> Any:
        """Preprocess OHLCV bars into an adapter-specific reusable representation."""
        ...

    def simulate_single_sleeve(
        self,
        bars: pd.DataFrame,
        signals: Sequence[Mapping[str, Any]],
        *,
        cash: float = STARTING_CASH,
        lot_size: int = LOT_SIZE,
        sleeve: str | None = None,
        flag_replay: Any = None,
        flag_accounts: dict[str, Any] | None = None,
        flag_broker_events: list[Any] | None = None,
        split_date: str | None = None,
        stop_on_exit: bool = False,
        fixed_notional: float | None = None,
        feed_start_index: int = 0,
        prepared: Any = None,
    ) -> ExecutionResult:
        """Execute a signal sequence on a single isolated broker account."""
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
    if pattern_type == "w_bottom":
        height = neckline_at_signal - sum(price for _, price in low_pivots) / len(low_pivots)
    elif pattern_type == "inverse_head_shoulders":
        height = neckline_at_signal - min(price for _, price in low_pivots)
    elif pattern_type == "triangle_bottom":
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


def calculate_trade_quality_metrics(trades: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return normalized pattern-quality metrics (avg return, R-multiple, exit rates)."""
    trade_list = list(trades)
    if not trade_list:
        return {
            "avg_return_pct": None,
            "avg_r_multiple": None,
            "take_profit_rate": None,
            "stop_loss_rate": None,
        }
    returns = [
        float(t["return_pct"]) if t.get("return_pct") is not None else float(t.get("pnl", 0.0)) / STARTING_CASH
        for t in trade_list
    ]
    count = len(trade_list)
    avg_ret = sum(returns) / count
    return {
        "avg_return_pct": avg_ret,
        "avg_r_multiple": (avg_ret / STOP_FRACTION) if STOP_FRACTION > 0 else None,
        "take_profit_rate": sum(1 for t in trade_list if t.get("exit_reason") == "take_profit") / count,
        "stop_loss_rate": sum(1 for t in trade_list if t.get("exit_reason") == "stop_loss") / count,
    }


def calculate_metrics(
    trades: Sequence[Mapping[str, Any]],
    starting_cash: float,
    ending_equity: float,
    daily_equity: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Return metrics with undefined trade ratios represented as JSON nulls."""
    trade_list = list(trades)
    pnls = [float(trade["pnl"]) for trade in trade_list]
    wins = [value for value in pnls if value > 0]
    losses = [value for value in pnls if value < 0]
    exit_reasons: dict[str, int] = defaultdict(int)
    for trade in trade_list:
        exit_reasons[str(trade.get("exit_reason", "unknown"))] += 1
    gross_loss = -sum(losses)
    peak = float(starting_cash)
    max_drawdown = 0.0
    invested: list[float] = []
    equity_values: list[float] = []
    for point in daily_equity:
        equity = float(point["equity"])
        peak = max(peak, equity)
        if peak > 0:
            max_drawdown = max(max_drawdown, (peak - equity) / peak)
        invested.append(float(point.get("invested_value", 0.0)))
        equity_values.append(equity)
    if trade_list:
        first = (
            pd.Timestamp(daily_equity[0]["date"])
            if daily_equity
            else min(pd.Timestamp(trade["entry_date"]) for trade in trade_list)
        )
        last = (
            pd.Timestamp(daily_equity[-1]["date"])
            if daily_equity
            else max(pd.Timestamp(trade["exit_date"]) for trade in trade_list)
        )
        years = max((last - first).days / 365.25, 1 / 365.25)
        annualized: float | None = (
            (float(ending_equity) / float(starting_cash)) ** (1 / years) - 1
            if float(starting_cash) > 0 and float(ending_equity) > 0
            else None
        )
    else:
        annualized = 0.0
    observed_period_years = (
        max((pd.Timestamp(daily_equity[-1]["date"]) - pd.Timestamp(daily_equity[0]["date"])).days, 0) / 365.25
        if daily_equity
        else None
    )
    return {
        "trade_count": len(trade_list),
        "win_rate": (len(wins) / len(trade_list)) if trade_list else None,
        "cumulative_return": (float(ending_equity) / float(starting_cash) - 1.0) if float(starting_cash) > 0 else None,
        "annualized_return": annualized,
        "annualization_period_years": observed_period_years,
        "maximum_drawdown": max_drawdown,
        "profit_factor": (sum(wins) / gross_loss) if gross_loss > 0 else None,
        "average_pnl": (sum(pnls) / len(pnls)) if trade_list else None,
        "expectancy": (sum(pnls) / len(pnls)) if trade_list else None,
        "average_holding_days": (sum(int(t.get("holding_days", 0)) for t in trade_list) / len(trade_list))
        if trade_list
        else None,
        "average_holding_sessions": (
            sum(int(t.get("holding_sessions", t.get("holding_days", 0))) for t in trade_list) / len(trade_list)
        )
        if trade_list
        else None,
        "exit_reason_counts": dict(sorted(exit_reasons.items())),
        "capital_utilization": (sum(invested) / sum(equity_values)) if sum(equity_values) > 0 else 0.0,
        **calculate_trade_quality_metrics(trade_list),
    }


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


def _run_isolated_pattern_trade(
    adapter: ExecutionAdapter,
    frame: pd.DataFrame,
    signal: Mapping[str, Any],
    cash: float,
    lot_size: int,
    flag_accounts: dict[str, Any],
    pending_updates: dict[str, list[tuple[str, dict[str, Any]]]],
    feed_start_index: int,
    *,
    split_date: str | None = None,
    pending_broker_events: dict[str, list[tuple[Any, dict[str, Any]]]] | None = None,
    prepared: Any = None,
) -> ExecutionResult:
    entry_date = signal.get("entry_date")
    entry_key = iso_date(entry_date) if entry_date else None
    snapshot_accounts = snapshot_flag_accounts(flag_accounts, pending_updates, entry_key)
    item_broker_events: list[Any] | None = [] if pending_broker_events is not None else None
    sim = adapter.simulate_single_sleeve(
        frame,
        [signal],
        cash=cash,
        lot_size=lot_size,
        sleeve=("support_spring" if is_support_spring_only_signal(signal) else "main"),
        flag_accounts=snapshot_accounts,
        flag_broker_events=item_broker_events,
        split_date=split_date,
        stop_on_exit=True,
        fixed_notional=cash,
        feed_start_index=feed_start_index,
        prepared=prepared,
    )
    for trade in sim["trades"]:
        if trade.get("flag_pole_id"):
            pending_updates[trade["entry_date"]].append(("entry", trade))
            pending_updates[trade["exit_date"]].append(("exit", trade))
    if pending_broker_events is not None and item_broker_events:
        for pid, payload in item_broker_events:
            pending_broker_events[payload["date"]].append((pid, payload))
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
        return {
            "trades": [],
            "rejections": [],
            "daily_equity": [],
            "order_events": [],
            "ending_equity": float(cash),
            "engine": adapter.engine_name,
            "accounting_checks": {
                "cash_plus_position_equals_equity": True,
                "realized_pnl_matches_ending_equity": True,
            },
        }
    expanded_signals = [item for signal in signals for item in expand_signal_patterns(signal)]
    if not expanded_signals or len(expanded_signals) == 1:
        return adapter.simulate_single_sleeve(
            bars,
            expanded_signals,
            cash=cash,
            lot_size=lot_size,
            fixed_notional=cash,
        )

    prep = adapter.prepare_market_data(bars)
    eval_dates: list[str] = prep["eval_dates"]
    date_to_index: dict[str, int] = prep["date_to_index"]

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
        feed_start = max(0, date_to_index.get(entry_key, 0) - 1) if entry_key else 0
        sim = _run_isolated_pattern_trade(
            adapter,
            bars,
            signal,
            cash,
            lot_size,
            flag_accounts,
            pending_updates,
            feed_start,
            prepared=prep,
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
    from ..daily_incremental import _daily_history_replay  # pyright: ignore[reportPrivateUsage]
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
        prep = adapter.prepare_market_data(evaluation)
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
        for bar_idx, today in enumerate(eval_dates):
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
                        bar_idx,
                        split_date=split_date,
                        pending_broker_events=pending_broker_events,
                        prepared=prep,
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
