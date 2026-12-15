"""Causal fixed 8% stop / measured-pattern-target replay.

Each code/timeframe is an isolated cash account. Signal discovery is causal:
the recognizer only sees bars available at that observation, while retaining
the full observed prefix as background for its quality gates.
"""

from __future__ import annotations

from copy import deepcopy
import math
import time
from collections import defaultdict

import pandas as pd
import backtrader as bt

from .backtest import (
    BacktraderExecutionAdapter,
    calculate_metrics,
    calculate_trade_quality_metrics,
    expand_signal_patterns as _expand_signal_patterns,
    select_measured_target as _select_measured_target,
    simulate_flag_reentry,
    simulate_independent_trades,
)
from .market import aggregate_weekly, default_china_calendar
from .patterns import PATTERN_LABELS, _at, flag_structure_exit_buffer
from .migration import migration_status


STRATEGY_VERSION_V1 = "pattern_fixed_8_20_v1"
STRATEGY_VERSION_V2 = "pattern_fixed_8_20_main_parent_v2"
STRATEGY_VERSION = "daily_four_patterns_measured_target_v2"
SUPPORTED_STRATEGY_VERSIONS = frozenset({STRATEGY_VERSION})
MAIN_BOTTOM_TYPES = {"w_bottom", "inverse_head_shoulders", "triangle_bottom", "pure_neckline_bottom"}
PATTERN_TYPES = set(MAIN_BOTTOM_TYPES) | {"bull_flag", "triangle_top"}
LOT_SIZE = 100
STARTING_CASH = 100000.0
STOP_FRACTION = 0.08
TARGET_FRACTION = None
TARGET_METHOD = "signal_pattern_first_measured_target"
SUPPORT_SPRING_TARGET_FRACTION = 0.20
SUPPORT_SPRING_TARGET_METHOD = "fixed_20pct_entry_target"
EXPERIMENT_BASELINE = "baseline_four_type_v1"
EXPERIMENT_OPEN_ADMISSION = "open_admission_four_tags_v1"
EXPERIMENT_NECKLINE_MIN3 = "neckline_min3_v1"
EXPERIMENT_NECKLINE_SPAN_FIRST = "neckline_span_first_v1"
EXPERIMENT_PATTERN_TYPES = frozenset(PATTERN_TYPES)


def _iso(value):
    return pd.Timestamp(value).date().isoformat()


def calculate_trade_quality_metrics(trades):
    """Return normalized pattern-quality metrics (avg return, R-multiple, exit rates)."""
    trades = list(trades)
    if not trades:
        return {
            "avg_return_pct": None,
            "avg_r_multiple": None,
            "take_profit_rate": None,
            "stop_loss_rate": None,
        }
    returns = [
        float(t["return_pct"]) if t.get("return_pct") is not None else float(t.get("pnl", 0.0)) / STARTING_CASH
        for t in trades
    ]
    count = len(trades)
    avg_ret = sum(returns) / count
    return {
        "avg_return_pct": avg_ret,
        "avg_r_multiple": (avg_ret / STOP_FRACTION) if STOP_FRACTION > 0 else None,
        "take_profit_rate": sum(1 for t in trades if t.get("exit_reason") == "take_profit") / count,
        "stop_loss_rate": sum(1 for t in trades if t.get("exit_reason") == "stop_loss") / count,
    }


def calculate_metrics(trades, starting_cash, ending_equity, daily_equity):
    """Return metrics with undefined trade ratios represented as JSON nulls."""
    trades = list(trades)
    pnls = [float(trade["pnl"]) for trade in trades]
    wins = [value for value in pnls if value > 0]
    losses = [value for value in pnls if value < 0]
    exit_reasons = defaultdict(int)
    for trade in trades:
        exit_reasons[str(trade.get("exit_reason", "unknown"))] += 1
    gross_loss = -sum(losses)
    peak = float(starting_cash)
    max_drawdown = 0.0
    invested = []
    equity_values = []
    for point in daily_equity:
        equity = float(point["equity"])
        peak = max(peak, equity)
        if peak > 0:
            max_drawdown = max(max_drawdown, (peak - equity) / peak)
        invested.append(float(point.get("invested_value", 0.0)))
        equity_values.append(equity)
    if trades:
        first = pd.Timestamp(daily_equity[0]["date"]) if daily_equity else min(pd.Timestamp(trade["entry_date"]) for trade in trades)
        last = pd.Timestamp(daily_equity[-1]["date"]) if daily_equity else max(pd.Timestamp(trade["exit_date"]) for trade in trades)
        years = max((last - first).days / 365.25, 1 / 365.25)
        annualized = ((float(ending_equity) / float(starting_cash)) ** (1 / years) - 1
                      if float(starting_cash) > 0 and float(ending_equity) > 0 else None)
    else:
        annualized = 0.0
    observed_period_years = (max((pd.Timestamp(daily_equity[-1]["date"]) - pd.Timestamp(daily_equity[0]["date"])).days, 0) / 365.25
                             if daily_equity else None)
    return {
        "trade_count": len(trades),
        "win_rate": (len(wins) / len(trades)) if trades else None,
        "cumulative_return": (float(ending_equity) / float(starting_cash) - 1.0)
        if float(starting_cash) > 0 else None,
        "annualized_return": annualized,
        "annualization_period_years": observed_period_years,
        "maximum_drawdown": max_drawdown,
        "profit_factor": (sum(wins) / gross_loss) if gross_loss > 0 else (None if not wins else None),
        "average_pnl": (sum(pnls) / len(pnls)) if trades else None,
        "expectancy": (sum(pnls) / len(pnls)) if trades else None,
        "average_holding_days": (sum(int(t.get("holding_days", 0)) for t in trades) / len(trades)) if trades else None,
        "average_holding_sessions": (sum(int(t.get("holding_sessions", t.get("holding_days", 0))) for t in trades) / len(trades)) if trades else None,
        "exit_reason_counts": dict(sorted(exit_reasons.items())),
        "capital_utilization": (sum(invested) / sum(equity_values)) if sum(equity_values) > 0 else 0.0,
        **calculate_trade_quality_metrics(trades),
    }


def _pattern_value(pattern, code):
    for item in pattern.get("evidence", []) or []:
        if isinstance(item, dict) and item.get("code") == code:
            return item.get("value") or {}
    return {}


def _signal_pattern_payloads(signal):
    """Recover full snapshots only by the exact pattern id carried by the signal."""
    snapshots = {}
    for pattern in signal.get("patterns", []) or []:
        if isinstance(pattern, dict) and pattern.get("pattern_id"):
            snapshots[str(pattern["pattern_id"])] = pattern
    pattern = signal.get("pattern")
    if isinstance(pattern, dict) and pattern.get("pattern_id"):
        snapshots[str(pattern["pattern_id"])] = pattern
    primary_id = signal.get("primary_pattern_id") or signal.get("pattern_id")
    if not primary_id and isinstance(pattern, dict):
        primary_id = pattern.get("pattern_id")
    if not primary_id:
        primary_id = next(iter(signal.get("pattern_ids", []) or []), None)
    if not primary_id:
        primary_id = next((item.get("pattern_id") for item in signal.get("pattern_tags", []) or []
                           if isinstance(item, dict)), None)
    if not primary_id:
        return []
    return [(str(primary_id), snapshots.get(str(primary_id)))]


def _signal_global_index(pattern, signal_date, bars, date_to_index):
    value = pattern.get("confirmed_at")
    try:
        if value is not None and math.isfinite(float(value)):
            return int(value)
    except (TypeError, ValueError):
        pass
    breakout = _pattern_value(pattern, "neckline_breakout")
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


def _fixed_20pct_target_payload(pattern, entry_price):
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


def _measured_pattern_target(pattern, signal, bars, date_to_index):
    """Return an active frozen target or a bull-flag target that awaits its high break."""
    pattern_type = pattern.get("pattern_type")
    if pattern_type == "triangle_top" and pattern.get("direction") != "bullish":
        return None
    if pattern.get("direction") not in (None, "bullish"):
        return None
    signal_date = str(signal.get("signal_date"))[:10]
    breakout = _pattern_value(pattern, "neckline_breakout")
    if pattern_type == "support_spring":
        try:
            ref_entry = float(signal.get("entry_price") or 0.0)
        except (TypeError, ValueError):
            ref_entry = 0.0
        return _fixed_20pct_target_payload(pattern, ref_entry)
    if pattern_type == "bull_flag":
        flag = _pattern_value(pattern, "flag_breakout")
        geometry = _pattern_value(pattern, "flag_geometry")
        points = pattern.get("key_points", {}) or {}
        anchors = geometry.get("anchors") or []
        try:
            wave_low = float(points["pivot_1"])
            first_wave_high = float(flag.get("prior_high", points.get("pivot_2")))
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
        exit_evidence = {"structure_exit_price": float(structure_exit)} if structure_exit is not None else {}
        if dynamic_exit := flag.get("dynamic_structure_exit"):
            exit_evidence["dynamic_structure_exit"] = dynamic_exit
        if flag.get("measured_target_locked") is True:
            return {"price": None, "status": "pending_prior_high",
                    "source_pattern_id": pattern.get("pattern_id"),
                    "method": "bull_flag_pullback_low_plus_first_wave_impulse",
                    "first_wave_high": first_wave_high, "pullback_low": pullback_low,
                    "impulse": impulse, **exit_evidence}
        return {"price": pullback_low + impulse, "status": "active",
                "source_pattern_id": pattern.get("pattern_id"),
                "method": "bull_flag_pullback_low_plus_first_wave_impulse",
                "unlocked_date": flag.get("target_unlocked_date") or signal_date,
                "first_wave_high": first_wave_high, "pullback_low": pullback_low,
                "impulse": impulse, **exit_evidence}

    stored = _pattern_value(pattern, "targets")
    prices = stored.get("prices") or []
    try:
        target = float(prices[0])
        if stored.get("available") is not False and math.isfinite(target) and target > 0:
            return {"price": target, "status": "active", "source_pattern_id": pattern.get("pattern_id"),
                    "method": "stored_frozen_pattern_measured_target"}
    except (IndexError, TypeError, ValueError):
        pass

    points = pattern.get("key_points", {}) or {}
    low_pivots = []
    for key, price in points.items():
        if not key.startswith("pivot_") or not key[6:].isdigit():
            continue
        number = key[6:]
        if points.get("pivot_%s_kind" % number) != "low":
            continue
        try:
            low_pivots.append((int(points["pivot_%s_index" % number]), float(price)))
        except (KeyError, TypeError, ValueError):
            continue
    low_pivots.sort()
    line = pattern.get("neckline") or _pattern_value(pattern, "main_structure").get("neckline")
    signal_index = _signal_global_index(pattern, signal_date, bars, date_to_index)
    if not low_pivots or not isinstance(line, dict) or signal_index is None:
        return None
    try:
        slope, intercept = float(line["slope"]), float(line["intercept"])
        signal_close = (float(bars.iloc[date_to_index[signal_date]].close)
                        if signal_date in date_to_index else float(breakout["close"]))
        frozen_neckline = breakout.get("frozen_neckline")
        neckline_at_signal = (float(frozen_neckline) if frozen_neckline is not None
                              else slope * signal_index + intercept)
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    if pattern_type == "w_bottom":
        height = neckline_at_signal - sum(price for _, price in low_pivots) / len(low_pivots)
    elif pattern_type == "inverse_head_shoulders":
        height = neckline_at_signal - min(price for _, price in low_pivots)
    elif pattern_type == "triangle_bottom":
        lower_slope = ((low_pivots[-1][1] - low_pivots[0][1]) /
                       (low_pivots[-1][0] - low_pivots[0][0])
                       if low_pivots[-1][0] != low_pivots[0][0] else 0.0)
        lower_intercept = low_pivots[0][1] - lower_slope * low_pivots[0][0]
        first_trough = int(points.get("first_trough_index", low_pivots[0][0]))
        height = (slope * first_trough + intercept) - (lower_slope * first_trough + lower_intercept)
    elif pattern_type == "pure_neckline_bottom":
        support_lower = _pattern_value(pattern, "main_structure").get("support_lower")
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
    return {"price": target, "status": "active", "source_pattern_id": pattern.get("pattern_id"),
            "method": "signal_close_plus_frozen_structure_height"}


def _select_measured_target(signal, entry_price, bars, date_to_index):
    pending = None
    invalid = False
    for pattern_id, pattern in _signal_pattern_payloads(signal):
        if not isinstance(pattern, dict) or str(pattern.get("pattern_id")) != pattern_id:
            continue
        if pattern.get("pattern_type") == "support_spring" and pattern.get("direction") in (None, "bullish"):
            fixed_target = _fixed_20pct_target_payload(pattern, entry_price)
            if fixed_target is not None:
                return fixed_target
            continue
        measured = _measured_pattern_target(pattern, signal, bars, date_to_index)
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
    return {"price": None, "status": "invalid" if invalid else "missing",
            "source_pattern_id": None, "method": TARGET_METHOD}


class _FixedRiskRewardStrategy(bt.Strategy):
    params = (("signals", None), ("lot_size", LOT_SIZE), ("last_date", None),
              ("bars", None), ("date_to_index", None), ("flag_replay", None),
              ("flag_accounts", None), ("flag_broker_events", None), ("split_date", None),
              ("stop_on_exit", False), ("fixed_notional", None))

    def __init__(self):
        self.bars = self.p.bars
        self.date_to_index = self.p.date_to_index
        self.by_entry = defaultdict(list)
        for signal in self.p.signals:
            self.by_entry[_iso(signal["entry_date"])].append(dict(signal))
        self.order_meta = {}
        self.pending = None
        self.exit_orders = {}
        self.position_meta = None
        self.previous_structure_atr = None
        self.previous_structure_close = None
        self.flag_pole_accounts = self.p.flag_accounts if self.p.flag_accounts is not None else {}
        self.flag_position_pattern_id = None
        self.trades = []
        self.rejections = []
        self.order_events = []
        self.curve = []
        self.recognition_seconds = 0.0
        self._stop_after_exit = False

    def _cancel_exit_orders(self, exclude_ref=None):
        for ref, order in list(self.exit_orders.items()):
            if exclude_ref is not None and ref == exclude_ref:
                continue
            if order.alive():
                self.cancel(order)
        self.exit_orders.clear()

    def next_open(self):
        if self._stop_after_exit and not self.exit_orders and self.position.size == 0:
            self.env.runstop()
            return
        today = self.data.datetime.date(0).isoformat()
        if self.position.size == 0 and self.exit_orders:
            self._cancel_exit_orders()
        if self.position.size and self.position_meta and self.position_meta.pop("structure_exit_pending", False):
            if float(self.data.open[0]) > self.position_meta["stop_price"]:
                # Orders submitted after yesterday's entry may still be in the
                # submission queue. Accept them before trying to cancel them.
                self.broker.check_submitted()
                self._cancel_exit_orders()
                order = self.close(exectype=bt.Order.Market)
                self.pending = order.ref
                self.order_meta[order.ref] = {"role": "structure_exit"}
                return
        if self.position.size and self.position_meta and self.position_meta.get("target_overshot"):
            if float(self.data.open[0]) <= self.position_meta["stop_price"]:
                # Preserve the stop's gap fill when the next open crosses it.
                self.position_meta["target_overshot"] = False
            else:
                self._cancel_exit_orders()
                order = self.close(exectype=bt.Order.Market)
                self.pending = order.ref
                self.order_meta[order.ref] = {"role": "measured_target_already_passed"}
                self.position_meta["target_overshot"] = False
                return
        if self.position.size:
            return
        if self.pending:
            return
        for signal in self.by_entry.get(today, []):
            flag_pattern_id, flag_attempt = next((
                (pattern_id, _pattern_value(pattern, "flag_reentry"))
                for pattern_id, pattern in _signal_pattern_payloads(signal)
                if isinstance(pattern, dict) and pattern.get("pattern_type") == "bull_flag"
            ), (None, {}))
            account = self.flag_pole_accounts.get(flag_attempt.get("pole_id"))
            if account is not None:
                reason = None
                if account["fills"] >= 3:
                    reason = "flag_reentry_limit"
                elif account.get("exit_reason") not in {"stop_loss", "structure_exit"}:
                    reason = "flag_reentry_prior_exit_not_stop"
                elif flag_attempt["rail_known_at"] < account["exit_date"]:
                    reason = "flag_reentry_rail_predates_exit"
                elif signal["signal_date"] <= account["exit_date"]:
                    reason = "flag_reentry_confirmation_not_after_exit"
                if reason:
                    self.rejections.append({"signal_date": signal["signal_date"], "entry_date": today,
                                            "pattern_ids": signal.get("pattern_ids", []), "reason": reason})
                    continue
            opening = float(self.data.open[0])
            measured = _select_measured_target(signal, opening, self.bars,
                                               self.date_to_index)
            if measured["status"] == "missing":
                self.rejections.append({"signal_date": signal["signal_date"], "entry_date": today,
                                        "pattern_ids": signal.get("pattern_ids", []),
                                        "reason": "missing_measured_target"})
                continue
            if measured["status"] == "invalid":
                self.rejections.append({"signal_date": signal["signal_date"], "entry_date": today,
                                        "pattern_ids": signal.get("pattern_ids", []),
                                        "reason": "measured_target_not_above_entry"})
                continue
            lot = int(signal.get("lot_size", self.p.lot_size))
            notional = float(self.p.fixed_notional) if self.p.fixed_notional is not None else float(self.broker.getcash())
            shares = int(min(notional, float(self.broker.getcash())) // (opening * lot)) * lot
            if shares <= 0:
                self.rejections.append({"signal_date": signal["signal_date"], "entry_date": today,
                                        "pattern_ids": signal.get("pattern_ids", []), "reason": "insufficient_cash"})
                continue
            order = self.buy(size=shares, exectype=bt.Order.Market)
            self.pending = order.ref
            self.order_meta[order.ref] = {"role": "entry", "signal": signal, "shares": shares,
                                          "signal_date": signal["signal_date"],
                                          "measured_target": measured, "flag_attempt": flag_attempt,
                                          "flag_pattern_id": flag_pattern_id}
            break

    def next(self):
        today = self.data.datetime.date(0).isoformat()
        if self.p.flag_replay is not None and len(self) <= len(self.bars):
            started = time.perf_counter()
            observed_date, observed_signals = next(self.p.flag_replay)
            self.recognition_seconds += time.perf_counter() - started
            if observed_date != today:
                raise RuntimeError(f"flag recognition date {observed_date} must match broker bar {today}")
            for signal in observed_signals:
                if self.p.split_date and signal["signal_date"] >= self.p.split_date:
                    signal["split"] = "historical_holdout_exposed"
                if _is_support_spring_only_signal(signal):
                    continue
                entry_date = signal.get("entry_date")
                if not entry_date or entry_date == self.p.last_date:
                    self.rejections.append({"signal_date": signal["signal_date"], "entry_date": entry_date,
                                            "pattern_ids": signal.get("pattern_ids", []),
                                            "reason": "no_next_t1_session"})
                else:
                    self.by_entry[entry_date].append(signal)
        if self.position.size == 0 and self.exit_orders:
            self._cancel_exit_orders()
        if today == self.p.last_date and self.position.size:
            self._cancel_exit_orders()
            # Enable close-on-close only for this final liquidation order.
            self.broker.set_coc(True)
            order = self.close(exectype=bt.Order.Market)
            self.pending = order.ref
            self.order_meta[order.ref] = {"role": "end_of_period"}
        elif self.position.size and self.position_meta:
            self._advance_position_at_close(today)
        close = float(self.data.close[0])
        invested_value = float(self.position.size) * close
        self.curve.append({"date": today, "cash": float(self.broker.getcash()),
                           "invested_value": invested_value,
                           "equity": float(self.broker.getcash()) + invested_value,
                           "shares": int(self.position.size)})

    def _advance_position_at_close(self, today):
        target_meta = self.position_meta
        close = float(self.data.close[0])
        structure_exit = target_meta.get("structure_exit_price")
        dynamic_exit = target_meta.get("dynamic_structure_exit")
        if dynamic_exit:
            sessions_since_entry = len(self) - 1 - target_meta.get("entry_bar_offset", target_meta["entry_index"])
            rail_index = dynamic_exit["confirmation_index"] + 1 + sessions_since_entry
            previous_atr = self.previous_structure_atr
            structure_exit = _at(dynamic_exit["upper_rail"], rail_index) - flag_structure_exit_buffer(
                previous_atr, dynamic_exit["tick_size"])
            high, low = float(self.data.high[0]), float(self.data.low[0])
            previous_close = self.previous_structure_close
            true_range = max(high - low, abs(high - previous_close), abs(low - previous_close))
            self.previous_structure_atr += (true_range - previous_atr) / 14.0
            self.previous_structure_close = close
        if structure_exit is not None and close < structure_exit:
            target_meta["structure_exit_pending"] = True
            if dynamic_exit:
                target_meta.update({"structure_exit_signal_date": today,
                                    "structure_exit_signal_price": structure_exit,
                                    "structure_exit_signal_close": close})
            return
        if target_meta.get("measured_target_status") != "pending_prior_high":
            return
        if close <= target_meta["first_wave_high"]:
            if structure_exit is not None:
                target_meta["pullback_low"] = min(target_meta["pullback_low"], float(self.data.low[0]))
            return
        target = target_meta["pullback_low"] + target_meta["impulse"]
        target_meta.update({"target_price": float(target), "measured_target_price": float(target),
                            "measured_target_status": "active",
                            "measured_target_unlocked_date": today})
        if structure_exit is None and target <= close:
            target_meta["target_overshot"] = True
        else:
            stop = next((order for order in self.exit_orders.values()
                         if self.order_meta.get(order.ref, {}).get("role") == "stop_loss"), None)
            limit = self.sell(size=target_meta["shares"], exectype=bt.Order.Limit,
                              price=target, oco=stop)
            self.exit_orders[limit.ref] = limit
            self.order_meta[limit.ref] = {"role": "take_profit"}

    def _record_flag_fill(self, kind, order, date, **details):
        if self.p.flag_broker_events is None:
            return
        entry = self.position_meta
        self.p.flag_broker_events.append((self.flag_position_pattern_id, {
            "kind": kind, "date": date, "price": float(order.executed.price),
            "shares": abs(int(order.executed.size)), "pole_id": entry["flag_pole_id"],
            "attempt_id": entry["flag_attempt_id"],
            "boundary_version_id": entry["flag_boundary_version_id"], **details,
        }))

    def notify_order(self, order):
        meta = self.order_meta.get(order.ref)
        if not meta:
            return
        if order.status in (order.Submitted, order.Accepted):
            if (meta["role"] in ("stop_loss", "take_profit")
                    and (self.position.size == 0 or order.ref not in self.exit_orders)):
                self.cancel(order)
            return
        if order.status == order.Completed:
            date = bt.num2date(order.executed.dt).date().isoformat()
            role = meta["role"]
            self.order_events.append({"order_ref": order.ref, "role": role, "date": date,
                                      "status": "completed", "size": abs(int(order.executed.size)),
                                      "price": float(order.executed.price),
                                      "commission": float(order.executed.comm),
                                      "cash_after": float(self.broker.getcash())})
            if role == "entry":
                signal = meta["signal"]
                measured = meta["measured_target"]
                executed_price = float(order.executed.price)
                target_fraction = measured.get("target_fraction")
                target_price = (
                    executed_price * (1.0 + float(target_fraction))
                    if target_fraction is not None
                    else measured.get("price")
                )
                self.position_meta = {"entry_index": self.date_to_index.get(date, len(self) - 1),
                                      "entry_bar_offset": len(self) - 1,
                                      "entry_date": date,
                                      "entry_price": executed_price, "shares": abs(int(order.executed.size)),
                                      "signal_date": signal["signal_date"], "pattern_ids": signal.get("pattern_ids", []),
                                      "pattern_types": signal.get("pattern_types", []),
                                      "pattern_tags": signal.get("pattern_tags", []),
                                      "pattern_labels": signal.get("pattern_labels", []),
                                      "stop_price": executed_price * (1 - STOP_FRACTION),
                                      "target_price": target_price,
                                      "target_fraction": float(target_fraction) if target_fraction is not None else None,
                                      "target_method": measured.get("method"),
                                      "measured_target_price": target_price,
                                      "measured_target_source_pattern_id": measured.get("source_pattern_id"),
                                      "measured_target_status": measured["status"],
                                      "measured_target_method": measured.get("method"),
                                      "measured_target_unlocked_date": measured.get("unlocked_date"),
                                      "first_wave_high": measured.get("first_wave_high"),
                                      "pullback_low": measured.get("pullback_low"),
                                      "impulse": measured.get("impulse"),
                                      "split": signal.get("split", "development")}
                if measured.get("structure_exit_price") is not None:
                    self.position_meta["structure_exit_price"] = measured["structure_exit_price"]
                if dynamic_exit := measured.get("dynamic_structure_exit"):
                    self.position_meta["dynamic_structure_exit"] = dynamic_exit
                    self.previous_structure_atr = dynamic_exit["confirmation_atr14"]
                    self.previous_structure_close = dynamic_exit["confirmation_close"]
                flag_attempt = meta["flag_attempt"]
                pole_id = flag_attempt.get("pole_id")
                if pole_id:
                    account = self.flag_pole_accounts.setdefault(pole_id, {"fills": 0, "closed_attempts": set()})
                    self.position_meta.update({
                        "flag_pole_id": pole_id, "flag_reentry_number": account["fills"],
                        "flag_attempt_id": flag_attempt["attempt_id"],
                        "flag_boundary_version_id": flag_attempt["boundary_version_id"],
                    })
                    account.update(fills=account["fills"] + 1, exit_date=None, exit_reason=None)
                    self.flag_position_pattern_id = meta["flag_pattern_id"]
                    self._record_flag_fill("broker_entry_filled", order, date)
                # These children are submitted only after the entry fill. The
                # broker cannot evaluate them against the already processed
                # entry bar; it activates them on the next trading bar (T+1).
                stop = self.sell(size=self.position_meta["shares"], exectype=bt.Order.Stop,
                                 price=self.position_meta["stop_price"])
                self.exit_orders = {stop.ref: stop}
                if self.position_meta["measured_target_status"] == "active":
                    target = self.sell(size=self.position_meta["shares"], exectype=bt.Order.Limit,
                                       price=self.position_meta["target_price"], oco=stop)
                    self.exit_orders[target.ref] = target
                    self.order_meta[target.ref] = {"role": "take_profit"}
                else:
                    self.position_meta["measured_target_status"] = "pending_prior_high"
                self.order_meta[stop.ref] = {"role": "stop_loss"}
            else:
                entry = self.position_meta
                if entry:
                    pnl = (float(order.executed.price) - entry["entry_price"]) * entry["shares"]
                    entry_index = max(0, int(entry.get("entry_bar_offset", entry["entry_index"])))
                    exit_index = max(entry_index, len(self) - 1)
                    entry_date = pd.Timestamp(entry["entry_date"])
                    exit_date = pd.Timestamp(date)
                    self.trades.append({**entry, "exit_date": date, "exit_price": float(order.executed.price),
                                        "exit_reason": role, "pnl": pnl,
                                        "return_pct": float(order.executed.price) / entry["entry_price"] - 1,
                                        "holding_sessions": max(exit_index - entry_index, 0),
                                        "holding_days": (exit_date - entry_date).days,
                                        "same_bar_stop_target_touched": bool(
                                            float(self.data.low[0]) <= entry["stop_price"]
                                            and entry["target_price"] is not None
                                            and float(self.data.high[0]) >= entry["target_price"]),
                                        "exit_shares": abs(int(order.executed.size))})
                    if entry.get("flag_pole_id"):
                        account = self.flag_pole_accounts[entry["flag_pole_id"]]
                        account.update(exit_date=date, exit_reason=role)
                        account["closed_attempts"].add(entry["flag_attempt_id"])
                        trigger = {}
                        if "structure_exit_signal_date" in entry:
                            trigger = {"trigger_date": entry["structure_exit_signal_date"],
                                       "threshold": entry["structure_exit_signal_price"],
                                       "close": entry["structure_exit_signal_close"]}
                        self._record_flag_fill("broker_exit_filled", order, date, reason=role, **trigger)
                        self.flag_position_pattern_id = None
                    self.position_meta = None
                    if self.p.stop_on_exit:
                        self._stop_after_exit = True
                self._cancel_exit_orders(exclude_ref=order.ref)
        elif order.status in (order.Canceled, order.Margin, order.Rejected, order.Expired):
            self.exit_orders.pop(order.ref, None)
            self.order_events.append({"order_ref": order.ref, "role": meta["role"],
                                      "status": order.getstatusname().lower()})
            if meta["role"] == "entry":
                self.rejections.append({"signal_date": meta.get("signal_date"), "reason": order.getstatusname().lower()})
        if self.pending == order.ref:
            self.pending = None


def _is_support_spring_only_signal(signal):
    pattern_types = list(signal.get("pattern_types") or [])
    if not pattern_types:
        patterns = signal.get("patterns") or []
        if patterns:
            pattern_types = [p.get("pattern_type") for p in patterns if isinstance(p, dict) and p.get("pattern_type")]
        elif isinstance(signal.get("pattern"), dict) and signal["pattern"].get("pattern_type"):
            pattern_types = [signal["pattern"]["pattern_type"]]
    return len(pattern_types) == 1 and pattern_types[0] == "support_spring"


class _PreparedArrayData(bt.feed.DataBase):
    params = (("rows", ()), ("start_index", 0))

    def start(self):
        super().start()
        self._idx = int(self.p.start_index)

    def _load(self):
        if self._idx >= len(self.p.rows):
            return False
        dt_num, o, h, l, c, v = self.p.rows[self._idx]
        self._idx += 1
        self.lines.datetime[0] = dt_num
        self.lines.open[0] = o
        self.lines.high[0] = h
        self.lines.low[0] = l
        self.lines.close[0] = c
        self.lines.volume[0] = v
        self.lines.openinterest[0] = 0.0
        return True


def _prepare_broker_frame(bars):
    frame = bars.copy().reset_index(drop=True)
    if frame.empty:
        return None
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values("date", kind="mergesort").drop_duplicates("date", keep="last").reset_index(drop=True)
    eval_dates = [d.strftime("%Y-%m-%d") for d in frame.date]
    date_to_index = {d: index for index, d in enumerate(eval_dates)}
    final_date = eval_dates[-1]
    sentinel = frame.iloc[-1].copy()
    sentinel["open"] = sentinel["high"] = sentinel["low"] = sentinel["close"] = float(frame.close.iloc[-1])
    sentinel["volume"] = 0.0
    # A same-date broker bar lets a real Backtrader market order fill at the
    # actual final close without changing the calendar or looking past it.
    broker_frame = pd.concat([frame, pd.DataFrame([sentinel])], ignore_index=True)
    broker_frame = broker_frame.set_index("date")[["open", "high", "low", "close", "volume"]].astype(float)
    raw_bars = broker_frame.iloc[:-1].reset_index(drop=True)
    rows = tuple(
        (bt.date2num(ts.to_pydatetime()), float(o), float(h), float(l), float(c), float(v))
        for ts, o, h, l, c, v in zip(
            broker_frame.index,
            broker_frame["open"],
            broker_frame["high"],
            broker_frame["low"],
            broker_frame["close"],
            broker_frame["volume"],
        )
    )
    return {
        "rows": rows,
        "raw_bars": raw_bars,
        "eval_dates": eval_dates,
        "date_to_index": date_to_index,
        "valid_dates": set(eval_dates),
        "final_date": final_date,
    }


def _simulate_single_sleeve(bars, signals, cash=STARTING_CASH, lot_size=LOT_SIZE, sleeve=None,
                            *, flag_replay=None, flag_accounts=None, flag_broker_events=None,
                            split_date=None, stop_on_exit=False, fixed_notional=None,
                            feed_start_index=0, prepared=None):
    """Submit actual orders to Backtrader's broker for one independent sleeve."""
    prep = prepared if prepared is not None else _prepare_broker_frame(bars)
    if prep is None:
        return {"trades": [], "rejections": [], "daily_equity": [], "order_events": [], "ending_equity": float(cash)}
    date_to_index = prep["date_to_index"]
    final_date = prep["final_date"]
    valid_dates = prep["valid_dates"]
    dated_signals = [dict(signal, entry_date=_iso(signal["entry_date"]) if signal.get("entry_date") else None)
                     for signal in signals]
    missing = [{"signal_date": signal["signal_date"], "entry_date": signal["entry_date"],
                "pattern_ids": signal.get("pattern_ids", []), "reason": "no_next_t1_session"}
               for signal in dated_signals if signal["entry_date"] not in valid_dates or signal["entry_date"] == final_date]
    dated_signals = [signal for signal in dated_signals if signal["entry_date"] in valid_dates and signal["entry_date"] != final_date]
    cerebro = bt.Cerebro(cheat_on_open=True, stdstats=False)
    data = _PreparedArrayData(rows=prep["rows"], start_index=int(feed_start_index))
    cerebro.adddata(data)
    cerebro.addstrategy(_FixedRiskRewardStrategy, signals=dated_signals, lot_size=int(lot_size),
                        last_date=final_date, bars=prep["raw_bars"],
                        date_to_index=date_to_index, flag_replay=flag_replay,
                        flag_accounts=flag_accounts, flag_broker_events=flag_broker_events,
                        split_date=split_date, stop_on_exit=stop_on_exit,
                        fixed_notional=fixed_notional)
    cerebro.broker.setcash(float(cash))
    cerebro.broker.setcommission(commission=0.0)
    cerebro.broker.set_coo(True)
    strategy = cerebro.run(runonce=False, preload=False)[0]
    ending = float(cerebro.broker.getcash())
    curve = strategy.curve[:-1] if strategy.curve and strategy.curve[-1]["shares"] == 0 else strategy.curve
    if curve and not strategy.position.size:
        curve[-1].update({"cash": ending, "invested_value": 0.0, "equity": ending, "shares": 0})
    trades = strategy.trades
    if sleeve is not None:
        trades = [{**trade, "sleeve": sleeve} for trade in trades]
    result = {"trades": trades, "rejections": strategy.rejections + missing,
            "order_events": strategy.order_events, "daily_equity": curve,
            "ending_equity": ending, "engine": "backtrader_broker",
            "accounting_checks": {
                "cash_plus_position_equals_equity": all(math.isclose(
                    point["cash"] + point["invested_value"], point["equity"], rel_tol=1e-9, abs_tol=1e-6)
                    for point in curve),
                "realized_pnl_matches_ending_equity": math.isclose(
                    float(cash) + sum(trade["pnl"] for trade in trades), ending,
                    rel_tol=1e-9, abs_tol=1e-6),
            }}
    if flag_replay is not None:
        result["recognition_seconds"] = strategy.recognition_seconds
    return result


def _expand_signal_patterns(signal):
    """Expand a multi-pattern signal into one independent signal per pattern_id."""
    patterns = [p for p in (signal.get("patterns") or []) if isinstance(p, dict)]
    if not patterns and isinstance(signal.get("pattern"), dict):
        patterns = [signal["pattern"]]
    if len(patterns) <= 1:
        return [signal]
    tags_by_id = {
        str(tag.get("pattern_id")): tag
        for tag in (signal.get("pattern_tags") or [])
        if isinstance(tag, dict) and tag.get("pattern_id") is not None
    }
    seen_ids = set()
    expanded = []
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
        item.update({
            "pattern_id": pid,
            "primary_pattern_id": pid,
            "pattern_ids": [pid] if pid else [],
            "pattern_types": [ptype],
            "pattern_tags": [tag],
            "pattern_labels": [label],
            "pattern": pattern,
            "patterns": [pattern],
        })
        expanded.append(item)
    return expanded or [signal]


def _apply_flag_account_events(flag_accounts, pending_updates, up_to_date, *, pop=True):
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


def _snapshot_flag_accounts(flag_accounts, pending_updates=None, up_to_date=None):
    snapshot = {
        k: {**v, "closed_attempts": set(v.get("closed_attempts", ()))}
        for k, v in flag_accounts.items()
    }
    if pending_updates and up_to_date:
        _apply_flag_account_events(snapshot, pending_updates, up_to_date, pop=False)
    return snapshot


def _run_isolated_pattern_trade(frame, signal, cash, lot_size, flag_accounts, pending_updates,
                                feed_start_index, *, split_date=None, pending_broker_events=None,
                                prepared=None):
    entry_date = signal.get("entry_date")
    entry_key = _iso(entry_date) if entry_date else None
    snapshot_accounts = _snapshot_flag_accounts(flag_accounts, pending_updates, entry_key)
    item_broker_events = [] if pending_broker_events is not None else None
    sim = _simulate_single_sleeve(
        frame, [signal], cash=cash, lot_size=lot_size,
        sleeve=("support_spring" if _is_support_spring_only_signal(signal) else "main"),
        flag_accounts=snapshot_accounts, flag_broker_events=item_broker_events,
        split_date=split_date, stop_on_exit=True, fixed_notional=cash,
        feed_start_index=feed_start_index, prepared=prepared,
    )
    for trade in sim["trades"]:
        if trade.get("flag_pole_id"):
            pending_updates[trade["entry_date"]].append(("entry", trade))
            pending_updates[trade["exit_date"]].append(("exit", trade))
    if pending_broker_events is not None and item_broker_events:
        for pid, payload in item_broker_events:
            pending_broker_events[payload["date"]].append((pid, payload))
    return sim


def _assemble_independent_result(eval_dates, trade_curves, trades, rejections, order_events, cash,
                                 recognition_seconds=None):
    trades.sort(key=lambda t: (t.get("entry_date", ""), t.get("exit_date", ""), tuple(t.get("pattern_ids", []))))
    base_cash = float(cash)
    ending = base_cash + sum(float(t["pnl"]) for t in trades)
    curve_maps = []
    for sub_curve in trade_curves:
        by_date = {pt["date"]: pt for pt in sub_curve}
        if by_date:
            curve_maps.append(by_date)
    max_concurrent = 1
    if curve_maps:
        max_concurrent = max(
            1,
            max(sum(1 for m in curve_maps if m.get(d, {}).get("shares", 0) > 0) for d in eval_dates),
        )
    last_delta = [0.0] * len(curve_maps)
    curve = []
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
        curve.append({
            "date": d,
            "cash": norm_equity - norm_invested,
            "invested_value": norm_invested,
            "equity": norm_equity,
            "shares": total_shares,
        })
    result = {
        "trades": trades,
        "rejections": rejections,
        "order_events": order_events,
        "daily_equity": curve,
        "ending_equity": ending,
        "engine": "backtrader_broker",
        "accounting_checks": {
            "cash_plus_position_equals_equity": all(
                math.isclose(pt["cash"] + pt["invested_value"], pt["equity"], rel_tol=1e-9, abs_tol=1e-6)
                for pt in curve
            ),
            "realized_pnl_matches_ending_equity": math.isclose(
                base_cash + sum(trade["pnl"] for trade in trades), ending, rel_tol=1e-9, abs_tol=1e-6
            ),
        },
    }
    if recognition_seconds is not None:
        result["recognition_seconds"] = recognition_seconds
    return result


def simulate_fixed_trades(bars, signals, cash=STARTING_CASH, lot_size=LOT_SIZE):
    """Submit actual orders to Backtrader's broker as independent fixed-notional trades."""
    return simulate_independent_trades(
        bars,
        signals,
        adapter=BacktraderExecutionAdapter(),
        cash=cash,
        lot_size=lot_size,
    )


def _legacy_simulate_fixed_trades_unused(bars, signals, cash=STARTING_CASH, lot_size=LOT_SIZE):
    """Submit actual orders to Backtrader's broker as independent fixed-notional trades."""
    if bars is None or getattr(bars, "empty", True):
        return {"trades": [], "rejections": [], "daily_equity": [], "order_events": [], "ending_equity": float(cash)}
    expanded_signals = [item for signal in signals for item in _expand_signal_patterns(signal)]
    if not expanded_signals or len(expanded_signals) == 1:
        return _simulate_single_sleeve(bars, expanded_signals, cash=cash, lot_size=lot_size, fixed_notional=cash)

    prep = _prepare_broker_frame(bars)
    eval_dates = prep["eval_dates"]
    date_to_index = prep["date_to_index"]

    ordered_signals = sorted(
        expanded_signals,
        key=lambda s: (str(s.get("entry_date") or ""), str(s.get("signal_date") or "")),
    )
    flag_accounts = {}
    pending_updates = defaultdict(list)
    trades, rejections, order_events, trade_curves = [], [], [], []
    for signal in ordered_signals:
        entry_key = _iso(signal["entry_date"]) if signal.get("entry_date") else None
        if entry_key:
            _apply_flag_account_events(flag_accounts, pending_updates, entry_key)
        feed_start = max(0, date_to_index.get(entry_key, 0) - 1) if entry_key else 0
        sim = _run_isolated_pattern_trade(
            bars, signal, cash, lot_size, flag_accounts, pending_updates, feed_start, prepared=prep,
        )
        trades.extend(sim["trades"])
        rejections.extend(sim["rejections"])
        order_events.extend(sim["order_events"])
        if sim["trades"]:
            trade_curves.append(sim["daily_equity"])

    return _assemble_independent_result(eval_dates, trade_curves, trades, rejections, order_events, cash)


def _combine_sleeves(main_sim, spring_sim, cash):
    base_cash = float(cash)
    trades = sorted(
        main_sim["trades"] + spring_sim["trades"],
        key=lambda t: (t.get("entry_date", ""), t.get("exit_date", ""), tuple(t.get("pattern_ids", []))),
    )
    ending = base_cash + (float(main_sim["ending_equity"]) - base_cash) + (float(spring_sim["ending_equity"]) - base_cash)
    curve = []
    for m, s in zip(main_sim["daily_equity"], spring_sim["daily_equity"]):
        equity = base_cash + (float(m["equity"]) - base_cash) + (float(s["equity"]) - base_cash)
        invested = float(m["invested_value"]) + float(s["invested_value"])
        curve.append({
            "date": m["date"],
            "cash": equity - invested,
            "invested_value": invested,
            "equity": equity,
            "shares": int(m["shares"]) + int(s["shares"]),
        })
    return {
        "trades": trades,
        "rejections": main_sim["rejections"] + spring_sim["rejections"],
        "order_events": main_sim["order_events"] + spring_sim["order_events"],
        "daily_equity": curve,
        "ending_equity": ending,
        "engine": "backtrader_broker",
        "accounting_checks": {
            "cash_plus_position_equals_equity": all(
                math.isclose(point["cash"] + point["invested_value"], point["equity"], rel_tol=1e-9, abs_tol=1e-6)
                for point in curve
            ),
            "realized_pnl_matches_ending_equity": math.isclose(
                base_cash + sum(trade["pnl"] for trade in trades), ending, rel_tol=1e-9, abs_tol=1e-6
            ),
        },
    }


def simulate_flag_reentry_history(bars, code, kind, *, trade_start=None, recognizer="boundary_first",
                                  cash=STARTING_CASH, recognition_config=None,
                                  include_pattern_history=False, split_date=None,
                                  progress_callback=None):
    """Replay recognition on each broker close so only completed exits rearm a pole."""
    return simulate_flag_reentry(
        bars,
        code,
        kind,
        adapter=BacktraderExecutionAdapter(),
        trade_start=trade_start,
        recognizer=recognizer,
        cash=cash,
        recognition_config=recognition_config,
        include_pattern_history=include_pattern_history,
        split_date=split_date,
        progress_callback=progress_callback,
    )


def _legacy_simulate_flag_reentry_history_unused(bars, code, kind, *, trade_start=None, recognizer="boundary_first",
                                                 cash=STARTING_CASH, recognition_config=None,
                                                 include_pattern_history=False, split_date=None,
                                                 progress_callback=None):
    from .daily_incremental import _daily_history_replay
    from .research_config import current_recognition_experiment, recognition_experiment

    if recognition_config is None:
        recognition_config = current_recognition_experiment()
    if not getattr(recognition_config, "flag_stop_reentry", False):
        raise ValueError("flag reentry replay requires a flag stop reentry recognition profile")
    frame = bars.copy()
    flag_accounts = {}
    flag_broker_events = []
    if not frame.empty:
        frame["date"] = pd.to_datetime(frame.date, errors="coerce")
        frame = frame.dropna(subset=["date"]).sort_values("date", kind="mergesort")
        frame = frame.drop_duplicates("date", keep="last").reset_index(drop=True)
    evaluation = frame
    if trade_start is not None and not frame.empty:
        evaluation = frame[frame.date >= pd.Timestamp(_iso(trade_start))]
    if evaluation.empty:
        return {**simulate_fixed_trades(evaluation, [], cash=cash),
                "signals": [], "patterns": [], "recognition_stats": {}, "recognition_seconds": 0.0}
    with recognition_experiment(recognition_config):
        replay = _daily_history_replay(
            frame, code, kind, trade_start=trade_start, recognizer=recognizer,
            flag_pole_accounts=flag_accounts, include_pattern_history=include_pattern_history,
            flag_broker_events=flag_broker_events,
            progress_callback=progress_callback)
        prep = _prepare_broker_frame(evaluation)
        eval_dates = prep["eval_dates"]
        valid_dates = prep["valid_dates"]
        final_date = prep["final_date"]
        pending_updates = defaultdict(list)
        pending_broker_events = defaultdict(list)
        trades, rejections, order_events, trade_curves = [], [], [], []
        recognition_seconds = 0.0
        for bar_idx, today in enumerate(eval_dates):
            _apply_flag_account_events(flag_accounts, pending_updates, today)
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
                for item in _expand_signal_patterns(signal):
                    entry_date = item.get("entry_date")
                    entry_key = _iso(entry_date) if entry_date else None
                    if not entry_key or entry_key == final_date or entry_key not in valid_dates:
                        rejections.append({"signal_date": item["signal_date"], "entry_date": entry_date,
                                           "pattern_ids": item.get("pattern_ids", []), "reason": "no_next_t1_session"})
                        continue
                    sim = _run_isolated_pattern_trade(
                        evaluation, item, cash, LOT_SIZE, flag_accounts, pending_updates,
                        bar_idx, split_date=split_date, pending_broker_events=pending_broker_events,
                        prepared=prep,
                    )
                    trades.extend(sim["trades"])
                    rejections.extend(sim["rejections"])
                    order_events.extend(sim["order_events"])
                    if sim["trades"]:
                        trade_curves.append(sim["daily_equity"])
        _apply_flag_account_events(flag_accounts, pending_updates, final_date)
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
    result = _assemble_independent_result(
        eval_dates, trade_curves, trades, rejections, order_events, cash,
        recognition_seconds=recognition_seconds,
    )
    stats = {**recognized["performance"], "recognition_seconds": recognition_seconds}
    return {**result, "signals": signals, "patterns": recognized["patterns"],
            "recognition_stats": stats, "recognition_seconds": recognition_seconds}


def _quality_pass(pattern):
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


def _main_bottom_detector():
    from . import main_bottoms

    return main_bottoms


def _link_main_bottom_children(main_events, legacy_patterns, bars_by_timeframe=None):
    return _main_bottom_detector().link_main_bottom_children(
        main_events, legacy_patterns, bars_by_timeframe=bars_by_timeframe)


def _evidence_value(pattern, code):
    for item in getattr(pattern, "evidence", []) or []:
        if item.get("code") == code:
            return item.get("value")
    return None


def _execution_suppressed(pattern):
    value = _evidence_value(pattern, "execution_suppression") or {}
    return bool(value.get("suppressed"))


def _pattern_audit_tag(pattern):
    result = {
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
        result.update({
            "pattern_rule_version": getattr(pattern, "rule_version", None),
            "source_rule_version": getattr(pattern, "source_rule_version", None),
            "neckline_selection": {
                key: selection.get(key) for key in (
                    "rule_version", "selected_candidate_id", "selected_rank", "selected_line",
                    "effective_start_date", "freeze_date", "line_frozen_at", "structure_known_at",
                    "coverage", "score_order")
            },
            "neckline_tests": [{key: test.get(key) for key in (
                "group_id", "pivot_date", "known_date", "level", "departure_atr", "valid")}
                               for test in (_evidence_value(pattern, "neckline_tests") or [])],
        })
    return result


def _eligible_main_patterns(patterns, observed_date):
    """Only selected, signal-eligible main parents with a current price break buy."""
    eligible = []
    for pattern in patterns:
        if pattern.pattern_type not in MAIN_BOTTOM_TYPES or pattern.direction != "bullish":
            continue
        if getattr(pattern, "parent_id", None) or _execution_suppressed(pattern):
            continue
        structure = _evidence_value(pattern, "main_structure") or {}
        selection = _evidence_value(pattern, "main_selection") or {}
        breakout = _evidence_value(pattern, "neckline_breakout") or {}
        if (not structure or structure.get("role") != "main"
                or structure.get("signal_eligible") is not True
                or selection.get("selected") is not True
                or selection.get("decided_at") != observed_date
                or selection.get("primary_pattern_id") != pattern.pattern_id
                or pattern.state != "confirmed" or pattern.confirmation_date != observed_date
                or breakout.get("date") != observed_date):
            continue
        eligible.append(pattern)
    return eligible


def _prefix_signals(daily, timeframe, code, kind, calendar=None, trade_start=None,
                    strategy_version=STRATEGY_VERSION):
    if strategy_version not in SUPPORTED_STRATEGY_VERSIONS:
        raise ValueError("unsupported strategy: %s" % strategy_version)
    if timeframe != "1d":
        raise ValueError("backtests are daily only")
    from .daily_incremental import generate_daily_signals
    return generate_daily_signals(daily, code, kind, trade_start=trade_start)


def _experiment_spec(experiment_id):
    from .research_config import RecognitionExperimentConfig

    if experiment_id == EXPERIMENT_BASELINE:
        return None, "none"
    if experiment_id == EXPERIMENT_OPEN_ADMISSION:
        return (RecognitionExperimentConfig(experiment_id, admission_types=EXPERIMENT_PATTERN_TYPES),
                "entry_open_within_projected_boundary_plus_3_signal_atr")
    if experiment_id == EXPERIMENT_NECKLINE_SPAN_FIRST:
        return (RecognitionExperimentConfig(experiment_id, neckline_selection_order="span_first"),
                "none")
    if experiment_id == EXPERIMENT_NECKLINE_MIN3:
        return (RecognitionExperimentConfig(experiment_id, minimum_neckline_tests=3,
                                            admission_types=EXPERIMENT_PATTERN_TYPES),
                "current_four_type_admission")
    if experiment_id == "unified_bull_flag":
        from .research_config import resolve_named_experiment
        return resolve_named_experiment(experiment_id), "none"
    raise ValueError("unsupported research experiment: %s" % experiment_id)


def _wilder_atr_by_index(bars):
    """Return causal Wilder ATR values using the daily recognizer recurrence."""
    values = []
    previous_close = None
    atr = None
    for row in bars.to_dict("records"):
        high, low, close = float(row["high"]), float(row["low"]), float(row["close"])
        true_range = max(high - low,
                         abs(high - previous_close) if previous_close is not None else 0.0,
                         abs(low - previous_close) if previous_close is not None else 0.0)
        atr = true_range if atr is None else atr + (true_range - atr) / 14.0
        values.append(float(atr))
        previous_close = close
    return values


def _pattern_evidence(pattern, code):
    for item in pattern.get("evidence", []) or []:
        if item.get("code") == code:
            return item.get("value")
    return None


def _tag_admission_reason(pattern, tag, signal, bars, date_to_index, atr_values):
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
    signal_index, entry_index = date_to_index[signal_date], date_to_index[entry_date]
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
    return {"reason": "entry_open_within_projected_boundary_and_three_signal_atr",
            "entry_open": opening, "projected_frozen_boundary": projected,
            "upper_open_limit": upper, "signal_day_atr14": signal_atr,
            "signal_date": signal_date, "entry_date": entry_date}, None


def _open_admission_gate(bars, signals):
    """Keep only emitted tags whose actual T+1 open fits the causal price band."""
    date_to_index = {_iso(value): index for index, value in enumerate(bars.date)}
    atr_values = _wilder_atr_by_index(bars)
    accepted, decisions = [], []
    for original in signals:
        signal = deepcopy(original)
        snapshots = {item.get("pattern_id"): item for item in signal.get("patterns", [])
                     if isinstance(item, dict)}
        kept_patterns, kept_tags, rejected = [], [], []
        for tag in signal.get("pattern_tags", []) or []:
            snapshot = snapshots.get(tag.get("pattern_id"))
            if snapshot is None:
                rejected.append({"pattern_id": tag.get("pattern_id"),
                                 "pattern_type": tag.get("pattern_type"),
                                 "reason": "emitted_pattern_snapshot_missing"})
                continue
            details, reason = _tag_admission_reason(snapshot, tag, signal, bars,
                                                    date_to_index, atr_values)
            if reason:
                rejected.append({"pattern_id": tag.get("pattern_id"),
                                 "pattern_type": tag.get("pattern_type"), "reason": reason})
                continue
            admitted_tag = deepcopy(tag)
            admitted_tag["admission"] = details
            kept_tags.append(admitted_tag)
            admitted_pattern = deepcopy(snapshot)
            admitted_pattern.setdefault("evidence", []).append({"code": "entry_admission",
                                                                  "value": deepcopy(details)})
            kept_patterns.append(admitted_pattern)
        decisions.append({"signal_date": signal.get("signal_date"),
                          "entry_date": signal.get("entry_date"),
                          "admitted_pattern_ids": [p["pattern_id"] for p in kept_patterns],
                          "rejected_tags": rejected})
        if not kept_patterns:
            continue
        signal["patterns"] = kept_patterns
        signal["pattern_tags"] = kept_tags
        signal["pattern_ids"] = [p["pattern_id"] for p in kept_patterns]
        signal["pattern_types"] = [p["pattern_type"] for p in kept_patterns]
        signal["pattern_labels"] = [PATTERN_LABELS.get(p["pattern_type"], p["pattern_type"])
                                    for p in kept_patterns]
        signal["pattern"] = deepcopy(kept_patterns[0])
        signal["admission_gate"] = "entry_open_within_projected_boundary_plus_3_signal_atr"
        accepted.append(signal)
    return accepted, decisions


def _normalize_evaluation_windows(evaluation_windows):
    windows = []
    for index, item in enumerate(evaluation_windows or []):
        if not isinstance(item, dict) or not item.get("start") or not item.get("end"):
            raise ValueError("each evaluation window needs start and end")
        start, end = _iso(item["start"]), _iso(item["end"])
        if end < start:
            raise ValueError("evaluation window end precedes start")
        windows.append({"name": str(item.get("name") or "period_%d" % (index + 1)),
                        "start": start, "end": end})
    if not windows:
        raise ValueError("at least one evaluation window is required")
    return windows


def run_strategy_experiment(bars, code, kind, experiment_id, evaluation_windows,
                            cash=STARTING_CASH, lot_size=LOT_SIZE):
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
    from .research_config import recognition_experiment
    with recognition_experiment(spec):
        signals = _prefix_signals(frame, "1d", str(code), str(kind), trade_start=None,
                                  strategy_version=STRATEGY_VERSION)
    gate_decisions = []
    if experiment_id == EXPERIMENT_OPEN_ADMISSION:
        signals, gate_decisions = _open_admission_gate(frame, signals)
    windows = _normalize_evaluation_windows(evaluation_windows)
    periods = []
    for window in windows:
        period_bars = frame[(frame.date.dt.date.astype(str) >= window["start"])
                            & (frame.date.dt.date.astype(str) <= window["end"])].copy().reset_index(drop=True)
        period_signals = [deepcopy(signal) for signal in signals
                          if signal.get("entry_date") is not None
                          and window["start"] <= str(signal["entry_date"]) <= window["end"]]
        simulation = simulate_fixed_trades(period_bars, period_signals,
                                           cash=cash, lot_size=lot_size)
        metrics = calculate_metrics(simulation["trades"], cash, simulation["ending_equity"],
                                    simulation["daily_equity"])
        periods.append({"name": window["name"], "start": window["start"], "end": window["end"],
                        "data_sessions": len(period_bars), "starting_cash": float(cash),
                        "ending_equity": simulation["ending_equity"],
                        "signal_count": len(period_signals), "signals": period_signals,
                        "trades": simulation["trades"], "rejections": simulation["rejections"],
                        "order_events": simulation["order_events"], "metrics": metrics,
                        "accounting_checks": simulation.get("accounting_checks", {})})
    return {"experiment_id": experiment_id, "code": str(code), "kind": str(kind),
            "strategy_version": STRATEGY_VERSION, "research_only": True,
            "recognition_config": (spec.cache_key() if spec is not None else None),
            "admission_policy": admission_policy, "evaluation_windows": windows,
            "gate_decisions": gate_decisions, "periods": periods}


def run_strategy_experiment_suite(bars, code, kind, evaluation_windows,
                                  experiments=(EXPERIMENT_BASELINE,
                                               EXPERIMENT_OPEN_ADMISSION,
                                               EXPERIMENT_NECKLINE_MIN3)):
    """Run requested research variants with the same frozen bars and windows."""
    return {"code": str(code), "kind": str(kind), "research_only": True,
            "variants": [run_strategy_experiment(bars, code, kind, experiment_id,
                                                 evaluation_windows)
                         for experiment_id in experiments]}


def _default_split_date(bars, development_cutoff=None):
    if development_cutoff:
        return _iso(development_cutoff)
    dates = pd.to_datetime(bars.date).drop_duplicates().sort_values().reset_index(drop=True)
    if len(dates) < 2:
        return None
    return _iso(dates.iloc[min(len(dates) - 1, math.floor(len(dates) * 0.7))])


def run_fixed_backtest(bars, code, kind, timeframe="1d", cash=STARTING_CASH,
                       calendar=None, development_cutoff=None, trade_start=None,
                       strategy_version=STRATEGY_VERSION):
    """Run one isolated security/timeframe fixed-risk account."""
    if strategy_version not in SUPPORTED_STRATEGY_VERSIONS:
        raise ValueError("unsupported fixed strategy version: %s" % strategy_version)
    if not math.isclose(float(cash), STARTING_CASH, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("%s requires exactly %.0f initial cash per account" % (strategy_version, STARTING_CASH))
    if timeframe != "1d":
        raise ValueError("backtests are daily only")
    daily = bars.copy().reset_index(drop=True)
    if daily.empty:
        sim = simulate_fixed_trades(daily, [], cash=cash)
        result = _result_payload(sim, code, kind, timeframe, cash, [], None, strategy_version)
        result.update({"data_start": None, "trade_start": _iso(trade_start) if trade_start else None,
                       "evaluation_start": None, "data_end": None})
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
    from .research_config import current_recognition_experiment
    if getattr(current_recognition_experiment(), "flag_stop_reentry", False):
        sim = simulate_flag_reentry_history(daily, code, kind, cash=cash, trade_start=trade_start,
                                            split_date=split_date)
        signals = sim["signals"]
    else:
        signals = _prefix_signals(daily, timeframe, code, kind,
                                  calendar if calendar is not None else default_china_calendar(),
                                  trade_start=trade_start, strategy_version=strategy_version)
        for signal in signals:
            signal["split"] = "development" if split_date is None or signal["signal_date"] < split_date else "historical_holdout_exposed"
        sim = simulate_fixed_trades(evaluation_daily, signals, cash=cash)
    result = _result_payload(sim, code, kind, timeframe, cash, signals, split_date, strategy_version)
    result["data_start"] = data_start
    result["trade_start"] = _iso(trade_start) if trade_start else data_start
    result["evaluation_start"] = evaluation_start
    result["data_end"] = _iso(daily.date.iloc[-1])
    return result


def _result_payload(sim, code, kind, timeframe, starting_cash, signals, split_date,
                    strategy_version=STRATEGY_VERSION):
    metrics = calculate_metrics(sim["trades"], starting_cash, sim["ending_equity"], sim["daily_equity"])
    by_split = {}
    for label in ("development", "historical_holdout_exposed"):
        selected = [trade for trade in sim["trades"] if trade.get("split") == label]
        # Isolated account equity is reported only at whole-series level. Split
        # return is normalized to the account's initial cash without pretending
        # the slices were separately compounded accounts.
        net = sum(float(trade["pnl"]) for trade in selected)
        by_split[label] = {"trade_count": len(selected), "net_pnl": net,
                           "return_on_initial_cash": net / float(starting_cash)}
    assumptions = {"initial_cash_per_security_timeframe": float(starting_cash),
                   "commission": 0.0, "slippage": 0.0, "lot_size": LOT_SIZE,
                   "stop_fraction": STOP_FRACTION, "target_fraction": None,
                   "target_method": TARGET_METHOD,
                   "stop_from_actual_entry": True, "measured_target_from_signal_pattern": True,
                   "target_unlock_rule": "bull_flag_close_above_frozen_first_wave_high",
                   "t_plus_one": True,
                   "weekly_requires_completed_bars": True,
                   "annualization": "CAGR over observed trade period; less than one year remains labeled in metrics",
                   "capital_returns_are_independent_and_must_not_be_summed": True}
    if strategy_version == STRATEGY_VERSION:
        assumptions.update({"bottom_signal_source": "causal_selected_main_parent",
                            "bottom_signal_gates": ["selected_main_parent", "six_calendar_month_structure_gate",
                                                    "close_above_frozen_neckline_by_max_two_ticks_or_previous_atr14"],
                            "legacy_detector_fallback": False,
                            "supported_pattern_types": sorted(PATTERN_TYPES)})
    return {
        "strategy_version": strategy_version,
        "engine": sim.get("engine", "backtrader_broker"),
        "code": str(code), "kind": str(kind), "timeframe": str(timeframe),
        "starting_cash": float(starting_cash), "ending_equity": float(sim["ending_equity"]),
        "signal_count": len(signals), "signals": signals, "trades": sim["trades"],
        "rejections": sim["rejections"], "order_events": sim.get("order_events", []),
        "daily_equity": sim["daily_equity"],
        "metrics": metrics,
        "pattern_migration": migration_status(),
        "split": {"development_cutoff": split_date, "method": "chronological_70_30_frozen_cutoff",
                  "holdout_status": "historical_development_analysis; not an independent untouched holdout",
                  "groups": by_split},
        "assumptions": assumptions,
    }
