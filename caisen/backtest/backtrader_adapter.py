"""Backtrader-backed ExecutionAdapter preserving exact legacy broker semantics."""
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Mapping

import backtrader as bt  # pyright: ignore[reportMissingTypeStubs]
import pandas as pd

from ..pattern_engine.patterns import _at  # pyright: ignore[reportPrivateUsage]
from ..pattern_engine.primitives import confirmed_structure_exit_threshold, flag_structure_exit_buffer
from .adapter import (
    LOT_SIZE,
    STARTING_CASH,
    ExecutionPolicy,
    ExecutionResult,
    iso_date,
    select_measured_target,
)
from .metrics import STOP_FRACTION


class _PreparedArrayData(bt.feed.DataBase):  # pyright: ignore[reportUntypedBaseClass]
    params = (("rows", ()), ("start_index", 0))

    def start(self) -> None:
        super().start()
        self._idx = int(self.p.start_index)  # pyright: ignore[reportAttributeAccessIssue]

    def _load(self) -> Any:
        rows = self.p.rows  # pyright: ignore[reportAttributeAccessIssue]
        if self._idx >= len(rows):
            return False
        dt_num, o, h, l_val, c, v = rows[self._idx]
        self._idx += 1
        self.lines.datetime[0] = dt_num  # pyright: ignore[reportAttributeAccessIssue]
        self.lines.open[0] = o  # pyright: ignore[reportAttributeAccessIssue]
        self.lines.high[0] = h  # pyright: ignore[reportAttributeAccessIssue]
        self.lines.low[0] = l_val  # pyright: ignore[reportAttributeAccessIssue]
        self.lines.close[0] = c  # pyright: ignore[reportAttributeAccessIssue]
        self.lines.volume[0] = v  # pyright: ignore[reportAttributeAccessIssue]
        self.lines.openinterest[0] = 0.0  # pyright: ignore[reportAttributeAccessIssue]
        return True


class _FixedRiskRewardStrategy(bt.Strategy):  # pyright: ignore[reportUntypedBaseClass]
    params = (
        ("signals", None),
        ("lot_size", LOT_SIZE),
        ("stop_fraction", STOP_FRACTION),
        ("last_date", None),
        ("bars", None),
        ("date_to_index", None),
        ("split_date", None),
        ("stop_on_exit", False),
        ("fixed_notional", None),
    )

    def __init__(self) -> None:
        self.bars: pd.DataFrame = self.p.bars  # pyright: ignore[reportAttributeAccessIssue]
        self.date_to_index: dict[str, int] = self.p.date_to_index  # pyright: ignore[reportAttributeAccessIssue]
        self.by_entry: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for signal in self.p.signals:  # pyright: ignore[reportAttributeAccessIssue]
            self.by_entry[iso_date(signal["entry_date"])].append(dict(signal))
        self.order_meta: dict[int, dict[str, Any]] = {}
        self.pending: int | None = None
        self.exit_orders: dict[int, Any] = {}
        self.position_meta: dict[str, Any] | None = None
        self.previous_structure_atr: float | None = None
        self.previous_structure_close: float | None = None
        self.trades: list[dict[str, Any]] = []
        self.rejections: list[dict[str, Any]] = []
        self.order_events: list[dict[str, Any]] = []
        self.curve: list[dict[str, Any]] = []
        self._stop_after_exit: bool = False

    def _cancel_exit_orders(self, exclude_ref: int | None = None) -> None:
        for ref, order in list(self.exit_orders.items()):
            if exclude_ref is not None and ref == exclude_ref:
                continue
            if order.alive():
                self.cancel(order)
        self.exit_orders.clear()

    def next_open(self) -> None:
        if self._stop_after_exit and not self.exit_orders and self.position.size == 0:
            self.env.runstop()  # pyright: ignore[reportAttributeAccessIssue]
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
                order: Any = self.close(exectype=bt.Order.Market)
                self.pending = order.ref
                self.order_meta[order.ref] = {"role": "structure_exit"}
                return
        if self.position.size and self.position_meta and self.position_meta.get("target_overshot"):
            if float(self.data.open[0]) <= self.position_meta["stop_price"]:
                # Preserve the stop's gap fill when the next open crosses it.
                self.position_meta["target_overshot"] = False
            else:
                self._cancel_exit_orders()
                order: Any = self.close(exectype=bt.Order.Market)
                self.pending = order.ref
                self.order_meta[order.ref] = {"role": "measured_target_already_passed"}
                self.position_meta["target_overshot"] = False
                return
        if self.position.size:
            return
        if self.pending:
            return
        for signal in self.by_entry.get(today, []):
            opening = float(self.data.open[0])
            measured = select_measured_target(signal, opening, self.bars, self.date_to_index)
            if measured["status"] == "missing":
                self.rejections.append(
                    {
                        "signal_date": signal["signal_date"],
                        "entry_date": today,
                        "pattern_ids": signal.get("pattern_ids", []),
                        "reason": "missing_measured_target",
                    }
                )
                continue
            if measured["status"] == "invalid":
                self.rejections.append(
                    {
                        "signal_date": signal["signal_date"],
                        "entry_date": today,
                        "pattern_ids": signal.get("pattern_ids", []),
                        "reason": "measured_target_not_above_entry",
                    }
                )
                continue
            lot = int(signal.get("lot_size", self.p.lot_size))  # pyright: ignore[reportAttributeAccessIssue]
            fixed_notional = self.p.fixed_notional  # pyright: ignore[reportAttributeAccessIssue]
            notional = float(fixed_notional) if fixed_notional is not None else float(self.broker.getcash())
            shares = int(min(notional, float(self.broker.getcash())) // (opening * lot)) * lot
            if shares <= 0:
                self.rejections.append(
                    {
                        "signal_date": signal["signal_date"],
                        "entry_date": today,
                        "pattern_ids": signal.get("pattern_ids", []),
                        "reason": "insufficient_cash",
                    }
                )
                continue
            order: Any = self.buy(size=shares, exectype=bt.Order.Market)
            self.pending = order.ref
            self.order_meta[order.ref] = {
                "role": "entry",
                "signal": signal,
                "shares": shares,
                "signal_date": signal["signal_date"],
                "measured_target": measured,
            }
            break

    def next(self) -> None:
        today = self.data.datetime.date(0).isoformat()
        last_date = self.p.last_date  # pyright: ignore[reportAttributeAccessIssue]
        if self.position.size == 0 and self.exit_orders:
            self._cancel_exit_orders()
        if today == last_date and self.position.size:
            self._cancel_exit_orders()
            # Enable close-on-close only for this final liquidation order.
            self.broker.set_coc(True)
            order: Any = self.close(exectype=bt.Order.Market)
            self.pending = order.ref
            self.order_meta[order.ref] = {"role": "end_of_period"}
        elif self.position.size and self.position_meta:
            self._advance_position_at_close(today)
        close = float(self.data.close[0])
        invested_value = float(self.position.size) * close
        self.curve.append(
            {
                "date": today,
                "cash": float(self.broker.getcash()),
                "invested_value": invested_value,
                "equity": float(self.broker.getcash()) + invested_value,
                "shares": int(self.position.size),
            }
        )

    def _advance_position_at_close(self, today: str) -> None:
        target_meta = self.position_meta
        if target_meta is None:
            return
        close = float(self.data.close[0])
        structure_exit = target_meta.get("structure_exit_price")
        dynamic_exit = target_meta.get("dynamic_structure_exit")
        dynamic_price = None
        structure_exit_floor = None
        threshold_basis = None
        if dynamic_exit:
            sessions_since_entry = len(self) - 1 - target_meta.get("entry_bar_offset", target_meta["entry_index"])
            rail_index = dynamic_exit["confirmation_index"] + 1 + sessions_since_entry
            previous_atr = float(self.previous_structure_atr or 0.0)
            neckline = dynamic_exit.get("neckline")
            if isinstance(neckline, dict):
                atr_multiple = float(dynamic_exit.get("atr_multiple", 2.5))
                dynamic_price = _at(neckline, rail_index) - atr_multiple * previous_atr
                stop_fraction = float(self.p.stop_fraction)  # pyright: ignore[reportAttributeAccessIssue]
                structure_exit_floor = float(target_meta["entry_price"]) * (1.0 - stop_fraction)
                structure_exit, threshold_basis = confirmed_structure_exit_threshold(
                    dynamic_price, structure_exit_floor
                )
            else:
                dynamic_price = _at(dynamic_exit["upper_rail"], rail_index) - flag_structure_exit_buffer(
                    previous_atr, dynamic_exit["tick_size"]
                )
                structure_exit = dynamic_price
            high, low = float(self.data.high[0]), float(self.data.low[0])
            previous_close = float(self.previous_structure_close or close)
            true_range = max(high - low, abs(high - previous_close), abs(low - previous_close))
            self.previous_structure_atr = previous_atr + (true_range - previous_atr) / 14.0
            self.previous_structure_close = close
        if structure_exit is not None and close < structure_exit:
            target_meta["structure_exit_pending"] = True
            if dynamic_exit:
                signal_fields = {
                    "structure_exit_signal_date": today,
                    "structure_exit_signal_price": structure_exit,
                    "structure_exit_signal_close": close,
                }
                if structure_exit_floor is not None:
                    signal_fields.update(
                        {
                            "structure_exit_signal_dynamic_price": dynamic_price,
                            "structure_exit_signal_floor": structure_exit_floor,
                            "structure_exit_signal_threshold_basis": threshold_basis,
                        }
                    )
                target_meta.update(signal_fields)
            return
        if target_meta.get("measured_target_status") != "pending_prior_high":
            return
        if close <= target_meta["first_wave_high"]:
            if structure_exit is not None:
                target_meta["pullback_low"] = min(target_meta["pullback_low"], float(self.data.low[0]))
            return
        target = target_meta["pullback_low"] + target_meta["impulse"]
        target_meta.update(
            {
                "target_price": float(target),
                "measured_target_price": float(target),
                "measured_target_status": "active",
                "measured_target_unlocked_date": today,
            }
        )
        if structure_exit is None and target <= close:
            target_meta["target_overshot"] = True
        else:
            stop = next(
                (
                    order
                    for order in self.exit_orders.values()
                    if self.order_meta.get(order.ref, {}).get("role") == "stop_loss"
                ),
                None,
            )
            limit: Any = self.sell(size=target_meta["shares"], exectype=bt.Order.Limit, price=target, oco=stop)
            self.exit_orders[limit.ref] = limit
            self.order_meta[limit.ref] = {"role": "take_profit"}

    def notify_order(self, order: Any) -> None:
        meta = self.order_meta.get(order.ref)
        if not meta:
            return
        if order.status in (order.Submitted, order.Accepted):
            if meta["role"] in ("stop_loss", "take_profit") and (
                self.position.size == 0 or order.ref not in self.exit_orders
            ):
                self.cancel(order)
            return
        if order.status == order.Completed:
            date = bt.num2date(order.executed.dt).date().isoformat()
            role = meta["role"]
            self.order_events.append(
                {
                    "order_ref": order.ref,
                    "role": role,
                    "date": date,
                    "status": "completed",
                    "size": abs(int(order.executed.size)),
                    "price": float(order.executed.price),
                    "commission": float(order.executed.comm),
                    "cash_after": float(self.broker.getcash()),
                }
            )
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
                stop_fraction = float(self.p.stop_fraction)  # pyright: ignore[reportAttributeAccessIssue]
                self.position_meta = {
                    "entry_index": self.date_to_index.get(date, len(self) - 1),
                    "entry_bar_offset": len(self) - 1,
                    "entry_date": date,
                    "entry_price": executed_price,
                    "shares": abs(int(order.executed.size)),
                    "signal_date": signal["signal_date"],
                    "pattern_ids": signal.get("pattern_ids", []),
                    "pattern_types": signal.get("pattern_types", []),
                    "pattern_tags": signal.get("pattern_tags", []),
                    "pattern_labels": signal.get("pattern_labels", []),
                    "stop_price": executed_price * (1 - stop_fraction),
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
                    "split": signal.get("split", "development"),
                }
                if measured.get("structure_exit_price") is not None:
                    self.position_meta["structure_exit_price"] = measured["structure_exit_price"]
                if dynamic_exit := measured.get("dynamic_structure_exit"):
                    self.position_meta["dynamic_structure_exit"] = dynamic_exit
                    self.previous_structure_atr = float(dynamic_exit["confirmation_atr14"])
                    self.previous_structure_close = float(dynamic_exit["confirmation_close"])
                stop: Any = self.sell(
                    size=self.position_meta["shares"],
                    exectype=bt.Order.Stop,
                    price=self.position_meta["stop_price"],
                )
                self.exit_orders = {stop.ref: stop}
                if self.position_meta["measured_target_status"] == "active":
                    target: Any = self.sell(
                        size=self.position_meta["shares"],
                        exectype=bt.Order.Limit,
                        price=self.position_meta["target_price"],
                        oco=stop,
                    )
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
                    entry_dt = pd.Timestamp(entry["entry_date"])
                    exit_dt = pd.Timestamp(date)
                    self.trades.append(
                        {
                            **entry,
                            "exit_date": date,
                            "exit_price": float(order.executed.price),
                            "exit_reason": role,
                            "pnl": pnl,
                            "return_pct": float(order.executed.price) / entry["entry_price"] - 1,
                            "holding_sessions": max(exit_index - entry_index, 0),
                            "holding_days": (exit_dt - entry_dt).days,
                            "same_bar_stop_target_touched": bool(
                                float(self.data.low[0]) <= entry["stop_price"]
                                and entry["target_price"] is not None
                                and float(self.data.high[0]) >= entry["target_price"]
                            ),
                            "exit_shares": abs(int(order.executed.size)),
                        }
                    )
                    self.position_meta = None
                    if self.p.stop_on_exit:  # pyright: ignore[reportAttributeAccessIssue]
                        self._stop_after_exit = True
                self._cancel_exit_orders(exclude_ref=order.ref)
        elif order.status in (order.Canceled, order.Margin, order.Rejected, order.Expired):
            self.exit_orders.pop(order.ref, None)
            self.order_events.append(
                {
                    "order_ref": order.ref,
                    "role": meta["role"],
                    "status": order.getstatusname().lower(),
                }
            )
            if meta["role"] == "entry":
                self.rejections.append(
                    {"signal_date": meta.get("signal_date"), "reason": order.getstatusname().lower()}
                )
        if self.pending == order.ref:
            self.pending = None


class BacktraderExecutionAdapter:
    """ExecutionAdapter backed by Backtrader's Cerebro broker."""

    engine_name: str = "backtrader_broker"

    def __init__(self) -> None:
        self._cached_bars: pd.DataFrame | None = None
        self._cached_prep: dict[str, Any] | None = None

    def _prepare_market_data(self, bars: pd.DataFrame) -> dict[str, Any] | None:
        """Prepare sorted OHLCV rows and date mappings with a final-close sentinel bar."""
        if self._cached_bars is bars and self._cached_prep is not None:
            return self._cached_prep
        frame = bars.copy().reset_index(drop=True)
        if frame.empty:
            return None
        frame["date"] = pd.to_datetime(frame["date"])
        frame = frame.sort_values("date", kind="mergesort").drop_duplicates("date", keep="last").reset_index(drop=True)
        eval_dates = [d.strftime("%Y-%m-%d") for d in frame["date"]]
        date_to_index = {d: index for index, d in enumerate(eval_dates)}
        final_date = eval_dates[-1]
        sentinel = frame.iloc[-1].copy()
        sentinel["open"] = sentinel["high"] = sentinel["low"] = sentinel["close"] = float(frame["close"].iloc[-1])
        sentinel["volume"] = 0.0
        # A same-date broker bar lets a real Backtrader market order fill at the
        # actual final close without changing the calendar or looking past it.
        broker_frame = pd.concat([frame, pd.DataFrame([sentinel])], ignore_index=True)
        broker_frame = broker_frame.set_index("date")[["open", "high", "low", "close", "volume"]].astype(float)
        raw_bars = broker_frame.iloc[:-1].reset_index(drop=True)
        rows = tuple(
            (bt.date2num(ts.to_pydatetime()), float(o), float(h), float(l_val), float(c), float(v))
            for ts, o, h, l_val, c, v in zip(
                broker_frame.index,
                broker_frame["open"],
                broker_frame["high"],
                broker_frame["low"],
                broker_frame["close"],
                broker_frame["volume"],
            )
        )
        prep = {
            "rows": rows,
            "raw_bars": raw_bars,
            "eval_dates": eval_dates,
            "date_to_index": date_to_index,
            "valid_dates": set(eval_dates),
            "final_date": final_date,
        }
        self._cached_bars = bars
        self._cached_prep = prep
        return prep

    def execute_trade(
        self,
        bars: pd.DataFrame,
        signal: Mapping[str, Any] | None,
        *,
        policy: ExecutionPolicy | None = None,
    ) -> ExecutionResult:
        """Execute at most one Independent Pattern Trade on normalized OHLCV bars."""
        cfg = policy or {}
        cash = float(cfg.get("cash", STARTING_CASH))
        lot_size = int(cfg.get("lot_size", LOT_SIZE))
        stop_fraction = float(cfg.get("stop_fraction", STOP_FRACTION))
        fixed_notional = cfg.get("fixed_notional", cash)
        sleeve = cfg.get("sleeve")
        split_date = cfg.get("split_date")

        prep = self._prepare_market_data(bars)
        if prep is None:
            return {
                "trades": [],
                "rejections": [],
                "daily_equity": [],
                "order_events": [],
                "ending_equity": cash,
                "engine": self.engine_name,
                "accounting_checks": {
                    "cash_plus_position_equals_equity": True,
                    "realized_pnl_matches_ending_equity": True,
                },
            }
        date_to_index: dict[str, int] = prep["date_to_index"]
        final_date: str = prep["final_date"]
        valid_dates: set[str] = prep["valid_dates"]
        missing: list[dict[str, Any]] = []
        dated_signals: list[dict[str, Any]] = []
        feed_start_index = 0
        if signal is not None:
            entry_key = iso_date(signal["entry_date"]) if signal.get("entry_date") else None
            dated = {**dict(signal), "entry_date": entry_key}
            if entry_key not in valid_dates or entry_key == final_date:
                missing.append(
                    {
                        "signal_date": dated["signal_date"],
                        "entry_date": entry_key,
                        "pattern_ids": dated.get("pattern_ids", []),
                        "reason": "no_next_t1_session",
                    }
                )
            else:
                dated_signals.append(dated)
                assert entry_key is not None
                feed_start_index = max(0, date_to_index.get(entry_key, 0) - 1)
        cerebro = bt.Cerebro(cheat_on_open=True, stdstats=False)  # pyright: ignore[reportCallIssue]
        data = _PreparedArrayData(rows=prep["rows"], start_index=feed_start_index)
        cerebro.adddata(data)
        cerebro.addstrategy(
            _FixedRiskRewardStrategy,
            signals=dated_signals,
            lot_size=lot_size,
            stop_fraction=stop_fraction,
            last_date=final_date,
            bars=prep["raw_bars"],
            date_to_index=date_to_index,
            split_date=split_date,
            stop_on_exit=signal is not None,
            fixed_notional=fixed_notional,
        )
        cerebro.broker.setcash(cash)
        cerebro.broker.setcommission(commission=0.0)
        cerebro.broker.set_coo(True)
        strategy = cerebro.run(runonce=False, preload=False)[0]
        ending = float(cerebro.broker.getcash())
        curve: list[dict[str, Any]] = (
            strategy.curve[:-1] if strategy.curve and strategy.curve[-1]["shares"] == 0 else strategy.curve
        )
        if curve and not strategy.position.size:
            curve[-1].update({"cash": ending, "invested_value": 0.0, "equity": ending, "shares": 0})
        trades: list[dict[str, Any]] = strategy.trades
        if sleeve is not None:
            trades = [{**trade, "sleeve": sleeve} for trade in trades]
        result: ExecutionResult = {
            "trades": trades,
            "rejections": strategy.rejections + missing,
            "order_events": strategy.order_events,
            "daily_equity": curve,
            "ending_equity": ending,
            "engine": self.engine_name,
            "accounting_checks": {
                "cash_plus_position_equals_equity": all(
                    math.isclose(
                        point["cash"] + point["invested_value"],
                        point["equity"],
                        rel_tol=1e-9,
                        abs_tol=1e-6,
                    )
                    for point in curve
                ),
                "realized_pnl_matches_ending_equity": math.isclose(
                    cash + sum(trade["pnl"] for trade in trades),
                    ending,
                    rel_tol=1e-9,
                    abs_tol=1e-6,
                ),
            },
        }
        return result
