"""Backtesting.py-backed ExecutionAdapter for the Ticket 06 parity spike."""
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

from collections import defaultdict
import math
import time
from typing import Any, Mapping, Sequence, cast

from backtesting import Backtest, Strategy  # pyright: ignore[reportMissingTypeStubs]
import pandas as pd

from ..patterns import _at, flag_structure_exit_buffer  # pyright: ignore[reportPrivateUsage]
from .adapter import (
    LOT_SIZE,
    STARTING_CASH,
    STOP_FRACTION,
    ExecutionResult,
    check_flag_reentry_eligibility,
    is_support_spring_only_signal,
    iso_date,
    select_measured_target,
)


class _BacktestingPyStrategy(Strategy):  # pyright: ignore[reportUntypedBaseClass]
    """Strategy adapter mapping Caisen daily pattern rules onto backtesting.py."""

    # Parameters injected via Backtest.run(...)
    signals: Any = ()
    lot_size: int = LOT_SIZE
    last_date: str = ""
    raw_bars: Any = None
    date_to_index: Any = None
    flag_replay: Any = None
    flag_accounts: Any = None
    flag_broker_events: Any = None
    split_date: Any = None
    stop_on_exit: bool = False
    fixed_notional: Any = None
    eval_dates_set: Any = None
    dummy_date_str: str = ""
    sentinel_date_str: str = ""

    def init(self) -> None:
        self.by_signal_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for sig in self.signals:
            self.by_signal_date[iso_date(sig["signal_date"])].append(dict(sig))
        self.pending_entry_signal: dict[str, Any] | None = None
        self.pending_flag_attempt: dict[str, Any] = {}
        self.pending_flag_pattern_id: str | None = None
        self.position_meta: dict[str, Any] | None = None
        self.previous_structure_atr: float | None = None
        self.previous_structure_close: float | None = None
        self.flag_pole_accounts: dict[str, Any] = self.flag_accounts if self.flag_accounts is not None else {}
        self.flag_position_pattern_id: str | None = None
        self.recorded_trades: list[dict[str, Any]] = []
        self.rejections: list[dict[str, Any]] = []
        self.order_events: list[dict[str, Any]] = []
        self.curve: list[dict[str, Any]] = []
        self.recognition_seconds: float = 0.0
        self._closed_trade_count: int = 0
        self._active_trade_id: int | None = None
        self._pending_exit_reason: str | None = None
        self._bar_counter: int = -1

    def _broker_cash(self) -> float:
        bt_cash = float(self._broker._cash)  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]
        open_cost = sum(abs(int(t.size)) * float(t.entry_price) for t in self.trades)
        return bt_cash - open_cost

    def _current_date_str(self) -> str:
        ts: Any = self.data.index[-1]
        return iso_date(ts)

    def _sync_closed_trades(self, today: str) -> None:
        closed = list(self.closed_trades)
        while self._closed_trade_count < len(closed):
            bt_trade: Any = closed[self._closed_trade_count]
            self._closed_trade_count += 1
            entry = self.position_meta
            if entry is None:
                continue
            exit_price = float(bt_trade.exit_price)
            exit_ts: Any = pd.Timestamp(bt_trade.exit_time)
            is_sentinel = str(exit_ts.strftime("%Y-%m-%d %H:%M:%S")) == self.sentinel_date_str
            exit_date = self.last_date if is_sentinel else iso_date(exit_ts)
            if self._pending_exit_reason is not None:
                if (
                    self._pending_exit_reason in ("structure_exit", "measured_target_already_passed")
                    and float(self.data.Open[-1]) <= float(entry["stop_price"])
                ):
                    # Preserve gap-down open stop priority over pending structure/overshot exit.
                    role = "stop_loss"
                else:
                    role = self._pending_exit_reason
                self._pending_exit_reason = None
            elif entry.get("target_price") is not None and exit_price >= float(entry["target_price"]) - 1e-12:
                role = "take_profit"
            elif exit_price <= float(entry["stop_price"]) + 1e-12:
                role = "stop_loss"
            else:
                role = "end_of_period"

            shares = abs(int(bt_trade.size))
            pnl = (exit_price - entry["entry_price"]) * shares
            entry_idx = int(entry["entry_bar_offset"])
            exit_idx = len(self.raw_bars) if is_sentinel else int(self.date_to_index.get(exit_date, self._bar_counter))
            entry_dt = pd.Timestamp(entry["entry_date"])
            exit_dt = pd.Timestamp(exit_date)
            bar_low = float(self.data.Low[-1])
            bar_high = float(self.data.High[-1])
            self.recorded_trades.append(
                {
                    **entry,
                    "exit_date": exit_date,
                    "exit_price": exit_price,
                    "exit_reason": role,
                    "pnl": pnl,
                    "return_pct": exit_price / entry["entry_price"] - 1.0,
                    "holding_sessions": max(exit_idx - entry_idx, 0),
                    "holding_days": (exit_dt - entry_dt).days,
                    "same_bar_stop_target_touched": bool(
                        bar_low <= entry["stop_price"]
                        and entry["target_price"] is not None
                        and bar_high >= entry["target_price"]
                    ),
                    "exit_shares": shares,
                }
            )
            self.order_events.append(
                {
                    "order_ref": len(self.order_events) + 1,
                    "role": role,
                    "date": exit_date,
                    "status": "completed",
                    "size": shares,
                    "price": exit_price,
                    "commission": 0.0,
                    "cash_after": self._broker_cash(),
                }
            )
            if entry.get("flag_pole_id"):
                account = self.flag_pole_accounts[entry["flag_pole_id"]]
                account.update(exit_date=exit_date, exit_reason=role)
                account["closed_attempts"].add(entry["flag_attempt_id"])
                if self.flag_broker_events is not None:
                    trigger: dict[str, Any] = {}
                    if "structure_exit_signal_date" in entry:
                        trigger = {
                            "trigger_date": entry["structure_exit_signal_date"],
                            "threshold": entry["structure_exit_signal_price"],
                            "close": entry["structure_exit_signal_close"],
                        }
                    self.flag_broker_events.append(
                        (
                            self.flag_position_pattern_id,
                            {
                                "kind": "broker_exit_filled",
                                "date": exit_date,
                                "price": exit_price,
                                "shares": shares,
                                "pole_id": entry["flag_pole_id"],
                                "attempt_id": entry["flag_attempt_id"],
                                "boundary_version_id": entry["flag_boundary_version_id"],
                                "reason": role,
                                **trigger,
                            },
                        )
                    )
                self.flag_position_pattern_id = None
            self.position_meta = None
            self._active_trade_id = None

    def _on_new_entry_fill(self, today: str) -> None:
        if not self.trades or self.position_meta is not None:
            return
        bt_trade = self.trades[-1]
        if id(bt_trade) == self._active_trade_id:
            return
        self._active_trade_id = id(bt_trade)
        signal = self.pending_entry_signal
        self.pending_entry_signal = None
        if signal is None:
            return
        executed_price = float(bt_trade.entry_price)
        shares = abs(int(bt_trade.size))
        measured = select_measured_target(signal, executed_price, self.raw_bars, self.date_to_index)
        target_fraction = measured.get("target_fraction")
        target_price = (
            executed_price * (1.0 + float(target_fraction))
            if target_fraction is not None
            else measured.get("price")
        )
        self.order_events.append(
            {
                "order_ref": len(self.order_events) + 1,
                "role": "entry",
                "date": today,
                "status": "completed",
                "size": shares,
                "price": executed_price,
                "commission": 0.0,
                "cash_after": self._broker_cash(),
            }
        )
        self.position_meta = {
            "entry_index": self.date_to_index.get(today, self._bar_counter),
            "entry_bar_offset": self.date_to_index.get(today, self._bar_counter),
            "entry_date": today,
            "entry_price": executed_price,
            "shares": shares,
            "signal_date": signal["signal_date"],
            "pattern_ids": signal.get("pattern_ids", []),
            "pattern_types": signal.get("pattern_types", []),
            "pattern_tags": signal.get("pattern_tags", []),
            "pattern_labels": signal.get("pattern_labels", []),
            "stop_price": executed_price * (1.0 - STOP_FRACTION),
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

        flag_attempt = self.pending_flag_attempt
        pole_id = flag_attempt.get("pole_id")
        if pole_id:
            account = self.flag_pole_accounts.setdefault(pole_id, {"fills": 0, "closed_attempts": set()})
            self.position_meta.update(
                {
                    "flag_pole_id": pole_id,
                    "flag_reentry_number": account["fills"],
                    "flag_attempt_id": flag_attempt["attempt_id"],
                    "flag_boundary_version_id": flag_attempt["boundary_version_id"],
                }
            )
            account.update(fills=account["fills"] + 1, exit_date=None, exit_reason=None)
            self.flag_position_pattern_id = self.pending_flag_pattern_id
            if self.flag_broker_events is not None:
                self.flag_broker_events.append(
                    (
                        self.flag_position_pattern_id,
                        {
                            "kind": "broker_entry_filled",
                            "date": today,
                            "price": executed_price,
                            "shares": shares,
                            "pole_id": pole_id,
                            "attempt_id": flag_attempt["attempt_id"],
                            "boundary_version_id": flag_attempt["boundary_version_id"],
                        },
                    )
                )

        # Defer setting sl/tp until T+1 close so backtesting.py activates them at T+2.
        bt_trade.sl = self.position_meta["stop_price"]
        if self.position_meta["measured_target_status"] == "active" and target_price is not None:
            bt_trade.tp = float(target_price)
        else:
            self.position_meta["measured_target_status"] = "pending_prior_high"

    def _advance_position_at_close(self, today: str) -> None:
        target_meta = self.position_meta
        if target_meta is None or not self.trades:
            return
        bt_trade = self.trades[-1]
        close = float(self.data.Close[-1])
        structure_exit = target_meta.get("structure_exit_price")
        dynamic_exit = target_meta.get("dynamic_structure_exit")
        if dynamic_exit:
            current_idx = int(self.date_to_index.get(today, self._bar_counter))
            sessions_since_entry = current_idx - int(target_meta["entry_bar_offset"])
            rail_index = dynamic_exit["confirmation_index"] + 1 + sessions_since_entry
            previous_atr = float(self.previous_structure_atr or 0.0)
            structure_exit = _at(dynamic_exit["upper_rail"], rail_index) - flag_structure_exit_buffer(
                previous_atr, dynamic_exit["tick_size"]
            )
            high, low = float(self.data.High[-1]), float(self.data.Low[-1])
            previous_close = float(self.previous_structure_close or close)
            true_range = max(high - low, abs(high - previous_close), abs(low - previous_close))
            self.previous_structure_atr = previous_atr + (true_range - previous_atr) / 14.0
            self.previous_structure_close = close
        if structure_exit is not None and close < structure_exit:
            self._pending_exit_reason = "structure_exit"
            if dynamic_exit:
                target_meta.update(
                    {
                        "structure_exit_signal_date": today,
                        "structure_exit_signal_price": structure_exit,
                        "structure_exit_signal_close": close,
                    }
                )
            bt_trade.close()
            return
        if target_meta.get("measured_target_status") != "pending_prior_high":
            return
        if close <= target_meta["first_wave_high"]:
            if structure_exit is not None:
                target_meta["pullback_low"] = min(target_meta["pullback_low"], float(self.data.Low[-1]))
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
            self._pending_exit_reason = "measured_target_already_passed"
            bt_trade.close()
        else:
            bt_trade.tp = float(target)

    def next(self) -> None:
        raw_ts_idx: Any = self.data.index[-1]
        raw_ts: Any = pd.Timestamp(raw_ts_idx)
        raw_date = str(raw_ts.strftime("%Y-%m-%d %H:%M:%S"))
        if raw_date == self.dummy_date_str:
            return
        today = self._current_date_str()
        if raw_date == self.sentinel_date_str:
            self._sync_closed_trades(self.last_date)
            return

        self._bar_counter += 1
        self._sync_closed_trades(today)
        self._on_new_entry_fill(today)

        if self.flag_replay is not None and self._bar_counter < len(self.raw_bars):
            started = time.perf_counter()
            observed_date, observed_signals = next(self.flag_replay)
            self.recognition_seconds += time.perf_counter() - started
            if observed_date != today:
                raise RuntimeError(f"flag recognition date {observed_date} must match broker bar {today}")
            for signal in observed_signals:
                if self.split_date and signal["signal_date"] >= self.split_date:
                    signal["split"] = "historical_holdout_exposed"
                if is_support_spring_only_signal(signal):
                    continue
                entry_date = signal.get("entry_date")
                if not entry_date or entry_date == self.last_date:
                    self.rejections.append(
                        {
                            "signal_date": signal["signal_date"],
                            "entry_date": entry_date,
                            "pattern_ids": signal.get("pattern_ids", []),
                            "reason": "no_next_t1_session",
                        }
                    )
                else:
                    self.by_signal_date[iso_date(signal["signal_date"])].append(signal)

        if today == self.last_date and self.trades:
            bt_trade = self.trades[-1]
            bt_trade.sl = None  # pyright: ignore[reportAttributeAccessIssue]
            bt_trade.tp = None  # pyright: ignore[reportAttributeAccessIssue]
            self._pending_exit_reason = "end_of_period"
            bt_trade.close()
        elif self.trades and self.position_meta is not None:
            self._advance_position_at_close(today)

        if not self.trades and not self.orders:
            for signal in self.by_signal_date.get(today, []):
                entry_date = iso_date(signal["entry_date"]) if signal.get("entry_date") else None
                if not entry_date or entry_date not in self.eval_dates_set or entry_date == self.last_date:
                    continue
                flag_pattern_id, flag_attempt, reason = check_flag_reentry_eligibility(
                    signal, self.flag_pole_accounts
                )
                if reason:
                    self.rejections.append(
                        {
                            "signal_date": signal["signal_date"],
                            "entry_date": entry_date,
                            "pattern_ids": signal.get("pattern_ids", []),
                            "reason": reason,
                        }
                    )
                    continue
                # Causal constraint: backtesting.py Strategy.next() at T close cannot observe T+1 open.
                ref_price = float(self.data.Close[-1])
                measured = select_measured_target(signal, ref_price, self.raw_bars, self.date_to_index)
                if measured["status"] == "missing":
                    self.rejections.append(
                        {
                            "signal_date": signal["signal_date"],
                            "entry_date": entry_date,
                            "pattern_ids": signal.get("pattern_ids", []),
                            "reason": "missing_measured_target",
                        }
                    )
                    continue
                if measured["status"] == "invalid":
                    self.rejections.append(
                        {
                            "signal_date": signal["signal_date"],
                            "entry_date": entry_date,
                            "pattern_ids": signal.get("pattern_ids", []),
                            "reason": "measured_target_not_above_entry",
                        }
                    )
                    continue
                lot = int(signal.get("lot_size", self.lot_size))
                cash_avail = self._broker_cash()
                notional = float(self.fixed_notional) if self.fixed_notional is not None else cash_avail
                shares = int(min(notional, cash_avail) // (ref_price * lot)) * lot
                if shares <= 0:
                    self.rejections.append(
                        {
                            "signal_date": signal["signal_date"],
                            "entry_date": entry_date,
                            "pattern_ids": signal.get("pattern_ids", []),
                            "reason": "insufficient_cash",
                        }
                    )
                    continue
                self.pending_entry_signal = signal
                self.pending_flag_attempt = flag_attempt
                self.pending_flag_pattern_id = flag_pattern_id
                self.buy(size=shares)
                break

        close = float(self.data.Close[-1])
        shares_held = int(self.position.size)
        invested_value = float(shares_held) * close
        cash_now = self._broker_cash()
        self.curve.append(
            {
                "date": today,
                "cash": cash_now,
                "invested_value": invested_value,
                "equity": cash_now + invested_value,
                "shares": shares_held,
            }
        )


class BacktestingPyExecutionAdapter:
    """ExecutionAdapter backed by backtesting.py (for Ticket 06 parity spike)."""

    engine_name: str = "backtesting_py_broker"

    def prepare_market_data(self, bars: pd.DataFrame) -> dict[str, Any] | None:
        """Prepare OHLCV DataFrame with a prepended bar-0 shim and final-close sentinel."""
        frame = bars.copy().reset_index(drop=True)
        if frame.empty:
            return None
        frame["date"] = pd.to_datetime(frame["date"])
        frame = frame.sort_values("date", kind="mergesort").drop_duplicates("date", keep="last").reset_index(drop=True)
        eval_dates = [d.strftime("%Y-%m-%d") for d in frame["date"]]
        date_to_index = {d: index for index, d in enumerate(eval_dates)}
        final_date = eval_dates[-1]

        bt_df = frame[["date", "open", "high", "low", "close", "volume"]].copy()
        bt_df.columns = ["Date", "Open", "High", "Low", "Close", "Volume"]

        # backtesting.py skips bar index 0 (start = 1); prepend a dummy bar so bar 0 is visited.
        dummy_ts = frame["date"].iloc[0] - pd.Timedelta(days=1)
        dummy_row = pd.DataFrame(
            [
                {
                    "Date": dummy_ts,
                    "Open": float(frame["open"].iloc[0]),
                    "High": float(frame["high"].iloc[0]),
                    "Low": float(frame["low"].iloc[0]),
                    "Close": float(frame["close"].iloc[0]),
                    "Volume": 0.0,
                }
            ]
        )
        # Append a sentinel bar at last_date + 1s so trade.close() on last_date fills at last_date close.
        sentinel_ts = frame["date"].iloc[-1] + pd.Timedelta(seconds=1)
        final_close = float(frame["close"].iloc[-1])
        sentinel_row = pd.DataFrame(
            [
                {
                    "Date": sentinel_ts,
                    "Open": final_close,
                    "High": final_close,
                    "Low": final_close,
                    "Close": final_close,
                    "Volume": 0.0,
                }
            ]
        )
        full_bt_df = pd.concat([dummy_row, bt_df, sentinel_row], ignore_index=True)
        full_bt_df = full_bt_df.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]].astype(float)

        raw_bars = frame[["open", "high", "low", "close", "volume"]].astype(float).reset_index(drop=True)
        return {
            "bt_df": full_bt_df,
            "raw_bars": raw_bars,
            "eval_dates": eval_dates,
            "date_to_index": date_to_index,
            "valid_dates": set(eval_dates),
            "final_date": final_date,
            "dummy_date_str": dummy_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "sentinel_date_str": sentinel_ts.strftime("%Y-%m-%d %H:%M:%S"),
        }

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
        """Execute signals on backtesting.py's Backtest engine."""
        prep = prepared if prepared is not None else self.prepare_market_data(bars)
        if prep is None:
            return {
                "trades": [],
                "rejections": [],
                "daily_equity": [],
                "order_events": [],
                "ending_equity": float(cash),
                "engine": self.engine_name,
                "accounting_checks": {
                    "cash_plus_position_equals_equity": True,
                    "realized_pnl_matches_ending_equity": True,
                },
            }
        valid_dates: set[str] = prep["valid_dates"]
        final_date: str = prep["final_date"]
        dated_signals = [
            {**dict(signal), "entry_date": iso_date(signal["entry_date"]) if signal.get("entry_date") else None}
            for signal in signals
        ]
        missing = [
            {
                "signal_date": signal["signal_date"],
                "entry_date": signal["entry_date"],
                "pattern_ids": signal.get("pattern_ids", []),
                "reason": "no_next_t1_session",
            }
            for signal in dated_signals
            if signal["entry_date"] not in valid_dates or signal["entry_date"] == final_date
        ]
        dated_signals = [
            signal
            for signal in dated_signals
            if signal["entry_date"] in valid_dates and signal["entry_date"] != final_date
        ]

        bt_df: pd.DataFrame = prep["bt_df"]
        if feed_start_index > 0:
            # Keep dummy bar + bars[feed_start_index:] + sentinel bar.
            bt_df = pd.concat([bt_df.iloc[:1], bt_df.iloc[1 + int(feed_start_index) :]])

        bt = Backtest(bt_df, _BacktestingPyStrategy, cash=float(cash), commission=0.0, finalize_trades=False)
        stats = bt.run(
            signals=dated_signals,
            lot_size=int(lot_size),
            last_date=final_date,
            raw_bars=prep["raw_bars"],
            date_to_index=prep["date_to_index"],
            flag_replay=flag_replay,
            flag_accounts=flag_accounts,
            flag_broker_events=flag_broker_events,
            split_date=split_date,
            stop_on_exit=stop_on_exit,
            fixed_notional=fixed_notional,
            eval_dates_set=valid_dates,
            dummy_date_str=prep["dummy_date_str"],
            sentinel_date_str=prep["sentinel_date_str"],
        )
        strategy = cast(_BacktestingPyStrategy, stats["_strategy"])
        ending = float(stats["Equity Final [$]"])
        curve: list[dict[str, Any]] = strategy.curve
        if curve and not strategy.trades and curve[-1]["shares"] > 0:
            curve[-1].update({"cash": ending, "invested_value": 0.0, "equity": ending, "shares": 0})
        trades: list[dict[str, Any]] = strategy.recorded_trades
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
                    float(cash) + sum(trade["pnl"] for trade in trades),
                    ending,
                    rel_tol=1e-9,
                    abs_tol=1e-6,
                ),
            },
        }
        if flag_replay is not None:
            result["recognition_seconds"] = strategy.recognition_seconds
        return result
