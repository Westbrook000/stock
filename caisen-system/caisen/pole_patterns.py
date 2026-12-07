"""Causal recognizer for Flagpole + Parallel Flag Channel (Bull Flag V2) and Prior-Rally structures."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

from .main_bottoms import MAIN_RULES
from .patterns import _at, invalidation_atr_buffer
from .schemas import Pattern

SOURCE_RULE_VERSION = str(MAIN_RULES.get("source_rule_version", "unknown"))
_INV_PHI = (math.sqrt(5.0) - 1.0) / 2.0
_INV_PHI2 = 1.0 - _INV_PHI


@dataclass(frozen=True)
class PriorThrust:
    """Causal upward thrust (Flagpole or Prior Rally) selected by maximum close-based Kaufman ER."""

    lo0_idx: int
    hi0_idx: int
    lo0_date: str
    hi0_date: str
    lo0_price: float
    hi0_price: float
    lo0_close: float
    hi0_close: float
    pole_bars: int
    pole_height: float
    gain_pct: float
    er: float
    prior_position_ratio: Optional[float]


@dataclass(frozen=True)
class ParallelFlagChannel:
    """1D minimum-width downward-sloping parallel channel fitted after a Flagpole."""

    frozen_idx: int
    frozen_date: str
    flag_bars: int
    slope: float
    upper_intercept: float
    lower_intercept: float
    width: float
    width_ratio: float
    pullback_low: float
    pullback_low_idx: int
    pullback_low_date: str
    retrace_ratio: float
    max_wick_pierce_atr: float


def compute_prior_position_ratio(
    ref_price: float,
    upto_idx: int,
    prefix_min_low: list[float],
    prefix_max_high: list[float],
    prior_price_context: Optional[dict] = None,
) -> Optional[float]:
    """Return causal historical position ratio in [0, 1] at `upto_idx` for attribution."""
    if upto_idx < 0 or upto_idx >= len(prefix_min_low) or not math.isfinite(ref_price):
        return None
    ctx = prior_price_context or {}
    try:
        ctx_low = float(ctx.get("low", math.inf))
    except (TypeError, ValueError):
        ctx_low = math.inf
    try:
        ctx_high = float(ctx.get("high", -math.inf))
    except (TypeError, ValueError):
        ctx_high = -math.inf
    range_low = min(float(prefix_min_low[upto_idx]), ctx_low)
    range_high = max(float(prefix_max_high[upto_idx]), ctx_high)
    if not (math.isfinite(range_low) and math.isfinite(range_high) and range_high > range_low):
        return None
    ratio = (float(ref_price) - range_low) / (range_high - range_low)
    return float(min(max(ratio, 0.0), 1.0))


def find_best_prior_thrust(
    hi0_idx: int,
    close_arr: list[float],
    high_arr: list[float],
    low_arr: list[float],
    atr_arr: list[float],
    date_strings: list[str],
    close_abs_diff_prefix: list[float],
    prefix_min_low: list[float],
    prefix_max_high: list[float],
    *,
    prior_price_context: Optional[dict] = None,
    min_bars: int = 4,
    max_bars: int = 25,
    min_er: float = 0.45,
    min_gain_pct: float = 0.08,
    min_gain_atr: float = 4.0,
) -> Optional[PriorThrust]:
    """Find the causal origin `lo0` in `[hi0 - max_bars, hi0 - min_bars]` maximizing close-based ER."""
    if hi0_idx < min_bars or hi0_idx >= len(close_arr):
        return None
    hi_close = float(close_arr[hi0_idx])
    hi_price = float(high_arr[hi0_idx])
    hi_atr = float(atr_arr[hi0_idx]) if hi0_idx < len(atr_arr) else math.nan
    if not (math.isfinite(hi_close) and hi_close > 0.0 and math.isfinite(hi_price) and hi_price > 0.0):
        return None
    atr_pct = (hi_atr / hi_close) if (math.isfinite(hi_atr) and hi_atr > 0.0) else 0.0
    required_gain = max(float(min_gain_pct), float(min_gain_atr) * atr_pct)

    best_score: Optional[tuple[float, float, int]] = None
    best_lo0: Optional[int] = None
    best_gain = 0.0
    best_er = 0.0
    best_lo_price = 0.0
    best_lo_close = 0.0

    start_lo = max(0, hi0_idx - int(max_bars))
    end_lo = hi0_idx - int(min_bars)
    hi_prefix = float(close_abs_diff_prefix[hi0_idx])

    for lo0_idx in range(start_lo, end_lo + 1):
        lo_close = float(close_arr[lo0_idx])
        lo_price = float(low_arr[lo0_idx])
        if not (math.isfinite(lo_close) and lo_close > 0.0 and math.isfinite(lo_price) and lo_price > 0.0):
            continue
        net = hi_close - lo_close
        if net <= 0.0 or hi_price <= lo_price:
            continue
        gain_pct = net / lo_close
        if gain_pct < required_gain - 1e-12:
            continue
        path = hi_prefix - float(close_abs_diff_prefix[lo0_idx])
        er = (net / path) if path > 1e-15 else 1.0
        er = min(max(er, 0.0), 1.0)
        if er < float(min_er) - 1e-12:
            continue
        score = (er, gain_pct, lo0_idx)
        if best_score is None or score > best_score:
            best_score = score
            best_lo0 = lo0_idx
            best_gain = gain_pct
            best_er = er
            best_lo_price = lo_price
            best_lo_close = lo_close

    if best_lo0 is None:
        return None

    prior_pos = compute_prior_position_ratio(
        best_lo_close, best_lo0, prefix_min_low, prefix_max_high, prior_price_context
    )
    return PriorThrust(
        lo0_idx=int(best_lo0),
        hi0_idx=int(hi0_idx),
        lo0_date=date_strings[best_lo0],
        hi0_date=date_strings[hi0_idx],
        lo0_price=float(best_lo_price),
        hi0_price=float(hi_price),
        lo0_close=float(best_lo_close),
        hi0_close=float(hi_close),
        pole_bars=int(hi0_idx - best_lo0),
        pole_height=float(hi_price - best_lo_price),
        gain_pct=float(best_gain),
        er=float(best_er),
        prior_position_ratio=prior_pos,
    )


def check_dual_track_rail_coverage(
    body_arr: np.ndarray,
    extreme_arr: np.ndarray,
    atr_arr: np.ndarray,
    slope: float,
    intercept: float,
    start_idx: int,
    end_idx: int,
    *,
    is_upper: bool,
    tick_size: float,
    max_wick_pierce_atr: float,
    wick_start_idx: Optional[int] = None,
) -> tuple[bool, float]:
    """Validate Body-Strict Coverage and per-bar ATR Wick Piercing Cap along a rail."""
    if end_idx < start_idx:
        return False, math.inf
    xs = np.arange(start_idx, end_idx + 1, dtype=float)
    line_vals = float(slope) * xs + float(intercept)
    bodies = body_arr[start_idx : end_idx + 1]
    if is_upper:
        if np.any(np.isfinite(bodies) & (bodies > line_vals + 1e-12)):
            return False, math.inf
    else:
        if np.any(np.isfinite(bodies) & (bodies < line_vals - 1e-12)):
            return False, math.inf

    w_start = start_idx if wick_start_idx is None else max(start_idx, int(wick_start_idx))
    if w_start > end_idx:
        return True, 0.0
    w_offset = w_start - start_idx
    w_line = line_vals[w_offset:]
    w_ext = extreme_arr[w_start : end_idx + 1]
    w_atr = atr_arr[w_start : end_idx + 1]
    pierces = (w_ext - w_line) if is_upper else (w_line - w_ext)

    max_ratio = 0.0
    min_tick_cap = 2.0 * max(float(tick_size), 1e-6)
    for k in range(len(pierces)):
        p_val = float(pierces[k])
        if not math.isfinite(p_val) or p_val <= 1e-12:
            continue
        atr_k = float(w_atr[k]) if math.isfinite(w_atr[k]) else 0.0
        cap = max(min_tick_cap, float(max_wick_pierce_atr) * atr_k) if atr_k > 0.0 else min_tick_cap
        if p_val > cap + 1e-12:
            return False, math.inf
        if atr_k > 0.0:
            max_ratio = max(max_ratio, p_val / atr_k)
    return True, float(max_ratio)


def fit_parallel_flag_channel(
    pole: PriorThrust,
    frozen_idx: int,
    body_top_arr: np.ndarray,
    body_bot_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
    atr_arr: np.ndarray,
    date_strings: list[str],
    *,
    tick_size: float,
    flag_min_bars: int = 5,
    flag_max_bars: int = 20,
    min_retrace: float = 0.12,
    max_retrace: float = 0.50,
    max_channel_width_ratio: float = 0.35,
    max_wick_pierce_atr: float = 0.50,
) -> Optional[ParallelFlagChannel]:
    """Solve 1D convex minimum-width downward-sloping parallel channel over `[hi0+1, frozen_idx]`."""
    hi0_idx = pole.hi0_idx
    flag_bars = frozen_idx - hi0_idx
    if flag_bars < int(flag_min_bars) or flag_bars > int(flag_max_bars) or flag_bars > pole.pole_bars:
        return None
    pole_height = pole.pole_height
    if pole_height <= 0.0 or frozen_idx >= len(low_arr):
        return None

    pb_start = hi0_idx + 1
    pb_end = frozen_idx
    pb_highs = high_arr[pb_start : pb_end + 1]
    pb_closes = close_arr[pb_start : pb_end + 1]
    pb_lows = low_arr[pb_start : pb_end + 1]
    if not (np.all(np.isfinite(pb_highs)) and np.all(np.isfinite(pb_lows)) and np.all(np.isfinite(pb_closes))):
        return None
    if float(np.max(pb_highs)) > pole.hi0_price + 1e-12 or float(np.max(pb_closes)) > pole.hi0_price + 1e-12:
        return None

    rel_min = int(np.argmin(pb_lows))
    pullback_low_idx = pb_start + rel_min
    pullback_low = float(pb_lows[rel_min])
    retrace_ratio = (pole.hi0_price - pullback_low) / pole_height
    if retrace_ratio < float(min_retrace) - 1e-12 or retrace_ratio > float(max_retrace) + 1e-12:
        return None

    xs_u = np.arange(hi0_idx, pb_end + 1, dtype=float)
    bt_u = body_top_arr[hi0_idx : pb_end + 1]
    xs_l = np.arange(pb_start, pb_end + 1, dtype=float)
    bb_l = body_bot_arr[pb_start : pb_end + 1]
    if not (np.all(np.isfinite(bt_u)) and np.all(np.isfinite(bb_l))):
        return None

    a_min = -1.2 * pole_height / float(flag_bars)
    a_max = -1e-6 * max(pole_height, float(tick_size)) / float(flag_bars)
    if not (a_min < a_max < 0.0):
        return None

    def _eval(slope_val: float) -> tuple[float, float, float]:
        b_top = float(np.max(bt_u - slope_val * xs_u))
        b_bot = float(np.min(bb_l - slope_val * xs_l))
        return b_top - b_bot, b_top, b_bot

    lo = a_min
    hi = a_max
    x1 = lo + _INV_PHI2 * (hi - lo)
    x2 = lo + _INV_PHI * (hi - lo)
    w1, _, _ = _eval(x1)
    w2, _, _ = _eval(x2)
    for _ in range(16):
        if w1 <= w2:
            hi = x2
            x2 = x1
            w2 = w1
            x1 = lo + _INV_PHI2 * (hi - lo)
            w1, _, _ = _eval(x1)
        else:
            lo = x1
            x1 = x2
            w1 = w2
            x2 = lo + _INV_PHI * (hi - lo)
            w2, _, _ = _eval(x2)

    a_mid = 0.5 * (lo + hi)
    candidates = [(w1, x1), (w2, x2), (_eval(a_mid)[0], a_mid)]
    _, slope_best = min(candidates, key=lambda item: item[0])
    width, b_top, b_bot = _eval(slope_best)

    # Require genuine downward slope (reject flat horizontal boxes).
    if -slope_best * float(flag_bars) < max(float(tick_size), 0.01 * pole_height):
        return None

    width_ratio = width / pole_height
    if width < 0.0 or width_ratio > float(max_channel_width_ratio) + 1e-12:
        return None

    upper_ok, upper_pierce = check_dual_track_rail_coverage(
        body_top_arr,
        high_arr,
        atr_arr,
        slope_best,
        b_top,
        hi0_idx,
        pb_end,
        is_upper=True,
        tick_size=tick_size,
        max_wick_pierce_atr=max_wick_pierce_atr,
        wick_start_idx=pb_start,
    )
    if not upper_ok:
        return None
    lower_ok, lower_pierce = check_dual_track_rail_coverage(
        body_bot_arr,
        low_arr,
        atr_arr,
        slope_best,
        b_bot,
        pb_start,
        pb_end,
        is_upper=False,
        tick_size=tick_size,
        max_wick_pierce_atr=max_wick_pierce_atr,
        wick_start_idx=pb_start,
    )
    if not lower_ok:
        return None

    return ParallelFlagChannel(
        frozen_idx=int(frozen_idx),
        frozen_date=date_strings[frozen_idx],
        flag_bars=int(flag_bars),
        slope=float(slope_best),
        upper_intercept=float(b_top),
        lower_intercept=float(b_bot),
        width=float(width),
        width_ratio=float(width_ratio),
        pullback_low=float(pullback_low),
        pullback_low_idx=int(pullback_low_idx),
        pullback_low_date=date_strings[pullback_low_idx],
        retrace_ratio=float(retrace_ratio),
        max_wick_pierce_atr=float(max(upper_pierce, lower_pierce)),
    )


class PolePatternTracker:
    """Causal tracker for Bull Flag V2 (and future Prior-Rally Pole patterns)."""

    def __init__(
        self,
        code: str,
        kind: str,
        timeframe: str,
        tick_size: float,
        config,
        recognition_context: Optional[dict] = None,
        prior_price_context: Optional[dict] = None,
    ):
        self.code = str(code)
        self.kind = str(kind)
        self.timeframe = str(timeframe)
        self.tick_size = max(float(tick_size), 1e-6)
        self.config = config
        self.recognition_context = deepcopy(recognition_context or {})
        self.prior_price_context = prior_price_context or {}

        self.bull_flag_v2_mode = bool(getattr(config, "bull_flag_v2_mode", False))
        self.pole_min_bars = int(getattr(config, "bull_flag_v2_pole_min_bars", 4))
        self.pole_max_bars = int(getattr(config, "bull_flag_v2_pole_max_bars", 25))
        self.pole_min_er = float(getattr(config, "bull_flag_v2_pole_min_er", 0.45))
        self.pole_min_gain_pct = float(getattr(config, "bull_flag_v2_pole_min_gain_pct", 0.08))
        self.pole_min_gain_atr = float(getattr(config, "bull_flag_v2_pole_min_gain_atr", 4.0))
        self.flag_min_bars = int(getattr(config, "bull_flag_v2_flag_min_bars", 5))
        self.flag_max_bars = int(getattr(config, "bull_flag_v2_flag_max_bars", 20))
        self.min_retrace = float(getattr(config, "bull_flag_v2_min_retrace", 0.12))
        self.max_retrace = float(getattr(config, "bull_flag_v2_max_retrace", 0.50))
        self.max_channel_width_ratio = float(getattr(config, "bull_flag_v2_max_channel_width_ratio", 0.35))
        self.max_wick_pierce_atr = float(getattr(config, "bull_flag_v2_max_wick_pierce_atr", 0.50))

        self.close_abs_diff_prefix: list[float] = []
        self.body_top_values: list[float] = []
        self.body_bot_values: list[float] = []
        self.prefix_min_low: list[float] = []
        self.prefix_max_high: list[float] = []
        self._last_close: Optional[float] = None
        self._synced_through: int = -1

        # Active peak candidates keyed by hi0_idx:
        # {"hi0_idx": int, "hi0_price": float, "pole": Optional[PriorThrust],
        #  "pole_checked": bool, "channel": Optional[ParallelFlagChannel]}
        self.active_peaks: dict[int, dict] = {}
        self.consumed_peak_indices: set[int] = set()
        self.consumed_flag_phases: list[dict] = []
        self._consumed_by_bin: dict[int, list[dict]] = defaultdict(list)

        self.confirmed_patterns: list[Pattern] = []
        self.invalidated_patterns: list[Pattern] = []

    def on_bar(self, index: int, open_p: float, high_p: float, low_p: float, close_p: float):
        """Incrementally update O(1) prefix difference sum, candle bodies, and causal price bounds."""
        idx = int(index)
        if idx <= self._synced_through:
            return
        o_val = float(open_p)
        h_val = float(high_p)
        l_val = float(low_p)
        c_val = float(close_p)
        if idx == 0:
            self.close_abs_diff_prefix.append(0.0)
            self.prefix_min_low.append(l_val if math.isfinite(l_val) else math.inf)
            self.prefix_max_high.append(h_val if math.isfinite(h_val) else -math.inf)
        else:
            prev_c = self._last_close
            diff = abs(c_val - prev_c) if (prev_c is not None and math.isfinite(c_val) and math.isfinite(prev_c)) else 0.0
            self.close_abs_diff_prefix.append(self.close_abs_diff_prefix[-1] + diff)
            prev_min = self.prefix_min_low[-1]
            prev_max = self.prefix_max_high[-1]
            self.prefix_min_low.append(min(prev_min, l_val) if math.isfinite(l_val) else prev_min)
            self.prefix_max_high.append(max(prev_max, h_val) if math.isfinite(h_val) else prev_max)
        if math.isfinite(o_val) and math.isfinite(c_val):
            self.body_top_values.append(max(o_val, c_val))
            self.body_bot_values.append(min(o_val, c_val))
        else:
            self.body_top_values.append(c_val)
            self.body_bot_values.append(c_val)
        self._last_close = c_val if math.isfinite(c_val) else self._last_close
        self._synced_through = idx

    def _ensure_synced(self, session, current_index: int):
        if self._synced_through >= current_index:
            return
        for idx in range(self._synced_through + 1, current_index + 1):
            self.on_bar(
                idx,
                session.open_values[idx],
                session.high_values[idx],
                session.low_values[idx],
                session.close_values[idx],
            )

    def _boundary_bin(self, val: float) -> int:
        return int(math.floor(float(val) / max(self.tick_size, 1e-6)))

    def _is_flag_phase_consumed(self, upper_line: dict, hi0_idx: int, frozen_idx: int) -> bool:
        mid_idx = 0.5 * (hi0_idx + frozen_idx)
        mid_val = _at(upper_line, mid_idx)
        b = self._boundary_bin(mid_val)
        for db in (-2, -1, 0, 1, 2):
            for phase in self._consumed_by_bin.get(b + db, ()):
                tol = float(phase["tolerance"])
                p_line = phase["line"]
                p_hi0 = int(phase["hi0_idx"])
                p_end = int(phase["frozen_idx"])
                cmp_left = max(hi0_idx, p_hi0)
                cmp_right = min(frozen_idx, p_end)
                if cmp_right < cmp_left:
                    continue
                if (
                    abs(_at(upper_line, cmp_left) - _at(p_line, cmp_left)) <= tol
                    and abs(_at(upper_line, cmp_right) - _at(p_line, cmp_right)) <= tol
                ):
                    return True
        return False

    def _remember_consumed_flag_phase(
        self, upper_line: dict, hi0_idx: int, frozen_idx: int, atr_val: float, reason: str
    ):
        tol = max(2.0 * self.tick_size, 0.5 * max(float(atr_val), 0.0))
        mid_val = _at(upper_line, 0.5 * (hi0_idx + frozen_idx))
        phase = {
            "line": dict(upper_line),
            "hi0_idx": int(hi0_idx),
            "frozen_idx": int(frozen_idx),
            "tolerance": float(tol),
            "reason": str(reason),
        }
        self.consumed_flag_phases.append(phase)
        self._consumed_by_bin[self._boundary_bin(mid_val)].append(phase)

    def _build_flag_pattern(
        self,
        session,
        pole: PriorThrust,
        channel: ParallelFlagChannel,
        *,
        state: str,
        confirmed_idx: Optional[int] = None,
        breakout_close: Optional[float] = None,
        required_close: Optional[float] = None,
        prior_atr: Optional[float] = None,
        upper_at_confirm: Optional[float] = None,
    ) -> Pattern:
        offset = int(session.coordinate_offset)
        slope = float(channel.slope)
        upper_intercept_global = float(channel.upper_intercept - slope * offset)
        lower_intercept_global = float(channel.lower_intercept - slope * offset)
        upper_line = {"slope": slope, "intercept": upper_intercept_global}
        lower_line = {"slope": slope, "intercept": lower_intercept_global}

        anchors = [
            {"date": pole.lo0_date, "price": float(pole.lo0_price), "kind": "low"},
            {"date": pole.hi0_date, "price": float(pole.hi0_price), "kind": "high"},
            {"date": channel.pullback_low_date, "price": float(channel.pullback_low), "kind": "low"},
        ]
        if channel.frozen_idx != channel.pullback_low_idx:
            anchors.append(
                {
                    "date": channel.frozen_date,
                    "price": float(session.close_values[channel.frozen_idx]),
                    "kind": "high",
                }
            )

        key_points = {}
        pivot_entries = [
            (pole.lo0_idx, pole.lo0_date, pole.lo0_price, "low"),
            (pole.hi0_idx, pole.hi0_date, pole.hi0_price, "high"),
            (channel.pullback_low_idx, channel.pullback_low_date, channel.pullback_low, "low"),
        ]
        if channel.frozen_idx != channel.pullback_low_idx:
            pivot_entries.append(
                (
                    channel.frozen_idx,
                    channel.frozen_date,
                    float(session.close_values[channel.frozen_idx]),
                    "high",
                )
            )
        for n, (p_idx, p_date, p_price, p_kind) in enumerate(pivot_entries, 1):
            key_points[f"pivot_{n}_index"] = int(p_idx + offset)
            key_points[f"pivot_{n}_date"] = str(p_date)
            key_points[f"pivot_{n}"] = float(p_price)
            key_points[f"pivot_{n}_kind"] = str(p_kind)
        key_points["first_trough_index"] = int(pole.lo0_idx + offset)
        key_points["latest_anchor_index"] = int(channel.frozen_idx + offset)
        key_points["pivot_scale"] = "flag_v2"
        key_points["pullback_low"] = float(channel.pullback_low)

        geometry = {
            "version": "v2",
            "impulse": float(pole.pole_height),
            "correction_ratio": float(channel.retrace_ratio),
            "known_at": channel.frozen_date,
            "pole_lo0_index": int(pole.lo0_idx + offset),
            "pole_lo0_date": pole.lo0_date,
            "pole_hi0_index": int(pole.hi0_idx + offset),
            "pole_hi0_date": pole.hi0_date,
            "pole_bars": int(pole.pole_bars),
            "pole_gain_pct": float(pole.gain_pct),
            "pole_er": float(pole.er),
            "flag_bars": int(channel.flag_bars),
            "pullback_low": float(channel.pullback_low),
            "pullback_low_index": int(channel.pullback_low_idx + offset),
            "pullback_low_date": channel.pullback_low_date,
            "channel_slope": slope,
            "channel_upper_intercept": upper_intercept_global,
            "channel_lower_intercept": lower_intercept_global,
            "channel_width": float(channel.width),
            "channel_width_ratio": float(channel.width_ratio),
            "max_wick_pierce_atr": float(channel.max_wick_pierce_atr),
            "prior_position_ratio": pole.prior_position_ratio,
            "lower_rail": lower_line,
            "anchors": anchors,
        }

        pattern_id = f"{self.code}-{self.timeframe}-bull_flag-{pole.lo0_date}-{pole.hi0_date}-{channel.frozen_date}"
        data_version = session.provenance.get("data_version", "unknown")
        engine_version = self.recognition_context.get("engine_version", "caisen-pole-patterns-v2")

        if state == "forming":
            evidence = [
                {"code": "flag_geometry", "value": geometry},
                {
                    "code": "flag_lifecycle",
                    "value": {
                        "state": "forming",
                        "known_at": channel.frozen_date,
                        "anchors": anchors,
                        "events": [],
                    },
                },
                {"code": "recognition_context", "value": deepcopy(self.recognition_context)},
            ]
            return Pattern(
                pattern_id=pattern_id,
                code=self.code,
                kind=self.kind,
                timeframe=self.timeframe,
                pattern_type="bull_flag",
                direction="bullish",
                state="forming",
                formed_at=pole.lo0_date,
                confirmed_at=None,
                key_points=key_points,
                neckline=upper_line,
                invalidation=float(pole.lo0_price),
                targets=[],
                evidence=evidence,
                data_version=data_version,
                last_observed_date=channel.frozen_date,
                rule_version=engine_version,
                source_rule_version=SOURCE_RULE_VERSION,
            )

        confirm_idx = int(confirmed_idx)
        confirm_date = session.date_strings[confirm_idx]
        close_val = float(breakout_close)
        unlocked = close_val > float(pole.hi0_price)
        first_target = float(channel.pullback_low + pole.pole_height) if unlocked else None
        targets = [first_target] if first_target is not None else []
        evidence = [
            {"code": "flag_geometry", "value": geometry},
            {
                "code": "flag_breakout",
                "value": {
                    "date": confirm_date,
                    "close": close_val,
                    "frozen_boundary": float(upper_at_confirm),
                    "required_close": float(required_close),
                    "atr14_previous": float(prior_atr),
                    "prior_high": float(pole.hi0_price),
                    "impulse_size": float(pole.pole_height),
                    "pullback_low": float(channel.pullback_low),
                    "measured_target_locked": not unlocked,
                    "flag_breakout_stage": "prior_high_cleared" if unlocked else "channel_breakout",
                    "target": first_target,
                    "prior_position_ratio": pole.prior_position_ratio,
                },
            },
            {
                "code": "flag_lifecycle",
                "value": {
                    "state": "confirmed",
                    "known_at": channel.frozen_date,
                    "entry_eligible_at_confirmation": True,
                    "entry_eligibility_at_confirmation_status": "known",
                    "confirmation_selected_at": confirm_date,
                    "target": first_target,
                    "anchors": anchors,
                    "events": [
                        {
                            "date": confirm_date,
                            "kind": "confirmed",
                            "boundary": float(upper_at_confirm),
                        }
                    ],
                },
            },
            {"code": "recognition_context", "value": deepcopy(self.recognition_context)},
        ]
        return Pattern(
            pattern_id=pattern_id,
            code=self.code,
            kind=self.kind,
            timeframe=self.timeframe,
            pattern_type="bull_flag",
            direction="bullish",
            state="confirmed",
            formed_at=pole.lo0_date,
            confirmed_at=confirm_idx + offset,
            key_points=key_points,
            neckline=upper_line,
            invalidation=float(pole.lo0_price),
            targets=targets,
            evidence=evidence,
            data_version=data_version,
            confirmation_date=confirm_date,
            last_observed_date=confirm_date,
            rule_version=engine_version,
            source_rule_version=SOURCE_RULE_VERSION,
        )

    def _step_bull_flag_v2(
        self,
        session,
        current_index: int,
        body_top_arr: np.ndarray,
        body_bot_arr: np.ndarray,
        high_arr: np.ndarray,
        low_arr: np.ndarray,
        close_arr: np.ndarray,
        atr_arr: np.ndarray,
    ) -> list[Pattern]:
        confirmed_candidates: list[tuple[tuple[float, float, int], int, dict]] = []
        close_curr = float(close_arr[current_index])
        high_curr = float(high_arr[current_index])
        low_curr = float(low_arr[current_index])
        date_strings = session.date_strings
        usable_atr = (
            current_index >= 1
            and (current_index - 1) < len(atr_arr)
            and math.isfinite(atr_arr[current_index - 1])
            and float(atr_arr[current_index - 1]) > 0.0
        )
        prior_atr = float(atr_arr[current_index - 1]) if usable_atr else 0.0
        min_buf = 2.0 * self.tick_size

        # 1. Check Buffered Breakout on frozen channels from t - 1.
        if usable_atr and math.isfinite(close_curr):
            prev_atr = (
                float(atr_arr[current_index - 2])
                if current_index >= 2 and math.isfinite(atr_arr[current_index - 2])
                else 0.0
            )
            for hi0_idx, entry in list(self.active_peaks.items()):
                channel: Optional[ParallelFlagChannel] = entry.get("channel")
                pole: Optional[PriorThrust] = entry.get("pole")
                if channel is None or pole is None or hi0_idx in self.consumed_peak_indices:
                    continue
                if current_index <= channel.frozen_idx:
                    continue
                upper_local = {"slope": channel.slope, "intercept": channel.upper_intercept}
                if self._is_flag_phase_consumed(upper_local, hi0_idx, channel.frozen_idx):
                    self.consumed_peak_indices.add(hi0_idx)
                    self.active_peaks.pop(hi0_idx, None)
                    continue
                upper_at_curr = float(_at(upper_local, current_index))
                required_curr = upper_at_curr + max(min_buf, prior_atr)
                if current_index - 1 > channel.frozen_idx:
                    prev_close = float(close_arr[current_index - 1])
                    prev_req = float(_at(upper_local, current_index - 1)) + max(min_buf, prev_atr)
                    if prev_close > prev_req:
                        self._remember_consumed_flag_phase(
                            upper_local, hi0_idx, channel.frozen_idx, prior_atr, "buffered_crossing_previously_consumed"
                        )
                        self.consumed_peak_indices.add(hi0_idx)
                        self.active_peaks.pop(hi0_idx, None)
                        continue
                if close_curr > required_curr:
                    score = (pole.er, -channel.width_ratio, hi0_idx)
                    confirmed_candidates.append(
                        (
                            score,
                            hi0_idx,
                            {
                                "pole": pole,
                                "channel": channel,
                                "upper_local": upper_local,
                                "upper_at_curr": upper_at_curr,
                                "required_curr": required_curr,
                            },
                        )
                    )

        emitted: list[Pattern] = []
        if confirmed_candidates:
            confirmed_candidates.sort(key=lambda item: item[0], reverse=True)
            _, best_hi0, info = confirmed_candidates[0]
            pole = info["pole"]
            channel = info["channel"]
            pattern = self._build_flag_pattern(
                session,
                pole,
                channel,
                state="confirmed",
                confirmed_idx=current_index,
                breakout_close=close_curr,
                required_close=info["required_curr"],
                prior_atr=prior_atr,
                upper_at_confirm=info["upper_at_curr"],
            )
            self._remember_consumed_flag_phase(
                info["upper_local"], best_hi0, channel.frozen_idx, prior_atr, "confirmed"
            )
            for _, hi0_idx, _ in confirmed_candidates:
                self.consumed_peak_indices.add(hi0_idx)
                self.active_peaks.pop(hi0_idx, None)
            self.confirmed_patterns.append(pattern)
            emitted.append(pattern)

        # 2. Update surviving active peaks with bar `current_index` and retire breached peaks.
        inv_buf = invalidation_atr_buffer(session.atr_values, current_index)
        for hi0_idx, entry in list(self.active_peaks.items()):
            if hi0_idx in self.consumed_peak_indices:
                self.active_peaks.pop(hi0_idx, None)
                continue
            hi0_price = float(entry["hi0_price"])
            elapsed = current_index - hi0_idx
            if (
                not math.isfinite(high_curr)
                or not math.isfinite(low_curr)
                or not math.isfinite(close_curr)
                or high_curr > hi0_price + 1e-12
                or elapsed > self.flag_max_bars
            ):
                self.active_peaks.pop(hi0_idx, None)
                continue

            if elapsed >= self.flag_min_bars and not entry["pole_checked"]:
                entry["pole_checked"] = True
                pole = find_best_prior_thrust(
                    hi0_idx,
                    close_arr,
                    high_arr,
                    low_arr,
                    atr_arr,
                    date_strings,
                    self.close_abs_diff_prefix,
                    self.prefix_min_low,
                    self.prefix_max_high,
                    prior_price_context=self.prior_price_context,
                    min_bars=self.pole_min_bars,
                    max_bars=self.pole_max_bars,
                    min_er=self.pole_min_er,
                    min_gain_pct=self.pole_min_gain_pct,
                    min_gain_atr=self.pole_min_gain_atr,
                )
                entry["pole"] = pole
                if pole is not None:
                    # Verify bars (hi0_idx + 1 .. current_index - 1) did not already breach pole floor or max retrace.
                    pb_slice_low = low_arr[hi0_idx + 1 : current_index]
                    pb_slice_close = close_arr[hi0_idx + 1 : current_index]
                    if len(pb_slice_low):
                        min_pb_low = float(np.min(pb_slice_low))
                        if (pole.hi0_price - min_pb_low) / pole.pole_height > self.max_retrace + 1e-12:
                            entry["pole"] = None
                        else:
                            for j in range(hi0_idx + 1, current_index):
                                if float(close_arr[j]) < pole.lo0_price - invalidation_atr_buffer(session.atr_values, j):
                                    entry["pole"] = None
                                    break
                if entry["pole"] is None:
                    self.active_peaks.pop(hi0_idx, None)
                    continue

            pole = entry.get("pole")
            if pole is None:
                continue

            if elapsed > pole.pole_bars:
                self.active_peaks.pop(hi0_idx, None)
                continue
            if close_curr < pole.lo0_price - inv_buf:
                self.active_peaks.pop(hi0_idx, None)
                continue
            if (pole.hi0_price - low_curr) / pole.pole_height > self.max_retrace + 1e-12:
                self.active_peaks.pop(hi0_idx, None)
                continue

            if elapsed >= self.flag_min_bars:
                prev_channel: Optional[ParallelFlagChannel] = entry.get("channel")
                fitted = fit_parallel_flag_channel(
                    pole,
                    current_index,
                    body_top_arr,
                    body_bot_arr,
                    high_arr,
                    low_arr,
                    close_arr,
                    atr_arr,
                    date_strings,
                    tick_size=self.tick_size,
                    flag_min_bars=self.flag_min_bars,
                    flag_max_bars=self.flag_max_bars,
                    min_retrace=self.min_retrace,
                    max_retrace=self.max_retrace,
                    max_channel_width_ratio=self.max_channel_width_ratio,
                    max_wick_pierce_atr=self.max_wick_pierce_atr,
                )
                if fitted is not None:
                    entry["channel"] = fitted
                elif prev_channel is not None:
                    upper_prev = prev_channel.slope * current_index + prev_channel.upper_intercept
                    # Keep the frozen channel only when bar `current_index` closed inside the breakout buffer zone.
                    if close_curr <= upper_prev + 1e-12:
                        entry["channel"] = None

        # 3. Register current bar as a new candidate peak if it is >= previous bar's high.
        if current_index >= self.pole_min_bars and math.isfinite(high_curr) and high_curr > 0.0:
            prev_high = float(high_arr[current_index - 1])
            if not math.isfinite(prev_high) or high_curr >= prev_high - 1e-12:
                self.active_peaks[current_index] = {
                    "hi0_idx": int(current_index),
                    "hi0_price": float(high_curr),
                    "pole": None,
                    "pole_checked": False,
                    "channel": None,
                }

        return emitted

    def step_bar(self, session, current_index: int) -> list[Pattern]:
        """Advance causal pole-pattern tracking through `current_index` and return newly confirmed patterns."""
        if current_index < 0 or current_index >= len(session.bars):
            return []
        session._ensure_bar_views()
        self._ensure_synced(session, current_index)
        if not self.bull_flag_v2_mode:
            return []

        body_top_arr = session._cached_float_array("_pole_body_top_arr", self.body_top_values)
        body_bot_arr = session._cached_float_array("_pole_body_bot_arr", self.body_bot_values)
        high_arr = session._cached_float_array("_pole_high_arr", session.high_values)
        low_arr = session._cached_float_array("_pole_low_arr", session.low_values)
        close_arr = session._cached_float_array("_pole_close_arr", session.close_values)
        atr_arr = session._cached_float_array("_pole_atr_arr", session.atr_values)

        return self._step_bull_flag_v2(
            session, current_index, body_top_arr, body_bot_arr, high_arr, low_arr, close_arr, atr_arr
        )

    def export_forming_patterns(self, session) -> list[Pattern]:
        """Export active forming Bull Flag V2 candidates at the current scan bar for WATCH synthesis."""
        if not self.bull_flag_v2_mode or not session.date_strings or not self.active_peaks:
            return []
        last_idx = len(session.date_strings) - 1
        candidates: list[tuple[tuple[float, float, int], Pattern]] = []
        for hi0_idx, entry in self.active_peaks.items():
            pole: Optional[PriorThrust] = entry.get("pole")
            channel: Optional[ParallelFlagChannel] = entry.get("channel")
            if pole is None or channel is None or hi0_idx in self.consumed_peak_indices:
                continue
            upper_local = {"slope": channel.slope, "intercept": channel.upper_intercept}
            if self._is_flag_phase_consumed(upper_local, hi0_idx, channel.frozen_idx):
                continue
            pattern = self._build_flag_pattern(session, pole, channel, state="forming")
            pattern.last_observed_date = session.date_strings[last_idx]
            candidates.append(((pole.er, -channel.width_ratio, hi0_idx), pattern))
        if not candidates:
            return []
        candidates.sort(key=lambda item: item[0], reverse=True)
        return [candidates[0][1]]
