"""Tests for Ticket 01: causal Flagpole + Parallel Flag Channel Bull Flag V2."""

from __future__ import annotations

import pandas as pd

from caisen.research_config import (
    RecognitionExperimentConfig,
    production_default_recognition_config,
    recognition_context_snapshot,
    recognition_experiment,
    resolve_named_experiment,
)


def test_v8_bull_flag_v2_only_config_and_cache_key_isolation():
    v8_flag = resolve_named_experiment("v8_bull_flag_v2_only")
    prod = production_default_recognition_config()
    baseline = RecognitionExperimentConfig(experiment_id="baseline")

    assert v8_flag.experiment_id == "v8_bull_flag_v2_only"
    assert v8_flag.bull_flag_v2_mode is True
    assert v8_flag.pure_neckline_mode is False
    assert v8_flag.admission_types == frozenset({"bull_flag"})

    assert prod.bull_flag_v2_mode is True
    assert prod.triangle_top_mode is True
    assert len(baseline.cache_key()) == 6
    assert v8_flag.cache_key() != baseline.cache_key()
    assert v8_flag.cache_key() != prod.cache_key()

    custom_v8 = RecognitionExperimentConfig(
        experiment_id="v8_bull_flag_v2_only",
        admission_types=frozenset({"bull_flag"}),
        bull_flag_v2_mode=True,
        bull_flag_v2_pole_min_er=0.55,
    )
    assert custom_v8.cache_key() != v8_flag.cache_key()

    with recognition_experiment(v8_flag):
        snap = recognition_context_snapshot()["recognition_experiment"]
    assert snap["bull_flag_v2_mode"] is True
    assert snap["bull_flag_v2_params"]["pole_min_er"] == 0.45
    assert snap["bull_flag_v2_params"]["max_wick_pierce_atr"] == 0.50


def test_near_parallel_flag_research_config_is_opt_in_and_uses_first_round_widths():
    from caisen.research_config import resolve_named_experiment

    study = resolve_named_experiment("v8_near_parallel_flag_research")
    prod = production_default_recognition_config()
    assert study.bull_flag_v2_near_parallel_mode is True
    assert study.bull_flag_v2_min_terminal_width_ratio == 0.80
    assert study.bull_flag_v2_max_terminal_width_ratio == 1.00
    assert prod.bull_flag_v2_near_parallel_mode is False
    assert study.cache_key() != resolve_named_experiment("v8_bull_flag_v2_only").cache_key()


def test_near_parallel_flag_width_ratio_includes_both_bounds_and_rejects_flare_or_excess_taper():
    from caisen.pole_patterns import _valid_near_parallel_width_ratio

    assert _valid_near_parallel_width_ratio(100.0, 80.0, 0.80, 1.00)
    assert _valid_near_parallel_width_ratio(100.0, 100.0, 0.80, 1.00)
    assert not _valid_near_parallel_width_ratio(100.0, 79.9, 0.80, 1.00)
    assert not _valid_near_parallel_width_ratio(100.0, 100.1, 0.80, 1.00)


def test_near_parallel_research_flag_keeps_distinct_downward_rails_and_immediate_target():
    from caisen.daily_incremental import recognize_daily_history

    bars = _make_bull_flag_v2_bars(breakout_above_hi0=False, clear_hi0_offset=None)
    bars.loc[36, ["close", "open", "high", "low"]] = [11.70, 11.65, 11.75, 11.60]
    with recognition_experiment(resolve_named_experiment("v8_near_parallel_flag_research")):
        result = recognize_daily_history(bars, "000001", "stock")

    patterns = [p for p in result["patterns"] if p.pattern_type == "bull_flag" and p.state == "confirmed"]
    assert patterns
    pattern = patterns[-1]
    evidence = {item["code"]: item["value"] for item in pattern.evidence}
    geometry = evidence["flag_geometry"]
    assert geometry["channel_slope"] < 0.0
    assert geometry["channel_lower_slope"] < 0.0
    assert geometry["channel_lower_slope"] != geometry["channel_slope"]
    assert 0.80 <= geometry["channel_terminal_width_ratio"] <= 1.00
    assert evidence["flag_breakout"]["measured_target_locked"] is False
    assert pattern.targets == [geometry["pullback_low"] + geometry["impulse"]]


def _make_bull_flag_v2_bars(
    *,
    lo0_idx: int = 15,
    hi0_idx: int = 27,
    lo0_price: float = 10.0,
    hi0_price: float = 12.0,
    flag_bars: int = 8,
    retrace_pct: float = 0.35,
    channel_half_width: float = 0.14,
    pre_flat_bars: int = 0,
    breakout_above_hi0: bool = False,
    clear_hi0_offset: int | None = 3,
    extra_wick_atr: float | None = None,
    body_pierce: bool = False,
    flat_channel: bool = False,
    osc_scale: float = 1.0,
    noise_scale: float | None = None,
    total_days: int = 60,
) -> pd.DataFrame:
    """Build deterministic OHLCV bars for Bull Flag V2 tests."""
    shift = pre_flat_bars
    i_lo0 = lo0_idx + shift
    i_hi0 = hi0_idx + shift
    i_end = i_hi0 + flag_bars
    i_brk = i_end + 1
    days = max(total_days, i_brk + 15)
    dates = pd.bdate_range("2025-01-02", periods=days)
    pole_height = hi0_price - lo0_price
    pullback_target = hi0_price - retrace_pct * pole_height

    closes = [lo0_price] * days
    # Warmup / optional long flat pre-base before i_lo0
    for idx in range(i_lo0):
        closes[idx] = lo0_price + 0.12 + (0.06 if idx % 2 == 0 else -0.06)

    # Flagpole ramp from i_lo0 to i_hi0
    pole_span = max(i_hi0 - i_lo0, 1)
    for idx in range(i_lo0, i_hi0 + 1):
        t = (idx - i_lo0) / pole_span
        closes[idx] = lo0_price + 0.02 + t * (pole_height - 0.04)

    # Parallel flag channel from i_hi0 + 1 to i_end
    for step in range(1, flag_bars + 1):
        idx = i_hi0 + step
        if flat_channel:
            # Horizontal box: repeated flat tops near hi0 - 0.04 and flat bottoms at pullback_target
            closes[idx] = (hi0_price - 0.05) if step % 2 == 1 else (pullback_target + 0.05)
            continue
        t = step / max(flag_bars, 1)
        # Linear downward drift from near hi0 - half_width down to pullback_target + half_width
        top_center = hi0_price - channel_half_width
        bot_center = pullback_target + channel_half_width
        center = top_center * (1.0 - t) + bot_center * t
        # Small internal oscillation inside channel so upper & lower bounds stay parallel
        osc = (0.08 if step % 2 == 1 else -0.08) * channel_half_width * 4.0 * osc_scale
        closes[idx] = center + osc

    # Breakout bar i_brk and follow-through
    brk_close = hi0_price + 0.25 * pole_height if breakout_above_hi0 else hi0_price - 0.05 * pole_height
    closes[i_brk] = brk_close
    for idx in range(i_brk + 1, days):
        if clear_hi0_offset is not None and idx >= i_brk + clear_hi0_offset:
            closes[idx] = hi0_price + 0.25 * pole_height + (idx - (i_brk + clear_hi0_offset)) * 0.05
        else:
            closes[idx] = brk_close + 0.02

    if noise_scale is not None:
        # Compress entire price series to tiny oscillation around 1.000
        base = 1.0
        closes = [base + (c - lo0_price) * noise_scale for c in closes]

    rows = []
    for idx, (dt, close) in enumerate(zip(dates, closes)):
        pad = 0.03 * (noise_scale if noise_scale is not None else 1.0)
        open_p = close - 0.01 * (noise_scale if noise_scale is not None else 1.0)
        high = max(open_p, close) + pad
        low = min(open_p, close) - pad
        if noise_scale is None:
            if idx == i_lo0:
                low = lo0_price
                open_p = lo0_price + 0.01
                close = lo0_price + 0.02
                high = close + 0.02
            elif idx == i_hi0:
                high = hi0_price
                close = hi0_price - 0.02
                open_p = close - 0.03
                low = open_p - 0.02
            elif i_hi0 < idx <= i_end:
                open_p = close - 0.01
                high = close + channel_half_width * 0.55
                low = close - channel_half_width * 0.55
                if idx == i_end and not flat_channel:
                    low = pullback_target
                    close = pullback_target + 0.04
                    open_p = close + 0.01
                    high = close + 0.03
                if extra_wick_atr is not None and idx == i_hi0 + 5:
                    # Add explicit upper wick at bar i_hi0 + 5 (late enough not to start a new 5-bar flag)
                    high = close + extra_wick_atr
                if body_pierce and idx == i_hi0 + 5:
                    # Tall body near hi0 inside formation inflating channel above 35% / breaking downward slope
                    open_p = hi0_price - 0.05
                    close = hi0_price - 0.04
                    high = hi0_price - 0.03
            elif idx == i_brk:
                open_p = closes[i_brk - 1] + 0.01
                high = brk_close + 0.04
                low = open_p - 0.02
        rows.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "open": open_p,
                "high": high,
                "low": low,
                "close": close,
                "volume": 1_000_000.0,
            }
        )
    frame = pd.DataFrame(rows)
    frame.attrs["quality"] = {"tick_size": 0.001 if noise_scale else 0.01}
    return frame


def test_bull_flag_v2_confirms_parallel_channel_breakout_and_emits_signal():
    from caisen.daily_incremental import recognize_daily_history

    v8_flag = resolve_named_experiment("v8_bull_flag_v2_only")
    bars = _make_bull_flag_v2_bars(breakout_above_hi0=False, clear_hi0_offset=None)
    bars.loc[36, "close"] = 11.70
    bars.loc[36, "open"] = 11.65
    bars.loc[36, "high"] = 11.75
    bars.loc[36, "low"] = 11.60
    with recognition_experiment(v8_flag):
        result = recognize_daily_history(bars, "000001", "stock")

    flag_signals = [s for s in result["signals"] if "bull_flag" in s.get("pattern_types", [])]
    assert len(flag_signals) == 1
    sig = flag_signals[0]
    assert sig["signal_date"] == str(bars.iloc[36]["date"])
    pat = sig["patterns"][0]
    assert pat["pattern_type"] == "bull_flag"
    assert pat["direction"] == "bullish"
    assert pat["state"] == "confirmed"
    assert len(pat["targets"]) == 1
    evidence = {item["code"]: item["value"] for item in pat["evidence"]}
    geom = evidence["flag_geometry"]
    brk = evidence["flag_breakout"]
    assert geom["version"] == "v2"
    assert geom["pole_bars"] == 12
    assert geom["flag_bars"] == 8
    assert geom["pole_er"] >= 0.45
    assert geom["channel_width_ratio"] <= 0.35
    assert 0.12 <= geom["correction_ratio"] <= 0.50
    assert brk["flag_breakout_stage"] == "channel_breakout"
    assert brk["measured_target_locked"] is False
    assert pat["neckline"]["slope"] < 0


def test_bull_flag_attempt_freezes_channel_and_confirmation_price_until_confirmed():
    from caisen.daily_incremental import recognize_daily_history

    config = resolve_named_experiment("v8_bull_flag_v2_only")
    bars = _make_bull_flag_v2_bars(breakout_above_hi0=False, clear_hi0_offset=None)
    # The close first crosses the channel, but stays below the one ATR confirmation
    # threshold. A later bar remains above the channel and finally clears that frozen
    # threshold.
    for index, close in ((36, 11.50), (37, 11.52), (38, 11.66)):
        bars.loc[index, "close"] = close
        bars.loc[index, "open"] = close - 0.05
        bars.loc[index, "high"] = close + 0.05
        bars.loc[index, "low"] = close - 0.10

    with recognition_experiment(config):
        pending = recognize_daily_history(bars.iloc[:37].copy(), "000001", "stock")
        result = recognize_daily_history(bars, "000001", "stock")

    waiting = [pattern for pattern in pending["patterns"]
               if pattern.pattern_type == "bull_flag" and pattern.state == "forming"]
    assert waiting
    waiting_evidence = {item["code"]: item["value"] for item in waiting[0].evidence}
    assert waiting_evidence["flag_lifecycle"]["state"] == "waiting_confirmation"
    assert waiting_evidence["flag_lifecycle"]["attempt_started_at"] == str(bars.iloc[36]["date"])
    assert waiting_evidence["flag_lifecycle"]["required_close"] > waiting[0].neckline["slope"] * 36 + waiting[0].neckline["intercept"]

    signal = next(s for s in result["signals"] if "bull_flag" in s["pattern_types"])
    pattern = signal["patterns"][0]
    evidence = {item["code"]: item["value"] for item in pattern["evidence"]}
    geometry = evidence["flag_geometry"]
    breakout = evidence["flag_breakout"]
    lifecycle = evidence["flag_lifecycle"]

    assert signal["signal_date"] == str(bars.iloc[38]["date"])
    assert breakout["attempt_started_at"] == str(bars.iloc[36]["date"])
    assert breakout["confirmation_index"] == 38
    assert geometry["known_at"] == str(bars.iloc[35]["date"])
    assert breakout["frozen_boundary"] == geometry["channel_upper_intercept"] + geometry["channel_slope"] * 36
    assert breakout["required_close"] == breakout["frozen_boundary"] + breakout["atr14_previous"]
    assert [event["kind"] for event in lifecycle["events"]] == ["attempt_started", "confirmed"]


def test_bull_flag_structure_invalidation_precedes_pending_attempt_confirmation():
    from caisen.daily_incremental import recognize_daily_history

    bars = _make_bull_flag_v2_bars(breakout_above_hi0=False, clear_hi0_offset=None, total_days=38)
    for index, close in ((36, 11.50), (37, 11.00)):
        bars.loc[index, "close"] = close
        bars.loc[index, "open"] = close - 0.05
        bars.loc[index, "high"] = close + 0.05
        bars.loc[index, "low"] = close - 0.10
    bars = bars.iloc[:38].copy()

    with recognition_experiment(resolve_named_experiment("v8_bull_flag_v2_only")):
        result = recognize_daily_history(bars, "000001", "stock")

    assert not [signal for signal in result["signals"] if "bull_flag" in signal["pattern_types"]]


def test_bull_flag_v2_max_er_resists_long_flat_pre_base_dilution():
    from caisen.daily_incremental import recognize_daily_history

    v8_flag = resolve_named_experiment("v8_bull_flag_v2_only")
    bars = _make_bull_flag_v2_bars(
        pre_flat_bars=30,
        breakout_above_hi0=False,
        clear_hi0_offset=None,
    )
    bars.loc[66, "close"] = 11.70
    bars.loc[66, "open"] = 11.65
    bars.loc[66, "high"] = 11.75
    bars.loc[66, "low"] = 11.60
    with recognition_experiment(v8_flag):
        result = recognize_daily_history(bars, "000001", "stock")

    flag_signals = [s for s in result["signals"] if "bull_flag" in s.get("pattern_types", [])]
    assert len(flag_signals) == 1
    geom = {item["code"]: item["value"] for item in flag_signals[0]["patterns"][0]["evidence"]}["flag_geometry"]
    assert geom["pole_lo0_date"] == str(bars.iloc[45]["date"])
    assert geom["pole_hi0_date"] == str(bars.iloc[57]["date"])
    assert geom["pole_bars"] == 12
    assert geom["pole_er"] >= 0.90


def test_bull_flag_v2_rejects_micro_noise_and_excessive_wick_or_body_pierce_and_bad_geometry():
    from caisen.daily_incremental import recognize_daily_history

    v8_flag = resolve_named_experiment("v8_bull_flag_v2_only")

    def _run(bars: pd.DataFrame) -> list[dict]:
        with recognition_experiment(v8_flag):
            return [
                s
                for s in recognize_daily_history(bars, "511990", "etf")["signals"]
                if "bull_flag" in s.get("pattern_types", [])
            ]

    # 1. 0.037% money-market ETF micro-noise ripple must be rejected
    noise_bars = _make_bull_flag_v2_bars(
        lo0_price=10.0, hi0_price=12.0, noise_scale=0.000185, clear_hi0_offset=None
    )
    assert _run(noise_bars) == []

    # 2. Sub-8% pole (e.g. 5% gain) must be rejected
    small_pole = _make_bull_flag_v2_bars(lo0_price=10.0, hi0_price=10.5, clear_hi0_offset=None)
    assert _run(small_pole) == []

    # 3. Horizontal flat box (slope ~ 0) must be rejected
    flat_box = _make_bull_flag_v2_bars(flat_channel=True, clear_hi0_offset=None)
    assert _run(flat_box) == []

    # 4. Excessive retrace (> 50%) and insufficient retrace (< 12%) must be rejected
    deep_retrace = _make_bull_flag_v2_bars(retrace_pct=0.58, clear_hi0_offset=None)
    shallow_retrace = _make_bull_flag_v2_bars(retrace_pct=0.06, clear_hi0_offset=None)
    assert _run(deep_retrace) == []
    assert _run(shallow_retrace) == []

    # 5. Flag duration exceeding pole width (pole=6, flag=10) must be rejected
    oversized_flag = _make_bull_flag_v2_bars(
        lo0_idx=15, hi0_idx=21, flag_bars=10, osc_scale=0.0, clear_hi0_offset=None
    )
    assert _run(oversized_flag) == []

    # 6. Wide sloppy channel (> 35% of pole height) must be rejected
    wide_channel = _make_bull_flag_v2_bars(channel_half_width=0.45, clear_hi0_offset=None)
    assert _run(wide_channel) == []

    # 7. Upper wick exceeding 0.5 ATR cap during formation must be rejected,
    #    while a mild upper wick within 0.5 ATR passes.
    mild_wick = _make_bull_flag_v2_bars(extra_wick_atr=0.05, clear_hi0_offset=None)
    excessive_wick = _make_bull_flag_v2_bars(extra_wick_atr=0.35, clear_hi0_offset=None)
    assert len(_run(mild_wick)) == 1
    assert _run(excessive_wick) == []

    # 8. Body-Strict Coverage violation (body protruding above upper rail) must be rejected
    body_pierce = _make_bull_flag_v2_bars(body_pierce=True, clear_hi0_offset=None)
    assert _run(body_pierce) == []


def test_bull_flag_v2_atr_adaptive_pole_gain_gate():
    from caisen.daily_incremental import recognize_daily_history

    v8_flag = resolve_named_experiment("v8_bull_flag_v2_only")

    # Crisp 11% pole in low-ATR environment passes (>= max(8%, 4 * ATR_pct))
    low_vol_bars = _make_bull_flag_v2_bars(
        lo0_price=10.0, hi0_price=11.1, channel_half_width=0.07, clear_hi0_offset=None
    )
    with recognition_experiment(v8_flag):
        low_vol_sigs = [
            s
            for s in recognize_daily_history(low_vol_bars, "000001", "stock")["signals"]
            if "bull_flag" in s.get("pattern_types", [])
        ]
    assert len(low_vol_sigs) == 1

    # Same 11% pole when pre-pole ATR is ~4.5% (4 * ATR_pct = 18% > 11%) is rejected
    high_vol_bars = low_vol_bars.copy()
    for idx in range(0, 28):
        c = float(high_vol_bars.loc[idx, "close"])
        high_vol_bars.loc[idx, "high"] = c + 0.30
        high_vol_bars.loc[idx, "low"] = c - 0.30
    with recognition_experiment(v8_flag):
        high_vol_sigs = [
            s
            for s in recognize_daily_history(high_vol_bars, "000001", "stock")["signals"]
            if "bull_flag" in s.get("pattern_types", [])
        ]
    assert high_vol_sigs == []


def test_bull_flag_v2_unified_target_unlock_and_fixed_backtest():
    import pytest
    from caisen.daily_incremental import recognize_daily_history
    from caisen.fixed_backtest import simulate_fixed_trades

    v8_flag = resolve_named_experiment("v8_bull_flag_v2_only")

    # A channel breakout receives the flag measurement on its confirmation bar,
    # even when that close remains below the flagpole high.
    bars = _make_bull_flag_v2_bars(breakout_above_hi0=False, clear_hi0_offset=3, total_days=65)
    # Hold closes below the detected prior high through bar 38; clear it at bar 39.
    for idx in range(36, 39):
        bars.loc[idx, "close"] = 11.70
        bars.loc[idx, "open"] = 11.65
        bars.loc[idx, "high"] = 11.75
        bars.loc[idx, "low"] = 11.60
    # Keep post-breakout closes above hi0 (12.0) but below target (~13.30) on unlock day so target_reached doesn't fire same bar
    for idx in range(39, len(bars)):
        bars.loc[idx, "close"] = 12.30
        bars.loc[idx, "open"] = 12.15
        bars.loc[idx, "high"] = 12.40
        bars.loc[idx, "low"] = 12.10

    with recognition_experiment(v8_flag):
        res = recognize_daily_history(bars, "000001", "stock")

    flag_sigs = [s for s in res["signals"] if "bull_flag" in s.get("pattern_types", [])]
    assert len(flag_sigs) == 1

    # Inspect final lifecycle state of the confirmed bull_flag in res["patterns"]
    confirmed = [p for p in res["patterns"] if p.pattern_type == "bull_flag" and p.state == "confirmed"]
    assert len(confirmed) == 1
    pat = confirmed[0]
    ev = {item["code"]: item["value"] for item in pat.evidence}
    geom = ev["flag_geometry"]
    brk = ev["flag_breakout"]
    expected_target = geom["pullback_low"] + geom["impulse"]
    assert pat.invalidation == pytest.approx(geom["pullback_low"])
    assert brk["flag_breakout_stage"] == "channel_breakout"
    assert brk["measured_target_locked"] is False
    assert brk["target_unlocked_date"] == flag_sigs[0]["signal_date"]
    assert brk["target"] == pytest.approx(expected_target)
    assert pat.targets == [pytest.approx(expected_target)]

    # Fixed backtest consumes the same target immediately from the confirmation evidence.
    bt_res = simulate_fixed_trades(bars, flag_sigs)
    assert len(bt_res["trades"]) == 1
    trade = bt_res["trades"][0]
    assert trade["measured_target_status"] == "active"
    assert trade["measured_target_unlocked_date"] == flag_sigs[0]["signal_date"]
    assert trade["measured_target_price"] == pytest.approx(expected_target)

    # Case B: Immediate breakout already clearing hi0 unlocks immediately on confirmation bar
    immediate_bars = _make_bull_flag_v2_bars(breakout_above_hi0=True, clear_hi0_offset=None)
    with recognition_experiment(v8_flag):
        imm_res = recognize_daily_history(immediate_bars, "000001", "stock")
    imm_sigs = [s for s in imm_res["signals"] if "bull_flag" in s.get("pattern_types", [])]
    assert len(imm_sigs) == 1
    imm_pat = imm_sigs[0]["patterns"][0]
    imm_ev = {item["code"]: item["value"] for item in imm_pat["evidence"]}
    imm_expected = imm_ev["flag_geometry"]["pullback_low"] + imm_ev["flag_geometry"]["impulse"]
    assert imm_ev["flag_breakout"]["flag_breakout_stage"] == "prior_high_cleared"
    assert imm_ev["flag_breakout"]["measured_target_locked"] is False
    assert imm_pat["targets"] == [pytest.approx(imm_expected)]


def test_bull_flag_v2_consumed_boundary_phase_prevents_repeat_triggers():
    from caisen.daily_incremental import recognize_daily_history

    v8_flag = resolve_named_experiment("v8_bull_flag_v2_only")
    bars = _make_bull_flag_v2_bars(breakout_above_hi0=False, clear_hi0_offset=None)
    # Dip back inside channel on bar 37, then cross again on bar 38
    bars.loc[37, "open"] = 11.45
    bars.loc[37, "close"] = 11.40
    bars.loc[37, "high"] = 11.50
    bars.loc[37, "low"] = 11.35
    bars.loc[38, "open"] = 11.45
    bars.loc[38, "close"] = 11.95
    bars.loc[38, "high"] = 11.98
    bars.loc[38, "low"] = 11.42

    with recognition_experiment(v8_flag):
        res = recognize_daily_history(bars, "000001", "stock")
    flag_sigs = [s for s in res["signals"] if "bull_flag" in s.get("pattern_types", [])]
    assert len(flag_sigs) == 1
    assert flag_sigs[0]["signal_date"] == str(bars.iloc[36]["date"])


def test_bull_flag_v2_preserves_prefix_causality_and_snapshot_forming_contract():
    from caisen.daily_incremental import recognize_daily_history
    from caisen.patterns import current_pattern_snapshot

    v8_flag = resolve_named_experiment("v8_bull_flag_v2_only")
    full_bars = _make_bull_flag_v2_bars(breakout_above_hi0=False, clear_hi0_offset=3, total_days=65)
    with recognition_experiment(v8_flag):
        full_res = recognize_daily_history(full_bars, "000001", "stock")

    for k in (35, 36, 37, 42):
        prefix = full_bars.iloc[:k].copy()
        cutoff = str(prefix.iloc[-1]["date"])
        with recognition_experiment(v8_flag):
            pref_res = recognize_daily_history(prefix, "000001", "stock")
        pref_dates = [s["signal_date"] for s in pref_res["signals"]]
        full_dates = [s["signal_date"] for s in full_res["signals"] if s["signal_date"] <= cutoff]
        assert pref_dates == full_dates

        if k == 36:
            forming = [p for p in pref_res["patterns"] if p.pattern_type == "bull_flag" and p.state == "forming"]
            assert len(forming) == 1
            geom = next(item["value"] for item in forming[0].evidence if item["code"] == "flag_geometry")
            assert forming[0].invalidation == geom["pullback_low"]
            kp = forming[0].key_points
            assert any(key.startswith("pivot_") and key.endswith("_index") and isinstance(val, int) for key, val in kp.items())
            snap = current_pattern_snapshot(pref_res["patterns"])
            assert any(p.pattern_type == "bull_flag" and p.state == "forming" for p in snap)


def test_bull_flag_v2_forming_candidate_is_removed_after_pullback_low_break():
    from caisen.daily_incremental import recognize_daily_history

    v8_flag = resolve_named_experiment("v8_bull_flag_v2_only")
    full_bars = _make_bull_flag_v2_bars(
        breakout_above_hi0=False, clear_hi0_offset=3, total_days=65)
    bars = full_bars.iloc[:36].copy()
    breakdown = bars.iloc[-1].copy()
    breakdown["date"] = pd.Timestamp(breakdown["date"]) + pd.Timedelta(days=1)
    breakdown["open"] = 11.25
    breakdown["high"] = 11.20
    breakdown["low"] = 11.08
    breakdown["close"] = 11.10
    bars = pd.concat([bars, breakdown.to_frame().T], ignore_index=True)

    with recognition_experiment(v8_flag):
        result = recognize_daily_history(bars, "000001", "stock")

    flags = [p for p in result["patterns"] if p.pattern_type == "bull_flag"]
    assert not any(p.state == "forming" for p in flags)
    assert not any("bull_flag" in signal.get("pattern_types", []) for signal in result["signals"])


def test_explicit_v7_profile_does_not_emit_v2_flag_geometry():
    from caisen.daily_incremental import recognize_daily_history

    prod = resolve_named_experiment("v7")
    bars = _make_bull_flag_v2_bars(breakout_above_hi0=False, clear_hi0_offset=None)
    with recognition_experiment(prod):
        res = recognize_daily_history(bars, "000001", "stock")
    for sig in res["signals"]:
        for pat in sig.get("patterns", []):
            if pat.get("pattern_type") == "bull_flag":
                ev = {item["code"]: item["value"] for item in pat.get("evidence", [])}
                assert ev.get("flag_geometry", {}).get("version") != "v2"



