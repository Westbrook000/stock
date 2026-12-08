"""Tests for Ticket 02: Bull Flag Prior-High Confirmation in market scan decisions and UI."""

from __future__ import annotations

from pathlib import Path

import pytest

from caisen.daily_incremental import recognize_daily_history
from caisen.decision import synthesize_decision
from caisen.fixed_backtest import simulate_fixed_trades
from caisen.patterns import current_pattern_snapshot
from caisen.research_config import production_default_recognition_config, recognition_experiment
from caisen.scan_summary import scan_summary
from tests.test_bull_flag_a1 import _make_bull_flag_bars
from tests.test_bull_flag_v2 import _make_bull_flag_v2_bars


def _run_v2(bars, upto: int | None = None):
    sub = bars.iloc[:upto].copy().reset_index(drop=True) if upto is not None else bars.copy()
    sub.attrs = dict(bars.attrs)
    cfg = resolve_v8_flag()
    with recognition_experiment(cfg):
        return sub, recognize_daily_history(sub, "000001", "stock")


def resolve_v8_flag():
    from caisen.research_config import resolve_named_experiment

    return resolve_named_experiment("v8_bull_flag_v2_only")


def _synthesize_for_bars(sub_bars, recognition, *, has_position: bool = False, cash: float = 100000.0):
    latest_date = str(sub_bars.iloc[-1]["date"])[:10]
    snapshot = current_pattern_snapshot(recognition["patterns"])
    allowed_ids = [
        pid
        for sig in recognition["signals"]
        if str(sig.get("signal_date"))[:10] == latest_date
        for pid in sig.get("pattern_ids", [])
    ]
    return synthesize_decision(
        "000001",
        "stock",
        {"1d": snapshot, "1w": []},
        {"1d": float(sub_bars.iloc[-1]["close"])},
        {"1d": "usable", "1w": "unavailable"},
        bars_by_timeframe={"1d": sub_bars, "1w": sub_bars.iloc[0:0]},
        cash=cash,
        has_position=has_position,
        allowed_pattern_ids_by_timeframe={"1d": allowed_ids},
        watch_by_timeframe={"1d": recognition.get("latest_bar")},
        watch_patterns_by_timeframe={"1d": snapshot, "1w": []},
    )


def test_lifecycle_and_decision_transition_from_target_locked_to_prior_high_cleared():
    # Breakout on bar 36 below hi0 (12.0), then post-breakout close > hi0 on bar 39
    bars = _make_bull_flag_v2_bars(breakout_above_hi0=False, clear_hi0_offset=3, total_days=65)
    for idx in range(36, 39):
        bars.loc[idx, "close"] = 11.70
        bars.loc[idx, "open"] = 11.65
        bars.loc[idx, "high"] = 11.75
        bars.loc[idx, "low"] = 11.60
    for idx in range(39, len(bars)):
        bars.loc[idx, "close"] = 12.30
        bars.loc[idx, "open"] = 12.15
        bars.loc[idx, "high"] = 12.40
        bars.loc[idx, "low"] = 12.10

    # 1. Breakout day (bar 36 -> prefix[:37]): CONSIDER_BUY + bull_flag_target_locked
    brk_bars, brk_rec = _run_v2(bars, upto=37)
    brk_decision = _synthesize_for_bars(brk_bars, brk_rec)
    assert brk_decision["action"] == "CONSIDER_BUY"
    assert brk_decision["rank"]["action_priority"] == 0
    assert brk_decision["selected_plan"]["measured_target_status"] == "pending_prior_high"
    assert "bull_flag_target_locked" in brk_decision["reason_codes"]
    assert "bull_flag_prior_high_cleared" not in brk_decision["reason_codes"]
    brk_summary = scan_summary({**brk_decision, "latest_date": str(brk_bars.iloc[-1]["date"])[:10]})
    assert "bull_flag_target_locked" in brk_summary["reason_codes"]

    # 2. Next bar still below hi0 (bar 37 -> prefix[:38]): WAIT / HOLD both surface bull_flag_target_locked
    still_locked_bars, still_locked_rec = _run_v2(bars, upto=38)
    wait_locked = _synthesize_for_bars(still_locked_bars, still_locked_rec, has_position=False)
    hold_locked = _synthesize_for_bars(still_locked_bars, still_locked_rec, has_position=True)
    assert wait_locked["action"] == "WAIT"
    assert "bull_flag_target_locked" in wait_locked["reason_codes"]
    assert "bull_flag_prior_high_cleared" not in wait_locked["reason_codes"]
    assert "bull_flag_target_locked" in scan_summary(wait_locked)["reason_codes"]
    assert hold_locked["action"] == "HOLD"
    assert "bull_flag_target_locked" in hold_locked["reason_codes"]
    assert "bull_flag_target_locked" in scan_summary(hold_locked)["reason_codes"]

    # 3. Post-breakout close clears hi0 (bar 39 -> prefix[:40]):
    #    lifecycle advances to prior_high_cleared with pullback_low + impulse, and decision/scan emit bull_flag_prior_high_cleared
    cleared_bars, cleared_rec = _run_v2(bars, upto=40)
    confirmed_flags = [
        p for p in cleared_rec["patterns"] if p.pattern_type == "bull_flag" and p.state == "confirmed"
    ]
    assert len(confirmed_flags) == 1
    pat = confirmed_flags[0]
    ev = {item["code"]: item["value"] for item in pat.evidence}
    expected_target = ev["flag_geometry"]["pullback_low"] + ev["flag_geometry"]["impulse"]
    assert ev["flag_breakout"]["flag_breakout_stage"] == "prior_high_cleared"
    assert ev["flag_breakout"]["measured_target_locked"] is False
    assert ev["flag_breakout"]["target"] == pytest.approx(expected_target)
    assert ev["flag_lifecycle"]["target"] == pytest.approx(expected_target)
    assert pat.targets == [pytest.approx(expected_target)]

    wait_cleared = _synthesize_for_bars(cleared_bars, cleared_rec, has_position=False)
    hold_cleared = _synthesize_for_bars(cleared_bars, cleared_rec, has_position=True)
    assert wait_cleared["action"] == "WAIT"
    assert "bull_flag_prior_high_cleared" in wait_cleared["reason_codes"]
    assert "bull_flag_target_locked" not in wait_cleared["reason_codes"]
    assert "旗形已有效站上前高，等幅目标已确认" in wait_cleared["explanation"]
    assert "bull_flag_prior_high_cleared" in scan_summary(wait_cleared)["reason_codes"]

    assert hold_cleared["action"] == "HOLD"
    assert "bull_flag_prior_high_cleared" in hold_cleared["reason_codes"]
    assert "bull_flag_target_locked" not in hold_cleared["reason_codes"]
    assert "bull_flag_prior_high_cleared" in scan_summary(hold_cleared)["reason_codes"]


def test_same_day_prior_high_cleared_surfaces_reason_without_breaking_consider_buy_or_backtest():
    # Same-day unlock on breakout bar 36 (close > hi0)
    immediate_bars = _make_bull_flag_v2_bars(breakout_above_hi0=True, clear_hi0_offset=None, total_days=55)
    brk_bars, brk_rec = _run_v2(immediate_bars, upto=37)
    dec = _synthesize_for_bars(brk_bars, brk_rec)
    assert dec["action"] == "CONSIDER_BUY"
    assert dec["rank"]["action_priority"] == 0
    assert dec["selected_plan"]["measured_target_status"] == "active"
    assert "bull_flag_prior_high_cleared" in dec["reason_codes"]
    assert "bull_flag_target_locked" not in dec["reason_codes"]
    assert "bull_flag_prior_high_cleared" in scan_summary(dec)["reason_codes"]

    # Also verify WAIT when buy plan fails (e.g. insufficient cash) preserves bull_flag_prior_high_cleared
    cash_wait = _synthesize_for_bars(brk_bars, brk_rec, cash=10.0)
    assert cash_wait["action"] == "WAIT"
    assert "insufficient_cash_or_liquidity" in cash_wait["reason_codes"]
    assert "bull_flag_prior_high_cleared" in cash_wait["reason_codes"]
    assert "bull_flag_prior_high_cleared" in scan_summary(cash_wait)["reason_codes"]

    # Full-history backtest behavior remains completely unchanged for channel_breakout -> later unlock
    delayed_bars = _make_bull_flag_v2_bars(breakout_above_hi0=False, clear_hi0_offset=3, total_days=65)
    for idx in range(36, 39):
        delayed_bars.loc[idx, "close"] = 11.70
        delayed_bars.loc[idx, "open"] = 11.65
        delayed_bars.loc[idx, "high"] = 11.75
        delayed_bars.loc[idx, "low"] = 11.60
    for idx in range(39, len(delayed_bars)):
        delayed_bars.loc[idx, "close"] = 12.30
        delayed_bars.loc[idx, "open"] = 12.15
        delayed_bars.loc[idx, "high"] = 12.40
        delayed_bars.loc[idx, "low"] = 12.10
    _, full_rec = _run_v2(delayed_bars)
    flag_sigs = [s for s in full_rec["signals"] if "bull_flag" in s.get("pattern_types", [])]
    assert len(flag_sigs) == 1
    assert flag_sigs[0]["signal_date"] == str(delayed_bars.iloc[36]["date"])
    assert flag_sigs[0]["entry_date"] == str(delayed_bars.iloc[37]["date"])
    bt = simulate_fixed_trades(delayed_bars, flag_sigs)
    assert len(bt["trades"]) == 1
    assert bt["trades"][0]["entry_date"] == str(delayed_bars.iloc[37]["date"])
    assert bt["trades"][0]["measured_target_unlocked_date"] == str(delayed_bars.iloc[39]["date"])


def test_legacy_bull_flag_sets_flag_breakout_stage_and_advances_prior_high_cleared():
    bars = _make_bull_flag_bars(lo0=10.0, hi0=12.0, days=70)
    # Bar 47 breaks out above upper rail (~11.62 + ATR); close 11.95 clears rail while staying below hi0 (12.0),
    # then bar 52 clears hi0 (12.0)
    for idx in range(47, 52):
        bars.loc[idx, "close"] = 11.95
        bars.loc[idx, "open"] = 11.85
        bars.loc[idx, "high"] = 11.98
        bars.loc[idx, "low"] = 11.80
    for idx in range(52, len(bars)):
        bars.loc[idx, "close"] = 12.40
        bars.loc[idx, "open"] = 12.10
        bars.loc[idx, "high"] = 12.45
        bars.loc[idx, "low"] = 12.05

    prod = production_default_recognition_config()
    # Prefix through bar 48: channel_breakout + locked
    sub_brk = bars.iloc[:49].copy().reset_index(drop=True)
    with recognition_experiment(prod):
        rec_brk = recognize_daily_history(sub_brk, "000001", "stock")
    brk_flags = [p for p in rec_brk["patterns"] if p.pattern_type == "bull_flag" and p.state == "confirmed"]
    assert len(brk_flags) >= 1
    ev_brk = {item["code"]: item["value"] for item in brk_flags[-1].evidence}
    assert ev_brk["flag_breakout"]["flag_breakout_stage"] == "channel_breakout"
    assert ev_brk["flag_breakout"]["measured_target_locked"] is True

    # Prefix through bar 52: prior_high_cleared + unlocked
    sub_clr = bars.iloc[:53].copy().reset_index(drop=True)
    with recognition_experiment(prod):
        rec_clr = recognize_daily_history(sub_clr, "000001", "stock")
    clr_flags = [p for p in rec_clr["patterns"] if p.pattern_type == "bull_flag" and p.state == "confirmed"]
    assert len(clr_flags) >= 1
    ev_clr = {item["code"]: item["value"] for item in clr_flags[-1].evidence}
    assert ev_clr["flag_breakout"]["flag_breakout_stage"] == "prior_high_cleared"
    assert ev_clr["flag_breakout"]["measured_target_locked"] is False


def test_suppressed_bull_flag_does_not_leak_progress_reason():
    suppressed_flag = {
        "pattern_id": "000001-1d-bull_flag-suppressed",
        "code": "000001",
        "kind": "stock",
        "timeframe": "1d",
        "pattern_type": "bull_flag",
        "direction": "bullish",
        "state": "confirmed",
        "formed_at": "2025-01-03",
        "confirmation_date": "2025-02-01",
        "parent_id": "000001-1d-w_bottom-main",
        "evidence": [
            {
                "code": "flag_breakout",
                "value": {"flag_breakout_stage": "prior_high_cleared", "measured_target_locked": False},
            },
            {
                "code": "execution_suppression",
                "value": {"suppressed": True, "reason": "nested_in_main_bottom"},
            },
        ],
    }
    decision = synthesize_decision(
        "000001",
        "stock",
        {"1d": [suppressed_flag], "1w": []},
        {"1d": 12.0},
        {"1d": "usable", "1w": "unavailable"},
        bars_by_timeframe={"1d": _make_bull_flag_v2_bars(total_days=45).iloc[:1]},
    )
    assert decision["action"] == "WAIT"
    assert "bull_flag_prior_high_cleared" not in decision["reason_codes"]
    assert "bull_flag_target_locked" not in decision["reason_codes"]


def test_watch_with_active_cleared_bull_flag_keeps_progress_reason():
    bars = _make_bull_flag_v2_bars(breakout_above_hi0=True, clear_hi0_offset=None, total_days=55)
    brk_bars, brk_rec = _run_v2(bars, upto=37)
    confirmed_flag = next(
        p for p in brk_rec["patterns"] if p.pattern_type == "bull_flag" and p.state == "confirmed"
    )
    # Force non-confirmation date so 1d flag doesn't enter CONSIDER_BUY, while 1w forming pattern triggers WATCH
    confirmed_flag_dict = confirmed_flag.to_dict()
    confirmed_flag_dict["confirmation_date"] = "2025-01-03"
    weekly_forming = {
        "pattern_id": "000001-1w-w_bottom-forming",
        "code": "000001",
        "kind": "stock",
        "timeframe": "1w",
        "pattern_type": "w_bottom",
        "direction": "bullish",
        "state": "forming",
        "formed_at": "2025-01-03",
        "confirmed_at": None,
        "confirmation_date": None,
        "neckline": {"slope": 0.0, "intercept": 13.0},
        "evidence": [
            {
                "code": "main_structure",
                "value": {
                    "role": "main",
                    "terminal_state": None,
                    "eligibility_reason": "awaiting_fresh_neckline_breakout",
                },
            },
            {
                "code": "neckline_selection",
                "value": {"line_frozen_at": "2025-02-01", "structure_known_at": "2025-02-01"},
            },
        ],
    }
    latest_date = str(brk_bars.iloc[-1]["date"])[:10]
    decision = synthesize_decision(
        "000001",
        "stock",
        {"1d": [confirmed_flag_dict], "1w": [weekly_forming]},
        {"1d": float(brk_bars.iloc[-1]["close"]), "1w": 12.8},
        {"1d": "usable", "1w": "usable"},
        bars_by_timeframe={"1d": brk_bars, "1w": brk_bars},
        watch_by_timeframe={
            "1d": None,
            "1w": {"date": latest_date, "index": 0, "previous_atr": 0.5},
        },
        watch_patterns_by_timeframe={"1d": [confirmed_flag_dict], "1w": [weekly_forming]},
    )
    assert decision["action"] == "WATCH"
    assert "bull_flag_prior_high_cleared" in decision["reason_codes"]
    assert "bull_flag_prior_high_cleared" in scan_summary(decision)["reason_codes"]


def test_app_js_reason_names_maps_bull_flag_prior_high_cleared():
    app_js = (Path(__file__).parents[1] / "caisen" / "static" / "app.js").read_text(encoding="utf-8")
    assert "bull_flag_prior_high_cleared:'旗形已有效站上前高，等幅目标已确认'" in app_js
