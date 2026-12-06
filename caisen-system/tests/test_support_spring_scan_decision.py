"""Tests for Ticket 08: Support Spring WATCH/CONSIDER_BUY decision synthesis and market scan."""

from pathlib import Path
import pandas as pd

from caisen.api import _decision_patterns_by_timeframe, _supported_main_patterns
from caisen.daily_incremental import recognize_daily_history
from caisen.decision import synthesize_decision
from caisen.research_config import production_default_recognition_config, recognition_experiment
from caisen.scan_summary import scan_summary
from caisen import store
from tests.test_support_spring import _core_spring_config, _make_spring_bars


def _dt_bars(bars: pd.DataFrame) -> pd.DataFrame:
    df = bars.copy()
    df["date"] = pd.to_datetime(df["date"])
    df.attrs = dict(bars.attrs)
    return df


def _spring_watch_bars(
    *,
    break_close: float = 9.75,
    break_low: float = 9.5,
    latest_close: float = 9.85,
) -> pd.DataFrame:
    bars = _make_spring_bars(break_close=break_close, break_low=break_low, reclaim_close=latest_close)
    # Truncate right at the breakdown/watch bar (index 57 = break_bar + 2, before reclaim_bar 58)
    sub = bars.iloc[:58].copy().reset_index(drop=True)
    sub.iloc[-1, sub.columns.get_loc("close")] = latest_close
    sub.attrs["quality"] = {"tick_size": 0.01}
    return sub


def test_support_spring_watch_requires_valid_breakdown_within_2atr():
    cfg = _core_spring_config()
    bars_full = _make_spring_bars()

    # 1. Un-broken floor (right after touch_2 confirmed, before break_bar) must NOT trigger WATCH
    unbroken = bars_full.iloc[:36].copy().reset_index(drop=True)
    unbroken.attrs["quality"] = {"tick_size": 0.01}
    with recognition_experiment(cfg):
        rec_unbroken = recognize_daily_history(unbroken, "000001", "stock")
    assert [p for p in rec_unbroken["patterns"] if p.pattern_type == "support_spring"] == []

    # 2. Active valid breakdown within <= 2.0 ATR below floor triggers WATCH
    watch_bars = _spring_watch_bars(break_close=9.75, break_low=9.5, latest_close=9.85)
    with recognition_experiment(cfg):
        rec_watch = recognize_daily_history(watch_bars, "000001", "stock")
    forming_springs = [
        p for p in rec_watch["patterns"] if p.pattern_type == "support_spring" and p.state == "forming"
    ]
    assert len(forming_springs) == 1
    dec_watch = synthesize_decision(
        "000001",
        "stock",
        {"1d": forming_springs, "1w": []},
        {"1d": float(watch_bars["close"].iloc[-1])},
        {"1d": "usable", "1w": "unavailable"},
        bars_by_timeframe={"1d": _dt_bars(watch_bars)},
        watch_by_timeframe={"1d": rec_watch["latest_bar"]},
        watch_patterns_by_timeframe={"1d": forming_springs, "1w": []},
    )
    assert dec_watch["action"] == "WATCH"
    assert dec_watch["watch"][0]["pattern_type"] == "support_spring"
    assert 0.0 < dec_watch["watch"][0]["distance_atr"] <= 2.0

    # 3. Close > 2.0 ATR below floor must NOT trigger WATCH (and > 12% depth is consumed)
    far_bars = _spring_watch_bars(break_close=9.15, break_low=9.05, latest_close=9.15)
    with recognition_experiment(cfg):
        rec_far = recognize_daily_history(far_bars, "000001", "stock")
    forming_far = [p for p in rec_far["patterns"] if p.pattern_type == "support_spring" and p.state == "forming"]
    dec_far = synthesize_decision(
        "000001",
        "stock",
        {"1d": forming_far, "1w": []},
        {"1d": float(far_bars["close"].iloc[-1])},
        {"1d": "usable", "1w": "unavailable"},
        bars_by_timeframe={"1d": _dt_bars(far_bars)},
        watch_by_timeframe={"1d": rec_far["latest_bar"]},
        watch_patterns_by_timeframe={"1d": forming_far, "1w": []},
    )
    assert dec_far["action"] == "WAIT"


def test_support_spring_consider_buy_fixed_20pct_plan_and_invalidation_exclusion():
    cfg = _core_spring_config()
    bars_full = _make_spring_bars()
    with recognition_experiment(cfg):
        rec_full = recognize_daily_history(bars_full, "000001", "stock")
    sig = next(s for s in rec_full["signals"] if "support_spring" in s["pattern_types"])
    conf_idx = next(i for i, d in enumerate(bars_full["date"]) if d == sig["signal_date"])
    conf_bars = bars_full.iloc[: conf_idx + 1].copy().reset_index(drop=True)
    conf_bars.attrs["quality"] = {"tick_size": 0.01}

    with recognition_experiment(cfg):
        rec_conf = recognize_daily_history(conf_bars, "000001", "stock")
    supported = _supported_main_patterns(rec_conf["patterns"])
    assert any(p.pattern_type == "support_spring" and p.state == "confirmed" for p in supported)
    dec_pats = _decision_patterns_by_timeframe({"1d": supported, "1w": []})
    dec = synthesize_decision(
        "000001",
        "stock",
        dec_pats,
        {"1d": float(conf_bars["close"].iloc[-1])},
        {"1d": "usable", "1w": "unavailable"},
        bars_by_timeframe={"1d": _dt_bars(conf_bars)},
        allowed_pattern_ids_by_timeframe={"1d": [sig["pattern_ids"][0]]},
        watch_by_timeframe={"1d": rec_conf["latest_bar"]},
        watch_patterns_by_timeframe={"1d": supported, "1w": []},
    )
    assert dec["action"] == "CONSIDER_BUY"
    plan = dec["selected_plan"]
    assert plan["measured_target_method"] == "fixed_20pct_entry_target"
    assert abs(plan["measured_target_price"] - plan["entry_price"] * 1.20) < 1e-9
    assert abs(plan["stop"] - plan["entry_price"] * 0.92) < 1e-9
    assert abs(plan["reward_risk"] - 2.5) < 1e-6


def test_support_spring_scan_summary_and_store_query(tmp_path, monkeypatch):
    monkeypatch.setenv("CAISEN_DB", str(Path(tmp_path) / "scan.sqlite3"))
    cfg = production_default_recognition_config()
    assert cfg.support_spring_mode is True

    row = {
        "code": "000001",
        "kind": "stock",
        "name": "平安银行",
        "category": "equity",
        "action": "CONSIDER_BUY",
        "latest_date": "2025-03-10",
        "latest_close": 10.2,
        "patterns": [
            {
                "pattern_id": "000001:support_spring:12:low-24:low",
                "pattern_type": "support_spring",
                "timeframe": "1d",
                "state": "confirmed",
                "formed_at": "2025-01-15",
                "confirmation_date": "2025-03-10",
            }
        ],
        "selected_plan": {
            "pattern_id": "000001:support_spring:12:low-24:low",
            "timeframe": "1d",
            "planned_risk_pct": 0.08,
            "measured_target_status": "active",
            "measured_target_price": 12.24,
            "reward_risk": 2.5,
            "targets": [12.24],
        },
    }
    summary = scan_summary(row)
    assert summary["patterns"][0]["pattern_type"] == "support_spring"

    store.create_scan_run("run1", {"timeframes": ["1d", "1w"]}, total=1)
    store.save_scan_result("run1", 0, summary)
    found, total = store.query_scan_results("run1", pattern_types=["support_spring"])
    assert total == 1
    assert found[0]["code"] == "000001"
