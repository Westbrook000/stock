"""End-to-end strategy parity guards between daily backtest and market scan."""
from pathlib import Path
import shutil

import pandas as pd

from caisen import api, fixed_backtest, plans
from caisen.daily_incremental import recognize_daily_history
from caisen.market import InstrumentFile
from caisen.research_config import (
    MARKET_RECOGNITION_EXPERIMENT,
    UNIFIED_BULL_FLAG_EXPERIMENTS,
    recognition_experiment,
    resolve_named_experiment,
)


def test_default_scan_and_backtest_share_strategy_constants_and_experiment():
    assert api.DEFAULT_MARKET_RECOGNITION_EXPERIMENT == MARKET_RECOGNITION_EXPERIMENT
    assert api.DEFAULT_MARKET_RECOGNITION_EXPERIMENT in UNIFIED_BULL_FLAG_EXPERIMENTS
    assert plans.STOP_FRACTION == fixed_backtest.STOP_FRACTION == 0.08
    assert plans.TARGET_METHOD == fixed_backtest.TARGET_METHOD
    assert plans.STRATEGY_VERSION == fixed_backtest.STRATEGY_VERSION
    assert set(api.MARKET_SCAN_PATTERN_TYPES) - {"bear_flag"} <= set(plans.BUY_CANDIDATE_PATTERN_TYPES)


def test_market_scan_plan_matches_backtest_signal_and_dynamic_exit_on_000514(tmp_path):
    fixture = Path(__file__).parent / "fixtures" / "bull_flag_pole_gain_000514.csv"
    csv_path = tmp_path / "data" / "stocks" / "000514.csv"
    csv_path.parent.mkdir(parents=True)
    shutil.copyfile(fixture, csv_path)
    instrument = InstrumentFile("000514", "stock", str(csv_path))

    scan_summary, has_warnings = api._analyze_scan_instrument(
        instrument,
        {"timeframes": ["1d"], "date_to": "2024-03-11"},
        root=tmp_path,
    )
    assert has_warnings is False

    bars = pd.read_csv(fixture)
    bars_through_signal = bars[bars["date"] <= "2024-03-11"].copy()
    cfg = resolve_named_experiment(MARKET_RECOGNITION_EXPERIMENT)
    with recognition_experiment(cfg):
        bt = fixed_backtest.simulate_flag_reentry_history(
            bars, "000514", "stock", recognition_config=cfg,
        )
        rec = recognize_daily_history(bars_through_signal, "000514", "stock", tick_size=0.01)

    pattern_id = "000514-1d-bull_flag-2024-02-08-2024-02-28-2024-03-08"
    bt_signal = next(s for s in bt["signals"] if pattern_id in s.get("pattern_ids", []))
    bt_pattern = next(p for p in bt_signal["patterns"] if p["pattern_id"] == pattern_id)
    bt_dyn = {i["code"]: i["value"] for i in bt_pattern["evidence"]}["flag_breakout"]["dynamic_structure_exit"]

    scan_pat = next(p for p in scan_summary["patterns"] if p["pattern_id"] == pattern_id)
    assert scan_summary["action"] == "CONSIDER_BUY"
    assert scan_summary["selected_plan"]["planned_risk_pct"] == fixed_backtest.STOP_FRACTION == 0.08
    assert bt_signal["signal_date"] == scan_pat["confirmation_date"] == "2024-03-11"
    assert scan_pat["formed_at"] == bt_pattern["formed_at"]

    rec_pat = next(p for p in rec["patterns"] if p.pattern_id == pattern_id)
    plan = plans.build_trade_plan(
        rec_pat,
        entry_price=float(bars_through_signal["close"].iloc[-1]),
        bars=bars_through_signal,
    )
    assert plan["decision"] == "CONSIDER_BUY"
    assert plan["planned_risk_pct"] == fixed_backtest.STOP_FRACTION == 0.08
    assert plan["strategy_version"] == fixed_backtest.STRATEGY_VERSION
    assert plan["target_method"] == fixed_backtest.TARGET_METHOD
    assert plan["dynamic_structure_exit"]["upper_rail"] == bt_dyn["upper_rail"]
    assert plan["dynamic_structure_exit"]["tick_size"] == bt_dyn["tick_size"]


def test_five_year_scan_window_matches_full_history_backtest_recognition(tmp_path):
    fixture = Path(__file__).parent / "fixtures" / "bull_flag_pole_gain_000514.csv"
    tail = pd.read_csv(fixture)
    prefix_days = 1350  # pushes total history > 5 years so _recognition_window("1d") slices
    prefix_dates = pd.bdate_range(end="2023-11-30", periods=prefix_days).strftime("%Y-%m-%d").tolist()
    base_price = float(tail["open"].iloc[0])
    prefix = pd.DataFrame({
        "date": prefix_dates,
        "open": base_price,
        "high": base_price * 1.005,
        "low": base_price * 0.995,
        "close": base_price,
        "volume": float(tail["volume"].iloc[0]),
    })
    full_bars = pd.concat([prefix, tail], ignore_index=True)

    csv_path = tmp_path / "data" / "stocks" / "000514.csv"
    csv_path.parent.mkdir(parents=True)
    full_bars.to_csv(csv_path, index=False)
    instrument = InstrumentFile("000514", "stock", str(csv_path))

    scan_summary, has_warnings = api._analyze_scan_instrument(
        instrument,
        {"timeframes": ["1d"], "date_to": "2024-03-11"},
        root=tmp_path,
    )
    assert has_warnings is False

    cfg = resolve_named_experiment(MARKET_RECOGNITION_EXPERIMENT)
    with recognition_experiment(cfg):
        full_rec = recognize_daily_history(full_bars, "000514", "stock", tick_size=0.01)

    pattern_id = "000514-1d-bull_flag-2024-02-08-2024-02-28-2024-03-08"
    full_sig = next(s for s in full_rec["signals"] if pattern_id in s.get("pattern_ids", []))
    full_pat = next(p for p in full_sig["patterns"] if p["pattern_id"] == pattern_id)
    scan_pat = next(p for p in scan_summary["patterns"] if p["pattern_id"] == pattern_id)

    assert full_pat["confirmation_date"] == scan_pat["confirmation_date"] == "2024-03-11"
    assert scan_summary["action"] == "CONSIDER_BUY"
    assert scan_pat["formed_at"] == full_pat["formed_at"]
    assert scan_summary["selected_plan"]["planned_risk_pct"] == fixed_backtest.STOP_FRACTION == 0.08
