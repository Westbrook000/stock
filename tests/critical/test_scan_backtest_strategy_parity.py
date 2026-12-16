"""End-to-end strategy parity guards between daily backtest and market scan."""
from pathlib import Path

import pandas as pd
import pytest

from caisen import api, backtest as fixed_backtest, plans
from caisen.pattern_engine.session import recognize_daily_history
from caisen.market_data import InstrumentFile
from caisen.research_config import (
    MARKET_RECOGNITION_EXPERIMENT,
    UNIFIED_BULL_FLAG_EXPERIMENTS,
    recognition_experiment,
    resolve_named_experiment,
)

_FIXTURE_000514 = Path(__file__).resolve().parents[1] / "fixtures" / "bull_flag_pole_gain_000514.csv"
_PATTERN_ID_000514 = "000514-1d-bull_flag-2024-02-08-2024-02-28-2024-03-08"


def _run_scan_000514(tmp_path, bars):
    csv_path = tmp_path / "data" / "stocks" / "000514.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    bars.to_csv(csv_path, index=False)
    instrument = InstrumentFile("000514", "stock", str(csv_path))
    scan_summary, has_warnings = api._analyze_scan_instrument(
        instrument,
        {"timeframes": ["1d"], "date_to": "2024-03-11"},
        root=tmp_path,
    )
    assert has_warnings is False
    scan_pat = next(p for p in scan_summary["patterns"] if p["pattern_id"] == _PATTERN_ID_000514)
    return scan_summary, scan_pat


def test_default_scan_and_backtest_share_strategy_constants_and_experiment():
    assert api.DEFAULT_MARKET_RECOGNITION_EXPERIMENT == MARKET_RECOGNITION_EXPERIMENT
    assert api.DEFAULT_MARKET_RECOGNITION_EXPERIMENT in UNIFIED_BULL_FLAG_EXPERIMENTS
    assert plans.STOP_FRACTION == fixed_backtest.STOP_FRACTION == 0.08
    assert plans.TARGET_METHOD == fixed_backtest.TARGET_METHOD
    assert plans.STRATEGY_VERSION == fixed_backtest.STRATEGY_VERSION
    assert set(api.MARKET_SCAN_PATTERN_TYPES) - {"bear_flag"} <= set(plans.BUY_CANDIDATE_PATTERN_TYPES)


def test_market_scan_plan_matches_backtest_signal_and_dynamic_exit_on_000514(tmp_path):
    bars = pd.read_csv(_FIXTURE_000514)
    scan_summary, scan_pat = _run_scan_000514(tmp_path, bars)

    bars_through_signal = bars[bars["date"] <= "2024-03-11"].copy()
    cfg = resolve_named_experiment(MARKET_RECOGNITION_EXPERIMENT)
    with recognition_experiment(cfg):
        bt = fixed_backtest.simulate_flag_reentry_history(
            bars, "000514", "stock", recognition_config=cfg,
        )
        rec = recognize_daily_history(bars_through_signal, "000514", "stock", tick_size=0.01)

    bt_signal = next(s for s in bt["signals"] if _PATTERN_ID_000514 in s.get("pattern_ids", []))
    bt_pattern = next(p for p in bt_signal["patterns"] if p["pattern_id"] == _PATTERN_ID_000514)
    bt_dyn = {i["code"]: i["value"] for i in bt_pattern["evidence"]}["flag_breakout"]["dynamic_structure_exit"]

    assert scan_summary["action"] == "CONSIDER_BUY"
    assert scan_summary["selected_plan"]["planned_risk_pct"] == fixed_backtest.STOP_FRACTION == 0.08
    assert bt_signal["signal_date"] == scan_pat["confirmation_date"] == "2024-03-11"
    assert scan_pat["formed_at"] == bt_pattern["formed_at"]

    rec_pat = next(p for p in rec["patterns"] if p.pattern_id == _PATTERN_ID_000514)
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
    tail = pd.read_csv(_FIXTURE_000514)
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

    scan_summary, scan_pat = _run_scan_000514(tmp_path, full_bars)

    cfg = resolve_named_experiment(MARKET_RECOGNITION_EXPERIMENT)
    with recognition_experiment(cfg):
        full_rec = recognize_daily_history(full_bars, "000514", "stock", tick_size=0.01)

    full_sig = next(s for s in full_rec["signals"] if _PATTERN_ID_000514 in s.get("pattern_ids", []))
    full_pat = next(p for p in full_sig["patterns"] if p["pattern_id"] == _PATTERN_ID_000514)

    assert full_pat["confirmation_date"] == scan_pat["confirmation_date"] == "2024-03-11"
    assert scan_summary["action"] == "CONSIDER_BUY"
    assert scan_pat["formed_at"] == full_pat["formed_at"]
    assert scan_summary["selected_plan"]["planned_risk_pct"] == fixed_backtest.STOP_FRACTION == 0.08


def _resolve_local_data_root():
    for candidate in (Path(__file__).resolve().parents[2], Path("/Volumes/ZhiTai/stock")):
        if (candidate / "data" / "stocks").is_dir():
            return candidate
    return None


_LOCAL_DATA_ROOT = _resolve_local_data_root()
_TOP10_MULTI_SIGNAL_STOCKS = (
    "600235", "600115", "601139", "688616", "002948",
    "002035", "603015", "002661", "601368", "000411",
)


_KNOWN_TERMINAL_SIGNAL_REEMISSIONS = {
    ("603015", "2026-01-12"),  # structure 1020-1192 already confirmed 2026-01-08 and reached target_reached
}


@pytest.mark.slow
@pytest.mark.skipif(_LOCAL_DATA_ROOT is None, reason="local /data/stocks CSVs unavailable in clean CI checkout")
@pytest.mark.parametrize("code", _TOP10_MULTI_SIGNAL_STOCKS)
def test_local_multi_signal_stocks_match_backtest_and_scan_over_five_years(code):
    csv_path = _LOCAL_DATA_ROOT / "data" / "stocks" / f"{code}.csv"
    bars = pd.read_csv(csv_path)
    cfg = resolve_named_experiment(MARKET_RECOGNITION_EXPERIMENT)
    with recognition_experiment(cfg):
        bt = fixed_backtest.simulate_flag_reentry_history(
            bars, code, "stock", recognition_config=cfg,
        )

    recent_signals = [s for s in bt["signals"] if s["signal_date"] >= "2021-12-15"]
    assert recent_signals, f"expected 5-year signals for {code}"

    instrument = InstrumentFile(code, "stock", str(csv_path))
    mismatches = []
    for sig in recent_signals:
        signal_date = sig["signal_date"]
        if (code, signal_date) in _KNOWN_TERMINAL_SIGNAL_REEMISSIONS:
            continue
        scan_summary, _ = api._analyze_scan_instrument(
            instrument,
            {"timeframes": ["1d"], "date_to": signal_date},
            root=_LOCAL_DATA_ROOT,
        )
        confirmed_on_day = [
            pat for pat in scan_summary.get("patterns", [])
            if pat.get("confirmation_date") == signal_date
        ]
        if scan_summary.get("action") != "CONSIDER_BUY" or not confirmed_on_day:
            mismatches.append((signal_date, scan_summary.get("action"), scan_summary.get("reason_codes")))

    assert not mismatches, f"{code} scan vs backtest mismatches: {mismatches}"
