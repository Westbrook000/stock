from dataclasses import asdict, replace

import pytest

from caisen.research_config import (
    production_default_recognition_config,
    recognition_context_snapshot,
    recognition_experiment,
    resolve_named_experiment,
)


@pytest.mark.parametrize(
    "experiment,compare_to,expected_changes",
    [
        ("unified_bull_flag_dynamic_exit", "unified_bull_flag_complete_pole", {"dynamic_flag_exit": True}),
        ("unified_bull_flag_pole_gain_2atr", "unified_bull_flag_complete_pole",
         {"bull_flag_v2_pole_min_gain_atr": 2.0}),
        ("unified_bull_flag_stop_reentry", "unified_bull_flag_dynamic_exit", {"flag_stop_reentry": True}),
    ],
)
def test_bull_flag_experiment_isolates_the_specified_rule(experiment, compare_to, expected_changes):
    config = resolve_named_experiment(experiment)
    reference = resolve_named_experiment(compare_to)

    assert asdict(config) == {**asdict(reference), "experiment_id": experiment, **expected_changes}
    assert replace(config, experiment_id=compare_to).cache_key() != reference.cache_key()

    with recognition_experiment(config):
        snapshot = recognition_context_snapshot()["recognition_experiment"]
    assert snapshot["experiment_id"] == experiment
    assert snapshot["complete_flag_pole"] is True
    assert snapshot.get("dynamic_flag_exit", False) is config.dynamic_flag_exit
    assert snapshot.get("flag_stop_reentry", False) is config.flag_stop_reentry
    assert snapshot["bull_flag_v2_params"]["pole_min_gain_atr"] == config.bull_flag_v2_pole_min_gain_atr

    production = production_default_recognition_config()
    assert production.dynamic_flag_exit is False
    assert production.flag_stop_reentry is False
    assert production.bull_flag_v2_pole_min_gain_atr == 4.0


def test_000514_early_flag_requires_the_lower_pole_gain_gate():
    from pathlib import Path

    import pandas as pd

    from caisen.pattern_engine.session import recognize_daily_history

    # Local 000514 daily bars from 2023-12-01 through 2024-03-12, including ATR warmup.
    fixture = Path(__file__).parent / "fixtures" / "bull_flag_pole_gain_000514.csv"
    bars = pd.read_csv(fixture)
    pattern_id = "000514-1d-bull_flag-2024-02-08-2024-02-28-2024-03-08"
    baseline = resolve_named_experiment("unified_bull_flag_complete_pole")
    candidate = resolve_named_experiment("unified_bull_flag_pole_gain_2atr")

    with recognition_experiment(baseline):
        original = recognize_daily_history(bars, "000514", "stock", scan_pattern_types={"bull_flag"})
    with recognition_experiment(candidate):
        prefix = recognize_daily_history(bars[bars.date <= "2024-03-08"], "000514", "stock",
                                         scan_pattern_types={"bull_flag"})
        revised = recognize_daily_history(bars, "000514", "stock", scan_pattern_types={"bull_flag"})

    assert all(pattern.pattern_id != pattern_id for pattern in original["patterns"])
    forming = next(pattern for pattern in prefix["patterns"] if pattern.pattern_id == pattern_id)
    assert forming.state == "forming"
    assert not prefix["signals"]
    signal = next(signal for signal in revised["signals"] if signal["pattern"]["pattern_id"] == pattern_id)
    evidence = {item["code"]: item["value"] for item in signal["pattern"]["evidence"]}
    geometry = evidence["flag_geometry"]
    assert geometry["known_at"] == "2024-03-08"
    assert geometry["pole_er"] == pytest.approx(0.460674)
    assert geometry["pole_gain_pct"] == pytest.approx((3.21 - 2.80) / 2.80)
    assert len(geometry["rail_touch_fit"]["upper_touches"]) >= 2
    assert len(geometry["rail_touch_fit"]["lower_touches"]) >= 2
    assert signal["pattern"]["neckline"] == forming.neckline
    assert signal["signal_date"] == "2024-03-11"
    assert signal["entry_date"] == "2024-03-12"
    assert evidence["flag_breakout"]["required_close"] == pytest.approx(3.2471, abs=0.001)
    assert evidence["flag_breakout"]["close"] == 3.26


def test_workbench_accepts_stop_reentry_profile_for_a_flag_scan_and_fixed_backtest(monkeypatch):
    from types import SimpleNamespace

    from caisen import api, backtest as daily_research

    monkeypatch.setattr(api, "discover_instruments", lambda root: [])
    monkeypatch.setattr(api, "create_scan_run", lambda *args, **kwargs: None)
    monkeypatch.setattr(api, "_persist_job", lambda *args: None)
    monkeypatch.setattr(api, "_jobs", {})
    monkeypatch.setattr(api, "_daily_backtest_jobs", {})
    monkeypatch.setattr(api.threading, "Thread", lambda **kwargs: SimpleNamespace(start=lambda: None))
    resolve_config = daily_research.resolve_daily_research_config
    monkeypatch.setattr(daily_research, "resolve_daily_research_config",
                        lambda **kwargs: resolve_config(workers=2, recognizer="boundary_first", **kwargs))

    experiment = "unified_bull_flag_stop_reentry"
    scan = api.start_scan({"experiment": experiment, "pattern_types": ["bull_flag"]})
    backtest = api.start_daily_backtest({"experiment": experiment})
    scan_versions = api._jobs[scan["job_id"]]["versions"]
    backtest_params = backtest["params"]

    assert scan_versions["recognition_experiment"] == experiment
    assert backtest_params["recognition_experiment"] == experiment
    assert scan_versions["recognition_config"] == backtest_params["recognition_config"]


def test_daily_reentry_archives_signals_and_orders_from_one_causal_replay(tmp_path, monkeypatch):
    import json

    import pandas as pd

    from caisen import backtest as daily_research
    from caisen import backtest as fixed_backtest
    from caisen.market_data import InstrumentFile

    universe = tmp_path / "universe.json"
    universe.write_text(json.dumps({"id": "fixture", "stocks": ["600001"], "etfs": []}))
    bars = pd.DataFrame({
        "date": ["2026-01-01", "2026-01-02", "2026-01-03"], "open": [10, 10, 10],
        "high": [10, 10, 10], "low": [10, 10, 10], "close": [10, 10, 10], "volume": [100] * 3,
    })
    monkeypatch.setattr(daily_research, "discover_instruments",
                        lambda root: [InstrumentFile("600001", "stock", str(tmp_path / "600001.csv"))])
    monkeypatch.setattr(daily_research, "load_research_bars", lambda *args, **kwargs: {
        "bars": bars, "source": "local_csv", "data_revision": "fixture", "normalized_rows": len(bars),
        "first_date": "2026-01-01", "last_date": "2026-01-03", "tick_size": 0.01, "tick_size_source": "fixture",
    })

    calls = []
    order = {"kind": "entry", "date": "2026-01-02", "price": 10.0}

    def replay(frame, code, kind, **kwargs):
        calls.append((code, kind, frame.date.dt.strftime("%Y-%m-%d").tolist(), kwargs))
        return {
            "signals": [{"signal_date": "2026-01-02", "pattern_ids": ["f2"]}],
            "order_events": [order], "trades": [], "rejections": [], "daily_equity": [],
            "ending_equity": 100000.0, "recognition_stats": {"reentry_attempts": 1},
            "accounting_checks": {
                "cash_plus_position_equals_equity": True, "realized_pnl_matches_ending_equity": True,
            },
        }

    def unexpected_batch_replay(*args, **kwargs):
        pytest.fail("the daily research runner attempted a second, account-independent replay")

    monkeypatch.setattr(fixed_backtest, "simulate_flag_reentry_history", replay, raising=False)
    monkeypatch.setattr(daily_research, "simulate_fixed_trades", unexpected_batch_replay)
    config = resolve_named_experiment("unified_bull_flag_stop_reentry")
    report = daily_research.run_daily_research(
        universe, tmp_path / "run", workers=1, allow_test_universe=True, root=tmp_path,
        date_to="2026-01-02", trade_start="2026-01-02", recognition_config=config,
    )

    assert report["status"] == "complete"
    account = json.loads((tmp_path / "run" / "accounts" / "stock-600001.json").read_text())
    assert account["order_events"] == [order]
    assert account["signals"][0]["pattern_ids"] == ["f2"]
    assert account["signals"][0]["recognition_experiment"]["flag_stop_reentry"] is True
    assert account["recognition_stats"]["reentry_attempts"] == 1
    assert len(calls) == 1
    code, kind, dates, options = calls[0]
    assert (code, kind, dates) == ("600001", "stock", ["2026-01-01", "2026-01-02"])
    assert options["trade_start"] == "2026-01-02"
    assert options["recognition_config"] == config


def test_default_workbench_scans_and_replays_the_combined_flag_strategy(monkeypatch):
    from types import SimpleNamespace

    from caisen import api, backtest as daily_research

    monkeypatch.setattr(api, "discover_instruments", lambda root: [])
    monkeypatch.setattr(api, "create_scan_run", lambda *args, **kwargs: None)
    monkeypatch.setattr(api, "_persist_job", lambda *args, **kwargs: None)
    monkeypatch.setattr(api, "_jobs", {})
    monkeypatch.setattr(api, "_daily_backtest_jobs", {})
    monkeypatch.setattr(api.threading, "Thread", lambda **kwargs: SimpleNamespace(start=lambda: None))
    resolve_config = daily_research.resolve_daily_research_config
    monkeypatch.setattr(daily_research, "resolve_daily_research_config",
                        lambda **kwargs: resolve_config(workers=2, recognizer="boundary_first", **kwargs))

    scan = api.start_scan({})
    backtest = api.start_daily_backtest({})
    scan_versions = api._jobs[scan["job_id"]]["versions"]
    report_config = backtest["params"]["recognition_config"]

    assert scan_versions["recognition_experiment"] == "unified_bull_flag_market"
    assert scan_versions["recognition_config"] == report_config
    config = resolve_named_experiment(scan_versions["recognition_experiment"])
    assert config.dynamic_flag_exit is True
    assert config.flag_stop_reentry is True
    assert config.bull_flag_v2_pole_min_gain_atr == 2.0
    assert "bull_flag" in api.health()["scan_pattern_types"]
    assert "triangle_top" not in api.health()["scan_pattern_types"]
    with pytest.raises(api.HTTPException, match="统一下飘旗形"):
        api.start_scan({"pattern_types": ["triangle_top"]})
