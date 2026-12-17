import json

import pandas as pd

from caisen import api
from caisen.api.services.recognition import (
    DAILY_ENGINE_VERSION,
    DAILY_SOURCE_RULE_VERSION,
    LIFECYCLE_SCHEMA_VERSION,
    TICK_RULE_VERSION,
    _decision_patterns_by_timeframe,
    _gate_detail_plan_to_primary_signal,
    _main_bottom_chart_offset,
)
from caisen.market_data import InstrumentFile, MarketDataResult
from caisen.schemas import Pattern
from caisen.pattern_engine.patterns import current_pattern_snapshot


def _bars(dates):
    frame = pd.DataFrame({
        "date": pd.to_datetime(dates), "open": 10.0, "high": 10.5, "low": 9.5,
        "close": 10.0, "volume": 1000.0, "name": "样本标的",
    })
    frame.attrs["quality"] = {"tick_size": 0.01, "lot_size": 100, "category": "equity"}
    frame.attrs["provenance"] = {"data_version": "fixture-v1"}
    return frame


def test_main_bottom_chart_offset_uses_calendar_cutoff():
    bars = _bars(pd.bdate_range("2010-01-04", "2026-10-28"))
    offset = _main_bottom_chart_offset(bars, "1d")
    assert bars.date.iloc[offset] >= pd.Timestamp("2021-10-28")
    assert bars.date.iloc[offset - 1] < pd.Timestamp("2021-10-28")


def test_new_scan_task_uses_v17_without_rewriting_v16_baseline():
    from caisen import RULE_VERSION
    from caisen.v16_baseline import RULE_VERSION as V16_BASELINE_RULE_VERSION
    from caisen.store import get_scan_run

    class DeferredThread:
        def __init__(self, *args, **kwargs):
            pass
        def start(self):
            pass

    runtime = api.ApiRuntimeContext(
        discover_instruments=lambda root: [],
        thread_factory=DeferredThread,
    )
    with api.use_runtime(runtime):
        response = api.start_scan({"timeframes": ["1d"], "kinds": ["stock"]})
        saved = get_scan_run(response["job_id"])
        assert RULE_VERSION == "caisen-v17"
        assert saved["rule_version"] == "caisen-v17"
        assert runtime.jobs[response["job_id"]]["rule_version"] == "caisen-v17"
        assert saved["params"]["versions"]["engine_version"] == DAILY_ENGINE_VERSION
        assert saved["params"]["versions"]["source_rule_version"] == DAILY_SOURCE_RULE_VERSION
        assert saved["params"]["versions"]["lifecycle_schema_version"] == LIFECYCLE_SCHEMA_VERSION
        assert saved["params"]["versions"]["tick_rule_version"] == TICK_RULE_VERSION
        assert saved["versions"] == saved["params"]["versions"]
        assert runtime.jobs[response["job_id"]]["versions"] == saved["params"]["versions"]
        assert saved["rule_version"] == "caisen-v17"  # legacy application label remains explicit
        assert V16_BASELINE_RULE_VERSION == "caisen-v16"


def test_scan_progress_keeps_version_metadata():
    job_id = "version-progress-test"
    runtime = api.ApiRuntimeContext()
    with api.use_runtime(runtime):
        expected_versions = api._scan_version_metadata()
        runtime.jobs[job_id] = {
            "status": "queued",
            "rule_version": "caisen-v17",
            "versions": expected_versions,
        }
        api._scan_progress(job_id, 0, 2)
        assert runtime.jobs[job_id]["versions"] == expected_versions
        assert runtime.jobs[job_id]["rule_version"] == "caisen-v17"


def test_scan_job_status_is_small_and_reads_count_from_paged_result_store():
    from caisen import store

    store.create_scan_run("large-scan", {"kinds": ["stock"], "versions": {"engine_version": "v-test"}},
                          total=1, rule_version="caisen-v17", app_version="0.9.0")
    store.save_scan_result("large-scan", 0, {"code": "000001", "kind": "stock", "action": "WAIT",
                                               "patterns": [], "mini_bars": []})
    store.update_scan_run("large-scan", status="completed", progress=1, scanned=1, total=1,
                          inventory={"stock_count": 1, "etf_count": 0})
    runtime = api.ApiRuntimeContext()
    runtime.jobs["large-scan"] = {"status": "completed", "results": [{"payload": "x" * 1_000_000}]}
    with api.use_runtime(runtime):
        status = api.get_job("large-scan")
        assert status["status"] == "completed"
        assert status["result_count"] == 1
        assert status["versions"] == {"engine_version": "v-test"}
        assert "results" not in status
        assert len(json.dumps(status)) < 2_000


def test_completed_scan_job_payload_can_be_compacted_only_when_results_match():
    from caisen import store

    store.create_scan_run("compact-ok", {"kinds": ["stock"], "versions": {"engine_version": "v-test"}},
                          total=1, rule_version="caisen-v17", app_version="0.9.0")
    store.save_scan_result("compact-ok", 0, {"code": "000001", "kind": "stock", "action": "WAIT", "patterns": []})
    store.update_scan_run("compact-ok", status="completed", progress=1, scanned=1, total=1,
                          inventory={"stock_count": 1})
    store.save_job("compact-ok", {"status": "completed", "results": [{"large": "x" * 10000}]}, status="completed")
    assert store.compact_completed_scan_job("compact-ok") is True
    payload = store.get_job("compact-ok")
    assert payload is not None
    assert "results" not in payload
    assert payload["result_count"] == 1

    store.create_scan_run("compact-mismatch", {"kinds": ["stock"]}, total=2,
                          rule_version="caisen-v17", app_version="0.9.0")
    store.update_scan_run("compact-mismatch", status="completed", progress=1, scanned=2, total=2)
    original = {"status": "completed", "results": [{"preserve": True}]}
    store.save_job("compact-mismatch", original, status="completed")
    assert store.compact_completed_scan_job("compact-mismatch") is False
    assert store.get_job("compact-mismatch") == original


def test_scan_exposes_and_uses_exact_same_day_emitted_signal_ids():
    instrument = InstrumentFile("000001", "stock", "one.csv")
    daily = _bars(pd.bdate_range("2026-10-12", "2026-10-16"))
    weekly = _bars(pd.to_datetime(["2026-10-16"]))
    event_date = "2026-10-16"
    signal = {"signal_date": event_date, "entry_date": None,
              "pattern_ids": ["primary", "secondary-flag"],
              "pattern_types": ["pure_neckline_bottom", "bull_flag"],
              "pattern": {"pattern_id": "primary"},
              "patterns": [{"pattern_id": "primary"}, {"pattern_id": "secondary-flag"}]}
    recognition = {"patterns": [], "signals": [signal], "performance": {}}
    seen = {}
    runtime = api.ApiRuntimeContext(
        load_daily_bars=lambda item, root: MarketDataResult(item, bars=daily),
        aggregate_weekly=lambda result, **kwargs: MarketDataResult(
            instrument, bars=weekly, quality_status="usable"),
        recognize_daily_history=lambda *args, **kwargs: recognition,
        current_pattern_snapshot=lambda patterns: patterns,
        synthesize_decision=lambda code, kind, patterns, *args, **kwargs: (
            seen.update(kwargs) or {"code": code, "kind": kind, "action": "WAIT",
                                    "rank": {"action_priority": 1, "confirmed_timeframes": 0,
                                             "reward_risk": 0, "risk_pct": 1,
                                             "confirmation_ordinal": 0,
                                             "tie_break": {"kind": kind, "code": code}}}),
    )

    with api.use_runtime(runtime):
        row, _ = api._analyze_scan_instrument(instrument, {"timeframes": ["1d"]}, root="/tmp")

    assert seen["allowed_pattern_ids_by_timeframe"] == {
        "1d": ["primary", "secondary-flag"],
    }
    assert "strategy_events" not in row


def test_detail_plan_requires_a_same_day_emitted_signal_id():
    flag = Pattern(pattern_id="secondary-flag", code="000001", kind="stock", timeframe="1d",
                   pattern_type="bull_flag", direction="bullish", state="confirmed",
                   formed_at="2026-10-01", confirmed_at=3, confirmation_date="2026-10-16")
    gated = _gate_detail_plan_to_primary_signal(
        {"decision": "CONSIDER_BUY", "reason_codes": []},
        flag, "1d", "2026-10-16", {"1d": ["primary"]})
    assert gated["decision"] == "WAIT"
    assert gated["reason_codes"] == ["not_backtest_primary_event"]

    emitted = _gate_detail_plan_to_primary_signal(
        {"decision": "CONSIDER_BUY", "reason_codes": []},
        flag, "1d", "2026-10-16", {"1d": ["primary", "secondary-flag"]})
    assert emitted["decision"] == "CONSIDER_BUY"
    assert emitted["reason_codes"] == []


def test_analysis_maps_window_indices_to_full_chart():
    instrument = InstrumentFile("000001", "stock", "one.csv")
    daily = _bars(pd.bdate_range("2010-01-04", "2026-10-28"))
    weekly = _bars(pd.date_range("2010-01-08", "2026-10-23", freq="W-FRI"))
    main = Pattern(
        pattern_id="main-chart", code="000001", kind="stock", timeframe="1d", pattern_type="pure_neckline_bottom",
        direction="bullish", state="forming", formed_at="2022-01-01", confirmed_at=None,
        key_points={"pivot_1_index":2,"pivot_1_date":"2021-10-29","pivot_1":8.0,
                    "pivot_2_index":20,"pivot_2_date":"2021-11-24","pivot_2":12.0,
                    "pivot_3_index":40,"pivot_3_date":"2021-12-22","pivot_3":8.5},
        evidence=[{"code":"main_structure","value":{"role":"main","scale":"5y",
                   "signal_eligible":False,"support_lower":8.0,"support_upper":8.5,"neckline":{"slope":0,"intercept":12}}},
                  {"code":"main_selection","value":{"selected":True,"decided_at":"2026-10-28"}},
                  {"code":"neckline_tests","value":[{"group_id":"touch-a","pivot_date":"2021-11-24",
                   "known_date":"2021-11-26","level":12.0,"valid":True}]}],
    )
    seen_background={}
    def recognize_daily(frame, code, kind, **kwargs):
        seen_background["1d"]=(frame.date.min(),frame.date.max(),len(frame))
        return {"patterns": [main], "signals": [], "performance": {}}
    def recognize_weekly(frame, code, kind, **kwargs):
        seen_background["1w"]=(frame.date.min(),frame.date.max(),len(frame))
        return {"patterns": [], "signals": [], "performance": {}}

    runtime = api.ApiRuntimeContext(
        market_data=lambda code, kind: MarketDataResult(instrument, bars=daily, quality_status="usable"),
        aggregate_weekly=lambda result, **kwargs: MarketDataResult(instrument, bars=weekly, quality_status="usable"),
        detect_patterns=lambda *args, **kwargs: [],
        recognize_daily_history=recognize_daily,
        recognize_weekly_history=recognize_weekly,
        current_pattern_snapshot=lambda patterns: patterns,
    )
    with api.use_runtime(runtime):
        result = api.analysis("000001", "stock", "1d")
        again = api.analysis("000001", "stock", "1d")

    daily_offset = _main_bottom_chart_offset(daily, "1d")
    weekly_offset = _main_bottom_chart_offset(weekly, "1w")
    assert seen_background == {
        "1d":(daily.date.iloc[daily_offset],daily.date.max(),len(daily)-daily_offset),
        "1w":(weekly.date.iloc[weekly_offset],weekly.date.max(),len(weekly)-weekly_offset),
    }
    assert result["patterns"][0]["chart_offset"] == daily_offset
    assert result["decision"]["patterns"][0]["chart_offset"] == daily_offset
    assert result["_chart_offset"] == daily_offset
    assert result["_bars"][daily_offset]["date"] == str(daily.date.iloc[daily_offset].date())
    assert again["patterns"] == result["patterns"]
    from caisen import store
    assert store.get_pattern("main-chart") is None
    assert store.get_lifecycle_events() == []


def test_snapshot_keeps_all_main_events_of_one_existing_family():
    def make_event(pattern_id, formed_at, is_main):
        return Pattern(
            pattern_id=pattern_id, code="000001", kind="stock", timeframe="1d", pattern_type="pure_neckline_bottom",
            direction="bullish", state="forming", formed_at=formed_at, confirmed_at=None,
            evidence=[{"code":"main_structure","value":{"role":"main"}}] if is_main else [],
        )

    older_main = make_event("main-old", "2021-01-01", True)
    newer_main = make_event("main-new", "2025-01-01", True)
    older_legacy = make_event("legacy-old", "2021-01-01", False)
    newer_legacy = make_event("legacy-new", "2025-01-01", False)

    result = current_pattern_snapshot([older_main, newer_main, older_legacy, newer_legacy])

    assert {pattern.pattern_id for pattern in result} == {"main-old", "main-new", "legacy-new"}


def test_decision_includes_every_active_main_structure_regardless_of_primary_selection():
    def event(pattern_id, pattern_type, direction, state, selected, role="main"):
        return Pattern(
            pattern_id=pattern_id, code="000001", kind="stock", timeframe="1d", pattern_type=pattern_type,
            direction=direction, state=state, formed_at="2020-01-01", confirmed_at=10,
            evidence=([{"code":"main_structure","value":{"role":role,"signal_eligible":True}},
                      {"code":"main_selection","value":{"selected":selected}}] if role else []),
        )
    primary_main = event("primary-main", "pure_neckline_bottom", "bullish", "forming", True)
    co_confirmed_main = event("co-confirmed-main", "triangle_bottom", "bullish", "forming", False)
    legacy = event("legacy", "spring", "bearish", "confirmed", False, role=None)

    selected = _decision_patterns_by_timeframe({"1d":[primary_main, co_confirmed_main, legacy]})

    assert [item.pattern_id for item in selected["1d"]] == ["primary-main", "co-confirmed-main"]


def test_current_decision_does_not_reselect_an_expired_structure():
    expired = Pattern(
        pattern_id="expired", code="000008", kind="stock", timeframe="1d",
        pattern_type="pure_neckline_bottom", direction="bullish", state="expired",
        formed_at="2024-10-18", confirmed_at=None, evidence=[
            {"code": "main_structure", "value": {"role": "main", "signal_eligible": False,
                "terminal_state": "expired"}},
            {"code": "main_selection", "value": {"selected": True}},
        ])

    selected = _decision_patterns_by_timeframe({"1d": [expired]})

    assert selected["1d"] == []
