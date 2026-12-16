import pytest


def _variant(accounts, **identity):
    return {"metadata": {"data_fingerprint": "bars-v1",
                         "execution_fingerprint": "fills-v1",
                         "universe_fingerprint": "universe-v1",
                         "data_cutoff": "2026-10-30",
                         **identity}, "accounts": accounts}


def _account(code, *, signals=(), trades=(), daily_equity=()):
    return {"code": code, "signals": list(signals), "trades": list(trades),
            "daily_equity": list(daily_equity)}


def _signal(code, date, patterns, primary):
    return {"code": code, "signal_date": date, "primary_pattern_id": primary,
            "patterns": patterns}


def _pattern(pattern_id, pattern_type, events):
    return {"pattern_id": pattern_id, "pattern_type": pattern_type,
            "evidence": [{"code": "neckline_breakout", "value": {
                "attempt_events": events}}]}


def test_compact_pattern_history_keeps_distinct_attempts_and_flag_exit_evidence():
    from caisen.paired_replay import compact_pattern_history, _event_stats

    refit = {"kind": "rail_refitted", "date": "2026-01-01", "index": 4, "candidate_id": "rail"}
    attempt = {"kind": "attempt_started", "date": "2026-01-02", "index": 5,
               "candidate_id": "rail", "attempt_id": "a", "atr14_previous": 0.4, "required_close": 10.3}
    other_attempt = {**attempt, "attempt_id": "b"}
    exit_trigger = {"kind": "invalidated", "date": "2026-01-03", "boundary": 10.0, "threshold": 9.6,
                    "atr_buffer": 0.4, "close": 9.5, "reason": "close_below_dynamic_structure_exit"}
    unlocked = {"kind": "target_unlocked", "date": "2026-01-02", "index": 5, "price": 12.0}
    terminated = {"kind": "pole_terminated", "date": "2026-01-04", "index": 7,
                  "reason": "flag_max_retracement"}
    events = [refit, attempt, other_attempt, unlocked, exit_trigger, terminated]
    pattern = _pattern("flag", "bull_flag", [*events, refit.copy(), attempt.copy(), exit_trigger.copy()])

    archived = compact_pattern_history(pattern)

    assert archived["evidence"][0]["value"]["events"] == events
    assert compact_pattern_history(archived) == archived
    assert _event_stats([], [archived]) == _event_stats([], [pattern])


def test_paired_replay_reports_conflicts_waits_and_paired_trade_metrics():
    from caisen.paired_replay import summarize_paired_replay

    events = [{"kind": "attempt_started", "index": 10, "date": "2026-01-01"},
              {"kind": "confirmed", "index": 12, "date": "2026-01-03",
               "attempt_started_index": 10}]
    signal = _signal("AAA", "2026-01-03", [
        _pattern("w1", "w_bottom", events),
        _pattern("f1", "bull_flag", [{"kind": "attempt_started", "index": 12},
                                      {"kind": "confirmed", "index": 12,
                                       "attempt_started_index": 12}]),
    ], "w1")
    trade = {"pattern_ids": ["w1", "f1"], "pattern_types": ["w_bottom", "bull_flag"],
             "pnl": 200.0, "entry_date": "2026-01-04", "exit_date": "2026-01-08"}
    curve = [{"date": "2026-01-04", "equity": 100000, "invested_value": 0},
             {"date": "2026-01-08", "equity": 100200, "invested_value": 0}]
    runs = {name: _variant([_account("AAA", signals=[signal], trades=[trade], daily_equity=curve)])
            for name in ("production_v8", "frozen_confirmation")}

    report = summarize_paired_replay(runs)

    assert report["paired_account_count"] == 1
    summary = report["variants"]["frozen_confirmation"]
    assert summary["same_day_conflict_count"] == 1
    assert summary["pattern_events"]["w_bottom"]["confirmed"] == 1
    assert summary["pattern_events"]["w_bottom"]["mean_wait_bars"] == 2
    assert summary["trade_metrics"]["trade_count"] == 1
    assert summary["trade_metrics"]["net_pnl"] == 200
    assert summary["trade_metrics"]["profit_factor"] is None
    assert summary["trade_metrics"]["maximum_drawdown"] == 0
    assert report["conflicts"][0]["selected_pattern_id"] == "w1"


def test_paired_replay_refuses_different_frozen_data_or_execution_rules():
    from caisen.paired_replay import summarize_paired_replay

    runs = {name: _variant([_account("AAA")])
            for name in ("production_v8", "frozen_confirmation")}
    runs["frozen_confirmation"]["metadata"]["data_fingerprint"] = "different-bars"

    with pytest.raises(ValueError, match="data_fingerprint"):
        summarize_paired_replay(runs)


def test_attempt_lifecycle_statistics_include_non_signal_patterns():
    from caisen.paired_replay import summarize_paired_replay

    cancelled = _pattern("cancelled", "triangle_bottom", [
        {"kind": "attempt_started", "index": 4},
        {"kind": "attempt_cancelled", "index": 6},
    ])
    expired = _pattern("expired", "triangle_bottom", [
        {"kind": "attempt_started", "index": 7},
        {"kind": "attempt_expired", "index": 10},
    ])
    account = _account("AAA")
    account["patterns"] = [cancelled, expired]
    runs = {name: _variant([account])
            for name in ("production_v8", "frozen_confirmation")}

    report = summarize_paired_replay(runs)

    stats = report["variants"]["frozen_confirmation"]["pattern_events"]["triangle_bottom"]
    assert stats["attempt_started"] == 2
    assert stats["cancelled"] == 1
    assert stats["expired"] == 1


def test_pattern_summary_confirmation_does_not_double_count_candidate_outcome():
    from caisen.paired_replay import summarize_paired_replay

    pattern = _pattern("flag", "bull_flag", [
        {"kind": "attempt_started", "index": 4, "date": "2026-01-01",
         "candidate_id": "flag-candidate"},
        {"kind": "confirmed", "index": 5, "date": "2026-01-02",
         "candidate_id": "flag-candidate"},
        {"kind": "confirmed", "date": "2026-01-02", "reason": None},
    ])
    account = _account("AAA")
    account["patterns"] = [pattern]
    runs = {name: _variant([account])
            for name in ("production_v8", "frozen_confirmation")}

    report = summarize_paired_replay(runs)

    stats = report["variants"]["frozen_confirmation"]["pattern_events"]["bull_flag"]
    assert stats["attempt_started"] == 1
    assert stats["confirmed"] == 1
    assert stats["mean_wait_bars"] == 1


def test_pattern_confirmation_echoes_across_dates_are_deduplicated_by_boundary_version():
    from caisen.paired_replay import _event_stats

    pattern = _pattern("AAA:triangle", "triangle_bottom", [
        {"kind": "attempt_started", "index": 4, "date": "2026-01-01",
         "candidate_id": "attempt-1", "boundary_version_id": "line-v1"},
        {"kind": "confirmed", "index": 5, "date": "2026-01-02",
         "candidate_id": "attempt-1", "required_close": 10.5},
        {"kind": "confirmed", "date": "2026-01-02", "boundary_version_id": "line-v1",
         "required_close": 10.5},
        {"kind": "confirmed", "date": "2026-01-03", "boundary_version_id": "line-v1",
         "required_close": 10.5},
        {"kind": "attempt_started", "index": 8, "date": "2026-01-05",
         "candidate_id": "attempt-2", "boundary_version_id": "line-v2"},
        {"kind": "confirmed", "index": 9, "date": "2026-01-06",
         "candidate_id": "attempt-2", "required_close": 10.5},
        {"kind": "confirmed", "date": "2026-01-06", "boundary_version_id": "line-v2",
         "required_close": 10.5},
    ])
    echo_only_snapshot = _pattern("AAA:triangle-echo", "triangle_bottom", [
        {"kind": "confirmed", "date": "2026-01-03", "boundary_version_id": "line-v1",
         "required_close": 10.5},
        {"kind": "confirmed", "date": "2026-01-07", "boundary_version_id": "line-v2",
         "required_close": 10.5},
        {"kind": "structure_invalidated", "date": "2026-01-08",
         "boundary_version_id": "line-v1"},
        {"kind": "attempt_expired", "date": "2026-01-09",
         "boundary_version_id": "line-v2"},
    ])
    duplicate_candidate_snapshot = {**pattern, "pattern_id": "AAA:triangle-copy"}
    duplicate_boundary_snapshot = _pattern("AAA:triangle-echo-copy", "triangle_bottom", [
        {"kind": "structure_invalidated", "date": "2026-01-08",
         "boundary_version_id": "line-v1"},
        {"kind": "attempt_expired", "date": "2026-01-09",
         "boundary_version_id": "line-v2"},
    ])

    stats, _ = _event_stats([], [pattern, echo_only_snapshot,
                                 duplicate_candidate_snapshot, duplicate_boundary_snapshot])

    assert stats["triangle_bottom"]["attempt_started"] == 2
    assert stats["triangle_bottom"]["confirmed"] == 2
    assert stats["triangle_bottom"]["invalidated"] == 1
    assert stats["triangle_bottom"]["expired"] == 1


def test_distinct_candidate_attempts_with_same_code_date_and_threshold_both_count():
    from caisen.paired_replay import _event_stats

    first = _pattern("AAA:triangle-first", "triangle_bottom", [
        {"kind": "attempt_started", "index": 5, "date": "2026-01-02",
         "candidate_id": "attempt-a", "required_close": 10.5},
        {"kind": "confirmed", "index": 5, "date": "2026-01-02",
         "candidate_id": "attempt-a", "required_close": 10.5},
    ])
    second = _pattern("AAA:triangle-second", "triangle_bottom", [
        {"kind": "attempt_started", "index": 5, "date": "2026-01-02",
         "candidate_id": "attempt-b", "required_close": 10.5},
        {"kind": "confirmed", "index": 5, "date": "2026-01-02",
         "candidate_id": "attempt-b", "required_close": 10.5},
    ])

    stats, _ = _event_stats([], [first, second])

    assert stats["triangle_bottom"]["attempt_started"] == 2
    assert stats["triangle_bottom"]["confirmed"] == 2


def test_research_account_persists_full_pattern_lifecycle_snapshots():
    from caisen.backtest import _account_from_prepared

    pattern = _pattern("cancelled", "triangle_bottom", [
        {"kind": "attempt_started", "index": 4},
        {"kind": "attempt_cancelled", "index": 6},
    ])
    prepared = {"status": "no_data", "signals": [], "patterns": [pattern],
                "provenance": {}, "load_seconds": 0, "recognition_seconds": 0,
                "recognition_stats": {}, "recognizer": "boundary_first"}

    account = _account_from_prepared(prepared, "AAA", "stock")

    assert account["patterns"] == [pattern]


def test_prepare_account_can_capture_pattern_history_without_rerunning_bars(monkeypatch):
    import pandas as pd
    from types import SimpleNamespace
    from caisen import backtest as daily_research
    from caisen.pattern_engine import session as daily_incremental

    bars = pd.DataFrame([{"date": "2026-01-01", "open": 10, "high": 11,
                          "low": 9, "close": 10, "volume": 100}])
    pattern = _pattern("pending", "triangle_bottom", [
        {"kind": "attempt_started", "index": 0, "date": "2026-01-01"}])
    monkeypatch.setattr(daily_research, "load_research_bars", lambda *_args, **_kwargs: {
        "bars": bars, "source": "snapshot", "data_revision": "mtime_ns:1,size:2",
        "tick_size": 0.01, "tick_size_source": "registry", "first_date": "2026-01-01",
        "last_date": "2026-01-01", "normalized_rows": 1, "rejected_rows": 0})
    def recognize(*_args, performance=None, **_kwargs):
        performance["engine_version"] = "test-engine"
        return {"signals": [], "patterns": [SimpleNamespace(to_dict=lambda: pattern)]}

    monkeypatch.setattr(daily_incremental, "recognize_daily_history", recognize)

    prepared = daily_research._prepare_account(
        SimpleNamespace(code="AAA", kind="stock", path="/tmp/AAA.csv"), None,
        "2026-01-01", None, recognizer="boundary_first", include_pattern_history=True)

    assert prepared["signals"] == []
    assert prepared["patterns"][0]["pattern_id"] == "pending"
    assert [event["kind"] for event in prepared["patterns"][0]["evidence"][0]["value"]["events"]] == [
        "attempt_started"]
    assert prepared["recognition_stats"]["engine_version"] == "test-engine"


def test_paired_replay_flags_confirmation_or_evidence_after_signal_date():
    from caisen.paired_replay import summarize_paired_replay

    future = _pattern("future", "w_bottom", [{"kind": "confirmed", "date": "2026-01-05"}])
    future["confirmation_date"] = "2026-01-05"
    signal = _signal("AAA", "2026-01-03", [future], "future")
    runs = {name: _variant([_account("AAA", signals=[signal])])
            for name in ("production_v8", "frozen_confirmation")}

    report = summarize_paired_replay(runs)

    summary = report["variants"]["frozen_confirmation"]
    assert summary["causality_violation_count"] == 2


def test_backtest_uses_primary_pattern_target_and_retains_all_same_day_evidence():
    from caisen.backtest import _select_measured_target

    selected = _pattern("selected-w", "w_bottom", [])
    selected["evidence"].append({"code": "targets", "value": {"prices": [13.0], "available": True}})
    secondary = _pattern("secondary-flag", "bull_flag", [])
    secondary["evidence"].append({"code": "targets", "value": {"prices": [30.0], "available": True}})
    signal = {"primary_pattern_id": "selected-w", "patterns": [secondary, selected],
              "pattern": secondary, "pattern_ids": ["secondary-flag", "selected-w"]}

    target = _select_measured_target(signal, 10.0, None, {})

    assert target["price"] == 13.0
    assert target["source_pattern_id"] == "selected-w"
    assert {pattern["pattern_id"] for pattern in signal["patterns"]} == {"selected-w", "secondary-flag"}


def test_missing_legacy_lifecycle_history_is_reported_as_unavailable():
    from caisen.paired_replay import summarize_paired_replay

    pattern = _pattern("w1", "w_bottom", [])
    pattern.update(state="confirmed", confirmation_date="2026-01-02")
    signal = _signal("AAA", "2026-01-02", [pattern], "w1")
    runs = {name: _variant([_account("AAA", signals=[signal])])
            for name in ("production_v8", "frozen_confirmation")}
    runs["production_v8"]["event_history_available"] = False

    report = summarize_paired_replay(runs)

    counts = report["variants"]["production_v8"]["pattern_events"]["w_bottom"]
    assert counts["confirmed"] == 1
    assert counts["attempt_started"] is None
    assert counts["cancelled"] is None
    assert report["variants"]["production_v8"]["event_history_available"] is False

