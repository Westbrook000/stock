import pandas as pd
import pytest
from concurrent.futures import ThreadPoolExecutor
from fastapi import HTTPException

from caisen.market_data import InstrumentFile, MarketDataResult
from caisen import api
from caisen.schemas import Pattern


def make_bars():
    frame = pd.DataFrame({
        "date": pd.to_datetime(["2026-10-14", "2026-10-15", "2026-10-16"]),
        "open": [10.0, 10.0, 10.0], "high": [10.02, 10.04, 10.05],
        "low": [9.98, 9.99, 10.0], "close": [10.0, 10.02, 10.03],
        "volume": [1000, 1200, 1500], "name": ["样本公司"] * 3,
    })
    frame.attrs["quality"] = {"volume_unit_verified": False, "corporate_actions_verified": False,
                               "trading_rules_verified": False, "category": "unclassified"}
    frame.attrs["provenance"] = {"data_version": "fixture-v1"}
    return frame


def test_scan_worker_applies_kind_and_limit_before_loading(monkeypatch):
    instruments = [InstrumentFile("000001", "stock", "one.csv"),
                   InstrumentFile("000002", "etf", "two.csv"),
                   InstrumentFile("000003", "stock", "three.csv")]
    loaded = []
    monkeypatch.setattr(api, "discover_instruments", lambda root: instruments)
    def load(instrument, root):
        loaded.append(instrument.code)
        return MarketDataResult(instrument, bars=make_bars(), quality_status="usable_with_warnings")
    monkeypatch.setattr(api, "load_daily_bars", load)
    monkeypatch.setattr(api, "aggregate_weekly", lambda result, **kwargs: MarketDataResult(result.instrument, quality_status="insufficient"))
    monkeypatch.setattr(api, "detect_patterns", lambda *args, **kwargs: [])
    monkeypatch.setattr(api, "current_pattern_snapshot", lambda patterns: patterns)

    api._scan_worker("prefilter-job", {"kinds": ["etf"], "limit": 1, "timeframes": ["1d"]}, executor_factory=ThreadPoolExecutor)

    result = api._jobs["prefilter-job"]
    assert loaded == ["000002"]
    assert result["total"] == 1
    assert result["inventory"]["stock_count"] == 0
    assert result["inventory"]["etf_count"] == 1


def test_scan_request_rejects_invalid_prefilters():
    with pytest.raises(HTTPException):
        api.start_scan({"timeframes": ["1d"], "kinds": ["crypto"]})
    with pytest.raises(HTTPException):
        api.start_scan({"timeframes": ["1d"], "limit": 0})
    with pytest.raises(HTTPException):
        api.start_scan({"timeframes": ["1d"], "date_from": "2026-10-20", "date_to": "2026-10-01"})
    with pytest.raises(HTTPException):
        api.start_scan({"timeframes": ["1d"], "date_from": "not-a-date"})


def test_scan_date_cutoff_precedes_weekly_aggregation_but_keeps_earlier_background(monkeypatch):
    result = MarketDataResult(InstrumentFile("000001", "stock", "one.csv"), bars=make_bars())
    weekly_dates = []
    detected_dates = []
    monkeypatch.setattr(api, "discover_instruments", lambda root: [result.instrument])
    monkeypatch.setattr(api, "load_daily_bars", lambda instrument, root: result)
    def aggregate(sliced, **kwargs):
        source = sliced.bars if isinstance(sliced, MarketDataResult) else sliced
        weekly_dates.append(source.date.dt.strftime("%Y-%m-%d").tolist())
        weekly = source.tail(1).copy()
        return (MarketDataResult(sliced.instrument, bars=weekly, quality_status="usable")
                if isinstance(sliced, MarketDataResult) else weekly)
    def recognize_weekly(frame, *args, **kwargs):
        detected_dates.extend(frame.date.dt.strftime("%Y-%m-%d").tolist())
        return {"patterns": [], "signals": [], "performance": {}}
    monkeypatch.setattr(api, "aggregate_weekly", aggregate)
    def recognize_daily(frame, *args, **kwargs):
        detected_dates.extend(frame.date.dt.strftime("%Y-%m-%d").tolist())
        return {"patterns": [], "signals": [], "performance": {}}
    monkeypatch.setattr(api, "recognize_daily_history", recognize_daily)
    monkeypatch.setattr(api, "recognize_weekly_history", recognize_weekly)
    monkeypatch.setattr(api, "current_pattern_snapshot", lambda patterns: patterns)

    api._scan_worker("window-job", {"timeframes": ["1d", "1w"], "date_from": "2026-10-15", "date_to": "2026-10-15"}, executor_factory=ThreadPoolExecutor)

    row = api._jobs["window-job"]["results"][0]
    assert weekly_dates == [["2026-10-14", "2026-10-15"]]
    assert detected_dates == ["2026-10-14", "2026-10-15", "2026-10-15"]
    assert row["latest_date"] == "2026-10-15"
    assert "analysis_window" not in row


def test_scan_date_window_with_no_rows_keeps_insufficient_data_row(monkeypatch):
    result = MarketDataResult(InstrumentFile("000001", "stock", "one.csv"), bars=make_bars())
    monkeypatch.setattr(api, "discover_instruments", lambda root: [result.instrument])
    monkeypatch.setattr(api, "load_daily_bars", lambda instrument, root: result)

    api._scan_worker("empty-window-job", {"timeframes": ["1d"], "date_from": "2027-01-01"}, executor_factory=ThreadPoolExecutor)

    row = api._jobs["empty-window-job"]["results"][0]
    assert row["action"] == "INSUFFICIENT_DATA"
    assert row["reason_codes"] == ["no_market_data_in_selected_date_range"]
    assert row.get("latest_date") is None


def test_scan_pattern_display_prefilter_does_not_narrow_scan_or_decision_inputs(monkeypatch):
    instrument = InstrumentFile("000001", "stock", "one.csv")
    w_bottom = Pattern(pattern_id="w", code="000001", kind="stock", timeframe="1d",
                       pattern_type="w_bottom", direction="bullish", state="confirmed",
                       formed_at="2026-10-01", confirmed_at=2, confirmation_date="2026-10-15",
                       evidence=[{"code":"main_structure", "value":{"role":"main"}},
                                 {"code":"main_selection", "value":{"selected":True}}])
    m_top = Pattern(pattern_id="m", code="000001", kind="stock", timeframe="1d",
                    pattern_type="m_top", direction="bearish", state="confirmed",
                    formed_at="2026-10-01", confirmed_at=2, confirmation_date="2026-10-15")
    monkeypatch.setattr(api, "discover_instruments", lambda root: [instrument])
    monkeypatch.setattr(api, "load_daily_bars", lambda item, root: MarketDataResult(item, bars=make_bars()))
    monkeypatch.setattr(api, "aggregate_weekly", lambda result, **kwargs: MarketDataResult(result.instrument, quality_status="insufficient"))
    monkeypatch.setattr(api, "recognize_daily_history", lambda *args, **kwargs: {
        "patterns": [w_bottom, m_top], "signals": [], "performance": {}})
    monkeypatch.setattr(api, "recognize_weekly_history", lambda *args, **kwargs: {
        "patterns": [], "signals": [], "performance": {}})
    monkeypatch.setattr(api, "detect_patterns", lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("scan must not call the legacy recognizer")))
    monkeypatch.setattr(api, "current_pattern_snapshot", lambda patterns: patterns)
    decision_inputs = []
    def synthesize(code, kind, patterns_by_tf, *args, **kwargs):
        decision_inputs.append(patterns_by_tf)
        return {"code":code,"kind":kind,"action":"WAIT","rank":{"action_priority":1,
                "confirmed_timeframes":0,"reward_risk":0,"risk_pct":1,"confirmation_ordinal":0,
                "tie_break":{"kind":kind,"code":code}}}
    monkeypatch.setattr(api, "synthesize_decision", synthesize)

    api._scan_worker("shape-job", {"timeframes": ["1d"]}, executor_factory=ThreadPoolExecutor)

    assert {pattern["pattern_type"] for pattern in api._jobs["shape-job"]["results"][0]["patterns"]} == {"w_bottom"}
    assert {pattern.pattern_type for pattern in decision_inputs[0]["1d"]} == {"w_bottom"}
    assert "pattern_migration" not in api._jobs["shape-job"]["results"][0]


def test_backtest_job_ui_respects_saved_historical_target_metadata():
    from pathlib import Path
    page = (Path(__file__).parents[1] / "frontend" / "src" / "pages" / "DailyBacktestPage.tsx").read_text(encoding="utf-8")
    assert "savedTargetFraction = trading.target_fraction ?? params.target_pct" in page
    assert "固定止盈 ${Number(savedTargetFraction) * 100}%" in page
    assert "targetMethod === 'signal_pattern_first_measured_target'" in page
    assert "信号形态首个有效等幅目标" in page
    assert "（旗形等收盘突破前高）" in page
    assert "止盈规则 未记录" in page and "止损规则 未记录" in page
    assert "Number(trading.stop_fraction ?? 0.08)" not in page


def test_workbench_html_contains_one_click_scan_and_detail_navigation():
    from pathlib import Path
    root = Path(__file__).parents[1] / "frontend" / "src"
    scan = (root / "pages" / "ScanPage.tsx").read_text(encoding="utf-8")
    row_card = (root / "components" / "ScanResultRowCard.tsx").read_text(encoding="utf-8")

    assert "开始扫描" in scan
    assert "ShapeThumbnail" in row_card
    assert "openDetail" in row_card
    assert "getAnalysis" in (root / "pages" / "DetailPage.tsx").read_text(encoding="utf-8")


def test_pattern_card_distinguishes_engine_and_source_rule_versions():
    from pathlib import Path
    detail = (Path(__file__).parents[1] / "frontend" / "src" / "pages" / "DetailPage.tsx").read_text(encoding="utf-8")

    assert "引擎 {pattern.rule_version || '—'}" in detail
    assert "规则集 {pattern.source_rule_version || '—'}" in detail


def test_pattern_card_distinguishes_pivot_confirmation_from_price_breakout():
    from pathlib import Path
    detail = (Path(__file__).parents[1] / "frontend" / "src" / "pages" / "DetailPage.tsx").read_text(encoding="utf-8")

    assert "const confirmationLabel = pattern.confirmation_date ? '价格确认' : '结构点确认'" in detail
    assert "{confirmationLabel} {confirmed}" in detail


def test_detail_chart_returns_full_history_and_preview_weekly_bars(monkeypatch):
    from pathlib import Path

    daily = make_bars()
    daily = pd.concat([daily] * 174, ignore_index=True)
    daily["date"] = pd.bdate_range("2025-01-01", periods=len(daily))
    daily_result = MarketDataResult(
        InstrumentFile("000001", "stock", "one.csv"),
        bars=daily,
        quality_status="usable_with_warnings",
    )
    weekly_preview = daily.tail(52).copy()
    weekly_result = MarketDataResult(
        daily_result.instrument,
        bars=pd.DataFrame(columns=daily.columns),
        provisional_bars=weekly_preview,
        quality_status="insufficient",
        warnings=["calendar missing"],
    )
    monkeypatch.setattr(api, "_market_data", lambda code, kind: daily_result)
    monkeypatch.setattr(api, "aggregate_weekly", lambda result, calendar=None: weekly_result)
    monkeypatch.setattr(api, "detect_patterns", lambda *args, **kwargs: [])
    monkeypatch.setattr(api, "current_pattern_snapshot", lambda patterns: patterns)

    daily_payload = api.analysis("000001", timeframe="1d")
    weekly_payload = api.analysis("000001", timeframe="1w")

    assert len(daily_payload["_bars"]) == len(daily)
    assert daily_payload["_chart_offset"] == 0  # fewer than five calendar years
    assert weekly_payload["chart_is_preview"] is True
    assert len(weekly_payload["_bars"]) == len(weekly_preview)


def test_weekly_analysis_uses_full_weekly_prefix_in_shared_session(monkeypatch):
    daily = MarketDataResult(InstrumentFile("000001", "stock", "one.csv"), bars=make_bars())
    weekly = MarketDataResult(daily.instrument, bars=daily.bars.tail(1).copy(), quality_status="usable")
    seen = {}
    monkeypatch.setattr(api, "_market_data", lambda code, kind: daily)
    monkeypatch.setattr(api, "aggregate_weekly", lambda result, calendar=None: weekly)
    def recognize_weekly(frame, code, kind, **kwargs):
        seen["1w"] = frame.date.dt.strftime("%Y-%m-%d").tolist()
        return {"patterns": [], "signals": [], "performance": {}}
    def recognize_daily(frame, code, kind, **kwargs):
        seen["1d"] = frame.date.dt.strftime("%Y-%m-%d").tolist()
        return {"patterns": [], "signals": [], "performance": {}}
    monkeypatch.setattr(api, "recognize_daily_history", recognize_daily)
    monkeypatch.setattr(api, "recognize_weekly_history", recognize_weekly)
    monkeypatch.setattr(api, "current_pattern_snapshot", lambda patterns: patterns)
    monkeypatch.setattr(api, "synthesize_decision", lambda *args, **kwargs: {"action": "WAIT"})

    api.analysis("000001", timeframe="1w")

    expected = daily.bars.date.dt.strftime("%Y-%m-%d").tolist()
    assert seen["1d"] == expected
    assert seen["1w"] == weekly.bars.date.dt.strftime("%Y-%m-%d").tolist()


def test_detail_chart_exposes_range_controls_and_both_zoom_modes():
    from pathlib import Path
    root = Path(__file__).parents[1] / "frontend" / "src"
    detail = (root / "pages" / "DetailPage.tsx").read_text(encoding="utf-8")
    chart = (root / "lib" / "patternChart.ts").read_text(encoding="utf-8")

    assert "显示范围" in detail
    assert "type: 'inside'" in chart
    assert "type: 'slider'" in chart
    assert "resize" in detail
    assert "buildDetailChartOption" in detail
    assert "显示 ${chartModel.bars.length.toLocaleString()} / ${chartModel.allBars.length.toLocaleString()}" in detail
    assert "{ left: 120, right: 130, top: 66, height: '55%' }" in chart


def test_single_symbol_refresh_keeps_success_message_after_reanalysis():
    from pathlib import Path
    detail = (Path(__file__).parents[1] / "frontend" / "src" / "pages" / "DetailPage.tsx").read_text(encoding="utf-8")

    assert detail.index("await analysisQuery.refetch()") < detail.index("formatRefreshSummary(jobLike, true)")


def test_refresh_report_shows_provenance_dates_attempts_and_safe_failures():
    from pathlib import Path
    root = Path(__file__).parents[1] / "frontend" / "src"
    detail = (root / "pages" / "DetailPage.tsx").read_text(encoding="utf-8")
    report = (root / "lib" / "refreshReport.ts").read_text(encoding="utf-8")

    assert "formatRefreshSummary" in report
    assert "更新明细" in detail
    assert "data-resume-refresh" not in detail
    assert "重试失败标的" not in detail
    assert "/resume" not in detail
    assert "/api/v1/data/refresh/jobs" not in detail






def test_refresh_worker_reports_partial_successes_and_failure_counts(monkeypatch):
    instruments = [InstrumentFile("000001", "stock", "one.csv"),
                   InstrumentFile("510300", "etf", "two.csv")]
    monkeypatch.setattr(api, "discover_instruments", lambda root: instruments)
    def refresh(root, code, kind):
        if code == "510300":
            raise RuntimeError("provider throttled")
        return {"code": code, "kind": kind, "rows": 100}
    monkeypatch.setattr(api, "refresh_one", refresh)
    monkeypatch.setattr(api.time, "sleep", lambda duration: None)

    api._refresh_worker("refresh-fixture", {"scope": "all"})
    result = api._jobs["refresh-fixture"]

    assert result["status"] == "completed"
    assert result["total"] == 2
    assert result["success_count"] == 1
    assert result["failure_count"] == 1
    assert result["failures"][0]["error"] == "provider throttled"
















def test_refresh_endpoint_requires_single_symbol_or_explicit_all_scope(monkeypatch, tmp_path):
    captured = {}
    from pathlib import Path
    root = tmp_path
    path = root / "data" / "stocks" / "000001.csv"
    path.parent.mkdir(parents=True)
    path.write_text("date,open,high,low,close,volume\n2026-01-01,1,1,1,1,1\n", encoding="utf-8")
    monkeypatch.setattr(api, "ROOT", root)
    class FakeThread:
        def __init__(self, target, args, daemon):
            captured.update(target=target, args=args, daemon=daemon)
        def start(self):
            captured["started"] = True
    monkeypatch.setattr(api.threading, "Thread", FakeThread)

    result = api.start_data_refresh({"code": "000001", "kind": "stock"})

    assert result["status"] == "queued"
    assert result["scope"] == "single"
    assert captured["started"] is True
    payload = captured["args"][1]
    assert payload["job_type"] == "data_refresh"
    assert payload["scope"] == "single"
    assert payload["inventory"][0]["code"] == "000001"
    assert payload["inventory"][0]["kind"] == "stock"


def test_refresh_endpoint_rejects_symbol_missing_from_local_inventory(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(api, "ROOT", tmp_path)
    class FakeThread:
        def __init__(self, target, args, daemon):
            captured["created"] = True
        def start(self):
            captured["started"] = True
    monkeypatch.setattr(api.threading, "Thread", FakeThread)

    with pytest.raises(HTTPException) as error:
        api.start_data_refresh({"code": "000001", "kind": "stock"})

    assert error.value.status_code == 404
    assert not captured


def test_scan_history_routes_filter_persisted_results_without_rescanning(monkeypatch, tmp_path):
    from caisen.store import create_scan_run, save_scan_result, update_scan_run
    monkeypatch.setenv("CAISEN_DB", str(tmp_path / "history.sqlite3"))
    create_scan_run("history-1", {"kinds": ["stock"], "date_to": "2026-10-15"}, total=1,
                    rule_version="rules-v1", app_version="app-v1")
    save_scan_result("history-1", 0, {
        "code": "000001", "kind": "stock", "name": "样本公司", "category": "银行",
        "action": "WAIT", "patterns": [{"pattern_type": "w_bottom", "timeframe": "1d"}],
        "latest_date": "2026-10-15",
    })
    update_scan_run("history-1", status="completed", progress=1, scanned=1)

    history = api.list_scans(page=1)
    result = api.scan_results("history-1", q="样本", kind="stock", category="银行", action="WAIT",
                              pattern_types="w_bottom", timeframes="1d", page=1, sort="code")

    assert history["items"][0]["run_id"] == "history-1"
    assert history["items"][0]["params"]["date_to"] == "2026-10-15"
    assert result["total"] == 1
    assert result["items"][0]["code"] == "000001"


def test_history_ui_separates_new_scan_and_reads_saved_results_with_kind_and_rank_defaults():
    from pathlib import Path
    root = Path(__file__).parents[1] / "frontend" / "src"
    scan = (root / "pages" / "ScanPage.tsx").read_text(encoding="utf-8")
    caisen_api = (root / "api" / "caisenApi.ts").read_text(encoding="utf-8")
    http = (root / "api" / "httpClient.ts").read_text(encoding="utf-8")
    assert "历史结果" in scan and "新建扫描" in scan
    assert "getScanResults" in scan and "getHealth" in scan
    assert "/api/v1/scans/${encodeURIComponent(scanId)}/results?${query}" in caisen_api
    assert "列表显示任务当时保存的结果；打开详情会加载最新行情" in scan
    assert "JSON.parse(body)" in http and "response.status" in http


def test_fixed_backtest_post_is_retired(monkeypatch, tmp_path):
    with pytest.raises(HTTPException) as error:
        api.start_fixed_backtest({})
    assert error.value.status_code == 410


def test_fixed_backtest_page_is_removed_but_old_report_routes_remain():
    from pathlib import Path
    root = Path(__file__).parents[1] / "frontend" / "src"
    app_tsx = (root / "App.tsx").read_text(encoding="utf-8")
    caisen_api = (root / "api" / "caisenApi.ts").read_text(encoding="utf-8")
    bt_page = (root / "pages" / "DailyBacktestPage.tsx").read_text(encoding="utf-8")
    assert "fixed-simulation" not in app_tsx
    assert 'path="/daily-backtest"' in app_tsx
    assert "运行日线回测" in bt_page
    assert "/api/v1/fixed-backtests/" not in bt_page
    assert "/api/v1/backtests" in caisen_api


def test_fixed_backtest_recovery_marks_active_task_interrupted_and_keeps_checkpoint(monkeypatch, tmp_path):
    import json
    from caisen.store import connect
    monkeypatch.setenv("CAISEN_DB", str(tmp_path / "recovery.sqlite3"))
    output_dir = tmp_path / "fixed-output"
    report_dir = output_dir / "fixed-backtest-20261029T000000Z-ab12cd"
    report_dir.mkdir(parents=True)
    (report_dir / "fixed-backtest-report.html").write_text('<script src="fixed-backtest-report.js"></script>', encoding="utf-8")
    job = {"job_id": "running-fixed", "job_type": "fixed_backtest", "status": "running",
           "progress": .5, "params": {"date_from": "2026-10-01"}, "output_dir": str(output_dir)}
    with connect() as db:
        db.execute("INSERT INTO jobs(job_id,status,payload) VALUES(?,?,?)",
                   (job["job_id"], "running", json.dumps(job)))

    api._fixed_backtest_jobs.pop("running-fixed", None)
    api._recover_fixed_backtests()

    recovered = api.get_fixed_backtest_job("running-fixed")
    report = api.fixed_backtest_report("running-fixed")
    assert recovered["status"] == "interrupted"
    assert recovered["params"]["date_from"] == "2026-10-01"
    assert b"/static/fixed-backtest-report.js" in report.body


def test_scan_worker_marks_all_instrument_failures_failed_and_keeps_history(monkeypatch, tmp_path):
    from caisen.store import create_scan_run, get_scan_run, query_scan_results
    monkeypatch.setenv("CAISEN_DB", str(tmp_path / "all-failed.sqlite3"))
    instruments = [InstrumentFile("000001", "stock", "bad.csv")]
    monkeypatch.setattr(api, "discover_instruments", lambda root: instruments)
    monkeypatch.setattr(api, "load_daily_bars", lambda instrument, root: (_ for _ in ()).throw(ValueError("bad csv")))
    create_scan_run("all-failed", {"kinds": ["stock"], "timeframes": ["1d"]}, total=1,
                    rule_version="rules-v1", app_version="app-v1")

    api._scan_worker("all-failed", {"kinds": ["stock"], "timeframes": ["1d"]}, executor_factory=ThreadPoolExecutor)

    run = get_scan_run("all-failed")
    rows, count = query_scan_results("all-failed")
    assert run["status"] == "failed"
    assert count == 1
    assert rows[0]["state"] == "data_error"


def test_main_bottom_detail_groups_selected_parent_children_and_volume_support():
    from pathlib import Path
    root = Path(__file__).parents[1] / "frontend" / "src"
    detail = (root / "pages" / "DetailPage.tsx").read_text(encoding="utf-8")
    chart = (root / "lib" / "patternChart.ts").read_text(encoding="utf-8")
    assert "已选主结构" in detail
    assert "已纳入主结构的子形态" in detail
    assert "量能仅作辅助" in detail
    assert "不作买入门槛" in detail
    assert "neckline_tests" in chart
    assert "neckline_breakout" in chart


def test_scan_worker_uses_at_most_ten_workers_and_persists_ranked_progress(monkeypatch, tmp_path):
    import threading
    from caisen.store import create_scan_run, get_scan_run, query_scan_results

    instruments = [InstrumentFile(f"{index:06d}", "stock", f"{index}.csv") for index in range(12)]
    active = 0
    maximum = 0
    lock = threading.Lock()
    first_batch = threading.Barrier(10)
    monkeypatch.setenv("CAISEN_DB", str(tmp_path / "concurrent.sqlite3"))
    monkeypatch.setattr(api, "discover_instruments", lambda root: instruments)

    def load(instrument, root):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        try:
            if int(instrument.code) < 10:
                first_batch.wait(timeout=3)
            if instrument.code == "000011":
                raise ValueError("unreadable")
            return MarketDataResult(instrument, bars=make_bars(), quality_status="usable_with_warnings")
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(api, "load_daily_bars", load)
    monkeypatch.setattr(api, "aggregate_weekly", lambda result, **kwargs: MarketDataResult(result.instrument, quality_status="insufficient"))
    monkeypatch.setattr(api, "detect_patterns", lambda *args, **kwargs: [])
    monkeypatch.setattr(api, "current_pattern_snapshot", lambda patterns: patterns)
    monkeypatch.setattr(api, "synthesize_decision", lambda code, kind, *args, **kwargs: {
        "code": code, "kind": kind, "action": "CONSIDER_BUY" if code == "000009" else "WAIT",
        "patterns": [], "rank": {"action_priority": 0 if code == "000009" else 1,
                                   "confirmed_timeframes": 0, "reward_risk": 0, "risk_pct": 1,
                                   "confirmation_ordinal": 0, "tie_break": {"kind": kind, "code": code}},
    })
    original_update = api.update_scan_run
    progress_updates = []
    def record_progress(run_id, **fields):
        if "scanned" in fields:
            progress_updates.append(fields["scanned"])
        return original_update(run_id, **fields)
    monkeypatch.setattr(api, "update_scan_run", record_progress)
    create_scan_run("concurrent-scan", {"kinds": ["stock"], "timeframes": ["1d"]}, total=len(instruments))

    api._scan_worker("concurrent-scan", {"kinds": ["stock"], "timeframes": ["1d"]}, executor_factory=ThreadPoolExecutor)

    result = api._jobs["concurrent-scan"]
    saved, total = query_scan_results("concurrent-scan", limit=20)
    run = get_scan_run("concurrent-scan")
    assert maximum == 10
    assert result["status"] == "partial_failed"
    assert result["scanned"] == result["total"] == 12
    assert progress_updates == [*range(1, 13), 12]
    assert "results" not in result
    assert result["result_count"] == 12
    assert saved[0]["code"] == "000009"
    assert saved[-1]["state"] == "data_error"
    assert total == 12
    assert len(saved) == result["result_count"]
    assert run["status"] == "partial_failed"
    assert run["scanned"] == 12 and run["progress"] == 1
