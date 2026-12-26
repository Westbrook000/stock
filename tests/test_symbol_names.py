import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from caisen import api
from caisen.api.services import scan as scan_service
from caisen.api.services.analysis import analyze_instrument_service
from caisen.api.services.scan import scan_results_service
from caisen.market_data.names import (
    fetch_symbol_names,
    load_symbol_names,
    lookup_symbol_name,
    symbol_names_path,
    update_symbol_names,
)
from caisen.store import create_scan_run, save_scan_result


def test_update_merges_names_and_preserves_previous_entries(tmp_path):
    first = update_symbol_names(
        tmp_path,
        provider=lambda: {
            "stock": {"000001": "平安银行", "600000": "浦发银行"},
            "etf": {"510300": "沪深300ETF"},
        },
    )
    assert first["stock_count"] == 2
    assert first["etf_count"] == 1

    update_symbol_names(
        tmp_path,
        provider=lambda: {"stock": {"000001": "平安银行A", "000002": "万科A"}, "etf": {}},
    )
    names = load_symbol_names(tmp_path)
    assert names["stock"] == {
        "000001": "平安银行A",
        "000002": "万科A",
        "600000": "浦发银行",
    }
    assert names["etf"] == {"510300": "沪深300ETF"}
    assert lookup_symbol_name(tmp_path, "stock", "000001") == "平安银行A"
    assert lookup_symbol_name(tmp_path, "etf", "510300") == "沪深300ETF"
    assert lookup_symbol_name(tmp_path, "stock", "999999") is None


def test_failed_update_keeps_previous_names(tmp_path):
    update_symbol_names(
        tmp_path,
        provider=lambda: {"stock": {"000001": "平安银行"}, "etf": {}},
    )
    before = symbol_names_path(tmp_path).read_text(encoding="utf-8")

    def failing_provider():
        raise RuntimeError("provider down")

    with pytest.raises(RuntimeError, match="provider down"):
        update_symbol_names(tmp_path, provider=failing_provider)
    assert symbol_names_path(tmp_path).read_text(encoding="utf-8") == before
    assert lookup_symbol_name(tmp_path, "stock", "000001") == "平安银行"


def test_corrupt_names_file_falls_back_to_code(tmp_path):
    path = symbol_names_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text("not-json", encoding="utf-8")
    assert load_symbol_names(tmp_path) == {"stock": {}, "etf": {}}
    assert lookup_symbol_name(tmp_path, "stock", "000001") is None


def test_fetch_symbol_names_parses_stock_and_etf_providers(monkeypatch):
    calls = []

    def stock_info_a_code_name():
        return pd.DataFrame(
            {
                "code": ["000001", "000002", "000003"],
                "name": ["平安银行", "万  科Ａ", "000003"],
            }
        )

    def fund_etf_spot_em():
        calls.append("spot")
        raise RuntimeError("eastmoney unavailable")

    def fund_etf_category_sina(symbol):
        calls.append(symbol)
        return pd.DataFrame({"代码": ["sz159998", "sh510300"], "名称": ["计算机ETF天弘", "沪深300ETF"]})

    fake_akshare = SimpleNamespace(
        stock_info_a_code_name=stock_info_a_code_name,
        fund_etf_spot_em=fund_etf_spot_em,
        fund_etf_category_sina=fund_etf_category_sina,
    )
    monkeypatch.setitem(sys.modules, "akshare", fake_akshare)

    names = fetch_symbol_names()

    assert calls == ["spot", "ETF基金"]
    assert names["stock"] == {"000001": "平安银行", "000002": "万科Ａ"}
    assert names["etf"] == {"159998": "计算机ETF天弘", "510300": "沪深300ETF"}


def test_scan_results_enrich_legacy_rows_with_resolved_names(tmp_path):
    update_symbol_names(
        tmp_path,
        provider=lambda: {"stock": {"000001": "平安银行"}, "etf": {}},
    )
    runtime = api.ApiRuntimeContext(root=str(tmp_path))
    with api.use_runtime(runtime):
        create_scan_run("scan-names", {}, total=1)
        save_scan_result(
            "scan-names",
            0,
            {
                "code": "000001",
                "kind": "stock",
                "name": "1",
                "action": "WAIT",
                "patterns": [],
            },
        )
        result = scan_results_service("scan-names")

    assert result["items"][0]["name"] == "平安银行"


def test_historical_scan_search_and_sort_use_synced_names(tmp_path):
    update_symbol_names(
        tmp_path,
        provider=lambda: {
            "stock": {"000001": "平安银行", "600000": "浦发银行"},
            "etf": {},
        },
    )
    runtime = api.ApiRuntimeContext(root=str(tmp_path))
    with api.use_runtime(runtime):
        create_scan_run("scan-legacy-search", {}, total=2)
        save_scan_result(
            "scan-legacy-search",
            0,
            {"code": "600000", "kind": "stock", "name": "600000", "action": "WAIT", "patterns": []},
        )
        save_scan_result(
            "scan-legacy-search",
            1,
            {"code": "000001", "kind": "stock", "name": "1", "action": "WAIT", "patterns": []},
        )
        changed = scan_service.sync_scan_result_names(str(tmp_path))
        found = scan_results_service("scan-legacy-search", q="平安银行")
        by_name = scan_results_service("scan-legacy-search", sort="name")

    assert changed == 2
    assert found["total"] == 1
    assert found["items"][0]["code"] == "000001"
    assert found["items"][0]["name"] == "平安银行"
    assert [item["code"] for item in by_name["items"]] == ["000001", "600000"]


def test_analysis_service_adds_resolved_symbol_name(tmp_path):
    update_symbol_names(
        tmp_path,
        provider=lambda: {"stock": {"000001": "平安银行"}, "etf": {"510300": "沪深300ETF"}},
    )
    runtime = api.ApiRuntimeContext(
        root=str(tmp_path),
        analyze_instrument=lambda **kwargs: {
            "code": kwargs["code"],
            "kind": kwargs["kind"],
            "timeframe": kwargs["timeframe"],
        },
    )
    with api.use_runtime(runtime):
        stock = analyze_instrument_service("000001", "stock", "1d")
        etf = analyze_instrument_service("510300", "etf", "1w")
        unknown = analyze_instrument_service("999999", "stock", "1d")

    assert stock["name"] == "平安银行"
    assert etf["name"] == "沪深300ETF"
    assert unknown["name"] is None


def test_analysis_service_replaces_placeholder_runtime_name(tmp_path):
    update_symbol_names(
        tmp_path,
        provider=lambda: {"stock": {"000001": "平安银行"}, "etf": {}},
    )
    runtime = api.ApiRuntimeContext(
        root=str(tmp_path),
        analyze_instrument=lambda **kwargs: {
            "code": kwargs["code"],
            "kind": kwargs["kind"],
            "name": "1",
            "timeframe": kwargs["timeframe"],
        },
    )
    with api.use_runtime(runtime):
        stock = analyze_instrument_service("000001", "stock", "1d")

    assert stock["name"] == "平安银行"


def test_update_symbol_names_reports_updated_kinds(tmp_path):
    result = update_symbol_names(
        tmp_path,
        provider=lambda: {"stock": {"000001": "平安银行"}},
    )

    assert result["updated_kinds"] == ["stock"]


def test_daily_refresh_updates_symbol_names_and_continues_on_failure(monkeypatch, capsys):
    from scripts import daily_refresh

    calls = []

    def update_names(root):
        calls.append(root)
        return {"updated_at": "2026-12-23T00:00:00+00:00", "updated_kinds": ["stock", "etf"]}

    monkeypatch.setattr(daily_refresh, "update_symbol_names", update_names)
    monkeypatch.setattr(daily_refresh, "sync_scan_result_names", lambda root: 0)

    assert daily_refresh.refresh_symbol_names() is True
    assert calls == [daily_refresh.REPO_ROOT]
    assert "名称表" in capsys.readouterr().out

    def failing_names(root):
        raise RuntimeError("name provider down")

    monkeypatch.setattr(daily_refresh, "update_symbol_names", failing_names)
    assert daily_refresh.refresh_symbol_names() is False
    assert "保留旧名称" in capsys.readouterr().out
