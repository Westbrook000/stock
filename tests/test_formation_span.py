"""Canonical Formation Span fields exposed by the analysis API."""

from __future__ import annotations

import pandas as pd

from caisen import api
from caisen.market_data import InstrumentFile, MarketDataResult
from caisen.schemas import Pattern


def _bars() -> pd.DataFrame:
    dates = pd.bdate_range("2026-01-05", periods=12)
    frame = pd.DataFrame(
        {
            "date": dates,
            "open": [10.0] * 12,
            "high": [10.4] * 12,
            "low": [9.8] * 12,
            "close": [10.2] * 12,
            "volume": [1000.0] * 12,
        }
    )
    frame.attrs["quality"] = {
        "volume_unit_verified": True,
        "corporate_actions_verified": True,
        "trading_rules_verified": True,
        "tick_size": 0.01,
        "lot_size": 100,
    }
    frame.attrs["provenance"] = {"data_version": "fixture-v1"}
    return frame


def _pattern(pattern_id: str, pattern_type: str, formed_at: str, evidence: list[dict]) -> Pattern:
    return Pattern(
        pattern_id=pattern_id,
        code="000001",
        kind="stock",
        timeframe="1d",
        pattern_type=pattern_type,
        direction="bullish",
        state="forming",
        formed_at=formed_at,
        confirmed_at=None,
        evidence=evidence,
    )


def test_analysis_exposes_canonical_formation_span_for_four_active_patterns() -> None:
    daily = _bars()
    dates = daily["date"].dt.strftime("%Y-%m-%d").tolist()
    patterns = [
        _pattern(
            "flag-1",
            "bull_flag",
            dates[1],
            [
                {
                    "code": "flag_geometry",
                    "value": {
                        "pole_lo0_date": dates[1],
                        "pole_hi0_date": dates[3],
                        "known_at": dates[5],
                    },
                }
            ],
        ),
        _pattern(
            "spring-1",
            "support_spring",
            dates[0],
            [
                {
                    "code": "support_floor",
                    "value": {
                        "floor": 10.0,
                        "touch_count": 2,
                        "touches": [{"date": dates[0]}, {"date": dates[3]}],
                    },
                },
                {
                    "code": "spring_reclaim",
                    "value": {"breakdown_start_date": dates[4]},
                },
            ],
        ),
        _pattern(
            "pure-1",
            "pure_neckline_bottom",
            dates[2],
            [
                {
                    "code": "main_structure",
                    "value": {
                        "role": "main",
                        "first_trough_date": dates[2],
                        "frozen_at": dates[6],
                    },
                }
            ],
        ),
        _pattern(
            "triangle-1",
            "triangle_bottom",
            dates[1],
            [
                {
                    "code": "main_structure",
                    "value": {
                        "role": "main",
                        "first_trough_date": dates[1],
                        "frozen_at": dates[4],
                    },
                }
            ],
        ),
    ]
    instrument = InstrumentFile("000001", "stock", "000001.csv")
    daily_result = MarketDataResult(instrument, bars=daily, quality_status="usable")
    empty_weekly = pd.DataFrame(columns=daily.columns)
    weekly_result = MarketDataResult(instrument, bars=empty_weekly, quality_status="usable")
    runtime = api.ApiRuntimeContext(
        market_data=lambda code, kind: daily_result,
        aggregate_weekly=lambda result, calendar=None: weekly_result,
        recognize_daily_history=lambda *args, **kwargs: {"patterns": patterns, "signals": []},
        recognize_weekly_history=lambda *args, **kwargs: {"patterns": [], "signals": []},
        current_pattern_snapshot=lambda items: items,
        synthesize_decision=lambda *args, **kwargs: {
            "code": "000001",
            "kind": "stock",
            "action": "WAIT",
            "reason_codes": [],
            "patterns": [],
        },
    )

    with api.use_runtime(runtime):
        payload = api.analysis("000001", timeframe="1d")

    expected = {
        "bull_flag": (dates[1], dates[5], 5),
        "support_spring": (dates[0], dates[4], 5),
        "pure_neckline_bottom": (dates[2], dates[6], 5),
        "triangle_bottom": (dates[1], dates[4], 4),
    }
    for item in payload["patterns"]:
        start, end, bars = expected[item["pattern_type"]]
        assert item["formation_start"] == start
        assert item["formation_end"] == end
        assert item["formation_bars"] == bars
    decision_patterns = {item["pattern_type"]: item for item in payload["decision"]["patterns"]}
    assert set(decision_patterns) == set(expected)
    assert decision_patterns["bull_flag"]["formation_bars"] == 5
    assert decision_patterns["triangle_bottom"]["formation_start"] == dates[1]
