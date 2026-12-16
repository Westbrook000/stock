import pandas as pd

from caisen.backtest import calculate_metrics, simulate_fixed_trades


def _bars(rows):
    return pd.DataFrame(rows, columns=pd.Index(["date", "open", "high", "low", "close", "volume"]))


def _signal(patterns, signal_date, entry_date):
    return {
        "signal_date": signal_date,
        "entry_date": entry_date,
        "pattern_ids": [p["pattern_id"] for p in patterns],
        "pattern_types": [p["pattern_type"] for p in patterns],
        "pattern_tags": [
            {"pattern_id": p["pattern_id"], "pattern_type": p["pattern_type"]}
            for p in patterns
        ],
        "pattern": patterns[0],
        "patterns": patterns,
    }


def _pattern(pattern_id, pattern_type, target):
    return {
        "pattern_id": pattern_id,
        "pattern_type": pattern_type,
        "direction": "bullish",
        "confirmed_at": 0,
        "evidence": [{"code": "targets", "value": {"prices": [target], "available": True}}],
    }


def test_overlapping_signals_on_consecutive_days_trade_independently_with_fixed_notional():
    frame = _bars([
        ("2024-01-01", 10.0, 10.2, 9.8, 10.0, 1000),
        ("2024-01-02", 10.0, 10.6, 9.9, 10.5, 1000),
        ("2024-01-03", 10.5, 10.8, 10.3, 10.6, 1000),
        ("2024-01-04", 11.0, 12.1, 10.9, 11.8, 1000),
        ("2024-01-05", 12.0, 13.2, 11.9, 13.0, 1000),
    ])
    s1 = _signal([_pattern("p1", "pure_neckline_bottom", 12.0)], "2024-01-01", "2024-01-02")
    s2 = _signal([_pattern("p2", "triangle_top", 13.0)], "2024-01-02", "2024-01-03")

    result = simulate_fixed_trades(frame, [s1, s2])

    assert result["rejections"] == []
    assert len(result["trades"]) == 2
    t1, t2 = result["trades"]
    assert t1["pattern_ids"] == ["p1"]
    assert t1["entry_price"] == 10.0
    assert t1["shares"] == 10000
    assert t1["exit_reason"] == "take_profit"
    assert t1["exit_price"] == 12.0
    assert t1["pnl"] == 20000.0

    assert t2["pattern_ids"] == ["p2"]
    assert t2["entry_price"] == 10.5
    assert t2["shares"] == 9500
    assert t2["exit_reason"] == "take_profit"
    assert t2["exit_price"] == 13.0
    assert t2["pnl"] == 23750.0


def test_same_day_multiple_patterns_expand_to_independent_trades_with_own_targets():
    frame = _bars([
        ("2024-01-01", 10.0, 10.2, 9.8, 10.0, 1000),
        ("2024-01-02", 10.0, 10.5, 9.9, 10.2, 1000),
        ("2024-01-03", 10.3, 11.6, 10.1, 11.5, 1000),
        ("2024-01-04", 11.5, 12.6, 11.4, 12.5, 1000),
    ])
    p1 = _pattern("neck-1", "pure_neckline_bottom", 11.5)
    p2 = _pattern("neck-2", "pure_neckline_bottom", 12.5)
    p3 = {"pattern_id": "spring-1", "pattern_type": "support_spring", "direction": "bullish", "confirmed_at": 0}
    combined = _signal([p1, p2, p3], "2024-01-01", "2024-01-02")

    result = simulate_fixed_trades(frame, [combined])

    assert result["rejections"] == []
    assert len(result["trades"]) == 3
    by_pid = {t["pattern_ids"][0]: t for t in result["trades"]}
    assert by_pid["neck-1"]["target_price"] == 11.5
    assert by_pid["neck-1"]["exit_reason"] == "take_profit"
    assert by_pid["neck-1"]["exit_date"] == "2024-01-03"

    assert by_pid["neck-2"]["target_price"] == 12.5
    assert by_pid["neck-2"]["exit_reason"] == "take_profit"
    assert by_pid["neck-2"]["exit_date"] == "2024-01-04"

    assert by_pid["spring-1"]["target_price"] == 12.0
    assert by_pid["spring-1"]["exit_reason"] == "take_profit"
    assert by_pid["spring-1"]["exit_date"] == "2024-01-04"


def test_flag_reentry_history_allows_concurrent_other_shapes_and_poles_but_blocks_same_open_pole(monkeypatch):
    from caisen.pattern_engine import session as daily_incremental
    from caisen.backtest import simulate_flag_reentry_history
    from caisen.research_config import resolve_named_experiment

    frame = _bars([
        ("2024-01-01", 10.0, 10.2, 9.8, 10.0, 1000),
        ("2024-01-02", 10.0, 10.4, 9.9, 10.2, 1000),
        ("2024-01-03", 10.2, 10.6, 10.0, 10.4, 1000),
        ("2024-01-04", 10.5, 13.5, 10.4, 13.0, 1000),
    ])

    def flag_pat(pid, pole_id, rail_known_at):
        return {
            "pattern_id": pid,
            "pattern_type": "bull_flag",
            "direction": "bullish",
            "confirmed_at": 0,
            "key_points": {"pivot_1": 7.0, "pullback_low": 10.0},
            "evidence": [
                {"code": "flag_breakout", "value": {"target": 12.5, "prior_high": 11.0}},
                {"code": "flag_geometry", "value": {"version": "unified_v1"}},
                {"code": "flag_reentry", "value": {
                    "pole_id": pole_id,
                    "rail_known_at": rail_known_at,
                    "boundary_version_id": f"rail-{pid}",
                    "attempt_id": pid,
                }},
            ],
        }

    s_day0 = _signal([flag_pat("flag-a1", "pole-A", "2024-01-01")], "2024-01-01", "2024-01-02")
    s_day1 = _signal([
        _pattern("neck-1", "pure_neckline_bottom", 12.0),
        flag_pat("flag-b1", "pole-B", "2024-01-02"),
        flag_pat("flag-a2", "pole-A", "2024-01-02"),
    ], "2024-01-02", "2024-01-03")

    def fake_replay(*args, **kwargs):
        yield ("2024-01-01", [s_day0])
        yield ("2024-01-02", [s_day1])
        yield ("2024-01-03", [])
        yield ("2024-01-04", [])
        return {"signals": [s_day0, s_day1], "patterns": [], "performance": {}}

    monkeypatch.setattr(daily_incremental, "_daily_history_replay", fake_replay)
    config = resolve_named_experiment("unified_bull_flag_stop_reentry")
    result = simulate_flag_reentry_history(frame, "000001", "stock", recognition_config=config)

    traded_pids = sorted(t["pattern_ids"][0] for t in result["trades"])
    assert traded_pids == ["flag-a1", "flag-b1", "neck-1"]
    assert any(
        r["reason"] == "flag_reentry_prior_exit_not_stop" and r["pattern_ids"] == ["flag-a2"]
        for r in result["rejections"]
    )
    assert not any(r["reason"] == "position_already_open" for r in result["rejections"])


def test_pattern_quality_metrics_in_calculate_metrics_research_and_batch():
    from caisen.backtest import _group_metrics
    from caisen.fixed_batch import summarize_batch

    trades = [
        {
            "pattern_ids": ["p1"],
            "pattern_types": ["pure_neckline_bottom"],
            "pnl": 16000.0,
            "return_pct": 0.16,
            "exit_reason": "take_profit",
            "entry_date": "2024-01-02",
            "exit_date": "2024-01-05",
            "holding_days": 3,
            "holding_sessions": 2,
        },
        {
            "pattern_ids": ["p2"],
            "pattern_types": ["pure_neckline_bottom"],
            "pnl": -8000.0,
            "return_pct": -0.08,
            "exit_reason": "stop_loss",
            "entry_date": "2024-01-03",
            "exit_date": "2024-01-04",
            "holding_days": 1,
            "holding_sessions": 1,
        },
    ]

    metrics = calculate_metrics(trades, 100000.0, 108000.0, [])
    assert metrics["avg_return_pct"] == 0.04
    assert metrics["avg_r_multiple"] == 0.5
    assert metrics["take_profit_rate"] == 0.5
    assert metrics["stop_loss_rate"] == 0.5

    group = _group_metrics(trades)
    assert group["avg_return_pct"] == 0.04
    assert group["avg_r_multiple"] == 0.5
    assert group["take_profit_rate"] == 0.5
    assert group["stop_loss_rate"] == 0.5

    batch = summarize_batch([
        {
            "code": "000001",
            "kind": "stock",
            "timeframe": "1d",
            "starting_cash": 100000.0,
            "ending_equity": 108000.0,
            "signal_count": 2,
            "signals": [],
            "trades": trades,
            "daily_equity": [],
        }
    ])
    shape_group = next(g for g in batch["groups"] if g["dimension"] == "shape" and g["value"] == "pure_neckline_bottom")
    assert shape_group["avg_return_pct"] == 0.04
    assert shape_group["avg_r_multiple"] == 0.5
    assert shape_group["take_profit_rate"] == 0.5
    assert shape_group["stop_loss_rate"] == 0.5


def test_concurrent_trades_produce_normalized_non_flat_daily_equity_and_block_same_day_same_pole(monkeypatch):
    from caisen.pattern_engine import session as daily_incremental
    from caisen.backtest import simulate_flag_reentry_history
    from caisen.research_config import resolve_named_experiment

    frame = _bars([
        ("2024-01-01", 10.0, 10.2, 9.8, 10.0, 1000),
        ("2024-01-02", 10.0, 10.4, 9.5, 9.6, 1000),
        ("2024-01-03", 9.6, 12.5, 9.5, 12.2, 1000),
    ])

    def flag_pat(pid, pole_id):
        return {
            "pattern_id": pid,
            "pattern_type": "bull_flag",
            "direction": "bullish",
            "confirmed_at": 0,
            "key_points": {"pivot_1": 7.0, "pullback_low": 10.0},
            "evidence": [
                {"code": "flag_breakout", "value": {"target": 12.0, "prior_high": 11.0}},
                {"code": "flag_geometry", "value": {"version": "unified_v1"}},
                {"code": "flag_reentry", "value": {
                    "pole_id": pole_id,
                    "rail_known_at": "2024-01-01",
                    "boundary_version_id": f"rail-{pid}",
                    "attempt_id": pid,
                }},
            ],
        }

    s_day0 = _signal([flag_pat("a1", "pole-A"), flag_pat("a2", "pole-A"), flag_pat("b1", "pole-B")], "2024-01-01", "2024-01-02")

    def fake_replay(*args, **kwargs):
        yield ("2024-01-01", [s_day0])
        yield ("2024-01-02", [])
        yield ("2024-01-03", [])
        return {"signals": [s_day0], "patterns": [], "performance": {}}

    monkeypatch.setattr(daily_incremental, "_daily_history_replay", fake_replay)
    config = resolve_named_experiment("unified_bull_flag_stop_reentry")
    result = simulate_flag_reentry_history(frame, "000001", "stock", recognition_config=config)

    assert sorted(t["pattern_ids"][0] for t in result["trades"]) == ["a1", "b1"]
    assert any(
        r["reason"] == "flag_reentry_prior_exit_not_stop" and r["pattern_ids"] == ["a2"]
        for r in result["rejections"]
    )
    # Day 2 ("2024-01-02") has unrealized drawdown (close 9.6 < entry 10.0) and non-zero invested_value
    day2 = next(pt for pt in result["daily_equity"] if pt["date"] == "2024-01-02")
    assert day2["invested_value"] > 0
    assert day2["invested_value"] <= 100000.0
    assert day2["equity"] < 100000.0




