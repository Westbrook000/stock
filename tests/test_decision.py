import pandas as pd
import pytest

from caisen.decision import _label, rank_scan_results, synthesize_decision


def pattern(pattern_type="triangle_bottom", direction="bullish", state="confirmed", targets=None, **extra):
    result = {
        "pattern_id": "id-" + pattern_type,
        "code": "000001",
        "kind": "stock",
        "timeframe": "1d",
        "pattern_type": pattern_type,
        "direction": direction,
        "state": state,
        "formed_at": "2026-10-01",
        "confirmed_at": 3,
        "confirmation_date": "2026-10-10" if state == "confirmed" else None,
        "invalidation": 9.5,
        "targets": targets if targets is not None else [12.0],
        "evidence": [{"code": "targets", "value": {"available": True, "prices": [12.0]}}],
        "volume_verified": False,
        "execution_rules_verified": False,
    }
    result.update(extra)
    if pattern_type == "bull_flag" and "evidence" not in extra:
        result["evidence"].append({"code": "flag_breakout", "value": {
            "prior_high": 12.0, "impulse_size": 7.0}})
        result["key_points"] = {"pivot_1": 5.0, "pivot_2": 12.0, "pivot_5": 9.0}
    return result


def scan_bars(date="2026-10-10", close=10.0):
    return pd.DataFrame({"date": [date], "close": [close], "high": [close + .1], "low": [close - .1]})


def test_confirmed_bullish_plan_does_not_require_metadata_verification():
    result = synthesize_decision(
        "000001", "stock", {"1d": [pattern()], "1w": []},
        {"1d": 10.0}, {"1d": "usable_with_warnings", "1w": "insufficient"},
        bars_by_timeframe={"1d": scan_bars()},
    )

    assert result["action"] == "CONSIDER_BUY"
    assert result["selected_plan"]["pattern_id"] == "id-triangle_bottom"
    assert "volume_data_unverified" not in result["selected_plan"]["reason_codes"]
    assert result["data_quality"]["1w"] == "insufficient"
    assert result["selected_plan"]["data_warnings"] == []
    assert "probability" not in result


def test_only_first_confirmation_day_can_create_a_scan_buy_action():
    candidate = pattern()
    result = synthesize_decision(
        "000001", "stock", {"1d": [candidate], "1w": []},
        {"1d": 10.0}, {"1d": "usable", "1w": "insufficient"},
        bars_by_timeframe={"1d": [{"date": "2026-10-11"}]},
    )

    assert result["action"] == "WAIT"
    assert result["selected_plan"] is None
    assert result["candidate_plans"] == []


def test_complete_main_bottom_waiting_for_neckline_is_not_labeled_as_unformed():
    candidate = pattern(state="forming", evidence=[{"code": "main_structure", "value": {"role": "main"}}])

    assert _label(candidate) == "收敛三角形底部，已成型，等待颈线有效突破"


def test_expired_pattern_is_not_kept_as_an_active_decision_pattern():
    expired = pattern(state="expired", evidence=[{"code": "main_structure", "value": {
        "role": "main", "terminal_state": "expired"}}])

    result = synthesize_decision(
        "000001", "stock", {"1d": [expired], "1w": []},
        {"1d": 10.0}, {"1d": "usable", "1w": "insufficient"},
    )

    assert result["reason_codes"] == ["no_current_pattern"]


def test_only_migrated_bullish_bottom_shapes_can_create_buy_plans():
    allowed = ("triangle_bottom", "pure_neckline_bottom", "bull_flag", "triangle_top")
    excluded = ("spring", "bear_flag", "m_top", "false_breakout", "head_shoulders")

    for pattern_type in allowed:
        candidate = pattern(pattern_type, volume_verified=True, execution_rules_verified=True)
        result = synthesize_decision(
            "000001", "stock", {"1d": [candidate], "1w": []},
            {"1d": 10.0}, {"1d": "usable", "1w": "insufficient"},
            bars_by_timeframe={"1d": scan_bars()},
        )
        assert result["selected_plan"]["decision"] == "CONSIDER_BUY", pattern_type

    for pattern_type in excluded:
        candidate = pattern(pattern_type, direction="bullish", volume_verified=True,
                            execution_rules_verified=True)
        result = synthesize_decision(
            "000001", "stock", {"1d": [candidate], "1w": []},
            {"1d": 10.0}, {"1d": "usable", "1w": "insufficient"},
        )
        assert result["action"] == "WAIT", pattern_type
        assert result["candidate_plans"] == [], pattern_type
        assert all(item["pattern_type"] != pattern_type for item in result["patterns"])

    bearish_tri = pattern("triangle_top", direction="bearish", volume_verified=True,
                          execution_rules_verified=True)
    bear_res = synthesize_decision(
        "000001", "stock", {"1d": [bearish_tri], "1w": []},
        {"1d": 10.0}, {"1d": "usable", "1w": "insufficient"},
        bars_by_timeframe={"1d": scan_bars()},
    )
    assert bear_res["action"] == "SELL_IF_HELD"
    assert bear_res["candidate_plans"] == []


def test_one_qualified_timeframe_is_sufficient_for_buy_recommendation():
    daily = pattern(volume_verified=True, execution_rules_verified=True)
    weekly = pattern("triangle_bottom", volume_verified=False, execution_rules_verified=True,
                     timeframe="1w", state="forming", confirmation_date=None)
    result = synthesize_decision(
        "000001", "stock", {"1d": [daily], "1w": [weekly]},
        {"1d": 10.0, "1w": 10.0}, {"1d": "usable", "1w": "usable"},
        bars_by_timeframe={"1d": scan_bars(), "1w": scan_bars()},
    )
    assert result["action"] == "CONSIDER_BUY"
    assert result["selected_plan"]["timeframe"] == "1d"


def test_main_bottom_shapes_can_pass_without_volume_and_use_fixed_fill_risk():
    for pattern_type in ("triangle_bottom", "pure_neckline_bottom"):
        candidate = pattern(
            pattern_type, volume_verified=False, execution_rules_verified=True,
            evidence=[{"code":"main_structure", "value":{"role":"main","signal_eligible":True}},
                      {"code":"main_selection", "value":{"selected":True, "primary_pattern_id":"id-"+pattern_type}},
                      {"code":"volume_support", "value":{"status":"unknown"}},
                      {"code":"targets", "value":{"available":True,"prices":[12.0]}}],
        )
        result = synthesize_decision(
            "000001", "stock", {"1d": [candidate], "1w": []},
            {"1d": 10.0}, {"1d": "usable", "1w": "insufficient"},
            bars_by_timeframe={"1d": scan_bars()},
        )

        assert result["action"] == "CONSIDER_BUY", pattern_type
        assert result["selected_plan"]["pattern_id"] == candidate["pattern_id"]
        assert "volume_data_unverified" not in result["selected_plan"]["reason_codes"]
        assert result["selected_plan"]["planned_risk_pct"] == .08
        assert result["selected_plan"]["reward_risk"] == 2.5
        assert result["selected_plan"]["stop_basis"] == "actual_entry_fixed_fraction"
        assert result["selected_plan"]["data_warnings"] == []


def test_main_bottom_requires_explicit_structure_signal_eligibility():
    candidate = pattern(
        "triangle_bottom", volume_verified=False,
        evidence=[{"code":"main_structure", "value":{"role":"main","signal_eligible":False}},
                  {"code":"targets", "value":{"available":True,"prices":[12.0]}}],
    )
    result = synthesize_decision(
        "000001", "stock", {"1d": [candidate]},
        {"1d": 10.0}, {"1d": "usable"},
        bars_by_timeframe={"1d": scan_bars()},
    )

    assert result["action"] == "WAIT"
    assert "main_structure_not_signal_eligible" in result["candidate_plans"][0]["reason_codes"]


def test_same_day_main_structures_and_former_nested_children_compete_independently():
    main = pattern(
        "pure_neckline_bottom", pattern_id="main", volume_verified=False,
        evidence=[{"code":"main_structure", "value":{"role":"main","signal_eligible":True}},
                  {"code":"main_selection", "value":{"selected":True,"primary_pattern_id":"main"}},
                  {"code":"targets", "value":{"available":True,"prices":[12.0]}}],
    )
    second_main = pattern(
        "triangle_bottom", pattern_id="second-main", volume_verified=False,
        evidence=[{"code":"main_structure", "value":{"role":"main","signal_eligible":True}},
                  {"code":"main_selection", "value":{"selected":False,"primary_pattern_id":"main"}},
                  {"code":"targets", "value":{"available":True,"prices":[13.0]}}],
    )
    child = pattern("bull_flag", pattern_id="child",
                    volume_verified=False, execution_rules_verified=True,
                    evidence=[{"code":"execution_suppression",
                               "value":{"suppressed":True,"reason":"nested_in_main_bottom","parent_id":"main"}},
                              {"code":"targets", "value":{"available":True,"prices":[12.5]}}])
    result = synthesize_decision(
        "000001", "stock", {"1d": [main, second_main, child]},
        {"1d": 10.0}, {"1d": "usable"},
        bars_by_timeframe={"1d": scan_bars()},
    )

    assert result["action"] == "CONSIDER_BUY"
    assert [plan["pattern_id"] for plan in result["candidate_plans"]] == [
        "main", "second-main", "child",
    ]
    assert result["selected_plan"]["pattern_id"] == "second-main"
    assert all("nested_in_main_bottom" not in plan["reason_codes"]
               for plan in result["candidate_plans"])
    assert all("main_structure_not_selected_primary" not in plan["reason_codes"]
               for plan in result["candidate_plans"])


def test_target_reached_shape_is_visible_but_not_actionable():
    result = synthesize_decision(
        "000001", "stock", {"1d": [pattern(state="target_reached")], "1w": []},
        {"1d": 10.0}, {"1d": "usable", "1w": "insufficient"},
    )
    assert result["action"] == "WAIT"
    assert result["selected_plan"] is None
    assert result["patterns"][0]["display_label"].endswith("目标已达")


def test_invalidated_bullish_shape_remains_visible_but_does_not_keep_hold_signal():
    result = synthesize_decision(
        "000001", "stock", {"1d": [pattern(state="invalidated")]},
        {"1d": 10.0}, {"1d": "usable"}, has_position=True,
    )

    assert result["action"] == "WAIT"
    assert result["reason_codes"] == ["no_current_pattern"]
    assert result["patterns"][0]["display_label"].endswith("已失效")


def test_competing_topology_waits_without_a_buy_plan():
    candidate = pattern(flags=["ambiguous_structure"])
    result = synthesize_decision(
        "000001", "stock", {"1d": [candidate], "1w": []},
        {"1d": 10.0}, {"1d": "usable", "1w": "insufficient"},
    )

    assert result["action"] == "WAIT"
    assert result["selected_plan"] is None
    assert "ambiguous_structure" in result["reason_codes"]
    assert "多个候选形态共用结构点，暂不生成买卖计划" in result["explanation"]
    assert result["patterns"][0]["display_label"].endswith("结构存在歧义")


def test_forming_pattern_waits_and_keeps_unconfirmed_label():
    result = synthesize_decision(
        "000001", "stock", {"1d": [pattern(state="forming")]},
        {"1d": 10.0}, {"1d": "usable"},
    )

    assert result["action"] == "WAIT"
    assert result["patterns"][0]["display_label"] == "收敛三角形底部，未确认"
    assert "pattern_waiting_for_breakout" in result["reason_codes"]
    assert result["candidate_plans"] == []


def test_each_buy_candidate_stays_visible_and_waits_before_its_confirmation_breakout():
    for pattern_type in ("triangle_bottom", "pure_neckline_bottom"):
        result = synthesize_decision(
            "000001", "stock", {"1d": [pattern(pattern_type, state="forming")]},
            {"1d": 10.0}, {"1d": "usable"},
        )

        assert result["action"] == "WAIT", pattern_type
        assert result["reason_codes"] == ["pattern_waiting_for_breakout"], pattern_type
        assert result["candidate_plans"] == [], pattern_type
        assert result["patterns"][0]["state"] == "forming", pattern_type
        assert "未确认" in result["patterns"][0]["display_label"], pattern_type


def test_bull_flag_plan_ignores_locked_measured_target_and_uses_fixed_actual_fill():
    from caisen.plans import build_trade_plan
    locked_flag = pattern(
        "bull_flag", volume_verified=False, execution_rules_verified=True,
        evidence=[{"code": "measured_target_locked", "value": True}],
    )
    plan = build_trade_plan(locked_flag, 10.0, bars=scan_bars())

    assert plan["decision"] == "WAIT"
    assert round(plan["stop"], 2) == 9.2
    assert plan["targets"] == []
    assert plan["measured_target_status"] == "missing"
    assert plan["stop_basis"] == "actual_entry_fixed_fraction"
    assert plan["data_warnings"] == []


def test_unsupported_bearish_pattern_does_not_enter_new_path_conflict_logic():
    result = synthesize_decision(
        "000001", "stock",
        {"1d": [pattern(direction="bullish")], "1w": [pattern("head_shoulders", "bearish")]},
        {"1d": 10.0, "1w": 10.0}, {"1d": "usable", "1w": "usable"},
        bars_by_timeframe={"1d": scan_bars(), "1w": scan_bars()},
    )

    assert result["action"] == "CONSIDER_BUY"
    assert result["timeframe_conflict"] is False
    assert "timeframe_direction_conflict" not in result["reason_codes"]
    assert {item["pattern_type"] for item in result["patterns"]} == {"triangle_bottom"}


def test_unsupported_bearish_signal_does_not_trigger_sell_warning():
    result = synthesize_decision(
        "000001", "stock", {"1d": [pattern("m_top", "bearish")]},
        {"1d": 10.0}, {"1d": "usable"},
        bars_by_timeframe={"1d": scan_bars()},
    )
    assert result["action"] == "WAIT"
    assert result["reason_codes"] == ["no_current_pattern"]
    assert result["order_submitted"] is False


def test_ambiguous_bearish_topology_does_not_trigger_sell_warning():
    result = synthesize_decision(
        "000001", "stock",
        {"1d": [pattern("head_shoulders", "bearish", flags=["ambiguous_structure"])]},
        {"1d": 10.0}, {"1d": "usable"},
    )
    assert result["action"] == "WAIT"
    assert result["selected_plan"] is None
    assert result["reason_codes"] == ["no_current_pattern"]


def test_bullish_structure_with_existing_position_can_be_hold():
    result = synthesize_decision(
        "000001", "stock", {"1d": [pattern(state="forming")]},
        {"1d": 10.0}, {"1d": "usable"}, has_position=True,
    )
    assert result["action"] == "HOLD"


def test_fixed_8_20_execution_ignores_legacy_structural_risk_and_shape_target():
    candidate = pattern(invalidation=9.0, targets=[10.9],
                        evidence=[{"code":"targets", "value":{"available":True,"prices":[10.9]}}])
    result = synthesize_decision(
        "000001", "stock", {"1d": [candidate]},
        {"1d": 10.0}, {"1d": "usable"},
        bars_by_timeframe={"1d": scan_bars()},
    )
    plan = result["selected_plan"]
    assert result["action"] == "CONSIDER_BUY"
    assert round(plan["stop"], 2) == 9.2
    assert plan["targets"] == [10.9]
    assert plan["shape_targets"] == [10.9]
    assert plan["planned_risk_pct"] == .08
    assert plan["reward_risk"] == pytest.approx(1.125)
    assert plan["highest_allowed_entry"] is None


def test_missing_weekly_data_never_counts_as_a_confirmed_timeframe():
    result = synthesize_decision(
        "000001", "stock", {"1d": [pattern(volume_verified=True)], "1w": []},
        {"1d": 10.0}, {"1d": "usable_with_warnings", "1w": "insufficient"},
        bars_by_timeframe={"1d": scan_bars()},
    )
    assert result["action"] == "CONSIDER_BUY"
    assert result["rank"]["confirmed_timeframes"] == 1


def test_missing_bars_is_insufficient_and_empty_shape_is_wait():
    missing = synthesize_decision("000001", "stock", {}, {}, {})
    empty = synthesize_decision("000001", "stock", {"1d": []}, {"1d": 10}, {"1d": "usable"})
    assert missing["action"] == "INSUFFICIENT_DATA"
    assert empty["action"] == "WAIT"


def test_buy_scan_sort_is_rule_based_and_stable():
    records = [
        {"code": "000003", "kind": "stock", "action": "WAIT", "rank": {"confirmed_timeframes": 0}},
        {"code": "000002", "kind": "stock", "action": "CONSIDER_BUY", "rank": {"confirmed_timeframes": 1, "reward_risk": 2.1, "risk_pct": .05, "confirmation_ordinal": 739900}},
        {"code": "000001", "kind": "stock", "action": "CONSIDER_BUY", "rank": {"confirmed_timeframes": 2, "reward_risk": 2.0, "risk_pct": .05, "confirmation_ordinal": 739800}},
    ]

    assert [item["code"] for item in rank_scan_results(records)] == ["000001", "000002", "000003"]


def test_decision_only_selects_pattern_ids_from_emitted_first_confirmation_signals():
    selected = pattern(pattern_id="emitted-primary", confirmation_date="2026-10-10",
                       evidence=[{"code": "targets", "value": {"available": True, "prices": [13.0]}}])
    sibling = pattern("pure_neckline_bottom", pattern_id="unemitted-sibling",
                      confirmation_date="2026-10-10",
                      evidence=[{"code": "targets", "value": {"available": True, "prices": [14.0]}}])
    bars = pd.DataFrame({"date": ["2026-10-10"], "close": [10.0], "high": [10.1], "low": [9.9]})
    result = synthesize_decision(
        "000001", "stock", {"1d": [selected, sibling], "1w": []},
        {"1d": 10.0}, {"1d": "usable"}, bars_by_timeframe={"1d": bars},
        allowed_pattern_ids_by_timeframe={"1d": {"emitted-primary"}},
    )
    assert result["action"] == "CONSIDER_BUY"
    assert result["selected_plan"]["pattern_id"] == "emitted-primary"


def test_missing_primary_target_waits_instead_of_using_valid_secondary_flag_target():
    primary = pattern("triangle_bottom", pattern_id="emitted-main",
                      evidence=[
                          {"code": "main_structure", "value": {"role": "main", "signal_eligible": True}},
                          {"code": "main_selection", "value": {"selected": True,
                                                                      "primary_pattern_id": "emitted-main"}},
                      ])
    secondary = pattern("bull_flag", pattern_id="secondary-flag",
                        evidence=[{"code": "flag_breakout", "value": {
                            "prior_high": 12.0, "impulse_size": 7.0}}])
    secondary["key_points"] = {"pivot_1": 5.0, "pivot_2": 12.0, "pivot_5": 9.0}
    bars = scan_bars()
    result = synthesize_decision(
        "000001", "stock", {"1d": [primary, secondary], "1w": []},
        {"1d": 10.0}, {"1d": "usable"}, bars_by_timeframe={"1d": bars},
        allowed_pattern_ids_by_timeframe={"1d": {"emitted-main"}},
    )
    assert result["action"] == "WAIT"
    assert result["selected_plan"] is None
    assert [plan["pattern_id"] for plan in result["candidate_plans"]] == ["emitted-main"]
    assert "missing_measured_target" in result["candidate_plans"][0]["reason_codes"]


def test_main_bottom_keeps_neckline_as_structure_reference_but_stop_uses_actual_fill():
    candidate = pattern(
        "triangle_bottom", pattern_id="main-stop", invalidation=8.0, targets=[16.0],
        evidence=[
            {"code":"main_structure","value":{"role":"main","signal_eligible":True,
             "neckline_at_observed":13.0,"plan_stop_level":12.98,"support_lower":8.0,
             "support_upper":8.5,"first_trough_date":"2024-01-01"}},
            {"code":"main_selection","value":{"selected":True,"primary_pattern_id":"main-stop"}},
                {"code":"neckline_breakout","value":{"frozen_neckline":13.0}},
            {"code":"targets","value":{"available":True,"prices":[16.68]}},
        ],
    )
    result = synthesize_decision(
        "000001", "stock", {"1d":[candidate]},
        {"1d":13.9}, {"1d":"usable"},
        bars_by_timeframe={"1d":scan_bars(close=13.9)},
    )

    plan = result["selected_plan"]
    assert plan["decision"] == "CONSIDER_BUY"
    assert plan["structure_level"] == 13.0
    assert round(plan["stop"], 3) == 12.788
    assert plan["targets"] == [16.68]
    assert plan["stop_basis"] == "actual_entry_fixed_fraction"
    assert plan["main_bottom_reference"]["support_lower"] == 8.0
    assert plan["planned_risk_pct"] == .08
    assert plan["reward_risk"] == pytest.approx(2.5)


def test_watch_candidates_respect_coordinate_offset_only_for_v8_global_scales():
    # Global line: slope=-0.1, at global_index=110 (local index=10, offset=100) => level=10.2
    global_line = {"slope": -0.1, "intercept": 21.2}
    bars = scan_bars(date="2026-10-10", close=10.0)
    bars.attrs["chart_offset"] = 100

    v8_flag = pattern(
        "bull_flag",
        state="forming",
        confirmation_date=None,
        key_points={"pivot_scale": "flag_v2"},
        neckline=global_line,
        evidence=[{"code": "flag_lifecycle", "value": {"known_at": "2026-10-05"}}],
    )
    res_flag = synthesize_decision(
        "000001", "stock", {"1d": [v8_flag]},
        {"1d": 10.0}, {"1d": "usable"},
        bars_by_timeframe={"1d": bars},
        watch_by_timeframe={"1d": {"date": "2026-10-10", "index": 10, "coordinate_offset": 100, "previous_atr": 0.5}},
    )
    assert res_flag["action"] == "WATCH"
    assert res_flag["watch"][0]["boundary"] == pytest.approx(10.2)

    # Fallback to bars.attrs["chart_offset"] when watch_by_timeframe omits coordinate_offset
    v8_tri = pattern(
        "triangle_top",
        state="forming",
        confirmation_date=None,
        key_points={"pivot_scale": "triangle_top_v8"},
        neckline=global_line,
        evidence=[{"code": "triangle_geometry", "value": {"known_at": "2026-10-05"}}],
    )
    res_tri = synthesize_decision(
        "000001", "stock", {"1d": [v8_tri]},
        {"1d": 10.0}, {"1d": "usable"},
        bars_by_timeframe={"1d": bars},
        watch_by_timeframe={"1d": {"date": "2026-10-10", "index": 10, "previous_atr": 0.5}},
    )
    assert res_tri["action"] == "WATCH"
    assert res_tri["watch"][0]["boundary"] == pytest.approx(10.2)

    # V7 main_bottoms keep local window coordinates (level evaluated at local index=10, NOT 110)
    v7_line = {"slope": -0.1, "intercept": 11.2}  # at local index=10 => 10.2; at 110 => 0.2 (< close!)
    v7_w = pattern(
        "triangle_bottom",
        state="forming",
        confirmation_date=None,
        key_points={"pivot_scale": "2ATR"},
        neckline=v7_line,
        evidence=[
            {"code": "main_structure", "value": {"role": "main", "eligibility_reason": "awaiting_fresh_neckline_breakout"}},
            {"code": "neckline_selection", "value": {"line_frozen_at": "2026-10-05", "structure_known_at": "2026-10-05"}},
        ],
    )
    res_v7 = synthesize_decision(
        "000001", "stock", {"1d": [v7_w]},
        {"1d": 10.0}, {"1d": "usable"},
        bars_by_timeframe={"1d": bars},
        watch_by_timeframe={"1d": {"date": "2026-10-10", "index": 10, "coordinate_offset": 100, "previous_atr": 0.5}},
    )
    assert res_v7["action"] == "WATCH"
    assert res_v7["watch"][0]["boundary"] == pytest.approx(10.2)
