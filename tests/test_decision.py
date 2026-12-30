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


def watch_bars(rows):
    frame = pd.DataFrame(rows)
    frame.attrs["quality"] = {"tick_size": 0.01}
    return frame


def forming_main(pattern_id="pending", neckline=10.0, attempt=None):
    evidence = [
        {"code": "main_structure", "value": {
            "role": "main", "eligibility_reason": "awaiting_fresh_neckline_breakout"}},
        {"code": "neckline_selection", "value": {
            "line_frozen_at": "2026-10-01", "structure_known_at": "2026-10-01"}},
    ]
    if attempt is not None:
        evidence.append({"code": "neckline_breakout_attempt", "value": attempt})
    return pattern(
        "triangle_bottom", pattern_id=pattern_id, state="forming",
        neckline={"slope": 0.0, "intercept": neckline}, invalidation=8.0,
        targets=[], evidence=evidence,
    )


def confirmed_bottom(pattern_id="confirmed", neckline=10.0, targets=None,
                     extra_evidence=None, confirmation_date="2026-10-09"):
    resolved_targets = targets if targets is not None else [12.0]
    evidence = [
        {"code": "main_structure", "value": {
            "role": "main", "signal_eligible": True}},
        {"code": "neckline_breakout", "value": {
            "date": confirmation_date, "frozen_neckline": neckline,
            "required_close": neckline + 0.8}},
        {"code": "targets", "value": {
            "prices": list(resolved_targets), "available": bool(resolved_targets)}},
    ]
    evidence.extend(extra_evidence or [])
    return pattern(
        "pure_neckline_bottom", pattern_id=pattern_id, state="confirmed",
        neckline={"slope": 0.0, "intercept": neckline}, invalidation=8.0,
        targets=resolved_targets,
        confirmation_date=confirmation_date, evidence=evidence,
    )


def test_forming_pending_breakout_confirmation_creates_pending_watch_label():
    candidate = forming_main(attempt={
        "state": "waiting", "boundary_at_start": 10.0, "required_close": 10.8})
    bars = watch_bars([{
        "date": "2026-10-10", "open": 10.2, "high": 10.4, "low": 10.1, "close": 10.3}])
    result = synthesize_decision(
        "000001", "stock", {"1d": [candidate], "1w": []},
        {"1d": 10.3}, {"1d": "usable", "1w": "insufficient"},
        bars_by_timeframe={"1d": bars},
        watch_by_timeframe={"1d": {
            "date": "2026-10-10", "index": 0, "previous_atr": 1.0}},
    )

    assert result["action"] == "WATCH"
    assert result["reason_codes"] == ["pending_breakout_confirmation"]
    assert result["selected_plan"] is None
    assert result["candidate_plans"] == []
    assert len(result["watch"]) == 1
    item = result["watch"][0]
    assert item["pattern_id"] == "pending"
    assert item["boundary"] == pytest.approx(10.0)
    assert item["distance_atr"] == pytest.approx(0.3)
    assert item["labels"] == [{
        "label_kind": "pending_breakout_confirmation",
        "label": "站上颈线待确认",
        "level": pytest.approx(10.0),
        "distance_atr": pytest.approx(0.3),
        "required_close": pytest.approx(10.8),
    }]


def test_forming_below_boundary_watch_keeps_backward_compatible_reason_and_label():
    bars = watch_bars([{
        "date": "2026-10-10", "open": 9.95, "high": 9.98, "low": 9.85, "close": 9.9}])
    result = synthesize_decision(
        "000001", "stock", {"1d": [forming_main()], "1w": []},
        {"1d": 9.9}, {"1d": "usable", "1w": "insufficient"},
        bars_by_timeframe={"1d": bars},
        watch_by_timeframe={"1d": {
            "date": "2026-10-10", "index": 0, "previous_atr": 1.0}},
    )

    assert result["action"] == "WATCH"
    assert result["reason_codes"] == ["forming_near_frozen_boundary"]
    assert result["explanation"] == "形态已成型，收盘在冻结边界下方 2 ATR 内，尚未确认突破。"
    item = result["watch"][0]
    assert item["distance_atr"] == pytest.approx(0.1)
    assert [label["label_kind"] for label in item["labels"]] == ["below_boundary_proximity"]
    assert item["labels"][0]["label"] == "颈线下2ATR内接近"


def test_confirmed_pullback_emits_both_labels_and_counts_touch_to_confirmation_bar_low():
    candidate = confirmed_bottom()
    bars = watch_bars([
        {"date": "2026-10-09", "open": 10.0, "high": 10.2, "low": 9.7, "close": 10.1},
        {"date": "2026-10-10", "open": 10.0, "high": 10.05, "low": 9.95, "close": 10.02},
    ])
    result = synthesize_decision(
        "000001", "stock", {"1d": [candidate], "1w": []},
        {"1d": 10.02}, {"1d": "usable", "1w": "insufficient"},
        bars_by_timeframe={"1d": bars},
        watch_by_timeframe={"1d": {
            "date": "2026-10-10", "index": 1, "previous_atr": 1.0}},
    )

    assert result["action"] == "WATCH"
    assert result["selected_plan"] is None
    assert result["reason_codes"] == [
        "post_breakout_pullback_to_neckline",
        "post_breakout_pullback_to_breakout_low",
    ]
    assert result["explanation"] == (
        "突破后回调至颈线附近，观察回踩企稳；"
        "突破后回调至突破K线低点附近，观察回踩企稳。"
    )
    item = result["watch"][0]
    labels = item["labels"]
    assert [label["label_kind"] for label in labels] == [
        "pullback_to_neckline", "pullback_to_breakout_bar_low"]
    assert [label["label"] for label in labels] == [
        "回调至颈线附近", "回调至突破K线低点附近"]
    assert labels[0]["level"] == pytest.approx(10.0)
    assert labels[0]["tolerance"] == pytest.approx(0.5)
    assert labels[0]["pullback_level"] == "neckline"
    assert labels[1]["level"] == pytest.approx(9.7)
    assert labels[1]["tolerance"] == pytest.approx(0.5)
    assert labels[1]["pullback_level"] == "breakout_bar_low"
    assert labels[1]["confirmation_date"] == "2026-10-09"
    assert item["distance_atr"] == pytest.approx(0.02)


def test_confirmed_close_below_frozen_boundary_cancels_pullback_without_downgrade():
    bars = watch_bars([
        {"date": "2026-10-09", "open": 10.0, "high": 10.2, "low": 9.7, "close": 10.1},
        {"date": "2026-10-10", "open": 10.0, "high": 10.05, "low": 9.8, "close": 9.99},
    ])
    result = synthesize_decision(
        "000001", "stock", {"1d": [confirmed_bottom()], "1w": []},
        {"1d": 9.99}, {"1d": "usable", "1w": "insufficient"},
        bars_by_timeframe={"1d": bars},
        watch_by_timeframe={"1d": {
            "date": "2026-10-10", "index": 1, "previous_atr": 1.0}},
    )

    assert result["action"] == "WAIT"
    assert result["watch"] == []


def test_confirmed_pullback_is_suppressed_after_active_target_is_touched():
    candidate = confirmed_bottom(targets=[10.05])
    bars = watch_bars([
        {"date": "2026-10-09", "open": 10.0, "high": 10.2, "low": 9.7, "close": 10.1},
        {"date": "2026-10-10", "open": 10.0, "high": 10.06, "low": 9.95, "close": 10.02},
    ])
    result = synthesize_decision(
        "000001", "stock", {"1d": [candidate], "1w": []},
        {"1d": 10.02}, {"1d": "usable", "1w": "insufficient"},
        bars_by_timeframe={"1d": bars},
        watch_by_timeframe={"1d": {
            "date": "2026-10-10", "index": 1, "previous_atr": 1.0}},
    )

    assert result["action"] == "WAIT"
    assert result["watch"] == []


def test_support_spring_confirmed_pullback_has_no_target_invalidation():
    candidate = pattern(
        "support_spring", pattern_id="spring", state="confirmed",
        neckline={"slope": 0.0, "intercept": 10.0}, invalidation=9.5,
        targets=[], confirmation_date="2026-10-09",
        evidence=[
            {"code": "spring_reclaim", "value": {
                "breakdown_start_date": "2026-09-01",
                "reclaim_date": "2026-10-09",
                "reclaim_required_close": 10.8}},
            {"code": "targets", "value": {"prices": [], "available": False}},
        ],
    )
    bars = watch_bars([
        {"date": "2026-10-09", "open": 10.0, "high": 10.2, "low": 9.95, "close": 10.1},
        {"date": "2026-10-10", "open": 10.0, "high": 50.0, "low": 10.0, "close": 10.01},
    ])
    result = synthesize_decision(
        "000001", "stock", {"1d": [candidate], "1w": []},
        {"1d": 10.01}, {"1d": "usable", "1w": "insufficient"},
        bars_by_timeframe={"1d": bars},
        watch_by_timeframe={"1d": {
            "date": "2026-10-10", "index": 1, "previous_atr": 1.0}},
    )

    assert result["action"] == "WATCH"
    kinds = [label["label_kind"] for label in result["watch"][0]["labels"]]
    assert "pullback_to_neckline" in kinds
    assert "pullback_to_breakout_bar_low" in kinds


def test_watch_labels_prioritize_pending_breakout_over_proximity_per_adr0015():
    pending = forming_main("pending", neckline=10.0, attempt={
        "state": "waiting", "boundary_at_start": 10.0, "required_close": 10.8})
    below = forming_main("below", neckline=10.4)
    bars = watch_bars([{
        "date": "2026-10-10", "open": 10.25, "high": 10.35, "low": 10.2, "close": 10.3}])
    result = synthesize_decision(
        "000001", "stock", {"1d": [pending, below], "1w": []},
        {"1d": 10.3}, {"1d": "usable", "1w": "insufficient"},
        bars_by_timeframe={"1d": bars},
        watch_by_timeframe={"1d": {
            "date": "2026-10-10", "index": 0, "previous_atr": 1.0}},
    )

    assert result["action"] == "WATCH"
    assert [item["pattern_id"] for item in result["watch"]] == ["pending", "below"]
    assert [item["distance_atr"] for item in result["watch"]] == [
        pytest.approx(0.3), pytest.approx(0.1)]
    assert result["reason_codes"] == [
        "pending_breakout_confirmation", "forming_near_frozen_boundary"]
    assert result["explanation"] == (
        "收盘已站上冻结边界，等待达到冻结确认价；"
        "形态已成型，收盘在冻结边界下方 2 ATR 内，尚未确认突破。"
    )


def test_terminal_and_ambiguous_patterns_do_not_emit_watch_labels():
    ambiguous = confirmed_bottom("ambiguous")
    ambiguous["flags"] = ["ambiguous_structure"]
    terminal = confirmed_bottom("terminal")
    terminal["state"] = "target_reached"
    bars = watch_bars([
        {"date": "2026-10-09", "open": 10.0, "high": 10.2, "low": 9.7, "close": 10.1},
        {"date": "2026-10-10", "open": 10.0, "high": 10.05, "low": 9.95, "close": 10.02},
    ])
    result = synthesize_decision(
        "000001", "stock", {"1d": [ambiguous, terminal], "1w": []},
        {"1d": 10.02}, {"1d": "usable", "1w": "insufficient"},
        bars_by_timeframe={"1d": bars},
        watch_by_timeframe={"1d": {
            "date": "2026-10-10", "index": 1, "previous_atr": 1.0}},
    )

    assert result["action"] == "WAIT"
    assert result["watch"] == []


def test_pending_breakout_confirmation_supports_bull_flag_and_triangle_top():
    bars = watch_bars([{
        "date": "2026-10-10", "open": 10.2, "high": 10.4, "low": 10.1, "close": 10.3}])
    flag = pattern(
        "bull_flag", pattern_id="flag-pending", state="forming",
        neckline={"slope": 0.0, "intercept": 10.0}, targets=[],
        evidence=[
            {"code": "flag_geometry", "value": {"known_at": "2026-10-01"}},
            {"code": "flag_lifecycle", "value": {
                "state": "waiting_confirmation", "known_at": "2026-10-01",
                "frozen_boundary": 10.0, "required_close": 10.8}},
        ],
    )
    triangle = pattern(
        "triangle_top", pattern_id="triangle-pending", state="forming",
        neckline={"slope": 0.0, "intercept": 10.0}, targets=[],
        evidence=[
            {"code": "triangle_geometry", "value": {"known_at": "2026-10-01"}},
            {"code": "triangle_breakout_attempt", "value": {
                "state": "waiting",
                "events": [{"kind": "attempt_started", "date": "2026-10-08",
                            "boundary": 10.0, "required_close": 10.8}]}},
        ],
    )
    result = synthesize_decision(
        "000001", "stock", {"1d": [flag, triangle], "1w": []},
        {"1d": 10.3}, {"1d": "usable", "1w": "insufficient"},
        bars_by_timeframe={"1d": bars},
        watch_by_timeframe={"1d": {
            "date": "2026-10-10", "index": 0, "previous_atr": 1.0}},
    )

    assert result["action"] == "WATCH"
    assert {item["pattern_id"] for item in result["watch"]} == {
        "flag-pending", "triangle-pending"}
    for item in result["watch"]:
        assert [label["label_kind"] for label in item["labels"]] == [
            "pending_breakout_confirmation"]
        assert item["labels"][0]["required_close"] == pytest.approx(10.8)


def test_pending_breakout_equality_at_boundary_or_confirmation_price_is_not_pending():
    bars = watch_bars([{
        "date": "2026-10-10", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0}])
    candidate = forming_main(attempt={
        "state": "waiting", "boundary_at_start": 10.0, "required_close": 10.8})
    at_boundary = synthesize_decision(
        "000001", "stock", {"1d": [candidate], "1w": []},
        {"1d": 10.0}, {"1d": "usable", "1w": "insufficient"},
        bars_by_timeframe={"1d": bars},
        watch_by_timeframe={"1d": {
            "date": "2026-10-10", "index": 0, "previous_atr": 1.0}},
    )
    assert at_boundary["watch"] == []

    at_required = synthesize_decision(
        "000001", "stock", {"1d": [candidate], "1w": []},
        {"1d": 10.8}, {"1d": "usable", "1w": "insufficient"},
        bars_by_timeframe={"1d": bars},
        watch_by_timeframe={"1d": {
            "date": "2026-10-10", "index": 0, "previous_atr": 1.0}},
    )
    assert at_required["watch"] == []


def test_pullback_tolerance_uses_max_of_two_ticks_and_half_previous_atr():
    candidate = confirmed_bottom()
    tolerance = 0.05
    inside = watch_bars([
        {"date": "2026-10-09", "open": 10.0, "high": 10.2, "low": 8.0, "close": 10.1},
        {"date": "2026-10-10", "open": 10.0, "high": 10.1,
         "low": 10 + tolerance - 0.0001, "close": 10.03},
    ])
    outside = watch_bars([
        {"date": "2026-10-09", "open": 10.0, "high": 10.2, "low": 8.0, "close": 10.1},
        {"date": "2026-10-10", "open": 10.0, "high": 10.1,
         "low": 10 + tolerance + 0.0001, "close": 10.03},
    ])
    common = {
        "bars_by_timeframe": {"1d": inside},
        "watch_by_timeframe": {"1d": {
            "date": "2026-10-10", "index": 1, "previous_atr": 0.1}},
    }
    hit = synthesize_decision(
        "000001", "stock", {"1d": [candidate], "1w": []},
        {"1d": 10.03}, {"1d": "usable", "1w": "insufficient"}, **common)
    miss = synthesize_decision(
        "000001", "stock", {"1d": [candidate], "1w": []},
        {"1d": 10.03}, {"1d": "usable", "1w": "insufficient"},
        bars_by_timeframe={"1d": outside},
        watch_by_timeframe=common["watch_by_timeframe"])

    assert hit["watch"][0]["labels"][0]["tolerance"] == pytest.approx(tolerance)
    assert miss["watch"] == []


def test_confirmed_bull_flag_and_triangle_top_pullback_paths():
    bars = watch_bars([
        {"date": "2026-10-09", "open": 10.0, "high": 10.2, "low": 9.6, "close": 10.1},
        {"date": "2026-10-10", "open": 10.0, "high": 10.1, "low": 9.98, "close": 10.02},
    ])
    flag = pattern(
        "bull_flag", pattern_id="flag-confirmed", state="confirmed",
        neckline={"slope": 0.0, "intercept": 10.0}, targets=[12.0],
        confirmation_date="2026-10-09",
        evidence=[
            {"code": "flag_geometry", "value": {"known_at": "2026-10-01"}},
            {"code": "flag_breakout", "value": {
                "date": "2026-10-09", "frozen_boundary": 10.0,
                "required_close": 10.8, "measured_target_locked": False,
                "flag_breakout_stage": "prior_high_cleared"}},
        ],
    )
    triangle = pattern(
        "triangle_top", pattern_id="triangle-confirmed", state="confirmed",
        neckline={"slope": 0.0, "intercept": 10.0}, targets=[12.0],
        confirmation_date="2026-10-09",
        evidence=[
            {"code": "triangle_geometry", "value": {"known_at": "2026-10-01"}},
            {"code": "neckline_breakout", "value": {
                "date": "2026-10-09", "frozen_neckline": 10.0, "required_close": 10.8}},
        ],
    )
    result = synthesize_decision(
        "000001", "stock", {"1d": [flag, triangle], "1w": []},
        {"1d": 10.02}, {"1d": "usable", "1w": "insufficient"},
        bars_by_timeframe={"1d": bars},
        watch_by_timeframe={"1d": {
            "date": "2026-10-10", "index": 1, "previous_atr": 1.0}},
    )

    assert result["action"] == "WATCH"
    assert {item["pattern_id"] for item in result["watch"]} == {
        "flag-confirmed", "triangle-confirmed"}
    for item in result["watch"]:
        assert [label["label_kind"] for label in item["labels"]] == [
            "pullback_to_neckline", "pullback_to_breakout_bar_low"]


def test_watch_sort_breaks_distance_ties_by_timeframe_then_pattern_id():
    daily = forming_main("z-daily", neckline=10.1)
    weekly = forming_main("a-weekly", neckline=10.1)
    daily["timeframe"] = "1d"
    weekly["timeframe"] = "1w"
    bars = watch_bars([{
        "date": "2026-10-10", "open": 10.0, "high": 10.05, "low": 9.97, "close": 10.0}])
    result = synthesize_decision(
        "000001", "stock", {"1d": [daily], "1w": [weekly]},
        {"1d": 10.0, "1w": 10.0}, {"1d": "usable", "1w": "usable"},
        bars_by_timeframe={"1d": bars, "1w": bars},
        watch_by_timeframe={
            "1d": {"date": "2026-10-10", "index": 0, "previous_atr": 1.0},
            "1w": {"date": "2026-10-10", "index": 0, "previous_atr": 1.0},
        },
    )

    assert [item["timeframe"] for item in result["watch"]] == ["1d", "1w"]


def test_confirmed_pullback_uses_plan_measured_target_for_bull_flag():
    flag = pattern(
        "bull_flag", pattern_id="flag-target", state="confirmed",
        neckline={"slope": 0.0, "intercept": 10.0}, targets=[],
        confirmation_date="2026-10-09",
        key_points={"pivot_1": 5.0, "pivot_2": 10.0, "pullback_low": 8.0, "pivot_scale": "flag_v2"},
        evidence=[
            {"code": "flag_geometry", "value": {"known_at": "2026-10-01"}},
            {"code": "flag_breakout", "value": {
                "date": "2026-10-09", "frozen_boundary": 10.0,
                "required_close": 10.8, "prior_high": 12.0,
                "impulse_size": 7.0, "pullback_low": 8.0,
                "measured_target_locked": False}},
        ],
    )
    bars = watch_bars([
        {"date": "2026-10-09", "open": 10.0, "high": 10.2, "low": 9.6, "close": 10.1},
        {"date": "2026-10-10", "open": 10.0, "high": 15.05, "low": 9.98, "close": 10.02},
    ])
    result = synthesize_decision(
        "000001", "stock", {"1d": [flag], "1w": []},
        {"1d": 10.02}, {"1d": "usable", "1w": "insufficient"},
        bars_by_timeframe={"1d": bars},
        watch_by_timeframe={"1d": {
            "date": "2026-10-10", "index": 1, "previous_atr": 1.0}},
    )

    assert result["watch"] == []


def test_terminal_flag_lifecycle_and_ineligible_main_bottom_cannot_emit_watch():
    flag = pattern(
        "bull_flag", pattern_id="flag-terminal", state="confirmed",
        neckline={"slope": 0.0, "intercept": 10.0}, targets=[12.0],
        confirmation_date="2026-10-09",
        evidence=[
            {"code": "flag_geometry", "value": {"known_at": "2026-10-01"}},
            {"code": "flag_breakout", "value": {
                "date": "2026-10-09", "frozen_boundary": 10.0, "required_close": 10.8}},
            {"code": "flag_lifecycle", "value": {"state": "target_reached"}},
        ],
    )
    ineligible = confirmed_bottom("ineligible")
    for item in ineligible["evidence"]:
        if item["code"] == "main_structure":
            item["value"]["signal_eligible"] = False
    bars = watch_bars([
        {"date": "2026-10-09", "open": 10.0, "high": 10.2, "low": 9.6, "close": 10.1},
        {"date": "2026-10-10", "open": 10.0, "high": 10.1, "low": 9.98, "close": 10.02},
    ])
    result = synthesize_decision(
        "000001", "stock", {"1d": [flag, ineligible], "1w": []},
        {"1d": 10.02}, {"1d": "usable", "1w": "insufficient"},
        bars_by_timeframe={"1d": bars},
        watch_by_timeframe={"1d": {
            "date": "2026-10-10", "index": 1, "previous_atr": 1.0}},
    )

    assert result["watch"] == []


def test_confirmed_pullback_requires_available_ohlc_range():
    bars = pd.DataFrame([
        {"date": "2026-10-09", "close": 10.1},
        {"date": "2026-10-10", "close": 10.02},
    ])
    bars.attrs["quality"] = {"tick_size": 0.01}
    result = synthesize_decision(
        "000001", "stock", {"1d": [confirmed_bottom()], "1w": []},
        {"1d": 10.02}, {"1d": "usable", "1w": "insufficient"},
        bars_by_timeframe={"1d": bars},
        watch_by_timeframe={"1d": {
            "date": "2026-10-10", "index": 1, "previous_atr": 1.0}},
    )

    assert result["watch"] == []
