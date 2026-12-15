"""Explainable action labels and deterministic candidate ranking."""

from datetime import date
from math import isfinite

from .pattern_engine.patterns import PATTERN_LABELS
from .plans import BUY_CANDIDATE_PATTERN_TYPES, build_trade_plan
from .migration import SUPPORTED_NEW_PATH_TYPES, migration_status
from .pattern_engine.structure_boundary import TERMINAL_PATTERN_STATES


_ACTION_ORDER = {"CONSIDER_BUY": 0, "WATCH": 1, "WAIT": 2, "HOLD": 3, "SELL_IF_HELD": 4, "INSUFFICIENT_DATA": 5}
WATCH_MAX_DISTANCE_ATR = 2.0



def _value(pattern, field, default=None):
    if isinstance(pattern, dict):
        return pattern.get(field, default)
    return getattr(pattern, field, default)


def _evidence_value(pattern, code):
    for item in (_value(pattern, "evidence", []) or []):
        if isinstance(item, dict) and item.get("code") == code:
            return item.get("value")
    return None

def _bull_flag_progress(pattern):
    """Return prior-high confirmation progress code for an active confirmed bull_flag."""
    if (_value(pattern, "pattern_type") != "bull_flag"
            or _value(pattern, "direction") != "bullish"
            or _value(pattern, "state") != "confirmed"
            or _execution_suppressed(pattern)):
        return None
    breakout = _evidence_value(pattern, "flag_breakout")
    if isinstance(breakout, dict):
        stage = breakout.get("flag_breakout_stage")
        locked = breakout.get("measured_target_locked")
        if stage == "prior_high_cleared":
            return "bull_flag_prior_high_cleared"
        if stage == "channel_breakout" and locked is not False:
            return "bull_flag_target_locked"
    top_locked = _evidence_value(pattern, "measured_target_locked")
    if top_locked is True:
        return "bull_flag_target_locked"
    if top_locked is False:
        return "bull_flag_prior_high_cleared"
    return None


def _append_flag_progress_reasons(reasons, target_locked, prior_high_cleared):
    """Append informational bull_flag progress codes while preserving order and uniqueness."""
    if target_locked:
        reasons.append("bull_flag_target_locked")
    if prior_high_cleared:
        reasons.append("bull_flag_prior_high_cleared")
    return list(dict.fromkeys(reasons))


def _execution_suppressed(pattern):
    value = _evidence_value(pattern, "execution_suppression")
    return isinstance(value, dict) and value.get("suppressed") is True


def _to_dict(pattern):
    return pattern.to_dict() if hasattr(pattern, "to_dict") else dict(pattern)


def _latest_bar_date(bars):
    if bars is None:
        return None
    try:
        if bars.empty:
            return None
        value = bars.iloc[-1]["date"]
    except (AttributeError, KeyError, IndexError, TypeError):
        try:
            value = bars[-1]["date"]
        except (IndexError, KeyError, TypeError):
            return None
    return str(value)[:10]


def _is_first_confirmation_today(pattern, timeframe, bars_by_timeframe):
    if _value(pattern, "state") != "confirmed":
        return False
    observed = _latest_bar_date(bars_by_timeframe.get(timeframe))
    confirmed = _value(pattern, "confirmation_date")
    return observed is not None and confirmed is not None and str(confirmed)[:10] == observed


def _label(pattern):
    ptype = _value(pattern, "pattern_type")
    if ptype == "triangle_top" and _value(pattern, "direction") == "bullish":
        name = "收敛三角形"
    elif ptype == "bull_flag" and (_evidence_value(pattern, "flag_geometry") or {}).get("version") == "unified_v1":
        name = "下飘旗形"
    else:
        name = PATTERN_LABELS.get(ptype, ptype or "形态")
    state = _value(pattern, "state")
    main_bottom = isinstance(_evidence_value(pattern, "main_structure"), dict)
    if state == "forming":
        if (_value(pattern, "pattern_type") == "support_spring"
                and isinstance(_evidence_value(pattern, "spring_breakdown"), dict)):
            label = name + "，已站回支撑底，等待有效确认"
        else:
            label = name + ("，已成型，等待颈线有效突破" if main_bottom else "，未确认")
    elif state == "confirmed":
        label = name + "，价格确认"
    elif state == "invalidated":
        label = name + "，已失效"
    elif state == "target_reached":
        label = name + "，目标已达"
    elif state == "followthrough_confirmed":
        label = name + "，箱体后续边界已确认（历史）"
    else:
        label = name + "，" + str(state)
    if "ambiguous_structure" in (_value(pattern, "flags", []) or []):
        label += "，结构存在歧义"
    return label


def _watch_candidates(patterns_by_timeframe, prices, qualities, bars, contexts):
    matches = []
    for tf, patterns in patterns_by_timeframe.items():
        context = contexts.get(tf) or {}
        observed = _latest_bar_date(bars.get(tf))
        atr = context.get("previous_atr")
        index = context.get("index")
        close = prices.get(tf)
        if (not observed or context.get("date") != observed or not isinstance(index, int)
                or atr is None or not isfinite(atr) or atr <= 0 or close is None
                or qualities.get(tf) not in {"usable", "usable_with_warnings"}):
            continue
        for pattern in patterns:
            family = _value(pattern, "pattern_type")
            if (family not in BUY_CANDIDATE_PATTERN_TYPES or _value(pattern, "state") != "forming"
                    or _value(pattern, "confirmation_date") or _value(pattern, "direction") != "bullish"
                    or _value(pattern, "parent_id") or _execution_suppressed(pattern)
                    or "ambiguous_structure" in (_value(pattern, "flags") or [])):
                continue
            lifecycle = _evidence_value(pattern, "joint_lifecycle") or {}
            if lifecycle and (lifecycle.get("state_at") != "forming"
                              or lifecycle.get("canonical_confirmation_date")):
                continue
            if family == "bull_flag":
                flag = _evidence_value(pattern, "flag_lifecycle") or {}
                known = flag.get("known_at")
                if flag.get("buffered_crossing_consumed_at"):
                    continue
            elif family == "triangle_top":
                geom = _evidence_value(pattern, "triangle_geometry") or {}
                known = geom.get("known_at")
            elif family == "support_spring":
                breakdown = _evidence_value(pattern, "spring_breakdown") or {}
                if not isinstance(breakdown, dict) or breakdown.get("in_breakdown") is not True:
                    continue
                depth_ratio = breakdown.get("breakdown_depth_ratio")
                bars_since = breakdown.get("bars_since_breakdown")
                window_bars = breakdown.get("reclaim_window_bars")
                if (depth_ratio is None or not isfinite(float(depth_ratio))
                        or float(depth_ratio) > 0.12 + 1e-12
                        or bars_since is None or window_bars is None
                        or int(bars_since) < 0 or int(bars_since) > int(window_bars)):
                    continue
                known = breakdown.get("known_at") or breakdown.get("breakdown_start_date")
            else:
                structure = _evidence_value(pattern, "main_structure") or {}
                selection = _evidence_value(pattern, "neckline_selection") or {}
                if (structure.get("role") != "main" or structure.get("terminal_state")
                        or structure.get("eligibility_reason") != "awaiting_fresh_neckline_breakout"):
                    continue
                frozen, paired = selection.get("line_frozen_at"), (lifecycle.get("paired_at")
                                      or selection.get("structure_known_at"))
                known = max(frozen, paired) if frozen and paired else None
            if not known or str(known)[:10] > observed:
                continue
            line = lifecycle.get("boundary") or _value(pattern, "neckline")
            if not line or line.get("slope") is None or line.get("intercept") is None:
                continue
            key_points = _value(pattern, "key_points") or {}
            offset = int(context.get("coordinate_offset")
                         or (getattr(bars.get(tf), "attrs", {}) or {}).get("chart_offset", 0)
                         or 0)
            eval_index = index + offset if key_points.get("pivot_scale") in {"flag_v2", "triangle_top_v8"} else index
            level = float(line["slope"]) * eval_index + float(line["intercept"])
            if family == "support_spring":
                if close <= level + 1e-12:
                    continue
                breakdown = _evidence_value(pattern, "spring_breakdown") or {}
                reclaim_req = breakdown.get("reclaim_required_close")
                if reclaim_req is not None and isfinite(float(reclaim_req)):
                    boundary = float(reclaim_req)
                    distance_atr = max(0.0, (boundary - close) / atr)
                else:
                    boundary = level
                    distance_atr = (close - level) / atr
                matches.append({"pattern_id": _value(pattern, "pattern_id"), "pattern_type": family,
                                "timeframe": tf, "observed_date": observed, "boundary": boundary,
                                "close": close, "previous_atr": atr, "distance_atr": distance_atr})
                continue
            distance = level - close
            if 1e-12 < distance <= WATCH_MAX_DISTANCE_ATR * atr + 1e-12:
                matches.append({"pattern_id": _value(pattern, "pattern_id"), "pattern_type": family,
                                "timeframe": tf, "observed_date": observed, "boundary": level,
                                "close": close, "previous_atr": atr, "distance_atr": distance / atr})
    return sorted(matches, key=lambda match: (match["distance_atr"], match["timeframe"],
                                               match["pattern_id"] or ""))


def synthesize_decision(code, kind, patterns_by_timeframe, prices_by_timeframe,
                        quality_by_timeframe, bars_by_timeframe=None, cash=100000,
                        has_position=False, warnings_by_timeframe=None,
                        allowed_pattern_ids_by_timeframe=None, watch_by_timeframe=None,
                        watch_patterns_by_timeframe=None):
    """Synthesize one ticker row from independent daily/weekly evidence.

    ``quality_by_timeframe`` uses market data quality statuses. Missing or
    insufficient weekly data is kept as unknown and cannot create agreement.
    """
    bars_by_timeframe = bars_by_timeframe or {}
    warnings_by_timeframe = warnings_by_timeframe or {}
    allowed_pattern_ids_by_timeframe = allowed_pattern_ids_by_timeframe or {}
    allowed_ids = {
        tf: ({str(value) for value in allowed_pattern_ids_by_timeframe[tf]}
             if tf in allowed_pattern_ids_by_timeframe else None)
        for tf in ("1d", "1w")
    }
    timeframes = ("1d", "1w")
    patterns = [p for tf in timeframes for p in patterns_by_timeframe.get(tf, [])
                if _value(p, "pattern_type") in SUPPORTED_NEW_PATH_TYPES]
    patterns_by_timeframe = {
        tf: [p for p in patterns_by_timeframe.get(tf, [])
             if _value(p, "pattern_type") in SUPPORTED_NEW_PATH_TYPES]
        for tf in timeframes
    }
    active_patterns = [p for p in patterns if _value(p, "state") not in
                       TERMINAL_PATTERN_STATES | {"followthrough_confirmed"}]
    qualities = {tf: quality_by_timeframe.get(tf, "unavailable") for tf in timeframes}
    usable = any(qualities[tf] in ("usable", "usable_with_warnings") and prices_by_timeframe.get(tf) is not None for tf in timeframes)
    if not usable:
        result = _result(code, kind, "INSUFFICIENT_DATA", ["no_usable_timeframe_data"], patterns, qualities, None, 0)
        result["data_warnings"] = ["%s: %s" % (tf, warning) for tf in timeframes for warning in warnings_by_timeframe.get(tf, [])]
        return result

    confirmed = {tf: [p for p in patterns_by_timeframe.get(tf, [])
                      if _is_first_confirmation_today(p, tf, bars_by_timeframe)
                      and (allowed_ids[tf] is None or str(_value(p, "pattern_id")) in allowed_ids[tf]) and
                      "ambiguous_structure" not in (_value(p, "flags", []) or [])]
                 for tf in timeframes}
    directions = {tf: {str(_value(p, "direction")) for p in confirmed[tf]} for tf in timeframes}
    bullish_present = any("bullish" in directions[tf] for tf in timeframes)
    bearish_present = any("bearish" in directions[tf] for tf in timeframes)
    conflict = bullish_present and bearish_present
    confirmed_timeframes = sum(bool(directions[tf]) for tf in timeframes)

    waiting_for_breakout = any(
        _value(pattern, "pattern_type") in BUY_CANDIDATE_PATTERN_TYPES
        and _value(pattern, "direction") == "bullish"
        and _value(pattern, "state") == "forming"
        and not _execution_suppressed(pattern)
        for pattern in active_patterns
    )
    flag_progress = {_bull_flag_progress(pattern) for pattern in active_patterns}
    bull_flag_target_locked = "bull_flag_target_locked" in flag_progress
    bull_flag_prior_high_cleared = "bull_flag_prior_high_cleared" in flag_progress

    plans = []
    selected_main_ids = {
        str(_value(pattern, "pattern_id")) for pattern in patterns
        if isinstance(_evidence_value(pattern, "main_structure"), dict)
        and _evidence_value(pattern, "main_structure").get("role") == "main"
        and isinstance(_evidence_value(pattern, "main_selection"), dict)
        and _evidence_value(pattern, "main_selection").get("selected") is True
    }
    for tf in timeframes:
        price = prices_by_timeframe.get(tf)
        if price is None:
            continue
        for pattern in patterns_by_timeframe.get(tf, []):
            if (not _is_first_confirmation_today(pattern, tf, bars_by_timeframe)
                    or _value(pattern, "pattern_type") not in BUY_CANDIDATE_PATTERN_TYPES
                    or _value(pattern, "direction") != "bullish"
                    ):
                continue
            if allowed_ids[tf] is not None and str(_value(pattern, "pattern_id")) not in allowed_ids[tf]:
                continue
            if "ambiguous_structure" in (_value(pattern, "flags", []) or []):
                continue
            parent_id = _value(pattern, "parent_id")
            if (_execution_suppressed(pattern)
                    or parent_id and str(parent_id) in selected_main_ids):
                continue
            plan = build_trade_plan(
                pattern, float(price), cash=cash, bars=bars_by_timeframe.get(tf),
            )
            plan["timeframe"] = tf
            plans.append(plan)

    passing = [plan for plan in plans if plan["decision"] == "CONSIDER_BUY"]
    passing.sort(key=lambda plan: (
        -(min(float(plan.get("reward_risk") or 0), 10.0)),
        float(plan.get("planned_risk_pct") or float("inf")),
        plan.get("pattern_id") or "",
        plan["timeframe"],
    ))
    selected = passing[0] if passing else None
    watch = _watch_candidates(
        watch_patterns_by_timeframe if watch_patterns_by_timeframe is not None else patterns_by_timeframe,
        prices_by_timeframe, qualities, bars_by_timeframe, watch_by_timeframe or {})
    if conflict and selected is None:
        action = "WAIT"
        reasons = _append_flag_progress_reasons(
            ["timeframe_direction_conflict"], bull_flag_target_locked, bull_flag_prior_high_cleared)
    elif selected is not None:
        action = "CONSIDER_BUY"
        reasons = _append_flag_progress_reasons([], bull_flag_target_locked, bull_flag_prior_high_cleared)
    elif bearish_present:
        action, reasons = "SELL_IF_HELD", ["confirmed_bearish_structure_sell_warning_if_held"]
    elif has_position and any(_value(p, "direction") == "bullish" and
                              "ambiguous_structure" not in (_value(p, "flags", []) or [])
                              for p in active_patterns):
        action = "HOLD"
        reasons = _append_flag_progress_reasons(
            ["bullish_structure_exists_without_new_entry"],
            bull_flag_target_locked, bull_flag_prior_high_cleared)
    elif watch:
        watch_reason = (
            "forming_support_spring_reclaiming"
            if watch[0].get("pattern_type") == "support_spring"
            else "forming_near_frozen_boundary"
        )
        action = "WATCH"
        reasons = _append_flag_progress_reasons(
            [watch_reason], bull_flag_target_locked, bull_flag_prior_high_cleared)
    elif plans:
        action = "WAIT"
        reasons = sorted({reason for plan in plans for reason in plan.get("reason_codes", [])}) or ["buy_gates_not_met"]
        if waiting_for_breakout:
            reasons.append("pattern_waiting_for_breakout")
        reasons = _append_flag_progress_reasons(reasons, bull_flag_target_locked, bull_flag_prior_high_cleared)
    elif active_patterns:
        structural_ambiguity = any("ambiguous_structure" in (_value(p, "flags", []) or [])
                            for p in active_patterns)
        reasons = ["ambiguous_structure"] if structural_ambiguity else []
        if waiting_for_breakout:
            reasons.append("pattern_waiting_for_breakout")
        reasons = _append_flag_progress_reasons(reasons, bull_flag_target_locked, bull_flag_prior_high_cleared)
        action = "WAIT"
        if not reasons:
            reasons = ["no_confirmed_actionable_pattern"]
    else:
        action, reasons = "WAIT", ["no_current_pattern"]

    same_direction_confirmed = 0
    for tf in timeframes:
        if directions[tf] and len(directions[tf]) == 1 and next(iter(directions[tf])) == ("bullish" if selected else next(iter(directions[tf]))):
            same_direction_confirmed += 1
    selected_rr = float(selected.get("reward_risk") or 0) if selected else 0.0
    selected_risk = float(selected.get("planned_risk_pct") or 1.0) if selected else 1.0
    confirmation_dates = [
        str(_value(p, "confirmation_date", ""))
        for tf in timeframes for p in patterns_by_timeframe.get(tf, [])
        if _is_first_confirmation_today(p, tf, bars_by_timeframe)
        and _value(p, "confirmation_date")
    ]
    latest_confirmation = max(confirmation_dates, default="")
    try:
        confirmation_ordinal = date.fromisoformat(latest_confirmation).toordinal()
    except ValueError:
        confirmation_ordinal = 0
    rank = {
        "action_priority": _ACTION_ORDER[action],
        "confirmed_timeframes": same_direction_confirmed,
        "reward_risk": min(selected_rr, 10.0) if selected else 0.0,
        "risk_pct": selected_risk,
        "confirmation_date": latest_confirmation or None,
        "confirmation_ordinal": confirmation_ordinal,
        "tie_break": {"kind": kind, "code": code},
    }
    quality_warnings = []
    for tf, quality in qualities.items():
        if quality not in ("usable", "usable_with_warnings"):
            quality_warnings.append("%s data status: %s" % (tf, quality))
        quality_warnings.extend("%s: %s" % (tf, warning) for warning in warnings_by_timeframe.get(tf, []))
    quality_warnings = list(dict.fromkeys(quality_warnings))
    current_patterns = []
    for pattern in patterns:
        item = _to_dict(pattern)
        item["display_label"] = _label(pattern)
        current_patterns.append(item)
    result = {
        "code": code, "kind": kind, "action": action, "reason_codes": reasons,
        "explanation": _explain(action, reasons), "patterns": current_patterns,
        "data_quality": qualities, "data_warnings": quality_warnings,
        "timeframe_conflict": conflict, "confirmed_timeframes": confirmed_timeframes,
        "selected_plan": selected, "candidate_plans": plans, "watch": watch,
        "rank": rank, "order_submitted": False,
        "pattern_migration": migration_status(),
    }
    return result


def _result(code, kind, action, reasons, patterns, qualities, selected, confirmed_timeframes):
    return {
        "code": code, "kind": kind, "action": action, "reason_codes": reasons,
        "explanation": _explain(action, reasons),
        "patterns": [{**_to_dict(p), "display_label": _label(p)} for p in patterns],
        "data_quality": qualities, "data_warnings": [], "timeframe_conflict": False,
        "confirmed_timeframes": confirmed_timeframes, "selected_plan": selected,
        "candidate_plans": [], "watch": [], "rank": {"action_priority": _ACTION_ORDER[action], "confirmed_timeframes": 0,
        "reward_risk": 0, "risk_pct": 1, "confirmation_date": None, "confirmation_ordinal": 0,
        "tie_break": {"kind": kind, "code": code}}, "order_submitted": False,
        "pattern_migration": migration_status(),
    }


def _explain(action, reasons):
    if action == "CONSIDER_BUY":
        return "结构已有效突破确认；下一交易日开盘介入，按实际成交价止损8%，止盈参考形态冻结第一等幅目标。"
    if action == "WATCH":
        if "forming_support_spring_reclaiming" in (reasons or []):
            return "水平破底翻已站回支撑底，等待收盘达到有效确认门槛。"
        return "形态已成型，收盘在冻结边界下方 2 ATR 内，尚未确认突破。"
    if action == "SELL_IF_HELD":
        return "检测到已确认的空头/顶部结构；若已有持仓，作为退出风险提示，不代表做空或自动卖出。"
    if action == "INSUFFICIENT_DATA":
        return "没有可用于正式判断的有效行情数据。"
    labels = {
        "timeframe_direction_conflict": "日线与周线确认方向冲突，请分别复核。",
        "ambiguous_structure": "多个候选形态共用结构点，暂不生成买卖计划。",
        "no_confirmed_actionable_pattern": "当前没有通过确认与交易空间检查的形态。",
        "pattern_waiting_for_breakout": "形态已成型，等待颈线或结构边界收盘突破。",
        "bull_flag_target_locked": "旗形边界已突破，但前高尚未收盘突破，测幅目标未解锁。",
        "bull_flag_prior_high_cleared": "旗形已有效站上前高，等幅目标已确认。",
        "no_current_pattern": "当前周期没有识别到有效形态。",
        "confirmed_bearish_structure_sell_warning_if_held": "已确认顶部或空头结构；如有持仓，请复核退出计划。",
        "bullish_structure_exists_without_new_entry": "存在多头结构，但当前没有新的入场信号。",
        "buy_gates_not_met": "买入条件未全部满足。",
        "pattern_not_confirmed_bullish": "形态尚未确认为多头结构。",
        "volume_data_unverified": "成交量单位或企业行动未核验，形态仅作研究观察。",
        "invalid_structural_stop": "无法建立有效的结构止损。",
        "no_verified_target": "没有可用于计划的目标位。",
        "structural_risk_over_7pct": "结构止损对应风险超过 7%。",
        "first_target_already_reached_or_below_entry": "首个目标已触及或低于当前参考价。",
        "entry_above_maximum_allowed_price": "当前参考价高于最高允许买入价。",
        "insufficient_cash_or_liquidity": "现金或流动性不足以形成有效委托。",
        "net_first_target_below_2R": "首个目标空间不足 2R。",
    }
    return "；".join(labels.get(reason, "需复核：" + reason) for reason in reasons) or action


def rank_scan_results(results):
    """Sort scan rows using disclosed keys; no score is interpreted as probability."""
    return sorted(results, key=lambda item: (
        int(item.get("rank", {}).get("action_priority", _ACTION_ORDER.get(item.get("action"), 99))),
        -int(item.get("rank", {}).get("confirmed_timeframes", 0)),
        -float(item.get("rank", {}).get("reward_risk", 0)),
        float(item.get("rank", {}).get("risk_pct", 1)),
        -int(item.get("rank", {}).get("confirmation_ordinal", 0)),
        str(item.get("kind", "")), str(item.get("code", "")),
    ))
