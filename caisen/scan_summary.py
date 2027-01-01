"""Projection shared by online scans and the offline scan-history migration."""
from __future__ import annotations

import base64
import math
import re
from datetime import date as _date
from typing import Any

_TERMINAL = {"invalidated", "expired", "target_reached", "followthrough_confirmed"}
_PATTERN_FIELDS = ("pattern_type", "direction", "timeframe", "state", "formed_at", "confirmation_date")
_LEGACY_SUPPRESSION_FIELDS = frozenset({"parent_id", "parent_pattern_id", "execution_suppressed"})
_LEGACY_SUPPRESSION_EVIDENCE = frozenset({"execution_suppression", "main_children"})


def strip_legacy_suppression_metadata(value: Any) -> Any:
    """Recursively drop removed parent/child suppression fields from stored payloads."""
    if isinstance(value, list):
        return [
            strip_legacy_suppression_metadata(item)
            for item in value
            if not (isinstance(item, dict)
                    and item.get("code") in _LEGACY_SUPPRESSION_EVIDENCE)
        ]
    if isinstance(value, dict):
        return {
            key: strip_legacy_suppression_metadata(item)
            for key, item in value.items()
            if key not in _LEGACY_SUPPRESSION_FIELDS
        }
    return value


def _breakout_attempt(pattern):
    """Keep the small, user-facing lifecycle slice needed to explain scan status."""
    if isinstance(pattern.get("breakout_attempt"), dict):
        return pattern["breakout_attempt"]
    evidence = pattern.get("evidence") or []
    values = {item.get("code"): item.get("value") for item in evidence if isinstance(item, dict)}
    lifecycle = values.get("flag_lifecycle") or values.get("triangle_breakout_attempt") or {}
    neckline_attempt = values.get("neckline_breakout_attempt") or {}
    breakout = values.get("flag_breakout") or values.get("neckline_breakout") or {}
    structure = values.get("main_structure") or {}
    attempt = structure.get("breakout_attempt") or structure.get("confirmation_attempt") or {}
    lifecycle = lifecycle if isinstance(lifecycle, dict) else {}
    neckline_attempt = neckline_attempt if isinstance(neckline_attempt, dict) else {}
    breakout = breakout if isinstance(breakout, dict) else {}
    structure = structure if isinstance(structure, dict) else {}
    attempt = attempt if isinstance(attempt, dict) else {}
    events = (lifecycle.get("events") or neckline_attempt.get("events")
              or breakout.get("attempt_events") or attempt.get("events") or [])
    if not isinstance(events, list):
        events = []
    allowed = ("kind", "date", "boundary", "required_close", "atr14_previous",
               "close", "reason", "attempt_started_at", "confirmation_basis", "prior_high")
    compact_events = []
    for event in events[-12:]:
        if isinstance(event, dict):
            compact = {key: event[key] for key in allowed if key in event and
                       (not isinstance(event[key], float) or math.isfinite(event[key]))}
            if compact:
                compact_events.append(compact)
    latest = compact_events[-1] if compact_events else {}
    state = lifecycle.get("state") or neckline_attempt.get("state") or attempt.get("state")
    if state == "waiting":
        state = "waiting_confirmation"
    if state in (None, "none") and latest:
        state = {"attempt_started": "waiting_confirmation", "confirmed": "confirmed",
                 "attempt_cancelled": "cancelled", "attempt_expired": "expired",
                 "structure_invalidated": "invalidated"}.get(latest.get("kind"))
    started_at = next((value for value in (
        lifecycle.get("attempt_started_at"),
        neckline_attempt.get("started_at"),
        neckline_attempt.get("attempt_started_at"),
        attempt.get("start_date"),
        attempt.get("started_at"),
        breakout.get("attempt_started_at"),
        breakout.get("attempt_started_date"),
    ) if value is not None), None)
    boundary = next((value for value in (
        lifecycle.get("frozen_boundary"),
        neckline_attempt.get("boundary_at_start"),
        neckline_attempt.get("frozen_boundary"),
        neckline_attempt.get("frozen_neckline"),
        attempt.get("boundary_at_start"),
        attempt.get("boundary"),
        breakout.get("frozen_neckline"),
        breakout.get("frozen_boundary"),
        breakout.get("attempt_boundary_at_start"),
        breakout.get("boundary"),
    ) if value is not None), None)
    atr = next((value for value in (
        lifecycle.get("atr14_previous"),
        neckline_attempt.get("atr14_previous"),
        attempt.get("atr_reference"),
        attempt.get("atr14_previous"),
        breakout.get("atr14_previous"),
    ) if value is not None), None)
    required = next((value for value in (
        lifecycle.get("required_close"),
        neckline_attempt.get("required_close"),
        attempt.get("required_close"),
        breakout.get("required_close"),
    ) if value is not None), None)
    if started_at is None:
        started_event = next((event for event in reversed(compact_events)
                              if event.get("kind") == "attempt_started"), None)
        if started_event is not None:
            started_at = started_event.get("date")
    if boundary is None:
        boundary = latest.get("boundary")
    if atr is None:
        atr = latest.get("atr14_previous")
    if required is None:
        required = latest.get("required_close")
    if not state and not compact_events and not breakout:
        return None
    result = {"state": state or ("confirmed" if pattern.get("state") == "confirmed" else "none")}
    confirmation_date = (breakout.get("date")
                         or neckline_attempt.get("confirmed_at")
                         or next((event.get("date") for event in reversed(compact_events)
                                  if event.get("kind") == "confirmed"), None))
    for key, value in (("started_at", started_at), ("boundary", boundary),
                       ("atr14_previous", atr), ("required_close", required),
                       ("confirmed_at", confirmation_date)):
        if value is not None and (not isinstance(value, float) or math.isfinite(value)):
            result[key] = value
    if compact_events:
        result["events"] = compact_events
    return result


def finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


_finite_float = finite_float


def _days_between_iso(start: Any, end: Any) -> int | None:
    if not isinstance(start, str) or not isinstance(end, str):
        return None
    try:
        s = _date.fromisoformat(start[:10])
        e = _date.fromisoformat(end[:10])
    except ValueError:
        return None
    return max(0, (e - s).days)


def _volume_ratio_from_bars(bars: Any, by_date: dict[str, int] | None, target_date: Any) -> float | None:
    if bars is None or not by_date or not isinstance(target_date, str):
        return None
    idx = by_date.get(target_date[:10])
    if idx is None:
        return None
    try:
        from caisen.indicators import volume_ratio

        ratio = _finite_float(float(volume_ratio(bars, idx)))
    except Exception:
        return None
    return round(ratio, 4) if ratio is not None else None


def _evidence_map(pattern: Any) -> dict[str, Any]:
    if isinstance(pattern, dict):
        evidence = pattern.get("evidence") or []
    else:
        evidence = getattr(pattern, "evidence", None) or []
    out: dict[str, Any] = {}
    for item in evidence:
        if isinstance(item, dict) and isinstance(item.get("code"), str):
            out[item["code"]] = item.get("value")
    return out


def _get_field(pattern: Any, key: str, default: Any = None) -> Any:
    if isinstance(pattern, dict):
        return pattern.get(key, default)
    return getattr(pattern, key, default)


def extract_pattern_quality(
    pattern: Any,
    bars: Any = None,
    by_date: dict[str, int] | None = None,
) -> dict[str, Any] | None:
    """Project finite per-pattern quality metrics from existing pattern evidence."""
    existing = _get_field(pattern, "quality")
    if isinstance(existing, dict) and existing:
        cleaned: dict[str, Any] = {}
        for k, v in existing.items():
            if isinstance(v, bool) or isinstance(v, int):
                cleaned[k] = v
            else:
                fv = _finite_float(v)
                if fv is not None:
                    cleaned[k] = fv
        return cleaned or None

    ptype = str(_get_field(pattern, "pattern_type") or "")
    ev = _evidence_map(pattern)
    kp = _get_field(pattern, "key_points") or {}
    neck = _get_field(pattern, "neckline") or {}
    formed_at = _get_field(pattern, "formed_at")
    conf_date = _get_field(pattern, "confirmation_date")
    quality: dict[str, Any] = {}

    if ptype in ("pure_neckline_bottom", "triangle_bottom"):
        main = ev.get("main_structure") if isinstance(ev.get("main_structure"), dict) else {}
        sel = ev.get("neckline_selection") if isinstance(ev.get("neckline_selection"), dict) else {}
        td = ev.get("touch_distribution") if isinstance(ev.get("touch_distribution"), dict) else {}
        lp = ev.get("low_position") if isinstance(ev.get("low_position"), dict) else {}
        main_lp = main.get("low_position") if isinstance(main.get("low_position"), dict) else {}
        vc = ev.get("volume_confirmation") if isinstance(ev.get("volume_confirmation"), dict) else {}
        vs = ev.get("volume_support") if isinstance(ev.get("volume_support"), dict) else {}

        start_date = (
            main.get("first_trough_date")
            or td.get("first_touch_date")
            or sel.get("effective_start_date")
            or formed_at
        )
        end_date = (
            main.get("frozen_at")
            or sel.get("freeze_date")
            or sel.get("line_frozen_at")
            or conf_date
        )
        formation_days = _days_between_iso(start_date, end_date)
        if formation_days is not None:
            quality["formation_days"] = formation_days

        slope = _finite_float(neck.get("slope")) if isinstance(neck, dict) else None
        intercept = _finite_float(neck.get("intercept")) if isinstance(neck, dict) else None
        if slope is not None and intercept is not None:
            cov = sel.get("coverage") if isinstance(sel.get("coverage"), dict) else {}
            start_idx = cov.get("start_index")
            if not isinstance(start_idx, int):
                start_idx = kp.get("pivot_1_index") if isinstance(kp, dict) else None
            if not isinstance(start_idx, int):
                start_idx = kp.get("first_trough_index") if isinstance(kp, dict) else None
            end_idx = cov.get("end_index")
            if not isinstance(end_idx, int):
                end_idx = main.get("frozen_at_index")
            if not isinstance(end_idx, int):
                end_idx = kp.get("latest_anchor_index") if isinstance(kp, dict) else None
            if isinstance(start_idx, int) and isinstance(end_idx, int) and end_idx > start_idx:
                line_start = slope * start_idx + intercept
                line_end = slope * end_idx + intercept
                if line_start > 0 and math.isfinite(line_start) and math.isfinite(line_end):
                    span_days = max(formation_days or 1, 1)
                    ann_slope = ((line_end - line_start) / line_start) / (span_days / 365.0)
                    if math.isfinite(ann_slope):
                        quality["annualized_slope"] = round(ann_slope, 6)

        touch_count = (
            td.get("independent_test_count")
            or main.get("neckline_independent_test_count")
            or (len(sel["independent_tests"]) if isinstance(sel.get("independent_tests"), list) else None)
            or (len(ev["neckline_tests"]) if isinstance(ev.get("neckline_tests"), list) else None)
        )
        if isinstance(touch_count, int) and not isinstance(touch_count, bool) and touch_count > 0:
            quality["touch_count"] = touch_count

        if ptype == "pure_neckline_bottom":
            gap_ratio = _finite_float(td.get("max_touch_gap_ratio"))
            if gap_ratio is not None:
                quality["max_touch_gap_ratio"] = round(gap_ratio, 6)

        pos_ratio = _finite_float(
            lp.get("position_ratio", lp.get("pos_ratio", main_lp.get("position_ratio", main_lp.get("pos_ratio"))))
        )
        if pos_ratio is not None:
            quality["position_ratio"] = round(pos_ratio, 6)

        drawdown = _finite_float(lp.get("prepattern_drawdown", main_lp.get("prepattern_drawdown")))
        if drawdown is not None:
            quality["prepattern_drawdown"] = round(drawdown, 6)

        vol_ratio = _finite_float(vc.get("volume_ratio", vs.get("ratio")))
        if vol_ratio is None and conf_date:
            vol_ratio = _volume_ratio_from_bars(bars, by_date, conf_date)
        if vol_ratio is not None:
            quality["volume_ratio"] = round(vol_ratio, 4)

    elif ptype == "support_spring":
        sf = ev.get("support_floor") if isinstance(ev.get("support_floor"), dict) else {}
        sr = ev.get("spring_reclaim") if isinstance(ev.get("spring_reclaim"), dict) else {}
        sb = ev.get("spring_breakdown") if isinstance(ev.get("spring_breakdown"), dict) else {}
        lp = ev.get("low_position") if isinstance(ev.get("low_position"), dict) else {}

        base_days = sr.get("base_duration_days")
        if not isinstance(base_days, int) or isinstance(base_days, bool):
            base_days = sb.get("base_duration_days")
        if isinstance(base_days, int) and not isinstance(base_days, bool) and base_days >= 0:
            quality["formation_days"] = base_days
        else:
            bd_start = sb.get("breakdown_start_date") or sr.get("breakdown_start_date")
            fallback_days = _days_between_iso(formed_at, bd_start)
            if fallback_days is not None:
                quality["formation_days"] = fallback_days

        touch_count = sf.get("touch_count")
        if not isinstance(touch_count, int) or isinstance(touch_count, bool):
            touch_count = len(sf["touches"]) if isinstance(sf.get("touches"), list) else None
        if isinstance(touch_count, int) and not isinstance(touch_count, bool) and touch_count > 0:
            quality["touch_count"] = touch_count

        pos_ratio = _finite_float(lp.get("pos_ratio", lp.get("position_ratio")))
        if pos_ratio is not None:
            quality["position_ratio"] = round(pos_ratio, 6)

        reclaim_date = conf_date or sr.get("reclaim_date")
        vol_ratio = _volume_ratio_from_bars(bars, by_date, reclaim_date)
        if vol_ratio is not None:
            quality["volume_ratio"] = round(vol_ratio, 4)

    elif ptype == "bull_flag":
        fg = ev.get("flag_geometry") if isinstance(ev.get("flag_geometry"), dict) else {}
        fb = ev.get("flag_breakout") if isinstance(ev.get("flag_breakout"), dict) else {}
        fl = ev.get("flag_lifecycle") if isinstance(ev.get("flag_lifecycle"), dict) else {}

        start_date = fg.get("pole_lo0_date") or formed_at
        end_date = fg.get("known_at") or fl.get("known_at") or conf_date
        formation_days = _days_between_iso(start_date, end_date)
        if formation_days is not None:
            quality["formation_days"] = formation_days

        for key in ("correction_ratio", "channel_width_ratio", "pole_gain_pct", "pole_er"):
            val = _finite_float(fg.get(key))
            if val is not None:
                quality[key] = round(val, 6)

        if isinstance(fb.get("prior_high_cleared"), bool):
            quality["prior_high_cleared"] = fb["prior_high_cleared"]
        else:
            b_close = _finite_float(fb.get("close"))
            p_high = _finite_float(fb.get("prior_high"))
            if b_close is not None and p_high is not None:
                quality["prior_high_cleared"] = bool(b_close > p_high)

        brk_date = conf_date or fb.get("date")
        vol_ratio = _volume_ratio_from_bars(bars, by_date, brk_date)
        if vol_ratio is not None:
            quality["volume_ratio"] = round(vol_ratio, 4)

    return quality or None


def representative_patterns(row, by_type=False):
    plan = row.get("selected_plan") or {}
    watch = row.get("watch") or []
    relevant = ({item.get("pattern_id") for item in watch} if row.get("action") == "WATCH"
                else {plan.get("pattern_id")} if row.get("action") == "CONSIDER_BUY" else set())
    relevant.discard(None)
    for timeframe in ("1d", "1w"):
        matches = [p for p in row.get("patterns", []) or []
                   if p.get("timeframe") == timeframe and p.get("state") not in _TERMINAL]
        marked = next((p for p in matches if p.get("pattern_id") in relevant), None)
        main = [p for p in matches if p.get("selected_main") or p.get("is_main_structure")]
        selected = marked or max(main or matches, default=None,
                                 key=lambda p: p.get("confirmation_date") or p.get("formed_at") or "")
        if selected and not by_type:
            yield {k:selected[k] for k in _PATTERN_FIELDS if selected.get(k) is not None}
        elif selected:
            best = {}
            for pattern in matches:
                group = pattern.get("pattern_type")
                if not group:
                    continue
                key = (pattern is selected, pattern in main,
                       pattern.get("confirmation_date") or pattern.get("formed_at") or "")
                if group not in best or key > best[group][0]:
                    best[group] = (key, pattern)
            for _, pattern in sorted(best.values(), key=lambda item: item[0], reverse=True):
                compact = {k:pattern[k] for k in (*_PATTERN_FIELDS, "pattern_id") if pattern.get(k) is not None}
                compact["decision_pattern"] = pattern.get("pattern_id") in relevant
                attempt = _breakout_attempt(pattern)
                if attempt:
                    compact["breakout_attempt"] = attempt
                quality = extract_pattern_quality(pattern)
                if quality:
                    compact["quality"] = quality
                yield compact


def pattern_thumbnail(pattern, bars, by_date):
    """Project one stored pattern into a bounded, normalized chart."""
    points = pattern.key_points
    evidence = {item["code"]: item.get("value") for item in pattern.evidence}
    anchors = []
    offsets = set()
    for key, point_date in points.items():
        if not re.fullmatch(r"pivot_\d+_date", key) or point_date not in by_date:
            continue
        base = key[:-5]
        price = points.get(base)
        if isinstance(price, dict):
            price = price.get("price")
        if not isinstance(price, (float, int)) or not math.isfinite(price):
            continue
        index = by_date[point_date]
        anchors.append((index, price))
        pivot_index = points.get(base + "_index")
        if isinstance(pivot_index, int):
            offsets.add(index - pivot_index)
    if len(anchors) < 2:
        return None
    anchors.sort()
    first, last = anchors[0][0], anchors[-1][0]
    confirmed = by_date.get(pattern.confirmation_date)
    spring = evidence.get("spring_reclaim") or evidence.get("spring_breakdown") or {}
    low_date = by_date.get(spring.get("breakdown_min_low_date"))
    events = [(index, float(bars.low.iloc[index]) if index == low_date else float(bars.close.iloc[index]))
              for index in (low_date, confirmed) if index is not None]
    triangle = evidence.get("triangle_geometry") or {}
    flag = evidence.get("flag_geometry") or {}
    rally_start = by_date.get(triangle.get("rally_lo0_date"), first)
    channel_start = first
    if flag and len(anchors) >= 2:
        channel_start = anchors[1][0]
    line_end = confirmed if confirmed is not None else len(bars) - 1
    line_start = channel_start if (flag or triangle) else first
    end = max(last, line_end, *(index for index, _ in events))
    start = max(0, min(first, rally_start) - 2)
    end = min(len(bars) - 1, end + 2)
    offset = offsets.pop() if len(offsets) == 1 else -int(bars.attrs.get("chart_offset", 0))
    boundary = triangle.get("upper_rail") or pattern.neckline
    lower = (flag or triangle).get("lower_rail")
    if pattern.pattern_type == "triangle_bottom" and last > first:
        slope = (anchors[-1][1] - anchors[0][1]) / (last - first)
        lower = {"slope": slope, "intercept": anchors[0][1] - slope * (first - offset)}
    lines = [[(i, float(line["slope"]) * (i - offset) + float(line["intercept"]))
              for i in (line_start, max(line_start, line_end))]
             for line in (boundary, lower) if line and "slope" in line and "intercept" in line]
    if not all(math.isfinite(price) for line in lines for _, price in line):
        return None
    segment = bars.iloc[start:end + 1]
    stride = max(1, math.ceil(len(segment) / 54))
    closes = [(i, float(bars.close.iloc[i])) for i in range(start, end, stride)]
    closes.append((end, float(bars.close.iloc[end])))
    prices = [float(segment.low.min()), float(segment.high.max()),
              *(price for _, price in anchors + events), *(price for line in lines for _, price in line)]
    lo, hi = min(prices), max(prices)
    if not all(math.isfinite(price) for price in prices) or hi <= lo:
        return None

    def project(series):
        return [[round(255 * (index - start) / max(1, end - start)), round(255 * (price - lo) / (hi - lo))]
                for index, price in series]

    return {"close": project(closes), "anchors": project(anchors), "lines": [project(line) for line in lines],
            "events": project(events)}


def encode_mini_bars(bars):
    """Four unsigned bytes per candle: open, close, low, high, scaled to 0–255."""
    try:
        prices = [[float(bar[key]) for key in ("open", "close", "low", "high")]
                  for bar in bars[-24:]]
    except (KeyError, TypeError, ValueError):
        return None
    if not prices or not all(math.isfinite(price) for bar in prices for price in bar):
        return None
    lo = min(min(bar) for bar in prices)
    hi = max(max(bar) for bar in prices)
    encoded = bytes(round(255 * ((price - lo) / (hi - lo))) if hi > lo else 127
                    for bar in prices for price in bar)
    return base64.b64encode(encoded).decode("ascii")


_WATCH_ITEM_FIELDS = (
    "pattern_id", "pattern_type", "timeframe", "observed_date", "boundary",
    "close", "previous_atr", "distance_atr",
)
_WATCH_LABEL_FIELDS = (
    "label_kind", "label", "level", "distance_atr", "tolerance", "required_close",
    "pullback_level", "confirmation_date",
)


def _finite_field(value: Any) -> bool:
    return not (isinstance(value, float) and not math.isfinite(value))


def _project_watch_items(items: Any) -> list[dict[str, Any]]:
    projected_items: list[dict[str, Any]] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        projected = {
            key: item[key] for key in _WATCH_ITEM_FIELDS
            if item.get(key) is not None and _finite_field(item[key])
        }
        labels = []
        for label in item.get("labels") or []:
            if not isinstance(label, dict):
                continue
            compact = {
                key: label[key] for key in _WATCH_LABEL_FIELDS
                if label.get(key) is not None and _finite_field(label[key])
            }
            if compact:
                labels.append(compact)
        if labels:
            projected["labels"] = labels
        if projected:
            projected_items.append(projected)
    return projected_items


def scan_summary(row) -> dict[str, Any]:
    version = 2 if row.get("summary_version") == 2 else 1
    data: dict[str, Any] = {"summary_version": version}
    for key in ("code", "kind", "name", "category", "action", "latest_date", "latest_close", "state"):
        value = row.get(key)
        if value is not None and (not isinstance(value, float) or math.isfinite(value)):
            data[key] = value
    reasons = row.get("reason_codes") or []
    if reasons:
        data["reason_codes"] = list(dict.fromkeys(str(code)[:120] for code in reasons))[:4]
    if row.get("error"):
        data["error"] = str(row["error"])[:240]
    data["patterns"] = strip_legacy_suppression_metadata(
        (row.get("patterns") or []) if version == 2 else list(representative_patterns(row)))
    plan = row.get("selected_plan") or {}
    if plan:
        data["selected_plan"] = {key:plan[key] for key in (
            "timeframe", "planned_risk_pct", "measured_target_status", "measured_target_price",
            "reward_risk") if plan.get(key) is not None
            and (not isinstance(plan[key], float) or math.isfinite(plan[key]))}
        target = next(iter(plan.get("targets") or []), None)
        if isinstance(target, (int, float)) and math.isfinite(target):
            data["selected_plan"]["targets"] = [target]
    if row.get("action") == "WATCH" and row.get("watch"):
        data["watch"] = _project_watch_items(row["watch"])
    encoded = (row.get("mini_candles_u8") if row.get("summary_version") in (1, 2)
               else encode_mini_bars(row.get("mini_bars") or []))
    if encoded:
        data["mini_candles_u8"] = encoded
    return data
