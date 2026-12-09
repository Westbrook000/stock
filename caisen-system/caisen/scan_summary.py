"""Projection shared by online scans and the offline scan-history migration."""
import base64
import math

_TERMINAL = {"invalidated", "expired", "target_reached", "followthrough_confirmed"}
_PATTERN_FIELDS = ("pattern_type", "direction", "timeframe", "state", "formed_at", "confirmation_date")


def _breakout_attempt(pattern):
    """Keep the small, user-facing lifecycle slice needed to explain scan status."""
    if isinstance(pattern.get("breakout_attempt"), dict):
        return pattern["breakout_attempt"]
    evidence = pattern.get("evidence") or []
    values = {item.get("code"): item.get("value") for item in evidence if isinstance(item, dict)}
    lifecycle = values.get("flag_lifecycle") or values.get("triangle_breakout_attempt") or {}
    breakout = values.get("flag_breakout") or values.get("neckline_breakout") or {}
    structure = values.get("main_structure") or {}
    attempt = structure.get("breakout_attempt") or structure.get("confirmation_attempt") or {}
    events = (lifecycle.get("events") or breakout.get("attempt_events")
              or attempt.get("events") or [])
    if not isinstance(events, list):
        events = []
    allowed = ("kind", "date", "boundary", "required_close", "atr14_previous",
               "close", "reason", "attempt_started_at")
    compact_events = []
    for event in events[-12:]:
        if isinstance(event, dict):
            compact = {key: event[key] for key in allowed if key in event and
                       (not isinstance(event[key], float) or math.isfinite(event[key]))}
            if compact:
                compact_events.append(compact)
    latest = compact_events[-1] if compact_events else {}
    state = lifecycle.get("state") or attempt.get("state")
    if state == "waiting":
        state = "waiting_confirmation"
    if state in (None, "none") and latest:
        state = {"attempt_started": "waiting_confirmation", "confirmed": "confirmed",
                 "attempt_cancelled": "cancelled", "attempt_expired": "expired",
                 "structure_invalidated": "invalidated"}.get(latest.get("kind"))
    started_at = lifecycle.get("attempt_started_at", attempt.get("start_date"))
    boundary = lifecycle.get("frozen_boundary", attempt.get("boundary_at_start"))
    atr = lifecycle.get("atr14_previous", attempt.get("atr_reference"))
    required = lifecycle.get("required_close", attempt.get("required_close"))
    if started_at is None:
        started_at = latest.get("date") if latest.get("kind") == "attempt_started" else None
    if boundary is None:
        boundary = latest.get("boundary")
    if atr is None:
        atr = latest.get("atr14_previous")
    if required is None:
        required = latest.get("required_close")
    if not state and not compact_events and not breakout:
        return None
    result = {"state": state or ("confirmed" if pattern.get("state") == "confirmed" else "none")}
    confirmation_date = breakout.get("date") or next(
        (event.get("date") for event in reversed(compact_events) if event.get("kind") == "confirmed"), None)
    for key, value in (("started_at", started_at), ("boundary", boundary),
                       ("atr14_previous", atr), ("required_close", required),
                       ("confirmed_at", confirmation_date)):
        if value is not None and (not isinstance(value, float) or math.isfinite(value)):
            result[key] = value
    if compact_events:
        result["events"] = compact_events
    return result


def representative_patterns(row, by_type=False):
    plan = row.get("selected_plan") or {}
    watch = row.get("watch") or []
    relevant = ({item.get("pattern_id") for item in watch} if row.get("action") == "WATCH"
                else {plan.get("pattern_id")} if row.get("action") == "CONSIDER_BUY" else set())
    relevant.discard(None)
    for timeframe in ("1d", "1w"):
        matches = [p for p in row.get("patterns", []) or []
                   if p.get("timeframe") == timeframe and p.get("state") not in _TERMINAL]
        primary = [p for p in matches if not p.get("parent_id") and not p.get("execution_suppressed")]
        groups = {}
        for pattern in primary:
            groups.setdefault(pattern.get("pattern_type"), []).append(pattern)
        for group in groups.values():
            marked = next((p for p in group if p.get("pattern_id") in relevant), None)
            main = [p for p in group if p.get("selected_main") or p.get("is_main_structure")]
            selected = marked or max(main or group, key=lambda p:
                p.get("confirmation_date") or p.get("formed_at") or "")
            compact = {k:selected[k] for k in _PATTERN_FIELDS if selected.get(k) is not None}
            if by_type:
                compact["pattern_id"] = selected.get("pattern_id")
                compact["decision_pattern"] = selected.get("pattern_id") in relevant
            attempt = _breakout_attempt(selected)
            if attempt:
                compact["breakout_attempt"] = attempt
            yield compact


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


def scan_summary(row):
    data = {"summary_version": 1}
    for key in ("code", "kind", "name", "category", "action", "latest_date", "latest_close", "state"):
        value = row.get(key)
        if value is not None and (not isinstance(value, float) or math.isfinite(value)):
            data[key] = value
    reasons = row.get("reason_codes") or []
    if reasons:
        data["reason_codes"] = list(dict.fromkeys(str(code)[:120] for code in reasons))[:4]
    if row.get("error"):
        data["error"] = str(row["error"])[:240]
    data["patterns"] = list(representative_patterns(row))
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
        item = row["watch"][0]
        data["watch"] = [{key:item[key] for key in (
            "timeframe", "pattern_type", "observed_date", "boundary", "distance_atr") if item.get(key) is not None
            and (not isinstance(item[key], float) or math.isfinite(item[key]))}]
    encoded = (row.get("mini_candles_u8") if row.get("summary_version") == 1
               else encode_mini_bars(row.get("mini_bars") or []))
    if encoded:
        data["mini_candles_u8"] = encoded
    return data
