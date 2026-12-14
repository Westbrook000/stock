"""Audit paired frozen-data replays and same-day pattern arbitration.

This module consumes account result payloads from separate recognizer runs. It
does not run recognition itself; callers must supply the same frozen bars and
execution rules for every variant, recorded by their fingerprints.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math

import pandas as pd


VARIANT_NAMES = ("production_v8", "frozen_confirmation")
PAIRED_IDENTITY_FIELDS = ("data_fingerprint", "universe_fingerprint", "data_cutoff",
                          "execution_fingerprint")
_EVENT_KIND = {
    "attempt_started": "attempt_started",
    "confirmed": "confirmed",
    "attempt_cancelled": "cancelled",
    "invalidated": "invalidated",
    "structure_invalidated": "invalidated",
    "attempt_expired": "expired",
    "expired": "expired",
}
_ARCHIVED_EVENT_KINDS = set(_EVENT_KIND) | {
    "rail_refitted", "refit_above_rail", "pole_terminated", "target_unlocked",
    "broker_entry_filled", "broker_exit_filled",
}
_EVENT_FIELDS = ("kind", "index", "date", "candidate_id", "attempt_started_at",
                 "attempt_started_index", "boundary", "required_close", "close",
                 "atr14_previous", "buffer", "reason", "boundary_version_id",
                 "attempt_id", "pole_id", "price", "shares", "threshold", "atr_buffer",
                 "trigger_date", "crossing_basis")


def _pattern_snapshots(signal):
    snapshots = {}
    for pattern in signal.get("patterns", ()) or ():
        if isinstance(pattern, dict) and pattern.get("pattern_id"):
            snapshots[str(pattern["pattern_id"])] = pattern
    pattern = signal.get("pattern")
    if isinstance(pattern, dict) and pattern.get("pattern_id"):
        snapshots.setdefault(str(pattern["pattern_id"]), pattern)
    return list(snapshots.values())


def _events(value, kinds=_EVENT_KIND):
    """Yield lifecycle-shaped dicts at any depth in pattern evidence."""
    if isinstance(value, dict):
        if value.get("kind") in kinds:
            yield value
        for child in value.values():
            yield from _events(child, kinds)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _events(child, kinds)


def _confirmation_threshold(event):
    try:
        return round(float(event.get("required_close")), 8)
    except (TypeError, ValueError):
        return None


def _pattern_code(pattern_id):
    return pattern_id.split(":", 1)[0] if ":" in pattern_id else pattern_id


def compact_pattern_history(pattern):
    """Keep lifecycle evidence without copying bulky geometry and chart payloads."""
    if hasattr(pattern, "to_dict"):
        pattern = pattern.to_dict()
    if not isinstance(pattern, dict) or not pattern.get("pattern_id"):
        return None
    events = []
    seen = set()
    for event in _events(pattern.get("evidence", ()), _ARCHIVED_EVENT_KINDS):
        identity = (event.get("kind"), event.get("date"), event.get("index"),
                    event.get("candidate_id"), event.get("attempt_started_at"),
                    event.get("attempt_id"))
        if identity in seen:
            continue
        seen.add(identity)
        events.append({key: event[key] for key in _EVENT_FIELDS if key in event})
    return {"pattern_id": str(pattern["pattern_id"]),
            "pattern_type": str(pattern.get("pattern_type") or "unknown"),
            "state": pattern.get("state"),
            "confirmation_date": pattern.get("confirmation_date"),
            "evidence": [{"code": "lifecycle_events", "value": {"events": events}}]}


def _event_stats(signals, pattern_history=()):
    stats = defaultdict(lambda: {"signal_count": 0, "attempt_started": 0,
                                 "confirmed": 0, "cancelled": 0,
                                 "invalidated": 0, "expired": 0,
                                 "_wait_bars": []})
    conflicts = []
    snapshots_by_id = {}
    for signal in signals:
        patterns = _pattern_snapshots(signal)
        ids = [str(pattern["pattern_id"]) for pattern in patterns]
        if len(ids) > 1:
            conflicts.append({"code": str(signal.get("code", "")),
                              "signal_date": str(signal.get("signal_date", ""))[:10],
                              "pattern_ids": ids,
                              "pattern_types": [str(p.get("pattern_type", "unknown")) for p in patterns],
                              "selected_pattern_id": (signal.get("primary_pattern_id")
                                                       or (signal.get("pattern") or {}).get("pattern_id")
                                                       or next(iter(signal.get("pattern_ids", ())), None))})
        for pattern in patterns:
            pattern_id = str(pattern["pattern_id"])
            pattern_type = str(pattern.get("pattern_type") or "unknown")
            item = stats[pattern_type]
            item["signal_count"] += 1
            snapshots_by_id[pattern_id] = pattern
    for pattern in pattern_history:
        if isinstance(pattern, dict) and pattern.get("pattern_id"):
            snapshots_by_id[str(pattern["pattern_id"])] = pattern
    seen_events = set()
    for pattern_id, pattern in snapshots_by_id.items():
        pattern_type = str(pattern.get("pattern_type") or "unknown")
        code = _pattern_code(pattern_id)
        scope = (pattern_type, code)
        item = stats[pattern_type]
        started_indices = []
        lifecycle = list(_events(pattern.get("evidence", ())))
        for event in lifecycle:
            category = _EVENT_KIND[event["kind"]]
            event_date = str(event.get("date") or "")[:10]
            if event.get("candidate_id"):
                identity = ("candidate", scope, event.get("candidate_id"), event.get("kind"),
                            event_date, event.get("attempt_started_at") or event_date,
                            _confirmation_threshold(event))
            elif event.get("kind") == "confirmed":
                # Pattern-level confirmations are emitted repeatedly after
                # the actual attempt result. Count them only when they carry
                # their own attempt linkage (as support-spring events do).
                attempt_start = event.get("attempt_started_at") or event.get("attempt_started_index")
                if attempt_start is None:
                    continue
                identity = ("attempt", scope, event.get("kind"), event_date,
                            attempt_start, _confirmation_threshold(event))
            elif event.get("kind") == "attempt_started":
                identity = ("attempt", scope, event.get("kind"), event_date,
                            event.get("attempt_started_at") or event.get("index"),
                            _confirmation_threshold(event))
            elif (event.get("kind") in {"invalidated", "structure_invalidated", "attempt_expired", "expired"}
                  and event.get("boundary_version_id")):
                identity = ("boundary", scope, event.get("boundary_version_id"),
                            event.get("kind"), event_date)
            else:
                identity = (pattern_id, event.get("kind"), event.get("date"), event.get("index"),
                            event.get("candidate_id"), event.get("attempt_started_at"))
            if identity in seen_events:
                continue
            seen_events.add(identity)
            item[category] += 1
            try:
                index = int(event["index"])
            except (KeyError, TypeError, ValueError):
                index = None
            if category == "attempt_started" and index is not None:
                started_indices.append(index)
            if category in {"confirmed", "cancelled", "invalidated", "expired"}:
                try:
                    wait = index - int(event["attempt_started_index"])
                except (KeyError, TypeError, ValueError):
                    try:
                        wait = index - int(event["attempt_started_at"])
                    except (KeyError, TypeError, ValueError):
                        wait = None
                if wait is None and index is not None and started_indices:
                    wait = index - started_indices[-1]
                if wait is not None and wait >= 0:
                    item["_wait_bars"].append(wait)
        # Event order is causal, so a terminal event without its own start index
        # uses the latest preceding attempt start.
    result = {}
    for pattern_type, item in sorted(stats.items()):
        waits = item.pop("_wait_bars")
        item["mean_wait_bars"] = (sum(waits) / len(waits)) if waits else None
        result[pattern_type] = item
    return result, conflicts


def _causality_violations(signals):
    violations = []
    for signal in signals:
        signal_date = str(signal.get("signal_date") or "")[:10]
        if not signal_date:
            continue
        for pattern in _pattern_snapshots(signal):
            pattern_id = str(pattern["pattern_id"])
            confirmation_date = str(pattern.get("confirmation_date") or "")[:10]
            if confirmation_date and confirmation_date > signal_date:
                violations.append({"code": signal.get("code"), "signal_date": signal_date,
                                   "pattern_id": pattern_id, "event_date": confirmation_date,
                                   "reason": "confirmation_after_signal"})
            for event in _events(pattern.get("evidence", ())):
                event_date = str(event.get("date") or "")[:10]
                if event_date and event_date > signal_date:
                    violations.append({"code": signal.get("code"), "signal_date": signal_date,
                                       "pattern_id": pattern_id, "event_date": event_date,
                                       "reason": "pattern_event_after_signal"})
    return violations


def _aggregate_curve(accounts):
    rows_by_date = defaultdict(list)
    codes = set()
    for account in accounts:
        code = str(account["code"])
        if code in codes:
            raise ValueError("duplicate account code: %s" % code)
        codes.add(code)
        previous = float(account.get("starting_cash", 100000.0))
        for point in sorted(account.get("daily_equity", ()) or (),
                            key=lambda row: str(row.get("date", ""))):
            day = str(point.get("date", ""))[:10]
            if not day:
                continue
            previous = float(point["equity"])
            rows_by_date[day].append((code, previous))
    if not rows_by_date:
        return 0.0
    dates = sorted(rows_by_date)
    last = {}
    peak = sum(float(account.get("starting_cash", 100000.0)) for account in accounts)
    max_drawdown = 0.0
    for day in dates:
        last.update(dict(rows_by_date[day]))
        equity = sum(last.values()) + sum(float(account.get("starting_cash", 100000.0))
                                          for account in accounts if str(account["code"]) not in last)
        peak = max(peak, equity)
        if peak > 0:
            max_drawdown = max(max_drawdown, (peak - equity) / peak)
    return max_drawdown


def _trade_metrics(accounts):
    trades = [trade for account in accounts for trade in account.get("trades", ()) or ()]
    pnls = [float(trade.get("pnl", 0.0)) for trade in trades]
    wins = [value for value in pnls if value > 0]
    gross_loss = -sum(value for value in pnls if value < 0)
    return {"trade_count": len(trades),
            "win_rate": len(wins) / len(trades) if trades else None,
            "net_pnl": sum(pnls),
            "profit_factor": sum(wins) / gross_loss if gross_loss > 0 else None,
            "maximum_drawdown": _aggregate_curve(accounts)}


def _summarize_variant(run):
    accounts = run["accounts"]
    signals = [signal for account in accounts for signal in account.get("signals", ()) or ()]
    patterns = [pattern for account in accounts for pattern in account.get("patterns", ()) or ()]
    pattern_events, conflicts = _event_stats(signals, patterns)
    violations = _causality_violations(signals)
    event_history_available = bool(run.get("event_history_available", True))
    if not event_history_available:
        for item in pattern_events.values():
            item["confirmed"] = item["signal_count"]
            for field in ("attempt_started", "cancelled", "invalidated", "expired", "mean_wait_bars"):
                item[field] = None
    return {"account_count": len(accounts), "signal_count": len(signals),
            "pattern_events": pattern_events,
            "same_day_conflict_count": len(conflicts),
            "event_history_available": event_history_available,
            "causality_violation_count": len(violations),
            "causality_violations": violations,
            "trade_metrics": _trade_metrics(accounts)}, conflicts


def summarize_paired_replay(variant_runs):
    """Summarize the paired replays, refusing non-paired data or execution inputs.

    Each variant has ``metadata`` carrying the four fingerprints in
    ``PAIRED_IDENTITY_FIELDS`` and ``accounts`` containing full per-security
    result payloads. Account membership must match exactly across variants.
    """
    if not isinstance(variant_runs, dict) or set(variant_runs) != set(VARIANT_NAMES):
        raise ValueError("variants must be exactly: %s" % ", ".join(VARIANT_NAMES))
    identities = {}
    member_sets = {}
    for name in VARIANT_NAMES:
        run = variant_runs[name]
        metadata = run.get("metadata") or {}
        missing = [field for field in PAIRED_IDENTITY_FIELDS if not metadata.get(field)]
        if missing:
            raise ValueError("%s missing paired identity fields: %s" % (name, ", ".join(missing)))
        identities[name] = {field: metadata[field] for field in PAIRED_IDENTITY_FIELDS}
        accounts = run.get("accounts")
        if not isinstance(accounts, list):
            raise ValueError("%s accounts must be a list" % name)
        codes = [str(account.get("code", "")) for account in accounts]
        if not all(codes) or len(set(codes)) != len(codes):
            raise ValueError("%s has missing or duplicate account codes" % name)
        member_sets[name] = set(codes)
    reference = identities[VARIANT_NAMES[0]]
    for name, identity in identities.items():
        for field in PAIRED_IDENTITY_FIELDS:
            if identity[field] != reference[field]:
                raise ValueError("paired replay %s mismatch for %s" % (name, field))
    reference_members = member_sets[VARIANT_NAMES[0]]
    for name, members in member_sets.items():
        if members != reference_members:
            raise ValueError("paired replay account membership mismatch for %s" % name)

    summaries, conflicts = {}, {}
    for name in VARIANT_NAMES:
        summaries[name], conflicts[name] = _summarize_variant(variant_runs[name])
    return {"research_only": True, "paired_account_count": len(reference_members),
            "paired_identity": reference, "variants": summaries,
            "conflicts": conflicts["frozen_confirmation"]}

