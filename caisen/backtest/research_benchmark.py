"""Benchmarking and ledger parity verification for frozen-universe daily research."""
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

from datetime import date, datetime
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
from threading import Event, Thread
import time
from typing import Any, Callable, Mapping, Sequence
from uuid import uuid4

import pandas as pd

from ..pattern_engine.session import ENGINE_VERSION as DAILY_ENGINE_VERSION
from ..pattern_engine.main_bottoms import MAIN_RULES
from ..market_data import discover_instruments
from .adapter import iso_date
from .fixed_runner import STRATEGY_VERSION

RECOGNIZER_VERSION = DAILY_ENGINE_VERSION
ENGINE_VERSION = DAILY_ENGINE_VERSION
BENCHMARK_SELECTION_VERSION = "same-current-rules-36-v1"
BENCHMARK_TARGET_SESSIONS = {"short": 220, "medium": 520, "long": 1000}
BENCHMARK_PROTOCOL_VERSION = 6
BENCHMARK_REPETITIONS = 3
BENCHMARK_ENGINE_REPETITIONS = 1
BENCHMARK_WORKER_COUNTS = (1, 2, 4, 6, 8, 10)
BENCHMARK_PROCESS_TREE_RSS_CAP = 12 * 1024**3


def json_default(value: Any) -> Any:
    """Serialize Pandas/datetime/numpy scalar objects for JSON output."""
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError("not JSON serializable: %r" % (value,))


def atomic_write(path: str | Path, content: str) -> None:
    """Atomically write text to a target file via a temporary sibling file."""
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def trade_sort_key(trade: Mapping[str, Any]) -> tuple[str, str, str, str, str, tuple[str, ...], float]:
    """Return a deterministic sort key for executed trade records."""
    return (
        str(trade.get("kind", "")),
        str(trade.get("code", "")),
        str(trade.get("entry_date", "")),
        str(trade.get("exit_date", "")),
        str(trade.get("signal_date", "")),
        tuple(str(value) for value in trade.get("pattern_ids", [])),
        float(trade.get("pnl", 0.0)),
    )


def select_benchmark_workers(seconds_1: float, seconds_2: float, seconds_4: float) -> int:
    """Select the smallest worker count within 5% of the fastest 1/2/4-worker run."""
    timings = {1: float(seconds_1), 2: float(seconds_2), 4: float(seconds_4)}
    fastest = min(timings.values())
    if timings[1] <= fastest * 1.05:
        return 1
    if timings[2] <= timings[4] * 1.05:
        return 2
    return 4


def result_signature(report: Mapping[str, Any]) -> str:
    """Return a deterministic JSON signature across all account ledgers and summary."""
    accounts: list[dict[str, Any]] = []
    for row in report.get("account_summaries", []):
        account = json.loads(Path(row["account_json"]).read_text(encoding="utf-8"))
        order_refs: dict[Any, int] = {}
        normalized_events: list[dict[str, Any]] = []
        for event in account.get("order_events", []):
            stable_event = dict(event)
            if "order_ref" in stable_event:
                raw_ref = stable_event["order_ref"]
                if raw_ref not in order_refs:
                    order_refs[raw_ref] = len(order_refs) + 1
                stable_event["order_ref"] = order_refs[raw_ref]
            normalized_events.append(stable_event)
        account_row: dict[str, Any] = {
            key: account.get(key)
            for key in (
                "code",
                "kind",
                "status",
                "signals",
                "trades",
                "daily_equity",
                "rejections",
                "ending_equity",
                "metrics",
                "accounting_checks",
            )
        }
        account_row["order_events"] = normalized_events
        accounts.append(account_row)
    return json.dumps(
        {
            "accounts": accounts,
            "trades": report["trades"],
            "daily_equity": report["daily_equity"],
            "summary": report["summary"],
        },
        sort_keys=True,
        ensure_ascii=False,
        default=json_default,
    )


def process_tree_rss_bytes(root_pid: int) -> int:
    """Return resident bytes for a process and every live descendant using ps(1)."""
    try:
        output = subprocess.check_output(["ps", "-axo", "pid=,ppid=,rss="], text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return 0
    parents: dict[int, int] = {}
    rss: dict[int, int] = {}
    for line in output.splitlines():
        fields = line.split()
        if len(fields) != 3:
            continue
        try:
            pid, parent, resident_kb = map(int, fields)
        except ValueError:
            continue
        parents[pid], rss[pid] = parent, resident_kb
    descendants = {int(root_pid)}
    changed = True
    while changed:
        changed = False
        for pid, parent in parents.items():
            if parent in descendants and pid not in descendants:
                descendants.add(pid)
                changed = True
    return sum(rss.get(pid, 0) for pid in descendants) * 1024


def select_safe_worker_count(
    seconds_by_workers: Mapping[str, float | None],
    peak_bytes_by_workers: Mapping[str, int],
    parity_by_workers: Mapping[str, bool],
    cap_bytes: int = BENCHMARK_PROCESS_TREE_RSS_CAP,
) -> tuple[int | None, float | None, list[int]]:
    """Select the smallest parity-verified worker count within the RSS cap and 5% of fastest."""
    safe = {
        int(workers): float(seconds)
        for workers, seconds in seconds_by_workers.items()
        if seconds is not None
        and parity_by_workers.get(str(workers)) is True
        and 0 < int(peak_bytes_by_workers.get(str(workers), 0)) <= int(cap_bytes)
    }
    if not safe:
        return None, None, []
    fastest = min(safe.values())
    eligible = sorted(workers for workers, seconds in safe.items() if seconds <= fastest * 1.05)
    return min(eligible), fastest, eligible


def run_with_process_tree_peak(callable_run: Callable[[], Any]) -> tuple[Any, int]:
    """Run callable_run while sampling total process-tree RSS peak bytes."""
    stop = Event()
    peak = [0]

    def sample() -> None:
        while not stop.is_set():
            peak[0] = max(peak[0], process_tree_rss_bytes(os.getpid()))
            stop.wait(0.5)

    monitor = Thread(target=sample, name="process-tree-rss", daemon=True)
    monitor.start()
    try:
        result = callable_run()
    finally:
        peak[0] = max(peak[0], process_tree_rss_bytes(os.getpid()))
        stop.set()
        monitor.join()
    return result, peak[0]


def write_benchmark_progress(
    path: str | Path,
    snapshot: Mapping[str, Any],
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    *,
    atomic_write_fn: Callable[[str | Path, str], None] = atomic_write,
) -> None:
    """Persist benchmark progress snapshot and notify optional callback."""
    atomic_write_fn(path, json.dumps(snapshot, ensure_ascii=False, indent=2, default=json_default))
    if progress_callback:
        progress_callback(dict(snapshot))


def normalized_order_ref(raw: Any, refs: dict[Any, int]) -> int:
    """Map process-local Backtrader refs to first-seen stable account-local ids."""
    if raw not in refs:
        refs[raw] = len(refs) + 1
    return refs[raw]


def normalize_order_refs(value: Any, refs: dict[Any, int]) -> Any:
    """Copy nested event data while normalizing only ephemeral broker refs."""
    if isinstance(value, dict):
        normalized: dict[Any, Any] = {}
        for key, item in value.items():
            if key == "order_ref":
                normalized[key] = normalized_order_ref(item, refs)
            else:
                normalized[key] = normalize_order_refs(item, refs)
        return normalized
    if isinstance(value, list):
        return [normalize_order_refs(item, refs) for item in value]
    if isinstance(value, tuple):
        return tuple(normalize_order_refs(item, refs) for item in value)
    return value


def account_ledger_payloads(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Full stable per-account signal and Backtrader ledger, with ephemeral refs normalized."""
    accounts: list[dict[str, Any]] = []
    for row in report.get("account_summaries", []):
        account = json.loads(Path(row["account_json"]).read_text(encoding="utf-8"))
        refs: dict[Any, int] = {}
        events: list[Any] = []
        for event in account.get("order_events", []):
            events.append(normalize_order_refs(event, refs))
        accounts.append(
            {
                "code": account.get("code"),
                "kind": account.get("kind"),
                "status": account.get("status"),
                "signals": account.get("signals"),
                "trades": account.get("trades"),
                "daily_equity": account.get("daily_equity"),
                "rejections": account.get("rejections"),
                "order_events": events,
                "ending_equity": account.get("ending_equity"),
                "metrics": account.get("metrics"),
                "accounting_checks": account.get("accounting_checks"),
            }
        )
    accounts.sort(key=lambda account: (str(account.get("kind", "")), str(account.get("code", ""))))
    return accounts


def account_ledger_signature(report: Mapping[str, Any]) -> str:
    """Serialize normalized account ledgers into a canonical JSON signature."""
    return json.dumps(account_ledger_payloads(report), sort_keys=True, ensure_ascii=False, default=json_default)


def signal_event_signature_payload(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return causal pattern identity, frozen geometry, and persisted event data."""
    signal_fields = (
        "signal_date",
        "entry_date",
        "pattern_ids",
        "pattern_types",
        "pattern_tags",
        "patterns",
        "pattern",
        "instance_id",
        "pattern_instance_id",
        "structure_id",
        "boundary_version_id",
        "frozen_boundary",
        "events",
        "event",
        "pattern_events",
        "structure_events",
        "lifecycle_events",
        "event_history",
        "state_history",
        "lifecycle",
    )
    account_event_fields = {
        "events",
        "pattern_events",
        "structure_events",
        "lifecycle_events",
        "event_history",
        "pattern_instances",
        "boundary_instances",
        "instance_events",
        "boundary_events",
    }
    accounts: list[dict[str, Any]] = []
    for row in report.get("account_summaries", []):
        account = json.loads(Path(row["account_json"]).read_text(encoding="utf-8"))
        signals: list[Any] = []
        for signal in account.get("signals", []):
            if not isinstance(signal, dict):
                signals.append(signal)
                continue
            signals.append({key: signal[key] for key in signal_fields if key in signal})
        persisted_events = {
            key: value
            for key, value in account.items()
            if key in account_event_fields or key.endswith(("_events", "_history"))
        }
        refs: dict[Any, int] = {}
        # Match account_ledger_payloads: order_events establish the account-local
        # ref numbering before any other event or signal payload is normalized.
        normalized_events: dict[str, Any] = {}
        if "order_events" in persisted_events:
            normalized_events["order_events"] = normalize_order_refs(persisted_events["order_events"], refs)
        for key in sorted(persisted_events):
            if key == "order_events":
                continue
            normalized_events[key] = normalize_order_refs(persisted_events[key], refs)
        signals = normalize_order_refs(signals, refs)
        accounts.append(
            {
                "kind": account.get("kind", row.get("kind")),
                "code": account.get("code", row.get("code")),
                "signals": signals,
                "persisted_events": normalized_events,
            }
        )
    accounts.sort(key=lambda item: (str(item.get("kind", "")), str(item.get("code", ""))))
    return accounts


def signal_event_signature_sha256(report: Mapping[str, Any]) -> str:
    """Hash canonical signal/event signature payload with SHA-256."""
    payload = json.dumps(
        signal_event_signature_payload(report),
        sort_keys=True,
        ensure_ascii=False,
        default=json_default,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def first_value_difference(reference: Any, candidate: Any, path: str = "$") -> dict[str, Any] | None:
    """Find the first structural or value difference between two JSON-like trees."""
    if type(reference) is not type(candidate):
        return {"path": path, "reference": repr(reference)[:500], "candidate": repr(candidate)[:500]}
    if isinstance(reference, dict):
        for key in sorted(set(reference) | set(candidate)):
            if key not in reference or key not in candidate:
                return {
                    "path": path + "." + str(key),
                    "reference": "<missing>" if key not in reference else "<present>",
                    "candidate": "<missing>" if key not in candidate else "<present>",
                }
            result = first_value_difference(reference[key], candidate[key], path + "." + str(key))
            if result:
                return result
    elif isinstance(reference, list):
        if len(reference) != len(candidate):
            return {"path": path + ".length", "reference": len(reference), "candidate": len(candidate)}
        for index, (left, right) in enumerate(zip(reference, candidate)):
            result = first_value_difference(left, right, "%s[%d]" % (path, index))
            if result:
                return result
    elif reference != candidate:
        return {"path": path, "reference": repr(reference)[:500], "candidate": repr(candidate)[:500]}
    return None


def first_account_ledger_divergence(
    reference_report: Mapping[str, Any],
    candidate_report: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Return the first per-account ledger mismatch between two reports."""
    reference = {(item["kind"], item["code"]): item for item in account_ledger_payloads(reference_report)}
    candidate = {(item["kind"], item["code"]): item for item in account_ledger_payloads(candidate_report)}
    for key in sorted(set(reference) | set(candidate)):
        if key not in reference or key not in candidate:
            return {"kind": key[0], "code": key[1], "difference": "account_missing"}
        diff = first_value_difference(reference[key], candidate[key])
        if diff:
            return {"kind": key[0], "code": key[1], "difference": diff}
    return None


def account_reference_map(report: Mapping[str, Any]) -> dict[tuple[Any, Any], Mapping[str, Any]]:
    """Index report account_summaries by (kind, code)."""
    return {(row.get("kind"), row.get("code")): row for row in report.get("account_summaries", [])}


def compare_account_ledgers(
    reference_report: Mapping[str, Any],
    candidate_report: Mapping[str, Any],
    expected_keys: Sequence[tuple[str, str]] | set[tuple[str, str]],
) -> tuple[bool, dict[str, Any] | None]:
    """Compare all expected account ledgers between reference and candidate reports."""
    reference = account_reference_map(reference_report)
    candidate = account_reference_map(candidate_report)
    expected = set(expected_keys)
    if set(reference) != expected or set(candidate) != expected:
        return False, {
            "difference": "account_set_mismatch",
            "missing_reference": sorted(expected - set(reference)),
            "missing_candidate": sorted(expected - set(candidate)),
            "extra_reference": sorted(set(reference) - expected),
            "extra_candidate": sorted(set(candidate) - expected),
        }
    for key in sorted(expected):
        diff = first_account_ledger_divergence(
            {"account_summaries": [reference[key]]},
            {"account_summaries": [candidate[key]]},
        )
        if diff:
            return False, diff
    return True, None


def all_ledger_checks_pass(report: Mapping[str, Any], expected_count: int) -> bool:
    """Return True when every expected account has valid status and accounting checks."""
    rows = report.get("account_summaries", [])
    return (
        expected_count > 0
        and len(rows) == expected_count
        and all(
            row.get("status") in ("complete", "no_data", "no_bars_before_cutoff")
            and row.get("accounting_checks", {}).get("cash_plus_position_equals_equity") is True
            and row.get("accounting_checks", {}).get("realized_pnl_matches_ending_equity") is True
            for row in rows
        )
    )


def sum_recognition_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Aggregate recognition cache/evaluation counters across account summaries."""
    fields = (
        "boundary_pairs_generated",
        "boundary_pairs_reused",
        "coverage_checks",
        "coverage_reused",
        "candidate_evaluations",
        "candidate_refreshes",
        "pressure_window_builds",
        "pressure_window_cache_hits",
        "date_index_builds",
    )
    return {
        field: sum(int(row.get("recognition_stats", {}).get(field, 0) or 0) for row in rows)
        for field in fields
    }


def benchmark_daily_research(
    universe_path: str | Path,
    output_dir: str | Path,
    root: str | Path | None = None,
    date_to: str | None = None,
    trade_start: str | None = None,
    per_history: int = 2,
    repetitions: int = BENCHMARK_REPETITIONS,
    *,
    load_universe_fn: Callable[..., dict[str, Any]],
    discover_instruments_fn: Callable[[str | Path], Sequence[Any]] = discover_instruments,
    load_bars_fn: Callable[..., dict[str, Any]],
    select_benchmark_members_fn: Callable[..., list[dict[str, Any]]],
    run_daily_research_fn: Callable[..., dict[str, Any]],
    version_metadata_fn: Callable[[], dict[str, Any]],
    client_date_fn: Callable[[], str],
    atomic_write_fn: Callable[[str | Path, str], None] = atomic_write,
    perf_counter_fn: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Benchmark the same short/medium/long history cohort with 1/2/4 workers."""
    universe = load_universe_fn(universe_path)
    resolved_root = Path(root) if root else Path(__file__).resolve().parents[2]
    found = {(item.kind, item.code): item for item in discover_instruments_fn(resolved_root)}
    candidates = [("stock", code) for code in universe["stocks"]] + [("etf", code) for code in universe["etfs"]]
    resolved_date_to = min(iso_date(date_to or client_date_fn()), client_date_fn())
    resolved_output = Path(output_dir) / "benchmark"
    resolved_output.mkdir(parents=True, exist_ok=True)
    cohort_path = resolved_output / "cohort-v2.json"
    scan_started = perf_counter_fn()
    if cohort_path.exists():
        cohort_doc = json.loads(cohort_path.read_text(encoding="utf-8"))
        if (
            cohort_doc.get("universe_id") != universe.get("id")
            or cohort_doc.get("selection_version") != BENCHMARK_SELECTION_VERSION
        ):
            raise ValueError("saved benchmark cohort belongs to another universe")
        cohort = cohort_doc["symbols"]
        cohort_size = int(cohort_doc.get("per_history", per_history))
    else:
        records: list[dict[str, Any]] = []
        for kind, code in candidates:
            instrument = found.get((kind, code))
            if instrument is None:
                continue
            data = load_bars_fn(instrument, root=resolved_root)
            bars = data["bars"]
            if bars.empty:
                continue
            dates = pd.to_datetime(bars["date"], errors="coerce").dropna()
            count = int((dates.dt.normalize() <= pd.Timestamp(resolved_date_to)).sum())
            band = "short" if count <= 260 else ("medium" if count <= 780 else "long")
            records.append(
                {
                    "kind": kind,
                    "code": code,
                    "history_band": band,
                    "sessions": count,
                    "data_revision": data["data_revision"],
                }
            )
        cohort = select_benchmark_members_fn(records, per_history=per_history)
        cohort_size = int(per_history)
        cohort_doc = {
            "universe_id": universe.get("id"),
            "per_history": int(per_history),
            "selection_version": BENCHMARK_SELECTION_VERSION,
            "target_sessions": BENCHMARK_TARGET_SESSIONS,
            "history_bands_sessions": {"short": "1-260", "medium": "261-780", "long": "781+"},
            "symbols": cohort,
        }
        atomic_write_fn(cohort_path, json.dumps(cohort_doc, ensure_ascii=False, indent=2))
    missing_bands = [
        band for band in ("short", "medium", "long") if not any(member["history_band"] == band for member in cohort)
    ]
    benchmark_id = uuid4().hex
    codes = [(member["kind"], member["code"]) for member in cohort]
    rep_count = max(2, int(repetitions))
    runs: dict[int, list[dict[str, Any]]] = {worker_count: [] for worker_count in (1, 2, 4)}
    parity_by_repetition: dict[str, dict[str, bool]] = {}
    for repetition in range(1, rep_count + 1):
        round_runs: dict[int, dict[str, Any]] = {}
        for worker_count in (1, 2, 4):
            run = run_daily_research_fn(
                universe_path,
                resolved_output / benchmark_id / ("repeat-%02d" % repetition) / ("workers-%d" % worker_count),
                date_to=resolved_date_to,
                trade_start=trade_start,
                workers=worker_count,
                root=resolved_root,
                symbols=codes,
            )
            runs[worker_count].append(run)
            round_runs[worker_count] = run
        baseline = result_signature(round_runs[1])
        parity_by_repetition[str(repetition)] = {
            str(worker_count): result_signature(round_runs[worker_count]) == baseline for worker_count in (2, 4)
        }
    parity = {
        str(worker_count): all(checks[str(worker_count)] for checks in parity_by_repetition.values())
        for worker_count in (2, 4)
    }
    accounting_ok = all(
        account.get("status") in ("complete", "no_data", "no_bars_before_cutoff")
        and check.get("cash_plus_position_equals_equity") is True
        and check.get("realized_pnl_matches_ending_equity") is True
        for worker_runs in runs.values()
        for run in worker_runs
        for account in run["account_summaries"]
        for check in [account.get("accounting_checks", {})]
    )
    frozen_revisions = {(member["kind"], member["code"]): member.get("data_revision") for member in cohort}
    revisions_match = all(
        account.get("provenance", {}).get("data_revision") == frozen_revisions.get((account["kind"], account["code"]))
        for worker_runs in runs.values()
        for run in worker_runs
        for account in run["account_summaries"]
    )
    run_summaries: dict[str, dict[str, Any]] = {}
    per_band_seconds: dict[str, dict[str, float]] = {str(count): {} for count in (1, 2, 4)}
    for worker_count, worker_runs in runs.items():
        seconds_samples = [float(run["timings"]["total_seconds"]) for run in worker_runs]
        last_run = worker_runs[-1]
        run_summaries[str(worker_count)] = {
            "seconds": median(seconds_samples),
            "seconds_samples": seconds_samples,
            "signal_count": last_run["summary"]["signal_count"],
            "trade_count": last_run["summary"]["trade_count"],
            "account_count": last_run["summary"]["account_count"],
        }
        for band in ("short", "medium", "long"):
            codes_in_band = {(member["kind"], member["code"]) for member in cohort if member["history_band"] == band}
            band_samples = [
                sum(
                    account.get("timings", {}).get("recognition_seconds", 0.0)
                    + account.get("timings", {}).get("backtrader_seconds", 0.0)
                    for account in run["account_summaries"]
                    if (account["kind"], account["code"]) in codes_in_band
                )
                for run in worker_runs
            ]
            per_band_seconds[str(worker_count)][band] = median(band_samples)
        run_summaries[str(worker_count)]["per_history_seconds"] = per_band_seconds[str(worker_count)]
    totals = {str(count): run_summaries[str(count)]["seconds"] for count in (1, 2, 4)}
    parity_passed = not missing_bands and all(parity.values()) and accounting_ok and revisions_match
    result = {
        "status": "complete" if parity_passed else "insufficient_cohorts" if missing_bands else "parity_failed",
        "parity_passed": parity_passed,
        "universe_id": universe.get("id"),
        "date_to": resolved_date_to,
        "versions": version_metadata_fn(),
        "benchmark_protocol_version": BENCHMARK_PROTOCOL_VERSION,
        "repetitions": rep_count,
        "history_bands_sessions": {"short": "1-260", "medium": "261-780", "long": "781+"},
        "per_history_cohort": cohort_size,
        "cohort": cohort,
        "history_scan_seconds": perf_counter_fn() - scan_started,
        "runs": run_summaries,
        "median_seconds_by_worker_count": totals,
        "parity_by_worker_count": parity,
        "accounting_checks_passed": accounting_ok,
        "parity_by_repetition": parity_by_repetition,
        "data_revisions_match_frozen_cohort": revisions_match,
        "recommended_workers": select_benchmark_workers(totals["1"], totals["2"], totals["4"])
        if parity_passed
        else None,
        "error": (
            ("benchmark cohorts missing: " + ", ".join(missing_bands))
            if missing_bands
            else (None if parity_passed else "worker outputs, frozen revisions or accounting checks differ")
        ),
    }
    atomic_write_fn(resolved_output / "benchmark.json", json.dumps(result, ensure_ascii=False, indent=2))
    return result


def benchmark_current_v8_pool(
    universe_path: str | Path,
    output_dir: str | Path,
    root: str | Path | None = None,
    date_to: str = "2026-10-30",
    trade_start: str | None = None,
    cohort_path: str | Path | None = None,
    cases_path: str | Path | None = None,
    archive_reference_path: str | Path | None = None,
    snapshot_reference_path: str | Path | None = None,
    repetitions: int = 1,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    *,
    load_universe_fn: Callable[..., dict[str, Any]],
    discover_instruments_fn: Callable[[str | Path], Sequence[Any]] = discover_instruments,
    load_bars_fn: Callable[..., dict[str, Any]],
    run_daily_research_fn: Callable[..., dict[str, Any]],
    run_with_process_tree_peak_fn: Callable[[Callable[[], Any]], tuple[Any, int]] = run_with_process_tree_peak,
    version_metadata_fn: Callable[[], dict[str, Any]],
    client_date_fn: Callable[[], str],
    atomic_write_fn: Callable[[str | Path, str], None] = atomic_write,
    perf_counter_fn: Callable[[], float] = time.perf_counter,
    strategy_version: str = STRATEGY_VERSION,
) -> dict[str, Any]:
    """Benchmark boundary-first against 33 archived and 3 snapshot reference ledgers."""
    universe = load_universe_fn(universe_path)
    resolved_root = Path(root) if root else Path(__file__).resolve().parents[2]
    base = Path(output_dir) / "benchmark"
    base.mkdir(parents=True, exist_ok=True)
    resolved_cohort_path = Path(cohort_path) if cohort_path else base / "cohort-v3.json"
    resolved_cases_path = Path(cases_path) if cases_path else base / "regression-cases-v3.json"
    resolved_archive_path = (
        Path(archive_reference_path)
        if archive_reference_path
        else Path(__file__).resolve().parents[2] / "reports" / "daily-research" / "full-20261104-v8-thread2-boundary"
    )
    if snapshot_reference_path is None:
        raise ValueError("snapshot reference report for 600108/159718/516630 is required")
    resolved_snapshot_path = Path(snapshot_reference_path)
    cohort_doc = json.loads(resolved_cohort_path.read_text(encoding="utf-8"))
    cases_doc = json.loads(resolved_cases_path.read_text(encoding="utf-8"))
    if (
        cohort_doc.get("universe_id") != universe.get("id")
        or cohort_doc.get("selection_version") != "fixed-universe-stratified-v1"
        or cases_doc.get("universe_id") != universe.get("id")
    ):
        raise ValueError("cohort and regression manifests must match the production universe")
    archive_report = json.loads((resolved_archive_path / "daily-research.json").read_text(encoding="utf-8"))
    snapshot_report = json.loads((resolved_snapshot_path / "daily-research.json").read_text(encoding="utf-8"))
    resolved_date_to = min(iso_date(date_to), client_date_fn())
    expected_version = {
        "strategy_version": strategy_version,
        "recognizer_version": RECOGNIZER_VERSION,
        "source_rule_version": str(MAIN_RULES.get("source_rule_version", "unknown")),
    }
    for label, report in (("archive", archive_report), ("snapshot", snapshot_report)):
        if report.get("status") != "complete" or report.get("date_to") != resolved_date_to:
            raise ValueError("%s reference must be complete at cutoff %s" % (label, resolved_date_to))
        if report.get("parameters", {}).get("trade_start") != trade_start:
            raise ValueError("%s reference trade_start does not match the benchmark" % label)
        if any(report.get(key) != value for key, value in expected_version.items()):
            raise ValueError("%s reference versions do not match the current strategy/rules" % label)
    cohort, cases = cohort_doc.get("symbols", []), cases_doc.get("symbols", [])
    if len(cohort) != 24 or len(cases) != 3:
        raise ValueError("benchmark requires the frozen 24-member cohort and three external cases")
    fixed = {("stock", code) for code in universe["stocks"]} | {("etf", code) for code in universe["etfs"]}
    cohort_keys = {(row["kind"], row["code"]) for row in cohort}
    case_keys = {(row["kind"], row["code"]) for row in cases}
    if len(cohort_keys) != 24 or not cohort_keys <= fixed:
        raise ValueError("cohort must contain 24 unique symbols from the fixed universe")
    if case_keys != {("stock", "600108"), ("etf", "159718"), ("etf", "516630")}:
        raise ValueError("external regression set must be 600108/159718/516630")
    frozen_revisions = {
        (row["kind"], row["code"]): row.get("data_revision") for row in cohort + cases if row.get("data_revision")
    }
    archive_rows = account_reference_map(archive_report)
    snapshot_rows = account_reference_map(snapshot_report)
    top10 = sorted(
        archive_report.get("account_summaries", []),
        key=lambda row: (
            -float(row.get("timings", {}).get("recognition_seconds", 0.0)),
            row.get("kind", ""),
            row.get("code", ""),
        ),
    )[:10]
    top10_keys = {(row["kind"], row["code"]) for row in top10}
    expected_keys = cohort_keys | case_keys | top10_keys
    if len(expected_keys) != 36 or len(expected_keys - case_keys) != 33:
        raise ValueError("expected 36 unique records from cohort, top-10 and external cases")
    if not (expected_keys - case_keys) <= set(archive_rows) or not case_keys <= set(snapshot_rows):
        raise ValueError("reference reports do not cover the exact 36-symbol set")
    reference_rows: dict[tuple[str, str], dict[str, Any]] = {}
    for key in sorted(expected_keys):
        row = (snapshot_rows if key in case_keys else archive_rows)[key]
        source_report = snapshot_report if key in case_keys else archive_report
        if (
            row.get("recognizer") != "boundary_first"
            or any(row.get(name) != value for name, value in expected_version.items())
            or row.get("engine_version") != source_report.get("engine_version")
        ):
            raise ValueError("reference account semantic versions are inconsistent for %s:%s" % key)
        frozen_revision = frozen_revisions.get(key)
        if frozen_revision and row.get("provenance", {}).get("data_revision") != frozen_revision:
            raise ValueError("reference revision does not match its frozen manifest for %s:%s" % key)
        account_path = Path(row.get("account_json", ""))
        expected_dir = resolved_snapshot_path if key in case_keys else resolved_archive_path
        expected_path = expected_dir / "accounts" / ("%s-%s.json" % (key[0], re.sub(r"[^A-Za-z0-9_-]", "_", key[1])))
        if account_path.resolve() != expected_path.resolve() or not expected_path.is_file():
            raise ValueError("reference account path is not the expected frozen artifact: %s:%s" % key)
        if row.get("provenance", {}).get("used_last_date") != resolved_date_to:
            raise ValueError("reference account cutoff mismatch for %s:%s" % key)
        reference_rows[key] = dict(row)
    instruments = {(item.kind, item.code): item for item in discover_instruments_fn(resolved_root)}
    missing: list[tuple[str, str]] = []
    changed: list[dict[str, Any]] = []
    for key, row in reference_rows.items():
        instrument = instruments.get(key)
        if instrument is None:
            missing.append(key)
            continue
        stat = Path(instrument.path).stat()
        current = "mtime_ns:%d,size:%d" % (stat.st_mtime_ns, stat.st_size)
        frozen = row.get("provenance", {}).get("data_revision")
        if frozen != current:
            changed.append({"kind": key[0], "code": key[1], "frozen": frozen, "current": current})
    if missing or changed:
        raise ValueError("reference inputs changed: " + json.dumps({"missing": missing, "changed": changed}))
    reference_manifest: dict[str, Any] = {
        "protocol": "daily-v8-2atr-36-reference-v1",
        "status": "validated",
        "date_to": resolved_date_to,
        "references": [
            {
                "kind": key[0],
                "code": key[1],
                "source": "snapshot" if key in case_keys else "archive",
                "account_path": reference_rows[key]["account_json"],
                "data_revision": reference_rows[key]["provenance"]["data_revision"],
                "used_last_date": reference_rows[key]["provenance"]["used_last_date"],
                "recognition_seconds": reference_rows[key].get("timings", {}).get("recognition_seconds"),
            }
            for key in sorted(expected_keys)
        ],
        "archive_versions": {
            key: archive_report.get(key)
            for key in ("strategy_version", "recognizer_version", "engine_version", "source_rule_version")
        },
        "snapshot_versions": {
            key: snapshot_report.get(key)
            for key in ("strategy_version", "recognizer_version", "engine_version", "source_rule_version")
        },
        "top10_by_archive_recognition_seconds": [
            {
                "kind": row["kind"],
                "code": row["code"],
                "recognition_seconds": row.get("timings", {}).get("recognition_seconds"),
            }
            for row in top10
        ],
    }
    reference_report = {"account_summaries": [reference_rows[key] for key in sorted(expected_keys)]}
    if not all_ledger_checks_pass(reference_report, len(expected_keys)):
        raise ValueError("one or more frozen reference account ledgers failed their accounting checks")
    symbols = sorted(expected_keys)
    dispatch_sessions: dict[tuple[str, str], int] = {}
    cutoff = pd.Timestamp(resolved_date_to)
    for key in expected_keys:
        bars = load_bars_fn(instruments[key], root=resolved_root)["bars"]
        cutoff_dates = pd.to_datetime(bars["date"], errors="coerce").dt.normalize()
        dispatch_sessions[key] = int((cutoff_dates <= cutoff).sum())
    reference_manifest["dispatch_sessions_by_account"] = {
        "%s:%s" % key: dispatch_sessions[key] for key in sorted(dispatch_sessions)
    }
    benchmark_id = uuid4().hex
    run_root = base / benchmark_id
    run_root.mkdir(parents=True, exist_ok=False)
    manifest_path = run_root / "parity-reference-manifest.json"
    progress_path = run_root / "progress.json"

    def report_progress(snapshot: Mapping[str, Any]) -> None:
        write_benchmark_progress(
            progress_path,
            {"benchmark_id": benchmark_id, "status": "running", **snapshot},
            progress_callback,
            atomic_write_fn=atomic_write_fn,
        )

    atomic_write_fn(manifest_path, json.dumps(reference_manifest, ensure_ascii=False, indent=2))
    repetition_count = max(1, int(repetitions))
    worker_runs: dict[str, list[dict[str, Any]]] = {}
    details: dict[str, dict[str, Any]] = {}
    worker_parity: dict[str, list[bool]] = {}
    worker_divergence: dict[str, list[dict[str, Any] | None]] = {}
    peaks: dict[str, list[int]] = {}
    wall_samples: dict[str, list[float]] = {}
    candidate_parity = True
    run_error: str | None = None
    reference_ledger_sha256 = hashlib.sha256(account_ledger_signature(reference_report).encode("utf-8")).hexdigest()
    worker_counts_to_run = BENCHMARK_WORKER_COUNTS
    for workers in worker_counts_to_run:
        worker_runs[str(workers)] = []
        worker_parity[str(workers)] = []
        worker_divergence[str(workers)] = []
        peaks[str(workers)] = []
        wall_samples[str(workers)] = []
        for repetition in range(1, repetition_count + 1):
            report_progress(
                {
                    "stage": "worker_benchmark",
                    "completed": sum(len(v) for v in worker_runs.values()),
                    "total": repetition_count * len(worker_counts_to_run),
                    "workers": workers,
                    "repetition": repetition,
                }
            )
            label = "boundary-first-workers-%d-repeat-%02d" % (workers, repetition)
            started = perf_counter_fn()
            try:
                run, peak = run_with_process_tree_peak_fn(
                    lambda workers=workers, label=label: run_daily_research_fn(
                        universe_path,
                        run_root / label,
                        date_to=resolved_date_to,
                        trade_start=trade_start,
                        workers=workers,
                        root=resolved_root,
                        symbols=symbols,
                        recognizer="boundary_first",
                        execution_mode="spawn",
                        dispatch_sessions=dispatch_sessions,
                        signal_cache_dir=None,
                        recognition_config=None,
                    )
                )
            except Exception as exc:
                run_error = "%s: %s" % (type(exc).__name__, exc)
                candidate_parity = False
                report_progress(
                    {
                        "stage": "worker_failed",
                        "completed": sum(len(v) for v in worker_runs.values()),
                        "total": repetition_count * len(worker_counts_to_run),
                        "workers": workers,
                        "repetition": repetition,
                        "error": run_error,
                    }
                )
                break
            wall = perf_counter_fn() - started
            parity, divergence = compare_account_ledgers(reference_report, run, expected_keys)
            checks = all_ledger_checks_pass(run, len(expected_keys))
            revisions_ok = (
                all(
                    row.get("provenance", {}).get("data_revision")
                    == reference_rows[(row["kind"], row["code"])].get("provenance", {}).get("data_revision")
                    and row.get("provenance", {}).get("used_last_date") == resolved_date_to
                    for row in run.get("account_summaries", [])
                )
                and len(run.get("account_summaries", [])) == len(expected_keys)
            )
            worker_runs[str(workers)].append(run)
            worker_parity[str(workers)].append(parity)
            worker_divergence[str(workers)].append(divergence)
            peaks[str(workers)].append(peak)
            wall_samples[str(workers)].append(wall)
            details[str(workers)] = {
                "seconds_samples": wall_samples[str(workers)],
                "reported_total_seconds_samples": [
                    float(item["timings"]["total_seconds"]) for item in worker_runs[str(workers)]
                ],
                "sample_count": len(worker_runs[str(workers)]),
                "process_tree_peak_bytes_samples": peaks[str(workers)],
                "process_tree_peak_bytes": max(peaks[str(workers)], default=0),
                "memory_status": (
                    "unverified"
                    if max(peaks[str(workers)], default=0) <= 0
                    else "pass"
                    if max(peaks[str(workers)]) <= BENCHMARK_PROCESS_TREE_RSS_CAP
                    else "exceeds_limit"
                ),
                "ledger_parity_passed": all(worker_parity[str(workers)]),
                "parity_passed": all(worker_parity[str(workers)]),
                "first_divergence": next((item for item in worker_divergence[str(workers)] if item), None),
                "accounting_checks_passed": checks,
                "data_revisions_match_references": revisions_ok,
                "account_count": run.get("summary", {}).get("account_count", 0),
                "signal_count": run.get("summary", {}).get("signal_count", 0),
                "trade_count": run.get("summary", {}).get("trade_count", 0),
                "recognition_stats_totals": sum_recognition_stats(run.get("account_summaries", [])),
                "recognition_stats_by_account": {
                    "%s:%s" % (row["kind"], row["code"]): row.get("recognition_stats", {})
                    for row in run.get("account_summaries", [])
                },
                "ledger_signature_sha256": hashlib.sha256(account_ledger_signature(run).encode("utf-8")).hexdigest(),
                "run_report_path": run.get("artifacts", {}).get("json_path"),
            }
            report_progress(
                {
                    "stage": "worker_complete",
                    "completed": sum(len(v) for v in worker_runs.values()),
                    "total": repetition_count * len(worker_counts_to_run),
                    "workers": workers,
                    "repetition": repetition,
                    "ledger_parity_passed": parity,
                    "memory_status": details[str(workers)]["memory_status"],
                }
            )
            if workers == BENCHMARK_WORKER_COUNTS[0] and not (parity and checks and revisions_ok):
                candidate_parity = False
                break
        if not candidate_parity:
            break
    seconds = {key: median(value) if value else None for key, value in wall_samples.items()}
    parity_by_worker = {key: bool(worker_parity[key]) and all(worker_parity[key]) for key in worker_parity}
    accounting_by_worker = {
        key: bool(details.get(key, {}).get("accounting_checks_passed")) for key in worker_parity
    }
    revisions_by_worker = {
        key: bool(details.get(key, {}).get("data_revisions_match_references")) for key in worker_parity
    }
    eligible_peaks = {key: details[key]["process_tree_peak_bytes"] for key in details}
    selected, fastest, eligible = select_safe_worker_count(
        seconds,
        eligible_peaks,
        {
            key: parity_by_worker[key] and accounting_by_worker[key] and revisions_by_worker[key]
            for key in worker_parity
        },
    )
    all_runs_pass = all(
        parity_by_worker.get(str(w), False)
        and accounting_by_worker.get(str(w), False)
        and revisions_by_worker.get(str(w), False)
        for w in worker_counts_to_run
    )
    status = (
        "complete"
        if selected is not None and all_runs_pass
        else (
            "run_failed"
            if run_error
            else "parity_failed"
            if not all(parity_by_worker.values())
            else "memory_unverified"
            if any(details.get(str(w), {}).get("memory_status") == "unverified" for w in worker_counts_to_run)
            else "incomplete"
        )
    )
    result: dict[str, Any] = {
        "status": status,
        "benchmark_id": benchmark_id,
        "benchmark_protocol_version": BENCHMARK_PROTOCOL_VERSION,
        "universe_id": universe["id"],
        "date_to": resolved_date_to,
        "versions": version_metadata_fn(),
        "reference_manifest_path": str(manifest_path.resolve()),
        "reference_count": len(expected_keys),
        "archive_reference_count": 33,
        "snapshot_reference_count": 3,
        "top10_selection": "archive recognition_seconds descending",
        "reference_ledger_signature_sha256": reference_ledger_sha256,
        "worker_counts": details,
        "worker_wall_seconds": seconds,
        "candidate_parity_passed": all(parity_by_worker.values()) and all_runs_pass,
        "repetitions_per_configuration": repetition_count,
        "fastest_worker_seconds": fastest,
        "fastest_plus_5_percent_workers": eligible,
        "recommended_recognizer": "boundary_first" if status == "complete" else None,
        "recommended_workers": selected if status == "complete" else None,
        "process_tree_memory_cap_bytes": BENCHMARK_PROCESS_TREE_RSS_CAP,
        "archive_versions": {
            key: archive_report.get(key)
            for key in ("strategy_version", "recognizer_version", "engine_version", "source_rule_version")
        },
        "data_revisions_match_references": all(revisions_by_worker.values()),
        "ledger_parity_passed": all(parity_by_worker.values()),
        "parity_passed": status == "complete" and all(parity_by_worker.values()),
        "accounting_checks_passed": all(accounting_by_worker.values()),
        "error": None if status == "complete" else run_error or "one or more parity, input, accounting or memory gates failed",
    }
    result_path = run_root / "benchmark-result.json"
    result["report_path"] = str(result_path.resolve())
    atomic_write_fn(result_path, json.dumps(result, ensure_ascii=False, indent=2, default=json_default))
    write_benchmark_progress(
        progress_path,
        {
            "benchmark_id": benchmark_id,
            "status": status,
            "stage": "report_written",
            "completed": sum(len(value) for value in worker_runs.values()),
            "total": repetition_count * len(worker_counts_to_run),
            "report_path": str(result_path.resolve()),
        },
        progress_callback,
        atomic_write_fn=atomic_write_fn,
    )
    return result


def benchmark_engine_pool(
    universe_path: str | Path,
    output_dir: str | Path,
    root: str | Path | None = None,
    date_to: str = "2026-11-01",
    trade_start: str | None = None,
    cohort_path: str | Path | None = None,
    cases_path: str | Path | None = None,
    repetitions: int = BENCHMARK_ENGINE_REPETITIONS,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    reference_path: str | Path | None = None,
    *,
    load_universe_fn: Callable[..., dict[str, Any]],
    discover_instruments_fn: Callable[[str | Path], Sequence[Any]] = discover_instruments,
    run_daily_research_fn: Callable[..., dict[str, Any]],
    run_with_process_tree_peak_fn: Callable[[Callable[[], Any]], tuple[Any, int]] = run_with_process_tree_peak,
    version_metadata_fn: Callable[[], dict[str, Any]],
    client_date_fn: Callable[[], str],
    atomic_write_fn: Callable[[str | Path, str], None] = atomic_write,
    strategy_version: str = STRATEGY_VERSION,
) -> dict[str, Any]:
    """Check v7/boundary-first parity, then measure the exact frozen 24-member cohort."""
    universe = load_universe_fn(universe_path)
    resolved_root = Path(root) if root else Path(__file__).resolve().parents[2]
    base = Path(output_dir) / "benchmark"
    base.mkdir(parents=True, exist_ok=True)
    resolved_cohort_path = Path(cohort_path) if cohort_path else base / "cohort-v3.json"
    resolved_cases_path = Path(cases_path) if cases_path else base / "regression-cases-v3.json"
    cohort_doc = json.loads(resolved_cohort_path.read_text(encoding="utf-8"))
    cases_doc = json.loads(resolved_cases_path.read_text(encoding="utf-8"))
    if (
        cohort_doc.get("universe_id") != universe.get("id")
        or cohort_doc.get("selection_version") != "fixed-universe-stratified-v1"
    ):
        raise ValueError("fixed 24-member benchmark cohort does not match the production universe")
    if cases_doc.get("universe_id") != universe.get("id"):
        raise ValueError("regression cases do not match the production universe")
    cohort = cohort_doc.get("symbols", [])
    cases = cases_doc.get("symbols", [])
    if len(cohort) != 24 or len({(x["kind"], x["code"]) for x in cohort}) != 24 or len(cases) != 3:
        raise ValueError("benchmark protocol requires 24 cohort symbols and three regression cases")
    fixed_symbols = {("stock", code) for code in universe["stocks"]} | {("etf", code) for code in universe["etfs"]}
    cohort_symbols = {(x["kind"], x["code"]) for x in cohort}
    if not cohort_symbols <= fixed_symbols:
        raise ValueError("all 24 benchmark cohort members must come from the frozen 800/200 universe")
    band_counts = {
        band: sum(item.get("history_band") == band for item in cohort) for band in ("short", "medium", "long")
    }
    longest = cohort_doc.get("rules", {}).get("longest_in_fixed_universe", {})
    if band_counts != {"short": 8, "medium": 8, "long": 8} or any(
        (kind, longest.get(kind, {}).get("code")) not in cohort_symbols for kind in ("stock", "etf")
    ):
        raise ValueError("cohort must be stratified 8/8/8 and include the longest stock and ETF")
    required_cases = {("stock", "600108"), ("etf", "159718"), ("etf", "516630")}
    case_symbols = {(x["kind"], x["code"]) for x in cases}
    if case_symbols != required_cases or case_symbols & fixed_symbols or case_symbols & cohort_symbols:
        raise ValueError("regression cases must be 600108, 159718 and 516630")
    resolved_date_to = min(iso_date(date_to), client_date_fn())
    if resolved_date_to != cohort_doc.get("date_to") or resolved_date_to != cases_doc.get("date_to"):
        raise ValueError("benchmark cutoff must match the frozen cohort and regression cases")
    found = {(item.kind, item.code): item for item in discover_instruments_fn(resolved_root)}
    frozen = {(item["kind"], item["code"]): item.get("data_revision") for item in cohort + cases}
    missing = [key for key in frozen if key not in found]
    changed: list[dict[str, Any]] = []
    for key, revision in frozen.items():
        instrument = found.get(key)
        if instrument is None:
            continue
        stat = Path(instrument.path).stat()
        current_revision = "mtime_ns:%d,size:%d" % (stat.st_mtime_ns, stat.st_size)
        if revision and current_revision != revision:
            changed.append({"kind": key[0], "code": key[1], "frozen": revision, "current": current_revision})
    if missing or changed:
        raise ValueError(
            "frozen benchmark inputs changed or disappeared: %s"
            % json.dumps({"missing": missing, "changed": changed}, ensure_ascii=False)
        )
    benchmark_id = uuid4().hex
    run_root = base / benchmark_id
    run_root.mkdir(parents=True, exist_ok=True)
    progress_path = run_root / "progress.json"

    def report_progress(snapshot: Mapping[str, Any]) -> None:
        write_benchmark_progress(
            progress_path,
            {"benchmark_id": benchmark_id, "status": "running", **snapshot},
            progress_callback,
            atomic_write_fn=atomic_write_fn,
        )

    all_symbols = [(x["kind"], x["code"]) for x in cohort + cases]
    reference_symbols = [(x["kind"], x["code"]) for x in cohort]
    dispatch_sessions = {(x["kind"], x["code"]): int(x["sessions"]) for x in cohort + cases}
    report_progress({"stage": "v7_serial_reference", "completed": 0, "total": 2})
    resolved_reference_path = (
        Path(reference_path)
        if reference_path
        else base / ("reference-v7-27-%s-rerun" % resolved_date_to.replace("-", ""))
    )
    reference_report_path = resolved_reference_path / "daily-research.json"
    reused_reference = False
    if reference_report_path.exists():
        candidate = json.loads(reference_report_path.read_text(encoding="utf-8"))
        manifest_path = resolved_reference_path / "run-manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        rows = candidate.get("account_summaries", [])
        revisions_ok = all(
            row.get("provenance", {}).get("data_revision") == frozen.get((row.get("kind"), row.get("code")))
            for row in rows
        )
        expected, present = set(all_symbols), {(row.get("kind"), row.get("code")) for row in rows}
        expected_source_rule = str(MAIN_RULES.get("source_rule_version", "unknown"))
        paths_ok = all(
            Path(row.get("account_json", "")).resolve()
            == (
                resolved_reference_path
                / "accounts"
                / ("%s-%s.json" % (row.get("kind"), re.sub(r"[^A-Za-z0-9_-]", "_", row.get("code", ""))))
            ).resolve()
            and Path(row.get("account_json", "")).is_file()
            for row in rows
        )
        if (
            candidate.get("status") == "complete"
            and manifest.get("status") == "complete"
            and candidate.get("date_to") == resolved_date_to
            and candidate.get("recognizer") == "v7"
            and present == expected
            and revisions_ok
            and candidate.get("summary", {}).get("account_count") == len(expected)
            and paths_ok
            and candidate.get("parameters", {}).get("trade_start") == trade_start
            and candidate.get("strategy_version") == strategy_version
            and candidate.get("recognizer_version") == RECOGNIZER_VERSION
            and candidate.get("engine_version") == ENGINE_VERSION
            and candidate.get("source_rule_version") == expected_source_rule
            and manifest.get("parameters", {}).get("date_to") == resolved_date_to
            and manifest.get("parameters", {}).get("workers") == 1
            and manifest.get("parameters", {}).get("recognizer") == "v7"
            and manifest.get("parameters", {}).get("trade_start") == trade_start
            and manifest.get("strategy_version") == strategy_version
            and manifest.get("recognizer_version") == RECOGNIZER_VERSION
            and manifest.get("engine_version") == ENGINE_VERSION
            and manifest.get("source_rule_version") == expected_source_rule
            and Path(candidate.get("artifacts", {}).get("account_directory", "")).resolve()
            == (resolved_reference_path / "accounts").resolve()
        ):
            v7 = candidate
            v7_peak = int(candidate.get("memory", {}).get("rss_peak_bytes", 0))
            reused_reference = True
        else:
            raise ValueError("existing v7 reference report does not match frozen cohort, revisions or cutoff")
    else:
        v7, v7_peak = run_with_process_tree_peak_fn(
            lambda: run_daily_research_fn(
                universe_path,
                run_root / "v7-serial-27",
                date_to=resolved_date_to,
                trade_start=trade_start,
                workers=1,
                root=resolved_root,
                symbols=all_symbols,
                recognizer="v7",
                execution_mode="in_process",
                dispatch_sessions=dispatch_sessions,
            )
        )
    report_progress({"stage": "boundary_first_serial_parity", "completed": 1, "total": 2})
    boundary_serial, boundary_peak = run_with_process_tree_peak_fn(
        lambda: run_daily_research_fn(
            universe_path,
            run_root / "boundary-first-serial-27",
            date_to=resolved_date_to,
            trade_start=trade_start,
            workers=1,
            root=resolved_root,
            symbols=all_symbols,
            recognizer="boundary_first",
            execution_mode="in_process",
            dispatch_sessions=dispatch_sessions,
        )
    )
    parity_27 = result_signature(v7) == result_signature(boundary_serial)
    first_divergence_27: dict[str, Any] | None = None
    if not parity_27:
        first_divergence_27 = first_account_ledger_divergence(v7, boundary_serial)
        if first_divergence_27 is None:
            diff = (
                first_value_difference(v7.get("trades"), boundary_serial.get("trades"), "$.trades")
                or first_value_difference(v7.get("daily_equity"), boundary_serial.get("daily_equity"), "$.daily_equity")
                or first_value_difference(v7.get("summary"), boundary_serial.get("summary"), "$.summary")
            )
            first_divergence_27 = {"scope": "aggregate", "difference": diff}
    reference_ledger = account_ledger_signature(v7)
    cohort_v7_ledger = account_ledger_signature(
        {
            **v7,
            "account_summaries": [
                row for row in v7["account_summaries"] if (row["kind"], row["code"]) in set(reference_symbols)
            ],
        }
    )
    v7_rows = {(row["kind"], row["code"]): row for row in v7["account_summaries"]}
    boundary_rows = {(row["kind"], row["code"]): row for row in boundary_serial["account_summaries"]}
    recognition_comparison: dict[str, dict[str, Any]] = {}
    cache_fields = (
        "boundary_pairs_generated",
        "boundary_pairs_reused",
        "coverage_checks",
        "coverage_reused",
        "candidate_evaluations",
        "candidate_refreshes",
    )
    cache_totals = {field: 0 for field in cache_fields}
    for key in sorted(set(v7_rows) | set(boundary_rows)):
        reference_row, boundary_row = v7_rows.get(key, {}), boundary_rows.get(key, {})
        diff = first_account_ledger_divergence(
            {"account_summaries": [reference_row]} if reference_row else {"account_summaries": []},
            {"account_summaries": [boundary_row]} if boundary_row else {"account_summaries": []},
        )
        v7_seconds = float(reference_row.get("timings", {}).get("recognition_seconds", 0.0))
        boundary_seconds = float(boundary_row.get("timings", {}).get("recognition_seconds", 0.0))
        stats = boundary_row.get("recognition_stats", {})
        recognition_comparison["%s:%s" % key] = {
            "v7_recognition_seconds": v7_seconds,
            "boundary_first_recognition_seconds": boundary_seconds,
            "recognition_speedup": v7_seconds / boundary_seconds if boundary_seconds else None,
            "v7_signal_count": reference_row.get("signal_count"),
            "boundary_first_signal_count": boundary_row.get("signal_count"),
            "v7_trade_count": reference_row.get("trade_count"),
            "boundary_first_trade_count": boundary_row.get("trade_count"),
            "ledger_parity": diff is None,
            "first_difference": diff,
            "boundary_first_engine_stats": stats,
        }
        for field in cache_fields:
            cache_totals[field] += int(stats.get(field, 0) or 0)
    revision_matches = all(
        row.get("provenance", {}).get("data_revision") == frozen.get((row["kind"], row["code"]))
        for row in v7["account_summaries"] + boundary_serial["account_summaries"]
    )

    def ledger_checks_ok(report: Mapping[str, Any]) -> bool:
        return all(
            account.get("status") in ("complete", "no_data", "no_bars_before_cutoff")
            and account.get("accounting_checks", {}).get("cash_plus_position_equals_equity") is True
            and account.get("accounting_checks", {}).get("realized_pnl_matches_ending_equity") is True
            for account in report["account_summaries"]
        )

    accounting_ok = ledger_checks_ok(v7) and ledger_checks_ok(boundary_serial)
    repetition_count = max(1, int(repetitions))
    worker_runs: dict[int, list[dict[str, Any]]] = {workers: [] for workers in BENCHMARK_WORKER_COUNTS}
    worker_parity: dict[str, list[bool]] = {str(workers): [] for workers in BENCHMARK_WORKER_COUNTS}
    worker_divergences: dict[str, list[dict[str, Any] | None]] = {str(workers): [] for workers in BENCHMARK_WORKER_COUNTS}
    peak_by_workers: dict[str, list[int]] = {str(workers): [] for workers in BENCHMARK_WORKER_COUNTS}
    if parity_27 and revision_matches and accounting_ok:
        for repetition in range(1, repetition_count + 1):
            for workers in BENCHMARK_WORKER_COUNTS:
                report_progress(
                    {
                        "stage": "worker_benchmark",
                        "completed": len(sum(worker_parity.values(), [])),
                        "total": repetition_count * len(BENCHMARK_WORKER_COUNTS),
                        "workers": workers,
                        "repetition": repetition,
                    }
                )
                run, peak = run_with_process_tree_peak_fn(
                    lambda workers=workers, repetition=repetition: run_daily_research_fn(
                        universe_path,
                        run_root / ("boundary-first-workers-%d-repeat-%02d" % (workers, repetition)),
                        date_to=resolved_date_to,
                        trade_start=trade_start,
                        workers=workers,
                        root=resolved_root,
                        symbols=reference_symbols,
                        recognizer="boundary_first",
                        execution_mode="spawn",
                        dispatch_sessions=dispatch_sessions,
                    )
                )
                worker_runs[workers].append(run)
                peak_by_workers[str(workers)].append(peak)
                parity = (
                    account_ledger_signature(
                        {
                            **run,
                            "account_summaries": [
                                row
                                for row in run["account_summaries"]
                                if (row["kind"], row["code"]) in set(reference_symbols)
                            ],
                        }
                    )
                    == cohort_v7_ledger
                )
                worker_parity[str(workers)].append(parity)
                if not parity:
                    worker_divergences[str(workers)].append(
                        first_account_ledger_divergence(
                            {
                                **v7,
                                "account_summaries": [
                                    row
                                    for row in v7["account_summaries"]
                                    if (row["kind"], row["code"]) in set(reference_symbols)
                                ],
                            },
                            {
                                **run,
                                "account_summaries": [
                                    row
                                    for row in run["account_summaries"]
                                    if (row["kind"], row["code"]) in set(reference_symbols)
                                ],
                            },
                        )
                    )
                revision_matches = revision_matches and all(
                    row.get("provenance", {}).get("data_revision") == frozen.get((row["kind"], row["code"]))
                    for row in run["account_summaries"]
                )
                accounting_ok = accounting_ok and ledger_checks_ok(run)
    seconds_by_workers: dict[str, float | None] = {}
    details: dict[str, dict[str, Any]] = {}
    for workers, runs in worker_runs.items():
        samples = [float(run["timings"]["total_seconds"]) for run in runs]
        seconds_by_workers[str(workers)] = median(samples) if samples else None
        details[str(workers)] = {
            "seconds_samples": samples,
            "sample_count": len(samples),
            "median_seconds": seconds_by_workers[str(workers)],
            "process_tree_peak_bytes_samples": peak_by_workers[str(workers)],
            "process_tree_peak_bytes": max(peak_by_workers[str(workers)], default=0),
            "parity_passed": bool(worker_parity[str(workers)]) and all(worker_parity[str(workers)]),
            "first_divergence": next((item for item in worker_divergence_list if item), None)
            if (worker_divergence_list := worker_divergences[str(workers)])
            else None,
            "memory_status": (
                "unverified"
                if max(peak_by_workers[str(workers)], default=0) <= 0
                else "pass"
                if max(peak_by_workers[str(workers)]) <= BENCHMARK_PROCESS_TREE_RSS_CAP
                else "exceeds_limit"
            ),
            "account_count": (runs[-1]["summary"]["account_count"] if runs else 0),
            "signal_count": (runs[-1]["summary"]["signal_count"] if runs else 0),
            "trade_count": (runs[-1]["summary"]["trade_count"] if runs else 0),
            "recognition_stats": (
                {row["code"]: row.get("recognition_stats", {}) for row in runs[-1]["account_summaries"]}
                if runs
                else {}
            ),
        }
    all_peaks = [v7_peak, boundary_peak] + [peak for p_list in peak_by_workers.values() for peak in p_list]
    reference_memory_ok = (
        v7_peak > 0 and boundary_peak > 0 and max(v7_peak, boundary_peak) <= BENCHMARK_PROCESS_TREE_RSS_CAP
    )
    parity_ok = parity_27 and all(details[str(w)]["parity_passed"] for w in BENCHMARK_WORKER_COUNTS)
    recommended, fastest, eligible = select_safe_worker_count(
        seconds_by_workers,
        {key: value["process_tree_peak_bytes"] for key, value in details.items()},
        {key: bool(value["parity_passed"]) for key, value in details.items()},
    )
    if not (recommended is not None and reference_memory_ok and parity_ok and revision_matches and accounting_ok):
        recommended = None
    any_memory_unverified = v7_peak <= 0 or boundary_peak <= 0 or any(
        detail["memory_status"] == "unverified" for detail in details.values()
    )
    result_status = (
        "complete"
        if recommended is not None
        else "parity_failed"
        if not parity_ok
        else "memory_unverified"
        if any_memory_unverified
        else "memory_limit_exceeded"
        if not reference_memory_ok or not eligible
        else "incomplete"
    )
    result: dict[str, Any] = {
        "status": result_status,
        "parity_passed": parity_ok,
        "parity_27_v7_serial_vs_boundary_first": parity_27,
        "first_divergence_27": first_divergence_27,
        "universe_id": universe["id"],
        "date_to": resolved_date_to,
        "versions": version_metadata_fn(),
        "benchmark_protocol_version": BENCHMARK_PROTOCOL_VERSION,
        "benchmark_id": benchmark_id,
        "cohort_path": str(resolved_cohort_path.resolve()),
        "regression_cases_path": str(resolved_cases_path.resolve()),
        "reference_path": str(resolved_reference_path.resolve()),
        "reference_reused": reused_reference,
        "cohort_count": len(cohort),
        "regression_case_count": len(cases),
        "v7_serial_reference": {
            "total_seconds": v7["timings"]["total_seconds"],
            "process_tree_peak_bytes": v7_peak,
            "signal_count": v7["summary"]["signal_count"],
            "trade_count": v7["summary"]["trade_count"],
            "account_count": v7["summary"]["account_count"],
            "ledger_signature_sha256": hashlib.sha256(reference_ledger.encode()).hexdigest(),
        },
        "boundary_first_serial": {
            "total_seconds": boundary_serial["timings"]["total_seconds"],
            "process_tree_peak_bytes": boundary_peak,
            "signal_count": boundary_serial["summary"]["signal_count"],
            "trade_count": boundary_serial["summary"]["trade_count"],
            "account_count": boundary_serial["summary"]["account_count"],
        },
        "recognition_comparison_27": recognition_comparison,
        "boundary_first_engine_stats_totals_27": cache_totals,
        "worker_counts": details,
        "worker_median_seconds": seconds_by_workers,
        "repetitions": repetition_count,
        "fastest_worker_seconds": fastest,
        "fastest_plus_5_percent_workers": sorted(eligible),
        "recommended_recognizer": "boundary_first" if recommended is not None else None,
        "recommended_workers": recommended,
        "process_tree_peak_bytes": max(all_peaks, default=0),
        "process_tree_memory_cap_bytes": BENCHMARK_PROCESS_TREE_RSS_CAP,
        "process_tree_sample_interval_seconds": 0.5,
        "reference_process_tree_memory_verified": reference_memory_ok,
        "data_revisions_match_frozen_inputs": revision_matches,
        "accounting_checks_passed": accounting_ok,
        "error": None if recommended is not None else "parity, frozen-input, accounting or memory gate failed",
    }
    result_path = run_root / "benchmark-result.json"
    result["report_path"] = str(result_path.resolve())
    atomic_write_fn(result_path, json.dumps(result, ensure_ascii=False, indent=2, default=json_default))
    write_benchmark_progress(
        progress_path,
        {
            "benchmark_id": benchmark_id,
            "status": result["status"],
            "stage": "report_written",
            "completed": repetition_count * len(BENCHMARK_WORKER_COUNTS) if worker_runs and parity_27 else 0,
            "total": repetition_count * len(BENCHMARK_WORKER_COUNTS),
            "report_path": str(result_path.resolve()),
        },
        progress_callback,
        atomic_write_fn=atomic_write_fn,
    )
    if result["status"] == "complete":
        atomic_write_fn(
            base / "benchmark-execution-v3.json",
            json.dumps(result, ensure_ascii=False, indent=2, default=json_default),
        )
    return result
