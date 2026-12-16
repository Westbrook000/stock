"""Frozen-universe daily recognition and serial/spawn ExecutionAdapter replay runner."""
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import nullcontext
from datetime import datetime
import hashlib
import inspect
import json
import multiprocessing
import os
from pathlib import Path
import queue
import re
import resource
from threading import Lock
import time
from typing import Any, Callable, Mapping, Sequence
from uuid import uuid4
from zoneinfo import ZoneInfo

import pandas as pd

from ..market_data import TICK_RULE_VERSION, TICK_SIZE_SOURCE_URLS, discover_instruments
from ..pattern_engine.contracts import resolve_legacy_hook
from ..pattern_engine.main_bottoms import MAIN_RULES
from ..pattern_engine.session import BOUNDARY_FIRST_ENGINE_VERSION
from ..pattern_engine.session import ENGINE_VERSION as DAILY_ENGINE_VERSION
from ..runtime_identity import LOADED_SOURCE_IDENTITY, capture_source_identity
from .adapter import LOT_SIZE, ExecutionAdapter, iso_date
from .backtrader_adapter import BacktraderExecutionAdapter
from .fixed_runner import STRATEGY_VERSION, TARGET_FRACTION, simulate_fixed_trades, simulate_flag_reentry_history
from .metrics import STARTING_CASH, STOP_FRACTION, calculate_metrics
from .research_benchmark import (
    BENCHMARK_PROCESS_TREE_RSS_CAP,
    BENCHMARK_PROTOCOL_VERSION,
    BENCHMARK_TARGET_SESSIONS as BENCHMARK_TARGET_SESSIONS,
    BENCHMARK_WORKER_COUNTS,
    atomic_write,
    json_default,
)
from .research_report import (
    AggregateEquityCurve as AggregateEquityCurve,
    account_summary_row,
    group_metrics as group_metrics,
    report_html as report_html,
    summarize_research as summarize_research,
    write_research_reports,
)
from .snapshot_loader import (
    UNIVERSE_DATE as UNIVERSE_DATE,
    UNIVERSE_ID,
    UNIVERSE_SEED as UNIVERSE_SEED,
    client_date,
    create_universe as create_universe,
    current_execution_source_hashes,
    instrument_tick as instrument_tick,
    is_sha256_hex,
    load_research_bars,
    load_universe,
    select_benchmark_members as select_benchmark_members,
)

DEFAULT_DATE_TO: str | None = None
DEFAULT_RECOGNIZER = "boundary_first"
RECOGNIZER_VERSION = DAILY_ENGINE_VERSION
ENGINE_VERSION = DAILY_ENGINE_VERSION
_REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_PATH = (
    _REPO_ROOT / "reports" / "daily-research" / "benchmark" / "benchmark-execution-v7-current-rules-36-flag-history.json"
)
_DEFAULT_BENCHMARK_PATH = BENCHMARK_PATH
LEGACY_BENCHMARK_PATH = (
    _REPO_ROOT / "reports" / "daily-research" / "benchmark" / "benchmark-execution-v5-current-rules-36.json"
)
FALLBACK_BENCHMARK_PATHS = (
    _REPO_ROOT / "reports" / "daily-research" / "benchmark" / "benchmark-execution-v6-current-rules-36.json",
)
BENCHMARK_POLICY_SCOPE = "same-current-code-36-account-serial-vs-spawn"
_worker_progress_queue: Any = None


def set_worker_progress_queue(progress_queue: Any) -> None:
    """Bind worker progress queue and limit BLAS threads inside spawned workers."""
    global _worker_progress_queue
    for env_name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env_name] = "1"
    _worker_progress_queue = progress_queue


def worker_progress_callback(kind: str, code: str) -> Callable[[Mapping[str, Any]], None]:
    """Return a non-blocking progress reporter for spawned worker processes."""

    def send(snapshot: Mapping[str, Any]) -> None:
        if _worker_progress_queue is None:
            return
        keys = (
            "phase",
            "bars_completed",
            "bars_total",
            "current_date",
            "candidate_count",
            "candidate_evaluations",
            "elapsed_seconds",
        )
        message: dict[str, Any] = {"kind": str(kind), "code": str(code)}
        message.update({key: snapshot.get(key) for key in keys if key in snapshot})
        try:
            _worker_progress_queue.put_nowait(message)
        except (queue.Full, OSError, ValueError):
            pass

    return send


def _default_benchmark_candidates(benchmark_path: Path = BENCHMARK_PATH) -> list[Path]:
    if benchmark_path == _DEFAULT_BENCHMARK_PATH:
        candidates = [benchmark_path]
        for path in FALLBACK_BENCHMARK_PATHS:
            if path.exists():
                candidates.append(path)
        return candidates
    return [benchmark_path]


def _benchmark_explicitly_failed(benchmark_path: Path = BENCHMARK_PATH) -> bool:
    if not benchmark_path.exists():
        return False
    try:
        payload = json.loads(benchmark_path.read_text(encoding="utf-8"))
        return payload.get("status") == "parity_failed" or payload.get("parity_passed") is False
    except (OSError, ValueError, TypeError):
        return False


def default_multiprocess_workers(cpu_count: int | None = None) -> int:
    """Choose a safe bounded spawn worker count when no current parity certificate exists."""
    if cpu_count is None:
        env_workers = os.environ.get("CAISEN_DEFAULT_WORKERS")
        if env_workers is not None and str(env_workers).strip() != "":
            selected = int(env_workers)
            if selected not in BENCHMARK_WORKER_COUNTS:
                raise ValueError("CAISEN_DEFAULT_WORKERS must be 1, 2, 4, 6, 8 or 10")
            return selected
    cores = int(cpu_count if cpu_count is not None else (os.cpu_count() or 1))
    cap = max(1, min(8, cores - 2 if cores > 4 else cores))
    return max((count for count in BENCHMARK_WORKER_COUNTS if count <= cap), default=1)


def version_metadata(
    *,
    strategy_version: str = STRATEGY_VERSION,
    benchmark_protocol_version: int = BENCHMARK_PROTOCOL_VERSION,
) -> dict[str, Any]:
    """Return canonical strategy, recognizer, engine, and rule digest metadata."""
    return {
        "strategy_version": strategy_version,
        "recognizer_version": RECOGNIZER_VERSION,
        "engine_version": ENGINE_VERSION,
        "boundary_first_engine_version": BOUNDARY_FIRST_ENGINE_VERSION,
        "benchmark_protocol_version": benchmark_protocol_version,
        "source_rule_version": str(MAIN_RULES.get("source_rule_version", "unknown")),
        "neckline_selection_rule_version": MAIN_RULES.get("neckline_selection_rule_version"),
        "main_pattern_rule_version": MAIN_RULES.get("main_pattern_rule_version"),
        "consumed_boundary_phase_rule": MAIN_RULES.get("neckline_tests", {}).get("consumed_boundary_phase_rule"),
        "recognition_rules_sha256": hashlib.sha256(
            json.dumps(MAIN_RULES, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        ).hexdigest(),
    }


def validated_benchmark_config(
    expected_recognizer: str | None = None,
    *,
    benchmark_path: Path = BENCHMARK_PATH,
    benchmark_protocol_version: int = BENCHMARK_PROTOCOL_VERSION,
    strategy_version: str = STRATEGY_VERSION,
) -> dict[str, Any] | None:
    """Validate and return cached benchmark worker configuration when current."""
    expected_versions = version_metadata(
        strategy_version=strategy_version, benchmark_protocol_version=benchmark_protocol_version
    )
    source_hashes = current_execution_source_hashes()
    for candidate_path in _default_benchmark_candidates(benchmark_path):
        if not candidate_path.exists():
            continue
        try:
            benchmark = json.loads(candidate_path.read_text(encoding="utf-8"))
            recognizer = benchmark.get("recommended_recognizer")
            selected = int(benchmark.get("recommended_workers", 0))
            selected_run = benchmark.get("worker_counts", {}).get(str(selected), {})
            selected_peak = int(selected_run.get("process_tree_peak_bytes", 0))
            reference_ledger_signature = benchmark.get("reference_ledger_signature_sha256")
            candidate_ledger_signature = benchmark.get("candidate_ledger_signature_sha256")
            reference_event_signature = benchmark.get("reference_event_signature_sha256")
            candidate_event_signature = benchmark.get("candidate_event_signature_sha256")
            selected_ledger_signature = selected_run.get("ledger_signature_sha256")
            selected_event_signature = selected_run.get("event_signature_sha256")
            rss_cap = resolve_legacy_hook(
                "caisen.backtest",
                "BENCHMARK_PROCESS_TREE_RSS_CAP",
                BENCHMARK_PROCESS_TREE_RSS_CAP,
            )
            if (
                benchmark.get("status") != "complete"
                or benchmark.get("parity_passed") is not True
                or benchmark.get("benchmark_protocol_version") != benchmark_protocol_version
                or benchmark.get("policy_scope") != BENCHMARK_POLICY_SCOPE
                or benchmark.get("reference_count") != 36
                or benchmark.get("reference_mode") != "single_process_same_current_code"
                or benchmark.get("source_unchanged_during_run") is not True
                or benchmark.get("source_sha256") != source_hashes
                or benchmark.get("source_sha256_after") != source_hashes
                or not is_sha256_hex(reference_ledger_signature)
                or not is_sha256_hex(candidate_ledger_signature)
                or reference_ledger_signature != candidate_ledger_signature
                or not is_sha256_hex(selected_ledger_signature)
                or selected_ledger_signature != reference_ledger_signature
                or benchmark.get("event_parity_passed") is not True
                or not is_sha256_hex(reference_event_signature)
                or not is_sha256_hex(candidate_event_signature)
                or reference_event_signature != candidate_event_signature
                or not is_sha256_hex(selected_event_signature)
                or selected_event_signature != reference_event_signature
                or benchmark.get("accounting_checks_passed") is not True
                or benchmark.get("data_revisions_match_references") is not True
                or benchmark.get("performance_gate_passed") is not True
                or float(benchmark.get("speedup_vs_serial", 0)) <= 1.0
                or benchmark.get("universe_id") != UNIVERSE_ID
                or benchmark.get("versions") != expected_versions
                or recognizer not in ("v7", "boundary_first")
                or (expected_recognizer is not None and recognizer != expected_recognizer)
                or selected not in BENCHMARK_WORKER_COUNTS
                or selected_run.get("parity_passed") is not True
                or selected_run.get("event_parity_passed") is not True
                or selected_event_signature != reference_event_signature
                or selected_run.get("accounting_checks_passed") is not True
                or selected_run.get("data_revisions_match_references") is not True
                or selected_run.get("execution_mode") != "spawn"
                or selected_run.get("account_count") != 36
                or selected_run.get("memory_status") != "pass"
                or selected_peak <= 0
                or selected_peak > rss_cap
                or benchmark.get("process_tree_memory_cap_bytes") != rss_cap
            ):
                continue
            return {
                "workers": selected,
                "recognizer": recognizer,
                "source": str(candidate_path),
                "payload": benchmark,
            }
        except (OSError, ValueError, TypeError):
            continue
    return None


def _has_benchmark_artifact(
    benchmark_path: Path = BENCHMARK_PATH,
    legacy_benchmark_path: Path = LEGACY_BENCHMARK_PATH,
) -> bool:
    return any(path.exists() for path in _default_benchmark_candidates(benchmark_path)) or legacy_benchmark_path.exists()


def resolve_workers(
    workers: int | None,
    recognizer: str | None = None,
    fallback_workers: str | int | None = None,
    *,
    benchmark_path: Path = BENCHMARK_PATH,
    legacy_benchmark_path: Path = LEGACY_BENCHMARK_PATH,
    benchmark_protocol_version: int = BENCHMARK_PROTOCOL_VERSION,
    strategy_version: str = STRATEGY_VERSION,
) -> tuple[int, str]:
    """Resolve worker count and provenance source from explicit value, benchmark, or fallback."""
    if workers is not None:
        workers = int(workers)
        if workers not in BENCHMARK_WORKER_COUNTS:
            raise ValueError("workers must be 1, 2, 4, 6, 8 or 10")
        return workers, "explicit"
    config = validated_benchmark_config(
        expected_recognizer=recognizer,
        benchmark_path=benchmark_path,
        benchmark_protocol_version=benchmark_protocol_version,
        strategy_version=strategy_version,
    )
    if config:
        return int(config["workers"]), str(config["source"])
    fb = fallback_workers if fallback_workers is not None else os.environ.get("CAISEN_DEFAULT_WORKERS")
    if fb is not None and str(fb).strip() != "" and not _benchmark_explicitly_failed(benchmark_path):
        if str(fb).strip().lower() == "auto":
            selected = default_multiprocess_workers()
        else:
            selected = int(fb)
            if selected not in BENCHMARK_WORKER_COUNTS:
                raise ValueError("workers must be 1, 2, 4, 6, 8 or 10")
        if selected > 1:
            return selected, "default_multiprocess_fallback"
    return (
        1,
        "default_ineligible_benchmark"
        if _has_benchmark_artifact(benchmark_path, legacy_benchmark_path)
        else "default_no_benchmark",
    )


def resolve_execution_config(
    workers: int | None = None,
    recognizer: str | None = None,
    fallback_workers: str | int | None = None,
    *,
    benchmark_path: Path = BENCHMARK_PATH,
    legacy_benchmark_path: Path = LEGACY_BENCHMARK_PATH,
    benchmark_protocol_version: int = BENCHMARK_PROTOCOL_VERSION,
    strategy_version: str = STRATEGY_VERSION,
) -> tuple[int, str, str]:
    """Resolve worker count, worker source, and recognizer mode."""
    if recognizer not in (None, "v7", "boundary_first"):
        raise ValueError("recognizer must be v7 or boundary_first")
    if workers is not None:
        selected, source = resolve_workers(
            workers,
            benchmark_path=benchmark_path,
            legacy_benchmark_path=legacy_benchmark_path,
            benchmark_protocol_version=benchmark_protocol_version,
            strategy_version=strategy_version,
        )
        return selected, source, recognizer or DEFAULT_RECOGNIZER
    if recognizer is not None:
        selected, source = resolve_workers(
            None,
            recognizer=recognizer,
            fallback_workers=fallback_workers,
            benchmark_path=benchmark_path,
            legacy_benchmark_path=legacy_benchmark_path,
            benchmark_protocol_version=benchmark_protocol_version,
            strategy_version=strategy_version,
        )
        return selected, source, recognizer
    config = validated_benchmark_config(
        benchmark_path=benchmark_path,
        benchmark_protocol_version=benchmark_protocol_version,
        strategy_version=strategy_version,
    )
    if config:
        return int(config["workers"]), str(config["source"]), str(config["recognizer"])
    selected, source = resolve_workers(
        None,
        fallback_workers=fallback_workers,
        benchmark_path=benchmark_path,
        legacy_benchmark_path=legacy_benchmark_path,
        benchmark_protocol_version=benchmark_protocol_version,
        strategy_version=strategy_version,
    )
    return selected, source, DEFAULT_RECOGNIZER


def effective_rule_metadata() -> dict[str, Any]:
    """Return effective recognition rule thresholds and metadata."""
    neckline = MAIN_RULES.get("neckline_tests", {})
    breakout = MAIN_RULES.get("breakout", {})
    return {
        "neckline_selection_rule_version": MAIN_RULES.get("neckline_selection_rule_version"),
        "main_pattern_rule_version": MAIN_RULES.get("main_pattern_rule_version"),
        "consumed_boundary_phase_rule": neckline.get("consumed_boundary_phase_rule"),
        "candidate_reversal_atr_multiple": float(neckline.get("candidate_reversal_atr_multiple", 2.0)),
        "candidate_reversal_scope": neckline.get("candidate_reversal_scope"),
        "minimum_independent_neckline_groups": int(neckline.get("minimum_independent_groups", 2)),
        "breakout_close_buffer_previous_atr_multiple": float(
            breakout.get("close_buffer_previous_atr_multiple", 1.0)
        ),
        "breakout_minimum_buffer_ticks": int(breakout.get("minimum_buffer_ticks", 2)),
        "recognition_experiment": None,
    }


def resolve_daily_research_config(
    workers: int | None = None,
    recognizer: str | None = None,
    execution_mode: str = "spawn",
    fallback_workers: str | int | None = None,
    *,
    benchmark_path: Path = BENCHMARK_PATH,
    legacy_benchmark_path: Path = LEGACY_BENCHMARK_PATH,
    benchmark_protocol_version: int = BENCHMARK_PROTOCOL_VERSION,
    strategy_version: str = STRATEGY_VERSION,
) -> dict[str, Any]:
    """Return the exact production configuration used for a regular daily run."""
    selected_workers, worker_source, selected_recognizer = resolve_execution_config(
        workers,
        recognizer,
        fallback_workers=fallback_workers,
        benchmark_path=benchmark_path,
        legacy_benchmark_path=legacy_benchmark_path,
        benchmark_protocol_version=benchmark_protocol_version,
        strategy_version=strategy_version,
    )
    if execution_mode not in ("spawn", "in_process"):
        raise ValueError("execution_mode must be spawn or in_process")
    engine_version = BOUNDARY_FIRST_ENGINE_VERSION if selected_recognizer == "boundary_first" else ENGINE_VERSION
    return {
        "workers": selected_workers,
        "worker_source": worker_source,
        "recognizer": selected_recognizer,
        "execution_mode": execution_mode,
        "strategy_version": strategy_version,
        "recognizer_version": RECOGNIZER_VERSION,
        "engine_version": engine_version,
        "source_rule_version": str(MAIN_RULES.get("source_rule_version", "unknown")),
        "recognition_rules": effective_rule_metadata(),
        "versions": version_metadata(
            strategy_version=strategy_version,
            benchmark_protocol_version=benchmark_protocol_version,
        ),
        "trading_rules": {
            "initial_cash_per_symbol": STARTING_CASH,
            "lot_size": LOT_SIZE,
            "stop_fraction": STOP_FRACTION,
            "target_fraction": TARGET_FRACTION,
            "target_method": "signal_pattern_first_measured_target",
            "target_unlock_rule": "bull_flag_close_above_frozen_first_wave_high",
            "commission": 0.0,
            "slippage": 0.0,
            "max_hold_sessions": None,
            "end_of_period_close": True,
        },
    }


def recognition_config_value(recognition_config: Any) -> Any:
    """Extract canonical cache_key value from a recognition experiment config."""
    if recognition_config is None:
        return None
    cache_key = getattr(recognition_config, "cache_key", None)
    return cache_key() if callable(cache_key) else recognition_config


def recognition_experiment_metadata(recognition_config: Any) -> dict[str, Any] | None:
    """Serialize recognition experiment config into report/account metadata."""
    if recognition_config is None:
        return None
    config_value = recognition_config_value(recognition_config)
    if not config_value:
        return None
    experiment_id = getattr(recognition_config, "experiment_id", None)
    if isinstance(recognition_config, dict):
        experiment_id = recognition_config.get("experiment_id", experiment_id)
        minimum_tests = recognition_config.get("minimum_neckline_tests")
        admission_types = recognition_config.get("admission_types")
        internal_rebound_coverage = recognition_config.get("require_internal_rebound_coverage", False)
        minimum_anchor_span = recognition_config.get("require_minimum_anchor_span", False)
        pure_neckline_mode = recognition_config.get("pure_neckline_mode", False)
        bull_flag_v2_mode = recognition_config.get("bull_flag_v2_mode", False)
        triangle_top_mode = recognition_config.get("triangle_top_mode", False)
    else:
        minimum_tests = getattr(recognition_config, "minimum_neckline_tests", None)
        admission_types = getattr(recognition_config, "admission_types", None)
        internal_rebound_coverage = getattr(recognition_config, "require_internal_rebound_coverage", False)
        minimum_anchor_span = getattr(recognition_config, "require_minimum_anchor_span", False)
        pure_neckline_mode = getattr(recognition_config, "pure_neckline_mode", False)
        bull_flag_v2_mode = getattr(recognition_config, "bull_flag_v2_mode", False)
        triangle_top_mode = getattr(recognition_config, "triangle_top_mode", False)
    if isinstance(recognition_config, (tuple, list)) and config_value:
        experiment_id = config_value[0]
        if len(config_value) > 1:
            minimum_tests = config_value[1]
        if len(config_value) == 3:
            admission_types = config_value[2]
        elif len(config_value) >= 4:
            admission_types = config_value[3]
            if len(config_value) >= 5:
                internal_rebound_coverage = config_value[4]
            if len(config_value) >= 6:
                minimum_anchor_span = config_value[5]
            if len(config_value) >= 7 and config_value[6] == "pure_neckline_mode":
                pure_neckline_mode = True
    if experiment_id is None:
        return None
    cache_key = json.loads(json.dumps(config_value, ensure_ascii=False, default=json_default))
    result: dict[str, Any] = {"experiment_id": str(experiment_id)}
    if minimum_tests is not None:
        result["minimum_neckline_tests"] = int(minimum_tests)
    if admission_types is not None:
        result["admission_types"] = sorted(str(value) for value in admission_types)
    result["require_internal_rebound_coverage"] = bool(internal_rebound_coverage)
    result["require_minimum_anchor_span"] = bool(minimum_anchor_span)
    if pure_neckline_mode:
        result["pure_neckline_mode"] = True
    if bull_flag_v2_mode:
        result["bull_flag_v2_mode"] = True
    if triangle_top_mode:
        result["triangle_top_mode"] = True
    if getattr(recognition_config, "complete_flag_pole", False):
        result["complete_flag_pole"] = True
        result["bull_flag_v2_pole_min_gain_atr"] = float(
            getattr(recognition_config, "bull_flag_v2_pole_min_gain_atr", 0.0)
        )
    if getattr(recognition_config, "dynamic_flag_exit", False):
        result["dynamic_flag_exit"] = True
    if getattr(recognition_config, "flag_stop_reentry", False):
        result["flag_stop_reentry"] = True
    result["cache_key"] = cache_key
    return result


def stamp_recognition_experiment(account: dict[str, Any], recognition_config: Any) -> dict[str, Any]:
    """Attach recognition_experiment metadata to an account and its signals."""
    experiment = recognition_experiment_metadata(recognition_config)
    if experiment is None:
        return account
    existing = account.get("recognition_experiment")
    if existing is not None and existing != experiment:
        raise ValueError("account recognition experiment conflicts with the active config")
    account["recognition_experiment"] = experiment
    for signal in account.get("signals", []):
        if not isinstance(signal, dict):
            continue
        existing = signal.get("recognition_experiment")
        if existing is not None and existing != experiment:
            raise ValueError("signal recognition experiment conflicts with the active config")
        signal["recognition_experiment"] = experiment
    return account


def signal_cache_identity(
    instrument: Any,
    provenance: Mapping[str, Any],
    date_to: str | None,
    trade_start: str | None,
    recognizer: str,
    recognition_config: Any = None,
) -> tuple[str, dict[str, Any]]:
    """Return a stable key for one recognition result and its validation fields."""
    rules = json.dumps(MAIN_RULES, sort_keys=True, separators=(",", ":"), default=str)
    config_key = recognition_config_value(recognition_config)
    identity: dict[str, Any] = {
        "cache_schema": 1,
        "instrument": {"kind": str(instrument.kind), "code": str(instrument.code)},
        "source_path": str(Path(instrument.path).resolve()),
        "data_revision": provenance.get("data_revision"),
        "normalized_rows": provenance.get("normalized_rows"),
        "used_last_date": provenance.get("used_last_date"),
        "date_to": str(date_to),
        "trade_start": str(trade_start) if trade_start is not None else None,
        "tick_size": provenance.get("tick_size"),
        "tick_size_source": provenance.get("tick_size_source"),
        "tick_rule_version": provenance.get("tick_rule_version", TICK_RULE_VERSION),
        "recognizer": str(recognizer),
        "versions": {
            "recognizer_version": RECOGNIZER_VERSION,
            "engine_version": (BOUNDARY_FIRST_ENGINE_VERSION if recognizer == "boundary_first" else ENGINE_VERSION),
            "source_rule_version": str(MAIN_RULES.get("source_rule_version", "unknown")),
        },
        "recognition_config": config_key,
        "rules_sha256": hashlib.sha256(rules.encode("utf-8")).hexdigest(),
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest(), identity


def read_signal_cache(path: str | Path, expected_key: str) -> dict[str, Any] | None:
    """Read and validate a cached signal JSON payload."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    if (
        not isinstance(payload, dict)
        or payload.get("cache_schema") != 1
        or payload.get("key") != expected_key
        or not isinstance(payload.get("signals"), list)
        or not isinstance(payload.get("recognition_stats"), dict)
    ):
        return None
    return payload


def write_signal_cache(
    path: str | Path,
    key: str,
    identity: Mapping[str, Any],
    signals: Sequence[Any],
    recognition_stats: Mapping[str, Any],
    *,
    atomic_write_fn: Callable[[str | Path, str], None] = atomic_write,
) -> list[Any]:
    """Persist recognized signals to the signal cache and return normalized list."""
    payload = {
        "cache_schema": 1,
        "key": key,
        "identity": identity,
        "signals": list(signals),
        "recognition_stats": dict(recognition_stats),
    }
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=json_default)
    atomic_write_fn(path, encoded)
    return list(json.loads(encoded)["signals"])


def rss_peak_bytes() -> int:
    """Return current process max RSS in bytes."""
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if os.uname().sysname == "Darwin" else value * 1024)


def prepare_account(
    instrument: Any,
    root: str | Path,
    date_to: str,
    trade_start: str | None,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
    recognizer: str = "v7",
    signal_cache_dir: str | Path | None = None,
    recognition_config: Any = None,
    require_signal_cache: bool = False,
    include_pattern_history: bool = False,
    *,
    load_bars_fn: Callable[..., dict[str, Any]] = load_research_bars,
    atomic_write_fn: Callable[[str | Path, str], None] = atomic_write,
    adapter: ExecutionAdapter | None = None,
) -> dict[str, Any]:
    """Load bars, run causal recognition (or cache lookup), and prepare replay input."""
    if require_signal_cache and signal_cache_dir is None:
        raise ValueError("signal_cache_dir is required when require_signal_cache is true")
    if include_pattern_history and signal_cache_dir is not None:
        raise ValueError("pattern history requires recognition without signal cache")
    if recognition_config is None:
        from ..research_config import current_recognition_experiment

        recognition_config = current_recognition_experiment()
    started = time.perf_counter()
    if progress_callback:
        progress_callback({"phase": "loading", "bars_completed": 0, "bars_total": None})
    loaded = load_bars_fn(instrument, root=root)
    load_seconds = time.perf_counter() - started
    provenance: dict[str, Any] = {
        "source": loaded["source"],
        "data_revision": loaded["data_revision"],
        "tick_size": loaded["tick_size"],
        "tick_size_source": loaded["tick_size_source"],
        "tick_rule_version": loaded.get("tick_rule_version", TICK_RULE_VERSION),
        "tick_size_source_urls": loaded.get("tick_size_source_urls", list(TICK_SIZE_SOURCE_URLS.values())),
        "first_date": loaded["first_date"],
        "last_date": loaded["last_date"],
        "normalized_rows": int(loaded["normalized_rows"]),
        "rejected_rows": int(loaded.get("rejected_rows", 0)),
        "warnings": [],
    }
    bars = loaded["bars"].copy()
    if bars.empty:
        if progress_callback:
            progress_callback({"phase": "no_data", "bars_completed": 0, "bars_total": 0})
        return {
            "code": instrument.code,
            "kind": instrument.kind,
            "status": "no_data",
            "bars": bars,
            "signals": [],
            "patterns": [],
            "provenance": provenance,
            "load_seconds": load_seconds,
            "recognition_seconds": 0.0,
            "recognition_stats": {},
            "recognizer": recognizer,
            "recognition_config": recognition_config,
        }
    bars["date"] = pd.to_datetime(bars["date"], errors="coerce")
    cutoff = pd.Timestamp(date_to)
    bars = bars.loc[bars["date"].notna() & (bars["date"].dt.normalize() <= cutoff)].copy()
    bars = bars.sort_values("date", kind="mergesort").drop_duplicates("date", keep="last").reset_index(drop=True)
    provenance["used_last_date"] = bars.date.max().date().isoformat() if not bars.empty else None
    bar_provenance = dict(bars.attrs.get("provenance", {}) or {})
    bar_provenance.update(
        {
            "source": loaded["source"],
            "data_revision": loaded["data_revision"],
            "data_version": loaded["data_revision"],
            "first_date": loaded["first_date"],
            "last_date": loaded["last_date"],
            "normalized_rows": int(loaded["normalized_rows"]),
            "tick_size": loaded["tick_size"],
            "tick_size_source": loaded["tick_size_source"],
            "tick_rule_version": loaded.get("tick_rule_version", TICK_RULE_VERSION),
            "source_path": str(Path(instrument.path).resolve()),
            "date_to": str(date_to),
            "cutoff": str(date_to),
            "used_last_date": provenance["used_last_date"],
        }
    )
    bars.attrs["provenance"] = bar_provenance
    if bars.empty:
        if progress_callback:
            progress_callback({"phase": "no_bars_before_cutoff", "bars_completed": 0, "bars_total": 0})
        return {
            "code": instrument.code,
            "kind": instrument.kind,
            "status": "no_bars_before_cutoff",
            "bars": bars,
            "signals": [],
            "patterns": [],
            "provenance": provenance,
            "load_seconds": load_seconds,
            "recognition_seconds": 0.0,
            "recognition_stats": {},
            "recognizer": recognizer,
            "recognition_config": recognition_config,
        }
    if progress_callback:
        progress_callback({"phase": "recognition", "bars_completed": 0, "bars_total": len(bars)})
    recognized = time.perf_counter()
    if getattr(recognition_config, "flag_stop_reentry", False):
        reentry_fn = resolve_legacy_hook(
            "caisen.backtest", "simulate_flag_reentry_history", simulate_flag_reentry_history
        )
        replay = reentry_fn(
            bars,
            instrument.code,
            instrument.kind,
            trade_start=trade_start,
            recognizer=recognizer,
            cash=STARTING_CASH,
            recognition_config=recognition_config,
            include_pattern_history=include_pattern_history,
            progress_callback=progress_callback,
            adapter=adapter,
        )
        elapsed = time.perf_counter() - recognized
        recognition_seconds = float(replay.get("recognition_seconds", elapsed))
        patterns: list[Any] = []
        if include_pattern_history:
            from ..paired_replay import compact_pattern_history

            patterns = [
                summary
                for pattern in replay["patterns"]
                if (summary := compact_pattern_history(pattern)) is not None
            ]
        return {
            "code": instrument.code,
            "kind": instrument.kind,
            "status": "ready",
            "bars": bars,
            "signals": replay["signals"],
            "patterns": patterns,
            "provenance": provenance,
            "load_seconds": load_seconds,
            "recognition_seconds": recognition_seconds,
            "backtrader_seconds": max(0.0, elapsed - recognition_seconds),
            "recognition_stats": replay.get("recognition_stats", {}),
            "recognizer": recognizer,
            "recognition_config": recognition_config,
            "causal_replay": replay,
        }
    from ..pattern_engine.session import generate_daily_signals

    recognition_stats: dict[str, Any] = {}
    patterns = []
    cache_path: Path | None = None
    cache_identity: dict[str, Any] | None = None
    cache_key: str | None = None
    if signal_cache_dir is not None:
        cache_key, cache_identity = signal_cache_identity(
            instrument, provenance, date_to, trade_start, recognizer, recognition_config
        )
        cache_path = Path(signal_cache_dir) / (cache_key + ".json")
    cached = read_signal_cache(cache_path, cache_key) if cache_path is not None and cache_key is not None else None
    if cached is not None:
        signals = cached["signals"]
        recognition_stats.update(cached["recognition_stats"])
        recognition_stats["cache_hit"] = True
    else:
        if require_signal_cache:
            raise RuntimeError("required signal cache miss for %s:%s" % (instrument.kind, instrument.code))
        from ..research_config import recognition_experiment

        config_context: Any = (
            recognition_experiment(recognition_config) if recognition_config is not None else nullcontext()
        )
        with config_context:
            if include_pattern_history:
                from ..pattern_engine.session import recognize_daily_history

                recognized_result = recognize_daily_history(
                    bars,
                    instrument.code,
                    instrument.kind,
                    trade_start=trade_start,
                    progress_callback=progress_callback,
                    recognizer=recognizer,
                    performance=recognition_stats,
                )
                signals = recognized_result["signals"]
                from ..paired_replay import compact_pattern_history

                patterns = [
                    summary
                    for pattern in recognized_result["patterns"]
                    if (summary := compact_pattern_history(pattern)) is not None
                ]
            elif recognizer == "v7":
                options: dict[str, Any] = {"trade_start": trade_start, "progress_callback": progress_callback}
                if "performance" in inspect.signature(generate_daily_signals).parameters:
                    options["performance"] = recognition_stats
                signals = generate_daily_signals(bars, instrument.code, instrument.kind, **options)
            else:
                signals = generate_daily_signals(
                    bars,
                    instrument.code,
                    instrument.kind,
                    trade_start=trade_start,
                    progress_callback=progress_callback,
                    recognizer=recognizer,
                    performance=recognition_stats,
                )
    if cache_path is not None and cached is None and cache_key is not None and cache_identity is not None:
        recognition_stats["cache_hit"] = False
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        signals = write_signal_cache(
            cache_path, cache_key, cache_identity, signals, recognition_stats, atomic_write_fn=atomic_write_fn
        )
    recognition_seconds = time.perf_counter() - recognized
    return {
        "code": instrument.code,
        "kind": instrument.kind,
        "status": "ready",
        "bars": bars,
        "signals": signals,
        "patterns": patterns,
        "provenance": provenance,
        "load_seconds": load_seconds,
        "recognition_seconds": recognition_seconds,
        "recognition_stats": recognition_stats,
        "recognizer": recognizer,
        "recognition_config": recognition_config,
    }


def finalize_account(account: dict[str, Any], *, strategy_version: str = STRATEGY_VERSION) -> dict[str, Any]:
    """Attach metrics, version metadata, and accounting invariant checks to an account."""
    account["metrics"] = calculate_metrics(
        account["trades"], STARTING_CASH, account["ending_equity"], account["daily_equity"]
    )
    account.setdefault("recognizer", "v7")
    engine_version = account.get("recognition_stats", {}).get("engine_version")
    if not engine_version:
        engine_version = BOUNDARY_FIRST_ENGINE_VERSION if account["recognizer"] == "boundary_first" else ENGINE_VERSION
    account.update(
        {
            "strategy_version": strategy_version,
            "recognizer_version": RECOGNIZER_VERSION,
            "recognizer": account["recognizer"],
            "engine_version": engine_version,
            "source_rule_version": str(MAIN_RULES.get("source_rule_version", "unknown")),
        }
    )
    checks = account.get("accounting_checks", {})
    account["accounting_checks"] = {
        key: checks.get(key) is True for key in ("cash_plus_position_equals_equity", "realized_pnl_matches_ending_equity")
    }
    failures = [key for key, valid in account["accounting_checks"].items() if valid is not True]
    if failures:
        account["status"] = "accounting_failed"
        account["error"] = "accounting invariant failed: " + ", ".join(failures)
    return account


def account_from_prepared(
    prepared: Mapping[str, Any],
    code: str,
    kind: str,
    *,
    adapter: ExecutionAdapter | None = None,
    strategy_version: str = STRATEGY_VERSION,
) -> dict[str, Any]:
    """Build the same complete account payload for serial and spawned workers."""
    account: dict[str, Any] = {
        "code": str(code),
        "kind": str(kind),
        "status": prepared["status"],
        "recognizer": prepared.get("recognizer", "v7"),
        "starting_cash": STARTING_CASH,
        "ending_equity": STARTING_CASH,
        "signals": prepared["signals"],
        "patterns": prepared.get("patterns", []),
        "trades": [],
        "daily_equity": [],
        "rejections": [],
        "order_events": [],
        "provenance": prepared["provenance"],
        "timings": {
            "load_seconds": prepared["load_seconds"],
            "recognition_seconds": prepared["recognition_seconds"],
            "backtrader_seconds": 0.0,
        },
        "recognition_stats": prepared.get("recognition_stats", {}),
        "accounting_checks": {
            "cash_plus_position_equals_equity": True,
            "realized_pnl_matches_ending_equity": True,
        },
    }
    stamp_recognition_experiment(account, prepared.get("recognition_config"))
    if prepared["status"] == "ready":
        replay = prepared.get("causal_replay")
        if replay is None:
            replay_started = time.perf_counter()
            sim_fn = resolve_legacy_hook(
                "caisen.backtest", "simulate_fixed_trades", simulate_fixed_trades
            )
            replay = sim_fn(
                prepared["bars"],
                prepared["signals"],
                cash=STARTING_CASH,
                lot_size=LOT_SIZE,
                adapter=adapter or BacktraderExecutionAdapter(),
            )
            account["timings"]["backtrader_seconds"] = time.perf_counter() - replay_started
        else:
            account["timings"]["backtrader_seconds"] = prepared["backtrader_seconds"]
        account.update(
            {
                "status": "complete",
                "trades": replay["trades"],
                "rejections": replay["rejections"],
                "daily_equity": replay["daily_equity"],
                "ending_equity": replay["ending_equity"],
                "order_events": replay["order_events"],
                "accounting_checks": replay.get("accounting_checks", {}),
            }
        )
    return finalize_account(account, strategy_version=strategy_version)


def complete_account_task(
    instrument: Any,
    root: str | Path,
    date_to: str,
    trade_start: str | None,
    account_path: str | Path,
    recognizer: str = "v7",
    signal_cache_dir: str | Path | None = None,
    recognition_config: Any = None,
    require_signal_cache: bool = False,
    include_pattern_history: bool = False,
) -> dict[str, Any]:
    """Run and atomically persist one account; return only its compact summary over IPC."""
    prepared = prepare_account(
        instrument,
        root,
        date_to,
        trade_start,
        progress_callback=worker_progress_callback(instrument.kind, instrument.code),
        recognizer=recognizer,
        signal_cache_dir=signal_cache_dir,
        recognition_config=recognition_config,
        require_signal_cache=require_signal_cache,
        include_pattern_history=include_pattern_history,
    )
    account = account_from_prepared(prepared, instrument.code, instrument.kind)
    atomic_write(account_path, json.dumps(account, ensure_ascii=False, indent=2, default=json_default))
    return account_summary_row(account, account_path, Path(account_path).parent.parent)


def run_daily_research(
    universe_path: str | Path,
    output_dir: str | Path,
    date_to: str | None = DEFAULT_DATE_TO,
    trade_start: str | None = None,
    workers: int | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    root: str | Path | None = None,
    symbols: Sequence[Any] | None = None,
    allow_test_universe: bool = False,
    recognizer: str | None = None,
    execution_mode: str | None = None,
    dispatch_sessions: Mapping[tuple[str, str], int] | None = None,
    signal_cache_dir: str | Path | None = None,
    recognition_config: Any = None,
    require_signal_cache: bool = False,
    worker_source_override: str | None = None,
    fallback_workers: str | int | None = None,
    include_pattern_history: bool = False,
    snapshot_root: str | Path | None = None,
    *,
    discover_instruments_fn: Callable[[str | Path], Sequence[Any]] = discover_instruments,
    load_bars_fn: Callable[..., dict[str, Any]] = load_research_bars,
    atomic_write_fn: Callable[[str | Path, str], None] = atomic_write,
    benchmark_path: Path = BENCHMARK_PATH,
    legacy_benchmark_path: Path = LEGACY_BENCHMARK_PATH,
    benchmark_protocol_version: int = BENCHMARK_PROTOCOL_VERSION,
    strategy_version: str = STRATEGY_VERSION,
    adapter: ExecutionAdapter | None = None,
) -> dict[str, Any]:
    """Recognize and replay isolated accounts with a bounded worker pool."""
    actual_execution_mode = execution_mode or ("in_process" if allow_test_universe else "spawn")
    effective_config = resolve_daily_research_config(
        workers=workers,
        recognizer=recognizer,
        execution_mode=actual_execution_mode,
        fallback_workers=fallback_workers,
        benchmark_path=benchmark_path,
        legacy_benchmark_path=legacy_benchmark_path,
        benchmark_protocol_version=benchmark_protocol_version,
        strategy_version=strategy_version,
    )
    resolved_workers = int(effective_config["workers"])
    worker_source = worker_source_override or str(effective_config["worker_source"])
    resolved_recognizer = str(effective_config["recognizer"])
    if recognition_config is None:
        from ..research_config import current_recognition_experiment

        recognition_config = current_recognition_experiment()
    if getattr(recognition_config, "flag_stop_reentry", False):
        if require_signal_cache:
            raise ValueError("flag stop reentry requires causal recognition and cannot use a required signal cache")
        signal_cache_dir = None
    if require_signal_cache and signal_cache_dir is None:
        raise ValueError("signal_cache_dir is required when require_signal_cache is true")
    if include_pattern_history and signal_cache_dir is not None:
        raise ValueError("pattern history requires recognition without signal cache")
    snapshot: dict[str, Any] | None = None
    if snapshot_root is not None:
        from ..market_data.snapshot import UNIVERSE, verify_snapshot

        resolved_root = Path(snapshot_root).resolve()
        snapshot = verify_snapshot(resolved_root)
        if date_to is not None and date_to != snapshot["date_to"]:
            raise ValueError("date_to must match the frozen research snapshot")
        date_to = str(snapshot["date_to"])
        universe_path = resolved_root / UNIVERSE
    else:
        resolved_root = Path(root) if root else _REPO_ROOT
    time_mod = resolve_legacy_hook("caisen.backtest", "time", time)
    loaded_identity = resolve_legacy_hook(
        "caisen.backtest", "LOADED_SOURCE_IDENTITY", LOADED_SOURCE_IDENTITY
    )
    capture_identity_fn = resolve_legacy_hook(
        "caisen.backtest", "capture_source_identity", capture_source_identity
    )
    release_started = time_mod.perf_counter()
    universe = load_universe(universe_path, allow_test=allow_test_universe)
    today_date = client_date()
    resolved_date_to = (
        str(date_to)
        if snapshot is not None and date_to is not None
        else min(iso_date(date_to or today_date), today_date)
    )
    found = {(item.kind, item.code): item for item in discover_instruments_fn(resolved_root)}
    selected: list[tuple[str, str]] = [("stock", code) for code in universe["stocks"]] + [
        ("etf", code) for code in universe["etfs"]
    ]
    if symbols is not None:
        wanted = {
            (str(item[0]), str(item[1])) if isinstance(item, (tuple, list)) and len(item) == 2 else (None, str(item))
            for item in symbols
        }
        selected = [entry for entry in selected if entry in wanted or (None, entry[1]) in wanted]
        selected_keys = set(selected)
        for kind_item, code_item in sorted(
            (kind_val, code_val) for kind_val, code_val in wanted if kind_val is not None
        ):
            if (kind_item, code_item) not in selected_keys:
                selected.append((kind_item, code_item))
                selected_keys.add((kind_item, code_item))
    items: list[tuple[str, str, Any]] = [(kind, code, found.get((kind, code))) for kind, code in selected]
    total = len(items)
    resolved_output = Path(output_dir)
    resolved_output.mkdir(parents=True, exist_ok=True)
    manifest_path = resolved_output / "run-manifest.json"
    if manifest_path.exists():
        raise FileExistsError("research output already has a run manifest: %s" % manifest_path)
    account_dir = resolved_output / "accounts"
    account_dir.mkdir(exist_ok=True)
    json_path, html_path = resolved_output / "daily-research.json", resolved_output / "daily-research.html"
    progress_path = resolved_output / "progress.json"
    run_id = uuid4().hex
    selected_engine_version = BOUNDARY_FIRST_ENGINE_VERSION if resolved_recognizer == "boundary_first" else ENGINE_VERSION
    metadata: dict[str, Any] = {
        "run_id": run_id,
        "source_identity": dict(loaded_identity),
        "strategy_version": strategy_version,
        "recognizer_version": RECOGNIZER_VERSION,
        "engine_version": selected_engine_version,
        "versions": version_metadata(
            strategy_version=strategy_version, benchmark_protocol_version=benchmark_protocol_version
        ),
        "recognizer": resolved_recognizer,
        "source_rule_version": str(MAIN_RULES.get("source_rule_version", "unknown")),
        "recognition_rules": effective_config["recognition_rules"],
        "trading_rules": effective_config["trading_rules"],
        "universe": {
            "id": universe.get("id"),
            "date": universe.get("date"),
            "seed": universe.get("seed"),
            "stock_count": len(universe["stocks"]),
            "etf_count": len(universe["etfs"]),
            "selected_account_count": total,
        },
        "parameters": {
            "date_to": resolved_date_to,
            "client_date": today_date,
            "trade_start": trade_start,
            "workers": resolved_workers,
            "worker_source": worker_source,
            "recognizer": resolved_recognizer,
            "execution_mode": actual_execution_mode,
            "signal_cache_dir": (str(Path(signal_cache_dir).resolve()) if signal_cache_dir is not None else None),
            "recognition_config": recognition_config_value(recognition_config) or {},
            "initial_cash": STARTING_CASH,
            "lot_size": LOT_SIZE,
            "stop_pct": STOP_FRACTION,
            "target_pct": TARGET_FRACTION,
            "target_method": "signal_pattern_first_measured_target",
            "end_of_period_close": True,
            "include_pattern_history": bool(include_pattern_history),
        },
    }
    recognition_experiment = recognition_experiment_metadata(recognition_config)
    if snapshot is not None:
        metadata["input_snapshot"] = snapshot
    if recognition_experiment is not None:
        metadata["recognition_experiment"] = recognition_experiment
    if require_signal_cache:
        metadata["parameters"]["require_signal_cache"] = True
    manifest: dict[str, Any] = {
        **metadata,
        "status": "running",
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "output_dir": str(resolved_output.resolve()),
        "account_directory": str(account_dir.resolve()),
    }
    atomic_write_fn(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2))

    progress_state: dict[str, Any] = {
        "run_id": run_id,
        "status": "running",
        "stage": "recognition_and_replay",
        "completed": 0,
        "total": total,
        "elapsed_seconds": 0.0,
        "symbols_per_minute": 0.0,
        "eta_seconds": None,
        "cache_hits": 0,
        "active_symbols": [],
    }
    atomic_write_fn(progress_path, json.dumps(progress_state, ensure_ascii=False, indent=2))
    started = time_mod.perf_counter()
    last_progress_write = time.monotonic()
    account_summaries: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    starting_capital = total * STARTING_CASH
    timings = {"load_seconds": 0.0, "recognition_seconds": 0.0, "backtrader_seconds": 0.0}
    rss_start = rss_peak_bytes()
    completed = 0
    cache_hits = 0
    completed_symbols: set[str] = set()
    worker_progress: dict[str, dict[str, Any]] = {}
    worker_progress_lock = Lock()
    progress_queue: Any = None

    def make_progress_callback(kind: str, code: str) -> Callable[[Mapping[str, Any]], None]:
        key = "%s:%s" % (kind, code)

        def update(snapshot_item: Mapping[str, Any]) -> None:
            with worker_progress_lock:
                worker_progress[key] = {"kind": kind, "code": str(code), **dict(snapshot_item)}

        return update

    def drain_process_progress() -> None:
        if progress_queue is None:
            return
        while True:
            try:
                snapshot_item = progress_queue.get_nowait()
            except queue.Empty:
                return
            key = "%s:%s" % (snapshot_item.get("kind", ""), snapshot_item.get("code", ""))
            if key not in completed_symbols:
                with worker_progress_lock:
                    worker_progress[key] = dict(snapshot_item)

    def update_progress(symbol: str | None = None, force: bool = False, status: str = "running") -> None:
        nonlocal last_progress_write
        drain_process_progress()
        now = time.monotonic()
        if not force and now - last_progress_write < 2.0:
            return
        elapsed = time.perf_counter() - started
        rate_per_min = (completed / elapsed * 60.0) if elapsed > 0 and completed > 0 else 0.0
        eta_seconds = (
            (elapsed * (total - completed) / completed)
            if 0 < completed < total
            else 0.0
            if completed >= total
            else None
        )
        progress_state.update(
            status=status,
            completed=completed,
            total=total,
            elapsed_seconds=elapsed,
            symbols_per_minute=round(rate_per_min, 2),
            eta_seconds=round(eta_seconds, 1) if eta_seconds is not None else None,
            cache_hits=cache_hits,
        )
        if symbol:
            progress_state["symbol"] = symbol
        with worker_progress_lock:
            progress_state["active_symbols"] = sorted(
                (dict(item) for item in worker_progress.values()),
                key=lambda item: (item.get("kind", ""), item.get("code", "")),
            )
        atomic_write_fn(progress_path, json.dumps(progress_state, ensure_ascii=False, indent=2))
        if progress_callback:
            progress_callback(dict(progress_state))
        last_progress_write = now

    def accept_summary(row: dict[str, Any]) -> None:
        nonlocal completed, cache_hits
        account_summaries.append(row)
        code_val, kind_val = str(row["code"]), str(row["kind"])
        completed_symbols.add("%s:%s" % (kind_val, code_val))
        if (row.get("recognition_stats") or {}).get("cache_hit") is True:
            cache_hits += 1
        if row.get("error"):
            errors.append({"code": code_val, "kind": kind_val, "error": row["error"]})
        completed += 1
        with worker_progress_lock:
            worker_progress.pop("%s:%s" % (kind_val, code_val), None)
        update_progress(symbol=code_val)

    def persist_account(account: dict[str, Any]) -> None:
        code_val, kind_val = str(account["code"]), str(account["kind"])
        safe_code = re.sub(r"[^A-Za-z0-9_-]", "_", code_val)
        account_path = account_dir / ("%s-%s.json" % (kind_val, safe_code))
        account.setdefault("recognizer", resolved_recognizer)
        stamp_recognition_experiment(account, recognition_config)
        finalize_account(account, strategy_version=strategy_version)
        atomic_write_fn(account_path, json.dumps(account, ensure_ascii=False, indent=2, default=json_default))
        accept_summary(account_summary_row(account, account_path, resolved_output))

    def empty_account(
        code_val: str,
        kind_val: str,
        status: str,
        error: str | None = None,
        provenance: Mapping[str, Any] | None = None,
        signals: Sequence[Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "code": code_val,
            "kind": kind_val,
            "status": status,
            "starting_cash": STARTING_CASH,
            "ending_equity": STARTING_CASH,
            "signals": list(signals or []),
            "patterns": [],
            "trades": [],
            "daily_equity": [],
            "rejections": [],
            "order_events": [],
            "provenance": dict(provenance or {}),
            "accounting_checks": {
                "cash_plus_position_equals_equity": True,
                "realized_pnl_matches_ending_equity": True,
            },
            "error": error,
        }

    max_inflight = max(1, resolved_workers * 2)
    if execution_mode not in (None, "spawn", "in_process"):
        raise ValueError("execution_mode must be spawn or in_process")
    process_mode = execution_mode == "spawn" or (execution_mode is None and not allow_test_universe)
    if execution_mode == "in_process":
        process_mode = False
    if process_mode:
        process_context = multiprocessing.get_context("spawn")
        progress_queue = process_context.Queue(maxsize=max(16, resolved_workers * 4))
        executor: ProcessPoolExecutor | ThreadPoolExecutor = ProcessPoolExecutor(
            max_workers=resolved_workers,
            mp_context=process_context,
            initializer=set_worker_progress_queue,
            initargs=(progress_queue,),
        )
    else:
        executor = ThreadPoolExecutor(max_workers=resolved_workers, thread_name_prefix="daily-research")
    next_item = 0
    futures: dict[Future[Any], tuple[str, str]] = {}

    def estimated_input_size(instrument: Any) -> int:
        try:
            return Path(instrument.path).stat().st_size
        except OSError:
            return -1

    sessions_map = dispatch_sessions or {}
    items.sort(
        key=lambda row: (
            int(sessions_map.get((row[0], row[1]), estimated_input_size(row[2]) if row[2] is not None else -1)),
            row[0],
            row[1],
        ),
        reverse=True,
    )
    try:
        while next_item < total or futures:
            while next_item < total and len(futures) < max_inflight:
                kind_val, code_val, instrument = items[next_item]
                next_item += 1
                if instrument is None:
                    persist_account(
                        empty_account(
                            code_val,
                            kind_val,
                            "missing_inventory_file",
                            "symbol is absent from current local inventory",
                        )
                    )
                else:
                    callback = make_progress_callback(kind_val, code_val)
                    callback({"phase": "running" if process_mode else "queued", "bars_completed": 0, "bars_total": None})
                    if process_mode:
                        account_path = account_dir / (
                            "%s-%s.json" % (kind_val, re.sub(r"[^A-Za-z0-9_-]", "_", code_val))
                        )
                        future = executor.submit(
                            complete_account_task,
                            instrument,
                            str(resolved_root),
                            resolved_date_to,
                            trade_start,
                            str(account_path),
                            resolved_recognizer,
                            str(signal_cache_dir) if signal_cache_dir is not None else None,
                            recognition_config,
                            require_signal_cache,
                            include_pattern_history,
                        )
                    else:
                        prepare_fn = resolve_legacy_hook(
                            "caisen.backtest", "_prepare_account", prepare_account
                        )
                        if prepare_fn is prepare_account:
                            future = executor.submit(
                                prepare_account,
                                instrument,
                                resolved_root,
                                resolved_date_to,
                                trade_start,
                                callback,
                                resolved_recognizer,
                                signal_cache_dir,
                                recognition_config,
                                require_signal_cache,
                                include_pattern_history,
                                load_bars_fn=load_bars_fn,
                                atomic_write_fn=atomic_write_fn,
                                adapter=adapter,
                            )
                        else:
                            future = executor.submit(
                                prepare_fn,
                                instrument,
                                resolved_root,
                                resolved_date_to,
                                trade_start,
                                callback,
                                resolved_recognizer,
                                signal_cache_dir,
                                recognition_config,
                                require_signal_cache,
                                include_pattern_history,
                            )
                    futures[future] = (kind_val, code_val)
            if not futures:
                continue
            done, _ = wait(tuple(futures), timeout=2.0, return_when=FIRST_COMPLETED)
            if not done:
                update_progress()
                continue
            for future in done:
                kind_val, code_val = futures.pop(future)
                prepared: dict[str, Any] | None = None
                account: dict[str, Any] | None = None
                try:
                    result = future.result()
                    if process_mode:
                        row = result
                        prepared = None
                        timings["load_seconds"] += row["timings"]["load_seconds"]
                        timings["recognition_seconds"] += row["timings"]["recognition_seconds"]
                        timings["backtrader_seconds"] += row["timings"]["backtrader_seconds"]
                        make_progress_callback(kind_val, code_val)(
                            {"phase": "saving", "bars_completed": 0, "bars_total": 0}
                        )
                        update_progress(symbol=code_val)
                        accept_summary(row)
                        continue
                    prepared_result: dict[str, Any] = result
                    prepared = prepared_result
                    make_progress_callback(kind_val, code_val)(
                        {
                            "phase": "backtrader" if prepared_result.get("status") == "ready" else "saving",
                            "bars_completed": len(prepared_result.get("bars", [])),
                            "bars_total": len(prepared_result.get("bars", [])),
                        }
                    )
                    update_progress(symbol=code_val)
                    timings["load_seconds"] += prepared_result["load_seconds"]
                    timings["recognition_seconds"] += prepared_result["recognition_seconds"]
                    account = account_from_prepared(
                        prepared_result,
                        code_val,
                        kind_val,
                        adapter=adapter,
                        strategy_version=strategy_version,
                    )
                    timings["backtrader_seconds"] += account["timings"]["backtrader_seconds"]
                except Exception as exc:
                    account = empty_account(
                        code_val,
                        kind_val,
                        "failed",
                        "%s: %s" % (type(exc).__name__, exc),
                        provenance=(prepared or {}).get("provenance", {}),
                        signals=(prepared or {}).get("signals", []),
                    )
                persist_account(account)
    finally:
        executor.shutdown(wait=True, cancel_futures=False)

    progress_state["stage"] = "reporting"
    update_progress(force=True, status="reporting")
    if progress_queue is not None:
        progress_queue.close()
        progress_queue.join_thread()
    return write_research_reports(
        account_summaries=account_summaries,
        metadata=metadata,
        manifest=manifest,
        progress_state=progress_state,
        resolved_date_to=resolved_date_to,
        starting_capital=starting_capital,
        timings=timings,
        errors=errors,
        completed=completed,
        total=total,
        started=started,
        release_started=release_started,
        rss_start=rss_start,
        rss_peak_bytes_fn=rss_peak_bytes,
        loaded_identity=loaded_identity,
        capture_identity_fn=capture_identity_fn,
        json_path=json_path,
        html_path=html_path,
        manifest_path=manifest_path,
        progress_path=progress_path,
        account_dir=account_dir,
        time_mod=time_mod,
        atomic_write_fn=atomic_write_fn,
        progress_callback=progress_callback,
    )
