"""Modular daily backtest deep module with isolated Backtrader ExecutionAdapter."""
# pyright: reportUnknownVariableType=false, reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportPrivateUsage=false, reportUnusedImport=false, reportUnusedFunction=false

from __future__ import annotations

import time
from typing import Any

from ..market_data import TICK_RULE_VERSION, discover_instruments
from ..runtime_identity import LOADED_SOURCE_IDENTITY, capture_source_identity
from .adapter import (
    LOT_SIZE,
    MAIN_BOTTOM_TYPES,
    PATTERN_TYPES,
    SUPPORT_SPRING_TARGET_FRACTION,
    SUPPORT_SPRING_TARGET_METHOD,
    TARGET_METHOD,
    ExecutionAdapter,
    ExecutionPolicy,
    ExecutionResult,
    _signal_global_index,
    check_flag_reentry_eligibility,
    expand_signal_patterns,
    expand_signal_patterns as _expand_signal_patterns,
    select_measured_target,
    select_measured_target as _select_measured_target,
    signal_pattern_payloads as _signal_pattern_payloads,
    simulate_flag_reentry,
    simulate_independent_trades,
)
from .backtrader_adapter import BacktraderExecutionAdapter
from .fixed_runner import (
    EXPERIMENT_BASELINE,
    EXPERIMENT_NECKLINE_MIN3,
    EXPERIMENT_NECKLINE_SPAN_FIRST,
    EXPERIMENT_OPEN_ADMISSION,
    EXPERIMENT_PATTERN_TYPES,
    STRATEGY_VERSION,
    STRATEGY_VERSION_V1,
    STRATEGY_VERSION_V2,
    SUPPORTED_STRATEGY_VERSIONS,
    TARGET_FRACTION,
    _default_split_date,
    _eligible_main_patterns,
    _evidence_value,
    _execution_suppressed,
    _experiment_spec,
    _iso,
    _link_main_bottom_children,
    _main_bottom_detector,
    _normalize_evaluation_windows,
    _open_admission_gate,
    _pattern_audit_tag,
    _pattern_evidence,
    _prefix_signals,
    _quality_pass,
    _result_payload,
    _tag_admission_reason,
    _wilder_atr_by_index,
    run_fixed_backtest,
    run_strategy_experiment,
    run_strategy_experiment_suite,
    simulate_fixed_trades,
    simulate_flag_reentry_history,
)
from .metrics import (
    STARTING_CASH,
    STOP_FRACTION,
    calculate_metrics,
    calculate_trade_quality_metrics,
    group_trade_metrics,
)
from .research_benchmark import (
    BENCHMARK_ENGINE_REPETITIONS,
    BENCHMARK_PROCESS_TREE_RSS_CAP,
    BENCHMARK_PROTOCOL_VERSION,
    BENCHMARK_REPETITIONS,
    BENCHMARK_SELECTION_VERSION,
    BENCHMARK_WORKER_COUNTS,
    account_ledger_payloads as _account_ledger_payloads,
    account_ledger_signature as _account_ledger_signature,
    account_reference_map as _account_reference_map,
    all_ledger_checks_pass as _all_ledger_checks_pass,
    atomic_write as _atomic_write,
    benchmark_current_v8_pool as _benchmark_current_v8_pool_impl,
    benchmark_daily_research as _benchmark_daily_research_impl,
    benchmark_engine_pool as _benchmark_engine_pool_impl,
    compare_account_ledgers as _compare_account_ledgers,
    first_account_ledger_divergence as _first_account_ledger_divergence,
    first_value_difference as _first_value_difference,
    json_default as _json_default,
    normalize_order_refs as _normalize_order_refs,
    normalized_order_ref as _normalized_order_ref,
    process_tree_rss_bytes as _process_tree_rss_bytes,
    result_signature as _result_signature,
    run_with_process_tree_peak as _run_with_process_tree_peak,
    select_benchmark_workers as _select_benchmark_workers,
    select_safe_worker_count as _select_safe_worker_count,
    signal_event_signature_payload as _signal_event_signature_payload,
    signal_event_signature_sha256 as _signal_event_signature_sha256,
    sum_recognition_stats as _sum_recognition_stats,
    trade_sort_key as _trade_sort_key,
    write_benchmark_progress as _write_benchmark_progress,
)
from .research_runner import (
    BENCHMARK_PATH,
    BENCHMARK_POLICY_SCOPE,
    BENCHMARK_TARGET_SESSIONS,
    BOUNDARY_FIRST_ENGINE_VERSION,
    DEFAULT_DATE_TO,
    DEFAULT_RECOGNIZER,
    ENGINE_VERSION,
    FALLBACK_BENCHMARK_PATHS,
    LEGACY_BENCHMARK_PATH,
    MAIN_RULES,
    RECOGNIZER_VERSION,
    UNIVERSE_DATE,
    UNIVERSE_ID,
    UNIVERSE_SEED,
    _DEFAULT_BENCHMARK_PATH,
    AggregateEquityCurve as _aggregate_equity_curve,
    account_from_prepared as _account_from_prepared,
    account_summary_row as _account_summary_row,
    client_date as _client_date,
    complete_account_task as _complete_account_task,
    create_universe as _create_universe_impl,
    current_execution_source_hashes as _current_execution_source_hashes,
    default_multiprocess_workers,
    effective_rule_metadata as _effective_rule_metadata,
    finalize_account as _finalize_account,
    group_metrics as _group_metrics,
    instrument_tick as _instrument_tick,
    is_sha256_hex as _is_sha256_hex,
    load_research_bars,
    load_universe as _load_universe,
    prepare_account as _prepare_account_impl,
    read_signal_cache as _read_signal_cache,
    recognition_config_value as _recognition_config_value,
    recognition_experiment_metadata as _recognition_experiment_metadata,
    report_html as _report_html,
    resolve_daily_research_config as _resolve_daily_research_config_impl,
    resolve_execution_config as _resolve_execution_config_impl,
    resolve_workers as _resolve_workers_impl,
    rss_peak_bytes as _rss_peak_bytes,
    run_daily_research as _run_daily_research_impl,
    select_benchmark_members as _select_benchmark_members,
    set_worker_progress_queue as _set_worker_progress_queue,
    signal_cache_identity as _signal_cache_identity,
    stamp_recognition_experiment as _stamp_recognition_experiment,
    summarize_research as _summarize,
    validated_benchmark_config as _validated_benchmark_config_impl,
    version_metadata as _version_metadata_impl,
    worker_progress_callback as _worker_progress_callback,
    write_signal_cache as _write_signal_cache_impl,
)


def create_universe(instruments, path, seed=UNIVERSE_SEED, sampled_on=UNIVERSE_DATE):
    return _create_universe_impl(
        instruments, path, seed=seed, sampled_on=sampled_on, atomic_write_fn=_atomic_write
    )


def _version_metadata():
    return _version_metadata_impl(
        strategy_version=STRATEGY_VERSION,
        benchmark_protocol_version=BENCHMARK_PROTOCOL_VERSION,
    )


def _validated_benchmark_config(expected_recognizer=None):
    return _validated_benchmark_config_impl(
        expected_recognizer=expected_recognizer,
        benchmark_path=BENCHMARK_PATH,
        benchmark_protocol_version=BENCHMARK_PROTOCOL_VERSION,
        strategy_version=STRATEGY_VERSION,
    )


def _resolve_workers(workers, recognizer=None, fallback_workers=None):
    return _resolve_workers_impl(
        workers,
        recognizer=recognizer,
        fallback_workers=fallback_workers,
        benchmark_path=BENCHMARK_PATH,
        legacy_benchmark_path=LEGACY_BENCHMARK_PATH,
        benchmark_protocol_version=BENCHMARK_PROTOCOL_VERSION,
        strategy_version=STRATEGY_VERSION,
    )


def _resolve_execution_config(workers=None, recognizer=None, fallback_workers=None):
    return _resolve_execution_config_impl(
        workers=workers,
        recognizer=recognizer,
        fallback_workers=fallback_workers,
        benchmark_path=BENCHMARK_PATH,
        legacy_benchmark_path=LEGACY_BENCHMARK_PATH,
        benchmark_protocol_version=BENCHMARK_PROTOCOL_VERSION,
        strategy_version=STRATEGY_VERSION,
    )


def resolve_daily_research_config(
    workers=None, recognizer=None, execution_mode="spawn", fallback_workers=None
):
    return _resolve_daily_research_config_impl(
        workers=workers,
        recognizer=recognizer,
        execution_mode=execution_mode,
        fallback_workers=fallback_workers,
        benchmark_path=BENCHMARK_PATH,
        legacy_benchmark_path=LEGACY_BENCHMARK_PATH,
        benchmark_protocol_version=BENCHMARK_PROTOCOL_VERSION,
        strategy_version=STRATEGY_VERSION,
    )


def _write_signal_cache(path, key, identity, signals, recognition_stats):
    return _write_signal_cache_impl(
        path, key, identity, signals, recognition_stats, atomic_write_fn=_atomic_write
    )


def _prepare_account(
    instrument,
    root,
    date_to,
    trade_start,
    progress_callback=None,
    recognizer="v7",
    signal_cache_dir=None,
    recognition_config=None,
    require_signal_cache=False,
    include_pattern_history=False,
):
    return _prepare_account_impl(
        instrument,
        root,
        date_to,
        trade_start,
        progress_callback=progress_callback,
        recognizer=recognizer,
        signal_cache_dir=signal_cache_dir,
        recognition_config=recognition_config,
        require_signal_cache=require_signal_cache,
        include_pattern_history=include_pattern_history,
        load_bars_fn=load_research_bars,
        atomic_write_fn=_atomic_write,
    )


def run_daily_research(
    universe_path,
    output_dir,
    date_to=DEFAULT_DATE_TO,
    trade_start=None,
    workers=None,
    progress_callback=None,
    root=None,
    symbols=None,
    allow_test_universe=False,
    recognizer=None,
    execution_mode=None,
    dispatch_sessions=None,
    signal_cache_dir=None,
    recognition_config=None,
    require_signal_cache=False,
    worker_source_override=None,
    fallback_workers=None,
    include_pattern_history=False,
    snapshot_root=None,
):
    return _run_daily_research_impl(
        universe_path,
        output_dir,
        date_to=date_to,
        trade_start=trade_start,
        workers=workers,
        progress_callback=progress_callback,
        root=root,
        symbols=symbols,
        allow_test_universe=allow_test_universe,
        recognizer=recognizer,
        execution_mode=execution_mode,
        dispatch_sessions=dispatch_sessions,
        signal_cache_dir=signal_cache_dir,
        recognition_config=recognition_config,
        require_signal_cache=require_signal_cache,
        worker_source_override=worker_source_override,
        fallback_workers=fallback_workers,
        include_pattern_history=include_pattern_history,
        snapshot_root=snapshot_root,
        discover_instruments_fn=discover_instruments,
        load_bars_fn=load_research_bars,
        atomic_write_fn=_atomic_write,
        benchmark_path=BENCHMARK_PATH,
        legacy_benchmark_path=LEGACY_BENCHMARK_PATH,
        benchmark_protocol_version=BENCHMARK_PROTOCOL_VERSION,
        strategy_version=STRATEGY_VERSION,
    )


def benchmark_daily_research(
    universe_path,
    output_dir,
    root=None,
    date_to=DEFAULT_DATE_TO,
    trade_start=None,
    per_history=2,
    repetitions=BENCHMARK_REPETITIONS,
):
    return _benchmark_daily_research_impl(
        universe_path,
        output_dir,
        root=root,
        date_to=date_to,
        trade_start=trade_start,
        per_history=per_history,
        repetitions=repetitions,
        load_universe_fn=_load_universe,
        discover_instruments_fn=discover_instruments,
        load_bars_fn=load_research_bars,
        select_benchmark_members_fn=_select_benchmark_members,
        run_daily_research_fn=run_daily_research,
        version_metadata_fn=_version_metadata,
        client_date_fn=_client_date,
        atomic_write_fn=_atomic_write,
        perf_counter_fn=time.perf_counter,
    )


def benchmark_current_v8_pool(
    universe_path,
    output_dir,
    root=None,
    date_to="2026-10-30",
    trade_start=None,
    cohort_path=None,
    cases_path=None,
    archive_reference_path=None,
    snapshot_reference_path=None,
    repetitions=1,
    progress_callback=None,
):
    return _benchmark_current_v8_pool_impl(
        universe_path,
        output_dir,
        root=root,
        date_to=date_to,
        trade_start=trade_start,
        cohort_path=cohort_path,
        cases_path=cases_path,
        archive_reference_path=archive_reference_path,
        snapshot_reference_path=snapshot_reference_path,
        repetitions=repetitions,
        progress_callback=progress_callback,
        load_universe_fn=_load_universe,
        discover_instruments_fn=discover_instruments,
        load_bars_fn=load_research_bars,
        run_daily_research_fn=run_daily_research,
        run_with_process_tree_peak_fn=_run_with_process_tree_peak,
        version_metadata_fn=_version_metadata,
        client_date_fn=_client_date,
        atomic_write_fn=_atomic_write,
        perf_counter_fn=time.perf_counter,
        strategy_version=STRATEGY_VERSION,
    )


def benchmark_engine_pool(
    universe_path,
    output_dir,
    root=None,
    date_to="2026-11-01",
    trade_start=None,
    cohort_path=None,
    cases_path=None,
    repetitions=BENCHMARK_ENGINE_REPETITIONS,
    progress_callback=None,
    reference_path=None,
):
    return _benchmark_engine_pool_impl(
        universe_path,
        output_dir,
        root=root,
        date_to=date_to,
        trade_start=trade_start,
        cohort_path=cohort_path,
        cases_path=cases_path,
        repetitions=repetitions,
        progress_callback=progress_callback,
        reference_path=reference_path,
        load_universe_fn=_load_universe,
        discover_instruments_fn=discover_instruments,
        run_daily_research_fn=run_daily_research,
        run_with_process_tree_peak_fn=_run_with_process_tree_peak,
        version_metadata_fn=_version_metadata,
        client_date_fn=_client_date,
        atomic_write_fn=_atomic_write,
        strategy_version=STRATEGY_VERSION,
    )


def run_backtest(
    bars: Any,
    code: str,
    kind: str,
    timeframe: str = "1d",
    cash: float = STARTING_CASH,
    start: Any = None,
    calendar: Any = None,
) -> dict[str, Any]:
    """Compatibility entry point for the sole daily fixed-risk strategy."""
    return run_fixed_backtest(
        bars,
        code,
        kind,
        timeframe=timeframe,
        cash=cash,
        trade_start=start,
        calendar=calendar,
    )


__all__ = [
    "BENCHMARK_ENGINE_REPETITIONS",
    "BENCHMARK_PATH",
    "BENCHMARK_POLICY_SCOPE",
    "BENCHMARK_PROCESS_TREE_RSS_CAP",
    "BENCHMARK_PROTOCOL_VERSION",
    "BENCHMARK_REPETITIONS",
    "BENCHMARK_SELECTION_VERSION",
    "BENCHMARK_TARGET_SESSIONS",
    "BENCHMARK_WORKER_COUNTS",
    "BOUNDARY_FIRST_ENGINE_VERSION",
    "BacktraderExecutionAdapter",
    "DEFAULT_DATE_TO",
    "DEFAULT_RECOGNIZER",
    "ENGINE_VERSION",
    "EXPERIMENT_BASELINE",
    "EXPERIMENT_NECKLINE_MIN3",
    "EXPERIMENT_NECKLINE_SPAN_FIRST",
    "EXPERIMENT_OPEN_ADMISSION",
    "EXPERIMENT_PATTERN_TYPES",
    "ExecutionAdapter",
    "ExecutionPolicy",
    "ExecutionResult",
    "FALLBACK_BENCHMARK_PATHS",
    "LEGACY_BENCHMARK_PATH",
    "LOADED_SOURCE_IDENTITY",
    "LOT_SIZE",
    "MAIN_BOTTOM_TYPES",
    "MAIN_RULES",
    "PATTERN_TYPES",
    "RECOGNIZER_VERSION",
    "STARTING_CASH",
    "STOP_FRACTION",
    "STRATEGY_VERSION",
    "STRATEGY_VERSION_V1",
    "STRATEGY_VERSION_V2",
    "SUPPORTED_STRATEGY_VERSIONS",
    "SUPPORT_SPRING_TARGET_FRACTION",
    "SUPPORT_SPRING_TARGET_METHOD",
    "TARGET_FRACTION",
    "TARGET_METHOD",
    "TICK_RULE_VERSION",
    "UNIVERSE_DATE",
    "UNIVERSE_ID",
    "UNIVERSE_SEED",
    "benchmark_current_v8_pool",
    "benchmark_daily_research",
    "benchmark_engine_pool",
    "calculate_metrics",
    "calculate_trade_quality_metrics",
    "capture_source_identity",
    "check_flag_reentry_eligibility",
    "create_universe",
    "default_multiprocess_workers",
    "discover_instruments",
    "expand_signal_patterns",
    "group_trade_metrics",
    "load_research_bars",
    "resolve_daily_research_config",
    "run_backtest",
    "run_daily_research",
    "run_fixed_backtest",
    "run_strategy_experiment",
    "run_strategy_experiment_suite",
    "select_measured_target",
    "simulate_fixed_trades",
    "simulate_flag_reentry",
    "simulate_flag_reentry_history",
    "simulate_independent_trades",
]
