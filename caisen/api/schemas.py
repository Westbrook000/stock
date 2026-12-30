"""Pydantic v2 request and response contracts for the Caisen API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

from caisen.scan_summary import strip_legacy_suppression_metadata


def _drop_legacy_suppression_metadata(data: Any) -> Any:
    """Silently ignore removed nested-suppression fields in historical payloads."""
    return strip_legacy_suppression_metadata(data)


class _ExtensibleModel(BaseModel):
    model_config = ConfigDict(extra="allow")


class _PatternContractModel(_ExtensibleModel):
    @model_validator(mode="before")
    @classmethod
    def _ignore_legacy_suppression_fields(cls, data: Any) -> Any:
        return _drop_legacy_suppression_metadata(data)


DecisionAction = Literal[
    "CONSIDER_BUY",
    "WATCH",
    "SELL_IF_HELD",
    "WAIT",
    "INSUFFICIENT_DATA",
]

TimeframeLiteral = Literal["1d", "1w"]
InstrumentKindLiteral = Literal["stock", "etf"]


class HealthResponse(_ExtensibleModel):
    status: str
    system: str
    rule_version: str
    app_version: str
    broker_orders: bool
    scan_pattern_types: List[str]
    recognition_experiment: str
    recognition_config: Optional[List[Any]] = None
    source_identity: Dict[str, Any]
    pid: int
    research_snapshot_date: str
    research_snapshot_id: str


class ScanCreateRequest(_ExtensibleModel):
    timeframes: Optional[List[str]] = None
    kinds: Optional[List[str]] = None
    limit: Optional[int] = None
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    pattern_types: Optional[List[str]] = Field(
        default=None,
        description="Scan Shape Scope: enabled pattern types evaluated by the market scan.",
    )
    experiment: Optional[str] = None


class ScanCreateResponse(_ExtensibleModel):
    job_id: str
    status: str


class ScanRunItem(_ExtensibleModel):
    run_id: Optional[str] = None
    job_id: Optional[str] = None
    status: str
    progress: float = 0.0
    scanned: int = 0
    total: int = 0
    result_count: Optional[int] = None
    rule_version: Optional[str] = None
    app_version: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    params: Dict[str, Any] = {}
    versions: Optional[Dict[str, Any]] = None
    inventory: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]] = None
    error: Optional[str] = None


class ScanListResponse(_ExtensibleModel):
    items: List[ScanRunItem]
    total: int
    page: int
    page_size: int


class ScanBreakoutAttempt(_ExtensibleModel):
    state: Optional[str] = None
    started_at: Optional[str] = None
    boundary: Optional[float] = None
    atr14_previous: Optional[float] = None
    required_close: Optional[float] = None
    confirmed_at: Optional[str] = None
    events: Optional[List[Dict[str, Any]]] = None


class ScanDeleteResponse(_ExtensibleModel):
    run_id: str
    deleted: bool


class ScanPatternQuality(_ExtensibleModel):
    formation_days: Optional[int] = None
    annualized_slope: Optional[float] = None
    touch_count: Optional[int] = None
    max_touch_gap_ratio: Optional[float] = None
    position_ratio: Optional[float] = None
    prepattern_drawdown: Optional[float] = None
    volume_ratio: Optional[float] = None
    correction_ratio: Optional[float] = None
    channel_width_ratio: Optional[float] = None
    pole_gain_pct: Optional[float] = None
    pole_er: Optional[float] = None
    prior_high_cleared: Optional[bool] = None


class ScanPatternSummary(_PatternContractModel):
    pattern_id: Optional[str] = None
    pattern_type: str
    direction: Optional[str] = None
    timeframe: str
    state: Optional[str] = None
    formed_at: Optional[str] = None
    confirmation_date: Optional[str] = None
    is_main_structure: Optional[bool] = None
    selected_main: Optional[bool] = None
    decision_pattern: Optional[bool] = None
    evidence: List[Dict[str, Any]] = []
    thumbnail: Optional[Dict[str, Any]] = None
    breakout_attempt: Optional[ScanBreakoutAttempt] = None
    quality: Optional[ScanPatternQuality] = None


class ScanSelectedPlan(_ExtensibleModel):
    timeframe: Optional[str] = None
    planned_risk_pct: Optional[float] = None
    measured_target_status: Optional[str] = None
    measured_target_price: Optional[float] = None
    reward_risk: Optional[float] = None
    targets: List[float] = []


class ScanWatchLabel(_ExtensibleModel):
    label_kind: Optional[str] = None
    label: Optional[str] = None
    level: Optional[float] = None
    distance_atr: Optional[float] = None
    tolerance: Optional[float] = None
    required_close: Optional[float] = None
    pullback_level: Optional[str] = None
    confirmation_date: Optional[str] = None


class ScanWatchItem(_ExtensibleModel):
    pattern_id: Optional[str] = None
    timeframe: Optional[str] = None
    pattern_type: Optional[str] = None
    observed_date: Optional[str] = None
    boundary: Optional[float] = None
    close: Optional[float] = None
    previous_atr: Optional[float] = None
    distance_atr: Optional[float] = None
    labels: Optional[List[ScanWatchLabel]] = None


class ScanResultRow(_ExtensibleModel):
    summary_version: Optional[int] = None
    code: str
    kind: str
    name: Optional[str] = None
    category: Optional[str] = None
    action: str
    latest_date: Optional[str] = None
    latest_close: Optional[float] = None
    state: Optional[str] = None
    reason_codes: List[str] = []
    error: Optional[str] = None
    patterns: List[ScanPatternSummary] = []
    selected_plan: Optional[ScanSelectedPlan] = None
    watch: List[ScanWatchItem] = []
    mini_candles_u8: Optional[str] = None


class ScanResultsResponse(_ExtensibleModel):
    items: List[ScanResultRow]
    total: int
    page: int
    page_size: int
    detail_notice: str


class DataRefreshRequest(_ExtensibleModel):
    code: Optional[str] = None
    kind: Optional[str] = None
    scope: Optional[str] = None
    workers: Optional[int] = Field(default=None, ge=1, le=8)


class DataRefreshResponse(_ExtensibleModel):
    job_id: str
    status: str
    scope: str


class JobStatusResponse(_ExtensibleModel):
    job_id: Optional[str] = None
    job_type: Optional[str] = None
    status: str
    progress: float = 0.0
    scanned: Optional[int] = None
    completed: Optional[int] = None
    total: Optional[int] = None
    result_count: Optional[int] = None
    rule_version: Optional[str] = None
    versions: Optional[Dict[str, Any]] = None
    inventory: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]] = None
    error: Optional[str] = None
    pattern_types: Optional[List[str]] = None
    results: Optional[List[Any]] = None
    failures: Optional[List[Any]] = None
    success_count: Optional[int] = None
    failure_count: Optional[int] = None
    summary: Optional[Dict[str, Any]] = None
    symbol_names_updated: Optional[bool] = None
    symbol_names_updated_at: Optional[str] = None
    symbol_names_updated_kinds: Optional[List[str]] = None
    symbol_names_error: Optional[str] = None


class ChartBar(_ExtensibleModel):
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: float


class TradePlan(_ExtensibleModel):
    decision: Optional[str] = None
    reason_codes: List[str] = []
    timeframe: Optional[str] = None
    entry_price: Optional[float] = None
    stop_price: Optional[float] = None
    targets: List[float] = []
    planned_risk_pct: Optional[float] = None
    reward_risk: Optional[float] = None
    measured_target_status: Optional[str] = None
    measured_target_price: Optional[float] = None


class AnalysisPattern(_PatternContractModel):
    pattern_id: str
    code: str
    kind: str
    timeframe: str
    pattern_type: str
    direction: str
    state: str
    formed_at: str
    formation_start: Optional[str] = None
    formation_end: Optional[str] = None
    formation_bars: Optional[int] = None
    confirmed_at: Any = None
    key_points: Dict[str, Any] = {}
    neckline: Optional[Dict[str, float]] = None
    invalidation: Optional[float] = None
    targets: List[float] = []
    evidence: List[Dict[str, Any]] = []
    volume_ratio: Optional[float] = None
    volume_verified: bool = False
    rule_version: str = "caisen-v17"
    data_version: str = "unknown"
    flags: List[str] = []
    execution_rules_verified: bool = False
    last_observed_date: Optional[str] = None
    confirmation_date: Optional[str] = None
    source_rule_version: str = "caisen-rules-v7"
    chart_offset: int = 0
    display_label: Optional[str] = None
    trade_plan: Optional[TradePlan] = None


class StrategyEvent(_ExtensibleModel):
    timeframe: str
    signal_date: Optional[str] = None
    entry_date: Optional[str] = None
    primary_pattern_id: Optional[str] = None
    pattern_ids: List[str] = []


class DecisionPayload(_ExtensibleModel):
    code: Optional[str] = None
    kind: Optional[str] = None
    action: DecisionAction
    reason_codes: List[str] = []
    explanation: str = ""
    patterns: List[AnalysisPattern] = []
    data_quality: Dict[str, Any] = {}
    data_warnings: List[str] = []
    timeframe_conflict: bool = False
    confirmed_timeframes: int = 0
    selected_plan: Optional[TradePlan] = None
    candidate_plans: List[TradePlan] = []
    watch: List[ScanWatchItem] = []
    rank: Dict[str, Any] = {}
    order_submitted: bool = False
    pattern_migration: Dict[str, Any] = {}


class OtherConfirmedPatternSummary(_ExtensibleModel):
    pattern_type: str
    state: str
    direction: str
    confirmed_at: Any = None


class TimeframeComparison(_ExtensibleModel):
    requested: str
    other_timeframe: str
    other_confirmed_patterns: List[OtherConfirmedPatternSummary] = []
    conflict: bool = False


def _empty_chart_bars() -> List[ChartBar]:
    return []


class AnalysisResponse(_ExtensibleModel):
    code: str
    kind: str
    name: Optional[str] = None
    timeframe: str
    latest_date: Optional[str] = None
    bars: List[ChartBar] = Field(default_factory=_empty_chart_bars, alias="_bars")
    chart_offset: int = Field(default=0, alias="_chart_offset")
    chart_is_preview: bool = False
    bar_count: int = 0
    data_provenance: Dict[str, Any] = {}
    strategy_version: str
    target_method: str
    display_derivation_version: str
    recognition_experiment: str
    strategy_events: List[StrategyEvent] = []
    data_quality: Dict[str, Any] = {}
    patterns: List[AnalysisPattern] = []
    decision: DecisionPayload
    pattern_migration: Dict[str, Any] = {}
    book_pattern_catalog: Dict[str, Any] = {}
    timeframe_comparison: TimeframeComparison

    model_config = ConfigDict(extra="allow", populate_by_name=True)


class DailyBacktestCreateRequest(_ExtensibleModel):
    experiment: Optional[str] = None


class DailyBacktestCreateResponse(_ExtensibleModel):
    job_id: str
    status: str
    params: Dict[str, Any]
    strategy_version: str
    recognizer_version: str
    engine_version: str
    source_rule_version: str
    versions: Dict[str, Any]


class ShapePerformanceMetrics(_ExtensibleModel):
    trade_count: Optional[int] = None
    win_rate: Optional[float] = None
    avg_return_pct: Optional[float] = None
    avg_r_multiple: Optional[float] = None
    take_profit_rate: Optional[float] = None
    stop_loss_rate: Optional[float] = None


class DailyBacktestSummary(_ExtensibleModel):
    account_count: Optional[int] = None
    trade_count: Optional[int] = None
    win_rate: Optional[float] = None
    avg_return_pct: Optional[float] = None
    avg_r_multiple: Optional[float] = None
    take_profit_rate: Optional[float] = None
    stop_loss_rate: Optional[float] = None
    by_shape: Optional[Dict[str, ShapePerformanceMetrics]] = None


class DailyBacktestListItem(_ExtensibleModel):
    job_id: Optional[str] = None
    status: Optional[str] = None
    progress: Optional[float] = None
    completed: Optional[int] = None
    total: Optional[int] = None
    params: Optional[Dict[str, Any]] = None
    created_at: Optional[str] = None
    universe: Optional[Dict[str, Any]] = None
    summary: Optional[Union[DailyBacktestSummary, Dict[str, Any]]] = None
    error: Optional[str] = None
    strategy_version: Optional[str] = None
    recognizer_version: Optional[str] = None
    engine_version: Optional[str] = None
    source_rule_version: Optional[str] = None
    recognition_rules: Optional[Dict[str, Any]] = None
    trading_rules: Optional[Dict[str, Any]] = None
    effective_parameters: Optional[Dict[str, Any]] = None
    versions: Optional[Dict[str, Any]] = None
    report_url: Optional[str] = None


class DailyBacktestListResponse(_ExtensibleModel):
    items: List[DailyBacktestListItem]
    total: int
    page: int
    page_size: int


class DailyBacktestDetailResponse(DailyBacktestListItem):
    run_id: Optional[str] = None
    artifacts: Optional[Dict[str, Any]] = None
    timings: Optional[Dict[str, Any]] = None
    input_snapshot: Optional[Dict[str, Any]] = None
    account_files: Optional[List[str]] = None
    current: Optional[Dict[str, Any]] = None
    active_symbols: Optional[List[Dict[str, Any]]] = None
    stage: Optional[str] = None
    elapsed_seconds: Optional[float] = None


class FixedBacktestCreateRequest(_ExtensibleModel):
    pass


class FixedBacktestListItem(_ExtensibleModel):
    job_id: Optional[str] = None
    status: Optional[str] = None
    progress: Optional[float] = None
    completed: Optional[int] = None
    total: Optional[int] = None
    params: Optional[Dict[str, Any]] = None
    created_at: Optional[str] = None
    error: Optional[str] = None
    summary: Optional[Dict[str, Any]] = None
    strategy_version: Optional[str] = None
    development_cutoff: Optional[str] = None
    failures: Optional[List[Any]] = None
    report_url: Optional[str] = None


class FixedBacktestListResponse(_ExtensibleModel):
    items: List[FixedBacktestListItem]
    total: int
    page: int
    page_size: int


class FixedBacktestDetailResponse(FixedBacktestListItem):
    output: Optional[Dict[str, Any]] = None
