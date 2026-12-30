import { fetchJson } from './httpClient';
import type { components } from './schema';
import { buildScanResultsQuery, type ScanResultsQueryParams } from '../lib/scanResults';

export type HealthResponse = components['schemas']['HealthResponse'];
export type ScanCreateRequest = components['schemas']['ScanCreateRequest'];
export type ScanCreateResponse = components['schemas']['ScanCreateResponse'];
export type ScanRunItem = components['schemas']['ScanRunItem'];
export type ScanListResponse = components['schemas']['ScanListResponse'];
export type ScanBreakoutAttempt = components['schemas']['ScanBreakoutAttempt'];
export type ScanDeleteResponse = components['schemas']['ScanDeleteResponse'];
export type ScanPatternQuality = components['schemas']['ScanPatternQuality'];
export type ScanPatternSummary = components['schemas']['ScanPatternSummary'];
export type ScanResultRow = components['schemas']['ScanResultRow'];
export type ScanResultsResponse = components['schemas']['ScanResultsResponse'];
export type JobStatusResponse = components['schemas']['JobStatusResponse'];
export type DataRefreshRequest = components['schemas']['DataRefreshRequest'];
export type DataRefreshResponse = components['schemas']['DataRefreshResponse'];
export type AnalysisResponse = components['schemas']['AnalysisResponse'];
export type AnalysisPattern = components['schemas']['AnalysisPattern'];
export type DecisionPayload = components['schemas']['DecisionPayload'];
export type TradePlan = components['schemas']['TradePlan'];
export type ApiChartBar = components['schemas']['ChartBar'];
export type DailyBacktestCreateRequest = components['schemas']['DailyBacktestCreateRequest'];
export type DailyBacktestCreateResponse = components['schemas']['DailyBacktestCreateResponse'];
export type DailyBacktestListItem = components['schemas']['DailyBacktestListItem'];
export type DailyBacktestListResponse = components['schemas']['DailyBacktestListResponse'];
export type DailyBacktestDetailResponse = components['schemas']['DailyBacktestDetailResponse'];
export type DailyBacktestSummary = components['schemas']['DailyBacktestSummary'];
export type ShapePerformanceMetrics = components['schemas']['ShapePerformanceMetrics'];

export function getHealth(): Promise<HealthResponse> {
  return fetchJson<HealthResponse>('/api/v1/health');
}

export function createScan(payload: ScanCreateRequest): Promise<ScanCreateResponse> {
  return fetchJson<ScanCreateResponse>('/api/v1/scans', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function listScans(page = 1, includeSmall = false): Promise<ScanListResponse> {
  const query = new URLSearchParams({ page: String(page) });
  if (includeSmall) query.set('include_small', 'true');
  return fetchJson<ScanListResponse>(`/api/v1/scans?${query.toString()}`);
}

export function deleteScan(runId: string): Promise<ScanDeleteResponse> {
  return fetchJson<ScanDeleteResponse>(`/api/v1/scans/${encodeURIComponent(runId)}`, {
    method: 'DELETE',
  });
}

export function getScanResults(
  scanId: string,
  params: ScanResultsQueryParams = {},
): Promise<ScanResultsResponse> {
  const query = buildScanResultsQuery(params);
  return fetchJson<ScanResultsResponse>(
    `/api/v1/scans/${encodeURIComponent(scanId)}/results?${query}`,
  );
}

export function getJob(jobId: string): Promise<JobStatusResponse> {
  return fetchJson<JobStatusResponse>(`/api/v1/jobs/${encodeURIComponent(jobId)}`);
}

export function startDataRefresh(payload: DataRefreshRequest): Promise<DataRefreshResponse> {
  return fetchJson<DataRefreshResponse>('/api/v1/data/refresh', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export interface AnalysisQueryParams {
  code: string;
  kind?: string;
  timeframe?: string;
  experiment?: string | null;
}

export function getAnalysis(params: AnalysisQueryParams): Promise<AnalysisResponse> {
  const query = new URLSearchParams({
    code: params.code,
    kind: params.kind || 'stock',
    timeframe: params.timeframe || '1d',
  });
  if (params.experiment) query.set('experiment', params.experiment);
  return fetchJson<AnalysisResponse>(`/api/v1/analysis?${query.toString()}`);
}

export function createDailyBacktest(
  payload: DailyBacktestCreateRequest = {},
): Promise<DailyBacktestCreateResponse> {
  return fetchJson<DailyBacktestCreateResponse>('/api/v1/backtests', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function listDailyBacktests(page = 1): Promise<DailyBacktestListResponse> {
  return fetchJson<DailyBacktestListResponse>(
    `/api/v1/backtests?page=${encodeURIComponent(String(page))}`,
  );
}

export function getDailyBacktest(jobId: string): Promise<DailyBacktestDetailResponse> {
  return fetchJson<DailyBacktestDetailResponse>(
    `/api/v1/backtests/${encodeURIComponent(jobId)}`,
  );
}

export interface NecklineSnapshotItem {
  run_id: string;
  code: string;
  kind: string;
  name: string;
  action: string;
  mode: 'confirmed_pullback' | 'pre_breakout_watch';
  pattern_id?: string | null;
  latest_date?: string | null;
  entry_price?: number | null;
  stop_price?: number | null;
  structure_exit_price?: number | null;
  measured_target_price?: number | null;
  reward_risk?: number | null;
  frozen_neckline_price?: number | null;
  required_close?: number | null;
  pullback_upper_edge?: number | null;
  trigger_upper_price?: number | null;
  distance_atr?: number | null;
  watch_labels?: string[];
  quality?: Record<string, unknown>;
  geometry?: {
    formation_days?: number | null;
    annualized_slope?: number | null;
    touch_count?: number | null;
    position_ratio?: number | null;
    thumbnail?: {
      close: [number, number][];
      lines: [number, number][][];
      anchors: [number, number][];
      events: [number, number][];
    } | null;
    neckline_anchors?: { date: string; price: number }[] | null;
    structure_bottom_price?: number | null;
  } | null;
}

export interface AlertPoolConfig {
  confirmed_use_curated_filter: boolean;
  watch_use_curated_filter: boolean;
  watch_max_distance_atr: number;
  buffer_pct: number;
  expire_trading_days: number;
  min_bottom_formation_days: number;
  min_annualized_slope: number;
  max_bottom_position_ratio: number;
  min_bottom_touch_count: number;
  max_touch_gap_ratio?: number | null;
}

export interface NecklineRecommendationsResponse {
  run_id: string | null;
  latest_date: string | null;
  has_frozen_snapshots: boolean;
  config: AlertPoolConfig;
  confirmed_pullback: NecklineSnapshotItem[];
  pre_breakout_watch: NecklineSnapshotItem[];
  raw_confirmed_pullback: NecklineSnapshotItem[];
  raw_pre_breakout_watch: NecklineSnapshotItem[];
}

export interface AlertPoolEntry {
  code: string;
  kind: string;
  name: string;
  mode: string;
  source_run_id?: string | null;
  upper_price?: number | null;
  lower_price?: number | null;
  note: string;
  sync_status: string;
  status: string;
  removal_reason?: string | null;
  conflict_detail?: string | null;
  enrolled_trading_date?: string | null;
}

export interface AlertPoolListResponse {
  items: AlertPoolEntry[];
  total: number;
}

export function fetchNecklineRecommendations(
  runId?: string,
  strict?: boolean,
): Promise<NecklineRecommendationsResponse> {
  const query = new URLSearchParams();
  if (runId) query.set('run_id', runId);
  if (strict !== undefined) query.set('strict', String(strict));
  const qs = query.toString();
  return fetchJson<NecklineRecommendationsResponse>(
    `/api/v1/neckline-alerts/recommendations${qs ? `?${qs}` : ''}`,
  );
}

export function fetchAlertPool(status?: string): Promise<AlertPoolListResponse> {
  const qs = status ? `?status=${encodeURIComponent(status)}` : '';
  return fetchJson<AlertPoolListResponse>(`/api/v1/neckline-alerts/pool${qs}`);
}

export function enrollAlertPoolSymbol(payload: {
  code: string;
  run_id?: string;
  enrolled_via?: string;
  dry_run?: boolean;
}): Promise<AlertPoolEntry> {
  return fetchJson<AlertPoolEntry>('/api/v1/neckline-alerts/pool/enroll', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function enrollAlertPoolBatch(payload: {
  run_id?: string;
  enrolled_via?: string;
  dry_run?: boolean;
}): Promise<{ run_id: string | null; enrolled: AlertPoolEntry[]; conflicts: AlertPoolEntry[] }> {
  return fetchJson('/api/v1/neckline-alerts/pool/enroll-batch', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function removeAlertPoolSymbol(code: string, reason = 'web'): Promise<Record<string, unknown>> {
  return fetchJson<Record<string, unknown>>(
    `/api/v1/neckline-alerts/pool/${encodeURIComponent(code)}?reason=${encodeURIComponent(reason)}`,
    { method: 'DELETE' },
  );
}

export function fetchAlertPoolConfig(): Promise<AlertPoolConfig> {
  return fetchJson<AlertPoolConfig>('/api/v1/neckline-alerts/config');
}

export function updateAlertPoolConfig(updates: Partial<AlertPoolConfig>): Promise<AlertPoolConfig> {
  return fetchJson<AlertPoolConfig>('/api/v1/neckline-alerts/config', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(updates),
  });
}

export interface UnifiedMonitorSymbol {
  code: string;
  name: string;
  upper?: number | null;
  lower?: number | null;
  enabled: boolean;
  note: string;
  source: string;
  latest_quote?: {
    price?: number | null;
    change_pct?: number | null;
    timestamp?: string | null;
  } | null;
  mode?: string | null;
  sync_status: string;
  geometry?: NecklineSnapshotItem['geometry'];
}

export interface UnifiedMonitorResponse {
  reachable: boolean;
  error?: string | null;
  enabled: boolean;
  schedule_summary?: string | null;
  data_source: string;
  items: UnifiedMonitorSymbol[];
  total: number;
}

export function fetchUnifiedMonitorPool(): Promise<UnifiedMonitorResponse> {
  return fetchJson<UnifiedMonitorResponse>('/api/v1/neckline-alerts/monitor');
}

export function setMonitorEnabled(enabled: boolean): Promise<{ ok: boolean; enabled: boolean }> {
  return fetchJson('/api/v1/neckline-alerts/monitor/enabled', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ enabled }),
  });
}

export function saveMonitorSymbol(
  code: string,
  payload: { name?: string; upper?: number | null; lower?: number | null; enabled?: boolean; note?: string },
): Promise<{ ok: boolean; code: string }> {
  return fetchJson(`/api/v1/neckline-alerts/monitor/symbols/${encodeURIComponent(code)}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function deleteMonitorSymbol(code: string): Promise<{ ok: boolean; code: string }> {
  return fetchJson(`/api/v1/neckline-alerts/monitor/symbols/${encodeURIComponent(code)}`, {
    method: 'DELETE',
  });
}
