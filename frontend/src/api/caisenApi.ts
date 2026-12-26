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
