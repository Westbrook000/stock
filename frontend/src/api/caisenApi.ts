import { fetchJson } from './httpClient';
import type { components } from './schema';
import { buildScanResultsQuery, type ScanResultsQueryParams } from '../lib/scanResults';

export type HealthResponse = components['schemas']['HealthResponse'];
export type ScanCreateRequest = components['schemas']['ScanCreateRequest'];
export type ScanCreateResponse = components['schemas']['ScanCreateResponse'];
export type ScanRunItem = components['schemas']['ScanRunItem'];
export type ScanListResponse = components['schemas']['ScanListResponse'];
export type ScanPatternSummary = components['schemas']['ScanPatternSummary'];
export type ScanResultRow = components['schemas']['ScanResultRow'];
export type ScanResultsResponse = components['schemas']['ScanResultsResponse'];
export type JobStatusResponse = components['schemas']['JobStatusResponse'];
export type DataRefreshRequest = components['schemas']['DataRefreshRequest'];
export type DataRefreshResponse = components['schemas']['DataRefreshResponse'];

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

export function listScans(page = 1): Promise<ScanListResponse> {
  return fetchJson<ScanListResponse>(`/api/v1/scans?page=${encodeURIComponent(String(page))}`);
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
