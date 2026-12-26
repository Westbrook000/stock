import type { ScanResultRow } from '../api/caisenApi';

export const MAX_COMPARE_ITEMS = 4;
export const PATTERN_CLEARED_SENTINEL = 'none';
export const WORKBENCH_TASK_EVENT = 'caisen-workbench-task-change';

export type CompareKey = `${'stock' | 'etf'}:${string}`;

export interface CompareItemSnapshot {
  key: CompareKey;
  code: string;
  kind: 'stock' | 'etf';
  name?: string;
  action?: string;
  timeframe?: '1d' | '1w';
  patternType?: string;
  patternName?: string;
  latestClose?: number | null;
  plannedRiskPct?: number | null;
  rewardRisk?: number | null;
  targetPrice?: number | null;
  targetText?: string;
  invalidationText?: string;
  cutoff?: string;
}

export interface ReviewQueueItem {
  code: string;
  kind: 'stock' | 'etf';
  name?: string;
  timeframe: '1d' | '1w';
  pattern_id?: string;
}

export interface NewScanDraft {
  timeframes: string[];
  kinds: string[];
  limit: string;
  dateFrom: string;
  dateTo: string;
  patterns: string[];
}

export interface ActiveWorkbenchTask {
  kind: 'scan' | 'refresh' | 'backtest';
  jobId: string;
  label: string;
  href: string;
}

export const TASK_STATUS_LABELS: Record<string, string> = {
  queued: '排队中',
  running: '运行中',
  completed: '已完成',
  partial_failed: '部分失败',
  failed: '失败',
  interrupted: '已中断',
};

export const TASK_PHASE_LABELS: Record<string, string> = {
  loading: '读取行情',
  recognition: '形态识别',
  recognition_complete: '识别完成',
  backtrader: '模拟撮合',
  saving: '保存结果',
};

const COMPARE_STORAGE_KEY = 'caisen_workbench_compare_snapshots_v1';
const QUEUE_STORAGE_KEY = 'caisen_workbench_review_queue_v1';
const SCROLL_STORAGE_KEY = 'caisen_workbench_scan_scroll_y_v1';
const NEW_SCAN_DRAFT_KEY = 'caisen_workbench_new_scan_draft_v1';
const ACTIVE_TASK_KEY = 'caisen_workbench_active_task_v1';

export function taskStatusLabel(status?: string | null): string {
  if (!status) return '未知';
  return TASK_STATUS_LABELS[status] || status;
}

export function makeCompareKey(kind: 'stock' | 'etf', code: string): CompareKey {
  return `${kind}:${code}`;
}

export function parseCompareKey(key: string): { kind: 'stock' | 'etf'; code: string } {
  const colonIdx = key.indexOf(':');
  if (colonIdx <= 0) return { kind: 'stock', code: key };
  const rawKind = key.slice(0, colonIdx);
  const code = key.slice(colonIdx + 1).trim();
  return { kind: rawKind === 'etf' ? 'etf' : 'stock', code: code || key };
}

export function parseCompareParam(raw: string | null): CompareKey[] {
  if (!raw) return [];
  const seen = new Set<string>();
  const out: CompareKey[] = [];
  for (const part of raw.split(',')) {
    const trimmed = part.trim();
    if (!trimmed) continue;
    const colonIdx = trimmed.indexOf(':');
    if (colonIdx <= 0) continue;
    const { kind, code } = parseCompareKey(trimmed);
    if (!code) continue;
    const key: CompareKey = `${kind}:${code}`;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(key);
    if (out.length >= MAX_COMPARE_ITEMS) break;
  }
  return out;
}

export function toggleCompareParam(currentKeys: CompareKey[], key: CompareKey): CompareKey[] {
  if (currentKeys.includes(key)) {
    return currentKeys.filter((item) => item !== key);
  }
  if (currentKeys.length >= MAX_COMPARE_ITEMS) {
    return [...currentKeys.slice(1), key];
  }
  return [...currentKeys, key];
}

export function applyCompareKeysToParams(
  currentParams: URLSearchParams,
  nextKeys: CompareKey[],
): URLSearchParams {
  const next = new URLSearchParams(currentParams);
  if (nextKeys.length) next.set('compare', nextKeys.join(','));
  else next.delete('compare');
  return next;
}

export function buildReviewQueueFromRows(
  rows: ScanResultRow[],
  selectedTimeframe = '',
): ReviewQueueItem[] {
  return rows.map((row) => {
    const firstPattern = row.patterns?.find(
      (p) => !selectedTimeframe || p.timeframe === selectedTimeframe,
    );
    const tf: '1d' | '1w' =
      selectedTimeframe === '1w'
        ? '1w'
        : selectedTimeframe === '1d'
          ? '1d'
          : firstPattern?.timeframe === '1w'
            ? '1w'
            : '1d';
    const rawName = String(row.name ?? '').trim();
    return {
      code: row.code,
      kind: row.kind === 'etf' ? 'etf' : 'stock',
      name: rawName || row.code,
      timeframe: tf,
      pattern_id: firstPattern?.pattern_id || undefined,
    };
  });
}

export function readCompareSnapshots(): Record<string, CompareItemSnapshot> {
  try {
    const raw = window.sessionStorage.getItem(COMPARE_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as unknown;
    return parsed && typeof parsed === 'object'
      ? (parsed as Record<string, CompareItemSnapshot>)
      : {};
  } catch {
    return {};
  }
}

export function saveCompareSnapshot(snapshot: CompareItemSnapshot): void {
  try {
    const current = readCompareSnapshots();
    current[snapshot.key] = snapshot;
    window.sessionStorage.setItem(COMPARE_STORAGE_KEY, JSON.stringify(current));
  } catch {
    // Ignore storage quota or private browsing errors.
  }
}

export function saveReviewQueue(returnSearch: string, items: ReviewQueueItem[]): void {
  try {
    const normalized = returnSearch.startsWith('?') ? returnSearch : `?${returnSearch}`;
    window.sessionStorage.setItem(
      QUEUE_STORAGE_KEY,
      JSON.stringify({ returnSearch: normalized, items }),
    );
  } catch {
    // Ignore storage errors.
  }
}

export function readReviewQueue(expectedReturnSearch?: string): ReviewQueueItem[] {
  try {
    const raw = window.sessionStorage.getItem(QUEUE_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as {
      returnSearch?: string;
      items?: ReviewQueueItem[];
    };
    if (!Array.isArray(parsed.items)) return [];
    if (expectedReturnSearch) {
      const normalized = expectedReturnSearch.startsWith('?')
        ? expectedReturnSearch
        : `?${expectedReturnSearch}`;
      if (parsed.returnSearch !== normalized) return [];
    }
    return parsed.items;
  } catch {
    return [];
  }
}

export function saveScanScrollY(search: string, scrollY: number): void {
  try {
    const normalized = search.startsWith('?') ? search : `?${search}`;
    window.sessionStorage.setItem(
      SCROLL_STORAGE_KEY,
      JSON.stringify({ search: normalized, scrollY }),
    );
  } catch {
    // Ignore storage errors.
  }
}

export function consumeScanScrollY(search: string): number | null {
  try {
    const raw = window.sessionStorage.getItem(SCROLL_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as { search?: string; scrollY?: number };
    const normalized = search.startsWith('?') ? search : `?${search}`;
    if (parsed.search !== normalized || typeof parsed.scrollY !== 'number') {
      return null;
    }
    window.sessionStorage.removeItem(SCROLL_STORAGE_KEY);
    return parsed.scrollY;
  } catch {
    return null;
  }
}

export function saveNewScanDraft(draft: NewScanDraft): void {
  try {
    window.sessionStorage.setItem(NEW_SCAN_DRAFT_KEY, JSON.stringify(draft));
  } catch {
    // Ignore storage errors.
  }
}

export function readNewScanDraft(): NewScanDraft | null {
  try {
    const raw = window.sessionStorage.getItem(NEW_SCAN_DRAFT_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<NewScanDraft>;
    if (!parsed || typeof parsed !== 'object') return null;
    return {
      timeframes: Array.isArray(parsed.timeframes) ? parsed.timeframes : ['1d', '1w'],
      kinds: Array.isArray(parsed.kinds) ? parsed.kinds : ['stock', 'etf'],
      limit: typeof parsed.limit === 'string' ? parsed.limit : '',
      dateFrom: typeof parsed.dateFrom === 'string' ? parsed.dateFrom : '',
      dateTo: typeof parsed.dateTo === 'string' ? parsed.dateTo : '',
      patterns: Array.isArray(parsed.patterns) ? parsed.patterns : [],
    };
  } catch {
    return null;
  }
}

function notifyActiveTaskChange(): void {
  try {
    window.dispatchEvent(new CustomEvent(WORKBENCH_TASK_EVENT));
  } catch {
    // Ignore event dispatch errors in non-DOM contexts.
  }
}

export function saveActiveTask(task: ActiveWorkbenchTask): void {
  try {
    window.sessionStorage.setItem(ACTIVE_TASK_KEY, JSON.stringify(task));
    notifyActiveTaskChange();
  } catch {
    // Ignore storage errors.
  }
}

export function readActiveTask(): ActiveWorkbenchTask | null {
  try {
    const raw = window.sessionStorage.getItem(ACTIVE_TASK_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<ActiveWorkbenchTask>;
    if (!parsed?.jobId || !parsed?.kind || !parsed?.href) return null;
    return {
      kind: parsed.kind,
      jobId: parsed.jobId,
      label: parsed.label || '后台任务',
      href: parsed.href,
    };
  } catch {
    return null;
  }
}

export function clearActiveTask(expectedJobId?: string): void {
  try {
    if (expectedJobId) {
      const current = readActiveTask();
      if (current && current.jobId !== expectedJobId) return;
    }
    window.sessionStorage.removeItem(ACTIVE_TASK_KEY);
    notifyActiveTaskChange();
  } catch {
    // Ignore storage errors.
  }
}

export function encodeReturnParam(search: string): string {
  return search.startsWith('?') ? search.slice(1) : search;
}

export function decodeReturnParam(raw: string | null): string {
  if (!raw) return '';
  return raw.startsWith('?') ? raw : `?${raw}`;
}

export function withWorkbenchContext(
  pathname: string,
  currentParams: URLSearchParams,
  overrides: Record<string, string | null | undefined> = {},
): string {
  const next = new URLSearchParams();
  for (const key of ['experiment', 'compare'] as const) {
    const value = currentParams.get(key);
    if (value) next.set(key, value);
  }
  for (const [key, value] of Object.entries(overrides)) {
    if (value === null || value === undefined || value === '') next.delete(key);
    else next.set(key, value);
  }
  const qs = next.toString();
  return qs ? `${pathname}?${qs}` : pathname;
}
