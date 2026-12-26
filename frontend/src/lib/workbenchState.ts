export const MAX_COMPARE_ITEMS = 4;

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

export function taskStatusLabel(status?: string | null): string {
  if (!status) return '未知';
  return TASK_STATUS_LABELS[status] || status;
}

export function makeCompareKey(kind: 'stock' | 'etf', code: string): CompareKey {
  return `${kind}:${code}`;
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
    const rawKind = trimmed.slice(0, colonIdx);
    const rawCode = trimmed.slice(colonIdx + 1).trim();
    if (!rawCode) continue;
    const key: CompareKey = `${rawKind === 'etf' ? 'etf' : 'stock'}:${rawCode}`;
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
