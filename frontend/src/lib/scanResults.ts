import { TERMINAL_PATTERN_STATES } from './scanFilters';

export interface ScanResultsQueryParams {
  page?: number;
  action?: string;
  patternTypes?: string[];
  q?: string;
  kind?: string;
  category?: string;
  timeframes?: string;
  sort?: string;
  order?: string;
}

export interface BreakoutAttemptLike {
  state?: string | null;
  started_at?: string | null;
  confirmed_at?: string | null;
  required_close?: number | null;
}

export interface ScanPatternLike {
  pattern_id?: string | null;
  pattern_type?: string;
  timeframe?: string;
  state?: string | null;
  formed_at?: string | null;
  confirmation_date?: string | null;
  parent_id?: string | null;
  is_main_structure?: boolean | null;
  selected_main?: boolean | null;
  execution_suppressed?: boolean | null;
  decision_pattern?: boolean | null;
  breakout_attempt?: BreakoutAttemptLike | null;
}

export interface ScanRowLike {
  summary_version?: number | null;
  action?: string;
  watch?: Array<{ pattern_id?: string | null }>;
  selected_plan?: { pattern_id?: string | null } | null;
  patterns?: ScanPatternLike[];
}

export interface HistoryPatternOptions {
  timeframes?: string[];
  patternTypes?: string[];
}

export interface MiniCandle {
  open: number;
  close: number;
  low: number;
  high: number;
}

export function buildScanResultsQuery(params: ScanResultsQueryParams = {}): string {
  const {
    page = 1,
    action = '',
    patternTypes = [],
    q = '',
    kind = '',
    category = '',
    timeframes = '',
    sort = 'rank',
    order = 'asc',
  } = params;
  const query = new URLSearchParams({
    page: String(page),
    sort,
    order,
  });
  if (q.trim()) query.set('q', q.trim());
  if (kind) query.set('kind', kind);
  if (category.trim()) query.set('category', category.trim());
  if (action) query.set('action', action);
  if (patternTypes.length) query.set('pattern_types', patternTypes.join(','));
  if (timeframes) query.set('timeframes', timeframes);
  return query.toString();
}

export function historyPatterns<T extends ScanPatternLike>(
  row: ScanRowLike & { patterns?: T[] },
  options?: HistoryPatternOptions,
): T[] {
  const relevant =
    row.action === 'WATCH'
      ? (row.watch ?? []).map((item) => item.pattern_id).filter(Boolean)
      : row.action === 'CONSIDER_BUY'
        ? [row.selected_plan?.pattern_id].filter(Boolean)
        : [];
  const patterns = (row.patterns ?? []) as T[];

  if (options) {
    const timeframes = options.timeframes?.length ? options.timeframes : ['1d', '1w'];
    const patternTypes = options.patternTypes ?? [];
    return timeframes
      .flatMap((timeframe) => {
        const types = patternTypes.length
          ? patternTypes
          : [
              ...new Set(
                patterns
                  .filter((item) => item.timeframe === timeframe && item.pattern_type)
                  .map((item) => item.pattern_type as string),
              ),
            ];
        return types
          .map((patternType) => {
            const matches = patterns.filter(
              (item) =>
                item.timeframe === timeframe &&
                item.pattern_type === patternType &&
                !TERMINAL_PATTERN_STATES.has(item.state ?? ''),
            );
            const triggered = matches.find(
              (item) => item.pattern_id && relevant.includes(item.pattern_id),
            );
            const primary = matches.filter(
              (item) => !item.parent_id && !item.execution_suppressed,
            );
            const sorted = [...primary].sort((a, b) =>
              (b.confirmation_date || b.formed_at || '').localeCompare(
                a.confirmation_date || a.formed_at || '',
              ),
            );
            return triggered || sorted[0] || null;
          })
          .filter((item): item is T => item !== null);
      })
      .filter((item, index, all) => {
        const key = item.pattern_id || `${item.timeframe}:${item.pattern_type}`;
        return (
          all.findIndex(
            (other) => (other.pattern_id || `${other.timeframe}:${other.pattern_type}`) === key,
          ) === index
        );
      });
  }

  return ['1d', '1w'].flatMap((timeframe) => {
    const matches = patterns.filter(
      (item) => item.timeframe === timeframe && !TERMINAL_PATTERN_STATES.has(item.state ?? ''),
    );
    if (row.summary_version === 2) {
      return matches[0] ? [matches[0]] : [];
    }
    const triggered = matches.find(
      (item) => item.pattern_id && relevant.includes(item.pattern_id),
    );
    const primary = matches.filter((item) => !item.parent_id && !item.execution_suppressed);
    const main = primary.filter((item) => item.selected_main || item.is_main_structure);
    const pool = main.length ? main : primary;
    const latest = pool.reduce<T | null>((best, item) => {
      if (!best) return item;
      const itemDate = item.confirmation_date || item.formed_at || '';
      const bestDate = best.confirmation_date || best.formed_at || '';
      return itemDate > bestDate ? item : best;
    }, null);
    const chosen = triggered || latest;
    return chosen ? [chosen] : [];
  });
}

export function breakoutStatus(pattern?: ScanPatternLike | null): string {
  const attempt = pattern?.breakout_attempt;
  if (!attempt || !attempt.state || attempt.state === 'none') return '';
  const price =
    attempt.required_close !== null &&
    attempt.required_close !== undefined &&
    Number.isFinite(Number(attempt.required_close))
      ? Number(attempt.required_close).toFixed(3)
      : '—';
  if (attempt.state === 'waiting_confirmation') {
    return `待确认 · 首次越界 ${attempt.started_at || '日期未记录'} · 冻结确认价 ${price}`;
  }
  if (attempt.state === 'confirmed') {
    return `已确认 · ${attempt.confirmed_at || '日期未记录'} · 冻结确认价 ${price}`;
  }
  const labels: Record<string, string> = {
    cancelled: '尝试已取消',
    invalidated: '结构已失效',
    expired: '尝试已到期',
  };
  return labels[attempt.state] || '';
}

export function thumbnailPattern<T extends ScanPatternLike>(
  row: { patterns?: T[] },
  patternTypes: string[] = [],
  timeframe = '',
): T | undefined {
  const matches = (row.patterns ?? []).filter(
    (pattern) =>
      (!patternTypes.length || (pattern.pattern_type && patternTypes.includes(pattern.pattern_type))) &&
      (!timeframe || pattern.timeframe === timeframe),
  );
  const preferred = matches.find((pattern) => pattern.decision_pattern);
  return preferred || matches[0];
}

export function decodeMiniCandles(encoded?: string | null): MiniCandle[] {
  if (!encoded) return [];
  try {
    const bytes = atob(encoded);
    if (bytes.length > 96 || bytes.length % 4 !== 0) return [];
    return Array.from({ length: bytes.length / 4 }, (_, index) => {
      const start = index * 4;
      return {
        open: bytes.charCodeAt(start),
        close: bytes.charCodeAt(start + 1),
        low: bytes.charCodeAt(start + 2),
        high: bytes.charCodeAt(start + 3),
      };
    });
  } catch {
    return [];
  }
}
