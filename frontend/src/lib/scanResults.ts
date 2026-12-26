import type { ScanBreakoutAttempt } from '../api/caisenApi';
import { TERMINAL_PATTERN_STATES } from './scanFilters';

export interface ScanPatternQualityLike {
  formation_days?: number | null;
  annualized_slope?: number | null;
  touch_count?: number | null;
  position_ratio?: number | null;
  prepattern_drawdown?: number | null;
  volume_ratio?: number | null;
  correction_ratio?: number | null;
  channel_width_ratio?: number | null;
  pole_gain_pct?: number | null;
  pole_er?: number | null;
  prior_high_cleared?: boolean | null;
}

export interface QualityFilterParams {
  min_formation_days?: string;
  min_bottom_formation_days?: string;
  min_annualized_slope?: string;
  max_bottom_position_ratio?: string;
  min_prepattern_drawdown?: string;
  min_bottom_touch_count?: string;
  max_spring_position_ratio?: string;
  min_spring_touch_count?: string;
  min_spring_formation_days?: string;
  min_volume_ratio?: string;
  max_correction_ratio?: string;
  max_correction_ratio_exclusive?: string;
  max_channel_width_ratio?: string;
  min_pole_gain_pct?: string;
  min_pole_er?: string;
  prior_high_cleared?: string;
}

export const QUALITY_FILTER_KEYS: Array<keyof QualityFilterParams> = [
  'min_formation_days',
  'min_bottom_formation_days',
  'min_annualized_slope',
  'max_bottom_position_ratio',
  'min_prepattern_drawdown',
  'min_bottom_touch_count',
  'max_spring_position_ratio',
  'min_spring_touch_count',
  'min_spring_formation_days',
  'min_volume_ratio',
  'max_correction_ratio',
  'max_correction_ratio_exclusive',
  'max_channel_width_ratio',
  'min_pole_gain_pct',
  'min_pole_er',
  'prior_high_cleared',
];

export const CURATED_QUALITY_PRESET: QualityFilterParams = {
  min_bottom_formation_days: '365',
  min_annualized_slope: '-0.10',
  max_bottom_position_ratio: '0.35',
  min_bottom_touch_count: '3',
  max_spring_position_ratio: '0.25',
  min_spring_touch_count: '2',
  max_correction_ratio: '0.25',
  max_correction_ratio_exclusive: 'true',
  max_channel_width_ratio: '0.25',
};

export const EMPTY_QUALITY_FILTERS: QualityFilterParams = {};

export const QUALITY_SORT_OPTIONS: Array<{ value: string; label: string; defaultOrder: 'asc' | 'desc' }> = [
  { value: 'rank', label: '保持买入优先', defaultOrder: 'asc' },
  { value: 'formation_days', label: '形成周期（长→短）', defaultOrder: 'desc' },
  { value: 'annualized_slope', label: '颈线年化斜率（水平→陡降）', defaultOrder: 'desc' },
  { value: 'position_ratio', label: '历史位置分位（低→高）', defaultOrder: 'asc' },
  { value: 'touch_count', label: '独立触点数（多→少）', defaultOrder: 'desc' },
  { value: 'volume_ratio', label: '突破量比（高→低）', defaultOrder: 'desc' },
  { value: 'correction_ratio', label: '旗面回撤（浅→深）', defaultOrder: 'asc' },
  { value: 'channel_width_ratio', label: '通道宽度比（窄→宽）', defaultOrder: 'asc' },
  { value: 'code', label: '代码', defaultOrder: 'asc' },
  { value: 'name', label: '名称', defaultOrder: 'asc' },
  { value: 'category', label: '类别', defaultOrder: 'asc' },
  { value: 'action', label: '行动', defaultOrder: 'asc' },
];

export function readQualityFiltersFromSearch(
  searchParams: URLSearchParams,
  prefix = '',
): QualityFilterParams {
  const result: QualityFilterParams = {};
  for (const key of QUALITY_FILTER_KEYS) {
    const val = searchParams.get(`${prefix}${key}`);
    if (val && val.trim()) {
      result[key] = val.trim();
    }
  }
  return result;
}

export function qualityFiltersToParamUpdates(
  filters: QualityFilterParams,
  prefix = '',
): Record<string, string | null> {
  const updates: Record<string, string | null> = {};
  for (const key of QUALITY_FILTER_KEYS) {
    const val = filters[key]?.trim();
    updates[`${prefix}${key}`] = val ? val : null;
  }
  return updates;
}

export function hasAnyQualityFilter(filters: QualityFilterParams): boolean {
  return QUALITY_FILTER_KEYS.some(
    (key) => key !== 'max_correction_ratio_exclusive' && Boolean(filters[key]?.trim()),
  );
}

export function countActiveQualityFilters(filters: QualityFilterParams): number {
  return QUALITY_FILTER_KEYS.filter(
    (key) => key !== 'max_correction_ratio_exclusive' && Boolean(filters[key]?.trim()),
  ).length;
}

export function isCuratedQualityPreset(filters: QualityFilterParams): boolean {
  return QUALITY_FILTER_KEYS.every((key) => {
    const actual = filters[key]?.trim() ?? '';
    const expected = CURATED_QUALITY_PRESET[key]?.trim() ?? '';
    return actual === expected;
  });
}

function formatRatioPct(raw: string): string {
  const num = Number(raw);
  if (!Number.isFinite(num)) return raw;
  const pct = num * 100;
  return `${Number.isInteger(pct) ? pct : pct.toFixed(1)}%`;
}

export function buildQualityFilterChips(
  filters: QualityFilterParams,
  onUpdate: (next: QualityFilterParams) => void,
): Array<{ id: string; label: string; onRemove: () => void }> {
  if (!hasAnyQualityFilter(filters)) return [];
  if (isCuratedQualityPreset(filters)) {
    return [
      {
        id: 'quality-curated-preset',
        label: '质量：优质精选',
        onRemove: () => onUpdate({ ...EMPTY_QUALITY_FILTERS }),
      },
    ];
  }

  const removeField = (...keys: Array<keyof QualityFilterParams>) => {
    const next: QualityFilterParams = { ...filters };
    for (const k of keys) delete next[k];
    onUpdate(next);
  };

  const chips: Array<{ id: string; label: string; onRemove: () => void }> = [];
  if (filters.min_formation_days?.trim()) {
    chips.push({
      id: 'q-min_formation_days',
      label: `通用形成 ≥ ${filters.min_formation_days}天`,
      onRemove: () => removeField('min_formation_days'),
    });
  }
  if (filters.min_volume_ratio?.trim()) {
    chips.push({
      id: 'q-min_volume_ratio',
      label: `通用量比 ≥ ${filters.min_volume_ratio}倍`,
      onRemove: () => removeField('min_volume_ratio'),
    });
  }
  if (filters.min_bottom_formation_days?.trim()) {
    chips.push({
      id: 'q-min_bottom_formation_days',
      label: `大底形成 ≥ ${filters.min_bottom_formation_days}天`,
      onRemove: () => removeField('min_bottom_formation_days'),
    });
  }
  if (filters.min_annualized_slope?.trim()) {
    chips.push({
      id: 'q-min_annualized_slope',
      label: `年化斜率 ≥ ${formatRatioPct(filters.min_annualized_slope)}`,
      onRemove: () => removeField('min_annualized_slope'),
    });
  }
  if (filters.max_bottom_position_ratio?.trim()) {
    chips.push({
      id: 'q-max_bottom_position_ratio',
      label: `大底位阶 ≤ ${formatRatioPct(filters.max_bottom_position_ratio)}`,
      onRemove: () => removeField('max_bottom_position_ratio'),
    });
  }
  if (filters.min_bottom_touch_count?.trim()) {
    chips.push({
      id: 'q-min_bottom_touch_count',
      label: `大底触点 ≥ ${filters.min_bottom_touch_count}次`,
      onRemove: () => removeField('min_bottom_touch_count'),
    });
  }
  if (filters.min_prepattern_drawdown?.trim()) {
    chips.push({
      id: 'q-min_prepattern_drawdown',
      label: `前置回撤 ≥ ${formatRatioPct(filters.min_prepattern_drawdown)}`,
      onRemove: () => removeField('min_prepattern_drawdown'),
    });
  }
  if (filters.max_spring_position_ratio?.trim()) {
    chips.push({
      id: 'q-max_spring_position_ratio',
      label: `破底翻位阶 ≤ ${formatRatioPct(filters.max_spring_position_ratio)}`,
      onRemove: () => removeField('max_spring_position_ratio'),
    });
  }
  if (filters.min_spring_touch_count?.trim()) {
    chips.push({
      id: 'q-min_spring_touch_count',
      label: `支撑触点 ≥ ${filters.min_spring_touch_count}次`,
      onRemove: () => removeField('min_spring_touch_count'),
    });
  }
  if (filters.min_spring_formation_days?.trim()) {
    chips.push({
      id: 'q-min_spring_formation_days',
      label: `破底翻形成 ≥ ${filters.min_spring_formation_days}天`,
      onRemove: () => removeField('min_spring_formation_days'),
    });
  }
  if (filters.max_correction_ratio?.trim()) {
    const op = filters.max_correction_ratio_exclusive === 'true' ? '<' : '≤';
    chips.push({
      id: 'q-max_correction_ratio',
      label: `旗面回撤 ${op} ${formatRatioPct(filters.max_correction_ratio)}`,
      onRemove: () => removeField('max_correction_ratio', 'max_correction_ratio_exclusive'),
    });
  }
  if (filters.max_channel_width_ratio?.trim()) {
    chips.push({
      id: 'q-max_channel_width_ratio',
      label: `通道宽度比 ≤ ${formatRatioPct(filters.max_channel_width_ratio)}`,
      onRemove: () => removeField('max_channel_width_ratio'),
    });
  }
  if (filters.min_pole_gain_pct?.trim()) {
    chips.push({
      id: 'q-min_pole_gain_pct',
      label: `旗杆涨幅 ≥ ${formatRatioPct(filters.min_pole_gain_pct)}`,
      onRemove: () => removeField('min_pole_gain_pct'),
    });
  }
  if (filters.min_pole_er?.trim()) {
    chips.push({
      id: 'q-min_pole_er',
      label: `旗杆效率比 ≥ ${formatRatioPct(filters.min_pole_er)}`,
      onRemove: () => removeField('min_pole_er'),
    });
  }
  if (filters.prior_high_cleared === 'true') {
    chips.push({
      id: 'q-prior_high_cleared',
      label: '仅已突破前高',
      onRemove: () => removeField('prior_high_cleared'),
    });
  }
  return chips;
}

export function formatPatternQualityLine(pattern: ScanPatternLike): string {
  const q = pattern.quality;
  if (!q) return '';
  const parts: string[] = [];
  const ptype = pattern.pattern_type ?? '';
  if (ptype === 'pure_neckline_bottom' || ptype === 'triangle_bottom') {
    if (q.formation_days != null) parts.push(`${q.formation_days}天`);
    if (q.annualized_slope != null) {
      parts.push(`斜率 ${(q.annualized_slope * 100).toFixed(1)}%/年`);
    }
    if (q.position_ratio != null) {
      parts.push(`位阶 ${(q.position_ratio * 100).toFixed(0)}%`);
    }
    if (q.touch_count != null) parts.push(`${q.touch_count}触点`);
    if (q.prepattern_drawdown != null) {
      parts.push(`回撤 ${(q.prepattern_drawdown * 100).toFixed(0)}%`);
    }
    if (q.volume_ratio != null) parts.push(`量比 ${q.volume_ratio.toFixed(1)}x`);
  } else if (ptype === 'support_spring') {
    if (q.position_ratio != null) {
      parts.push(`位阶 ${(q.position_ratio * 100).toFixed(0)}%`);
    }
    if (q.touch_count != null) parts.push(`${q.touch_count}触点`);
    if (q.formation_days != null) parts.push(`${q.formation_days}天`);
    if (q.volume_ratio != null) parts.push(`量比 ${q.volume_ratio.toFixed(1)}x`);
  } else if (ptype === 'bull_flag') {
    if (q.correction_ratio != null) {
      parts.push(`回撤 ${(q.correction_ratio * 100).toFixed(0)}%`);
    }
    if (q.channel_width_ratio != null) {
      parts.push(`宽度 ${(q.channel_width_ratio * 100).toFixed(0)}%`);
    }
    if (q.pole_gain_pct != null) {
      parts.push(`杆涨 +${(q.pole_gain_pct * 100).toFixed(0)}%`);
    }
    if (q.pole_er != null) parts.push(`ER ${q.pole_er.toFixed(2)}`);
    if (q.formation_days != null) parts.push(`${q.formation_days}天`);
    if (q.volume_ratio != null) parts.push(`量比 ${q.volume_ratio.toFixed(1)}x`);
  }
  return parts.join(' · ');
}

export interface ScanResultsQueryParams extends QualityFilterParams {
  page?: number;
  action?: string;
  patternTypes?: string[];
  watchLabelKinds?: string[];
  q?: string;
  kind?: string;
  category?: string;
  timeframes?: string;
  sort?: string;
  order?: string;
}

export type BreakoutAttemptLike = ScanBreakoutAttempt;

export interface ScanPatternLike {
  pattern_id?: string | null;
  pattern_type?: string;
  timeframe?: string;
  state?: string | null;
  formed_at?: string | null;
  confirmation_date?: string | null;
  is_main_structure?: boolean | null;
  selected_main?: boolean | null;
  decision_pattern?: boolean | null;
  breakout_attempt?: BreakoutAttemptLike | null;
  quality?: ScanPatternQualityLike | null;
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
    watchLabelKinds = [],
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
  if (watchLabelKinds.length) query.set('watch_label_kinds', watchLabelKinds.join(','));
  if (timeframes) query.set('timeframes', timeframes);
  for (const key of QUALITY_FILTER_KEYS) {
    const val = params[key]?.trim();
    if (val) query.set(key, val);
  }
  return query.toString();
}

export function isDecisionPattern(
  row: ScanRowLike,
  pattern: ScanPatternLike,
  relevantIds?: Array<string | null | undefined>,
): boolean {
  if (row.action !== 'CONSIDER_BUY' && row.action !== 'WATCH') return false;
  const relevant =
    relevantIds ??
    (row.action === 'WATCH'
      ? (row.watch ?? []).map((item) => item.pattern_id).filter(Boolean)
      : [row.selected_plan?.pattern_id].filter(Boolean));
  if (pattern.pattern_id && relevant.includes(pattern.pattern_id)) return true;
  return pattern.decision_pattern === true;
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
            const triggered = matches.find((item) => isDecisionPattern(row, item, relevant));
            const sorted = [...matches].sort((a, b) =>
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
    const triggered = matches.find((item) => isDecisionPattern(row, item, relevant));
    const main = matches.filter((item) => item.selected_main || item.is_main_structure);
    const pool = main.length ? main : matches;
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
    return `已确认 · ${attempt.started_at || '日期未记录'} · 冻结确认价 ${price}`;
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
