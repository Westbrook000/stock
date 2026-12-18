import { formatNumber } from './patternCatalog';

type AnyRecord = Record<string, unknown>;

export interface EvidenceItem {
  label: string;
  value: string;
}

export interface EvidenceSection {
  title: string;
  items: EvidenceItem[];
}

export interface EvidencePatternLike {
  pattern_type?: string;
  key_points?: Record<string, unknown>;
  neckline?: { slope?: number; intercept?: number } | null;
  targets?: number[];
  evidence?: Array<{ code?: string; value?: unknown }>;
}

function asRecord(value: unknown): AnyRecord | undefined {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as AnyRecord)
    : undefined;
}

function evidenceValue(pattern: EvidencePatternLike, code: string): unknown {
  return pattern.evidence?.find((item) => item.code === code)?.value;
}

function evidenceRecord(pattern: EvidencePatternLike, code: string): AnyRecord {
  return asRecord(evidenceValue(pattern, code)) ?? {};
}

function num(value: unknown): number | undefined {
  if (value === null || value === undefined || value === '') return undefined;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : undefined;
}

function text(value: unknown): string | undefined {
  return typeof value === 'string' && value ? value : undefined;
}

function fmt(value: unknown, digits = 2): string {
  const parsed = num(value);
  return parsed === undefined ? '—' : formatNumber(parsed, digits);
}

function pct(value: unknown): string {
  const parsed = num(value);
  return parsed === undefined ? '—' : `${(parsed * 100).toFixed(1)}%`;
}

function daysBetween(start?: string, end?: string): number | undefined {
  if (!start || !end) return undefined;
  const startMs = Date.parse(`${start}T00:00:00Z`);
  const endMs = Date.parse(`${end}T00:00:00Z`);
  if (!Number.isFinite(startMs) || !Number.isFinite(endMs) || endMs < startMs) return undefined;
  return Math.round((endMs - startMs) / 86_400_000);
}

function linePrice(line: unknown, index: unknown): number | undefined {
  const record = asRecord(line);
  const slope = num(record?.slope);
  const intercept = num(record?.intercept);
  const at = num(index);
  if (slope === undefined || intercept === undefined || at === undefined) return undefined;
  return slope * at + intercept;
}

function pivotPriceByDate(keyPoints: AnyRecord, date?: string): number | undefined {
  if (!date) return undefined;
  for (const [key, value] of Object.entries(keyPoints)) {
    const match = key.match(/^pivot_(\d+)_date$/);
    if (match && value === date) return num(keyPoints[`pivot_${match[1]}`]);
  }
  return undefined;
}

function anchorPriceByDate(geometry: AnyRecord, date?: string): number | undefined {
  if (!date || !Array.isArray(geometry.anchors)) return undefined;
  const anchor = (geometry.anchors as AnyRecord[]).find((item) => item.date === date);
  return num(anchor?.price);
}

function bullFlagSections(pattern: EvidencePatternLike): EvidenceSection[] {
  const geometry = evidenceRecord(pattern, 'flag_geometry');
  const breakout = evidenceRecord(pattern, 'flag_breakout');
  const keyPoints = pattern.key_points ?? {};
  const poleLo = text(geometry.pole_lo0_date);
  const poleHi = text(geometry.pole_hi0_date);
  const poleBars = num(geometry.pole_bars);
  const flagBars = num(geometry.flag_bars);
  const gain = num(geometry.pole_gain_pct);
  const priorHigh =
    num(breakout.prior_high) ??
    anchorPriceByDate(geometry, poleHi) ??
    pivotPriceByDate(keyPoints, poleHi);
  const frozenIndex = num(keyPoints.latest_anchor_index);
  const frozenRail =
    num(breakout.frozen_boundary) ??
    linePrice(pattern.neckline, frozenIndex) ??
    linePrice(
      { slope: geometry.channel_slope, intercept: geometry.channel_upper_intercept },
      frozenIndex,
    );
  const close = num(breakout.close);
  const requiredClose = num(breakout.required_close);
  const confirmedDate = text(breakout.date);
  const target = num(breakout.target) ?? num(pattern.targets?.[0]);
  const hasBreakout = Object.keys(breakout).length > 0;
  const unlocked =
    breakout.flag_breakout_stage === 'prior_high_cleared' ||
    breakout.measured_target_locked === false;

  return [
    {
      title: '旗杆',
      items: [
        {
          label: '旗杆区间',
          value: poleLo && poleHi ? `${poleLo} ~ ${poleHi}` : [poleLo, poleHi].filter(Boolean).join(' ~ ') || '—',
        },
        { label: '旗杆K数', value: poleBars === undefined ? '—' : `${poleBars} 根` },
        { label: '旗杆涨幅', value: gain === undefined ? '—' : `+${(gain * 100).toFixed(1)}%` },
        { label: '效率比 ER', value: fmt(geometry.pole_er) },
      ],
    },
    {
      title: '旗面',
      items: [
        { label: '旗面K数', value: flagBars === undefined ? '—' : `${flagBars} 根` },
        { label: '回撤比例', value: pct(geometry.correction_ratio) },
        { label: '通道宽度比', value: pct(geometry.channel_width_ratio) },
        { label: '最大影线刺破', value: `${fmt(geometry.max_wick_pierce_atr)} ATR` },
      ],
    },
    {
      title: '突破与目标',
      items: [
        { label: '冻结上轨', value: fmt(frozenRail) },
        {
          label: '确认收盘',
          value:
            close === undefined
              ? '待确认'
              : `${fmt(close)}${confirmedDate ? `（${confirmedDate}）` : ''}`,
        },
        { label: '要求收盘', value: fmt(requiredClose) },
        { label: '前高', value: fmt(priorHigh ?? anchorPriceByDate(geometry, poleHi)) },
        { label: '测幅目标', value: fmt(target) },
        {
          label: '解锁状态',
          value: hasBreakout && unlocked ? '已解锁' : '待破前高解锁',
        },
      ],
    },
  ];
}

function supportSpringSections(pattern: EvidencePatternLike): EvidenceSection[] {
  const floor = evidenceRecord(pattern, 'support_floor');
  const reclaim = evidenceRecord(pattern, 'spring_reclaim');
  const breakdown = evidenceRecord(pattern, 'spring_breakdown');
  const spring = Object.keys(reclaim).length ? reclaim : breakdown;
  const lowPosition = evidenceRecord(pattern, 'low_position');
  const targets = evidenceRecord(pattern, 'targets');
  const touches = Array.isArray(floor.touches) ? (floor.touches as AnyRecord[]) : [];
  const touchCount = num(floor.touch_count) ?? (touches.length || undefined);
  const floorPrice = num(floor.floor) ?? num(pattern.neckline?.intercept);
  const baseDuration = num(spring.base_duration_days);
  const breakdownStart = text(spring.breakdown_start_date);
  const minLow = num(spring.breakdown_min_low);
  const depth = num(spring.breakdown_depth_ratio);
  const requiredClose = num(spring.reclaim_required_close);
  const reclaimClose = num(reclaim.reclaim_close);
  const reclaimDate = text(reclaim.reclaim_date);
  const barsSince = num(breakdown.bars_since_breakdown) ?? num(spring.bars_since_breakdown);
  const reclaimWindow = num(breakdown.reclaim_window_bars) ?? num(spring.reclaim_window_bars);
  const positionRatio = num(lowPosition.position_ratio) ?? num(lowPosition.pos_ratio);
  const targetFraction = num(targets.target_fraction) ?? 0.2;
  const targetRule =
    targets.method === 'fixed_20pct_entry_target' || Math.abs(targetFraction - 0.2) < 1e-9
      ? '固定止盈 +20%'
      : `固定止盈 +${(targetFraction * 100).toFixed(0)}%`;

  const breakdownItems: EvidenceItem[] = [
    { label: '破底起始', value: breakdownStart || '—' },
    { label: '破底最低', value: fmt(minLow, 3) },
    { label: '破底幅度', value: depth === undefined ? '—' : `-${(depth * 100).toFixed(1)}%` },
    { label: '站回要求收盘', value: fmt(requiredClose, 3) },
  ];
  if (reclaimClose !== undefined) {
    breakdownItems.push({
      label: '站回收盘',
      value: `${fmt(reclaimClose, 3)}${reclaimDate ? `（${reclaimDate}）` : ''}`,
    });
  } else if (barsSince !== undefined && reclaimWindow !== undefined) {
    breakdownItems.push({ label: '破底进度', value: `${barsSince} / ${reclaimWindow} 根K` });
  }

  return [
    {
      title: '支撑底',
      items: [
        { label: '支撑底价', value: fmt(floorPrice, 3) },
        { label: '支撑触点数', value: touchCount === undefined ? '—' : `${touchCount} 次` },
        { label: '基期天数', value: baseDuration === undefined ? '—' : `${baseDuration} 天` },
      ],
    },
    { title: '破底与站回', items: breakdownItems },
    {
      title: '位置与目标',
      items: [
        { label: '历史位置', value: pct(positionRatio) },
        { label: '目标规则', value: targetRule },
      ],
    },
  ];
}

function mainBottomSections(pattern: EvidencePatternLike): EvidenceSection[] {
  const main = evidenceRecord(pattern, 'main_structure');
  const selection = evidenceRecord(pattern, 'neckline_selection');
  const breakout = evidenceRecord(pattern, 'neckline_breakout');
  const touchDistribution = evidenceRecord(pattern, 'touch_distribution');
  const lowPosition = evidenceRecord(pattern, 'low_position');
  const mainLowPosition = asRecord(main.low_position) ?? {};
  const targets = evidenceRecord(pattern, 'targets');
  const independentTests = Array.isArray(selection.independent_tests)
    ? (selection.independent_tests as AnyRecord[])
    : [];
  const necklineTests = Array.isArray(evidenceValue(pattern, 'neckline_tests'))
    ? (evidenceValue(pattern, 'neckline_tests') as AnyRecord[])
    : [];

  const touchCount =
    num(touchDistribution.independent_test_count) ??
    num(main.neckline_independent_test_count) ??
    (independentTests.length || undefined) ??
    (necklineTests.length || undefined);
  let touchSpanDays = num(touchDistribution.touch_span_days);
  if (touchSpanDays === undefined && independentTests.length >= 2) {
    const dates = independentTests
      .map((item) => text(item.pivot_date))
      .filter((item): item is string => Boolean(item))
      .sort();
    touchSpanDays = daysBetween(dates[0], dates[dates.length - 1]);
  }
  if (touchSpanDays === undefined && necklineTests.length >= 2) {
    const dates = necklineTests
      .map((item) => text(item.pivot_date))
      .filter((item): item is string => Boolean(item))
      .sort();
    touchSpanDays = daysBetween(dates[0], dates[dates.length - 1]);
  }

  const positionRatio =
    num(lowPosition.position_ratio) ?? num(mainLowPosition.position_ratio);
  const drawdown =
    num(lowPosition.prepattern_drawdown) ?? num(mainLowPosition.prepattern_drawdown);
  const coverage = asRecord(selection.coverage) ?? {};
  const frozenNeckline =
    num(breakout.frozen_neckline) ??
    linePrice(main.neckline, main.frozen_at_index) ??
    linePrice(selection.selected_line, coverage.end_index) ??
    linePrice(selection.selected_line, independentTests[0]?.coverage_end_index);
  const requiredClose = num(breakout.required_close);
  const confirmationClose = num(breakout.close);
  const confirmationDate = text(breakout.date);
  const prices = Array.isArray(targets.prices)
    ? (targets.prices as unknown[]).map(num).filter((item): item is number => item !== undefined)
    : (pattern.targets ?? []).filter((item) => Number.isFinite(Number(item)));
  const targetText = prices.length
    ? prices
        .slice(0, 2)
        .map((price) => formatNumber(price))
        .join(' / ')
    : '—';

  return [
    {
      title: '结构与颈线',
      items: [
        { label: '独立触点数', value: touchCount === undefined ? '—' : `${touchCount} 次` },
        { label: '触点跨度', value: touchSpanDays === undefined ? '—' : `${touchSpanDays} 天` },
        { label: '区间位置', value: pct(positionRatio) },
        { label: '前高回撤', value: pct(drawdown) },
      ],
    },
    {
      title: '突破与目标',
      items: [
        { label: '冻结颈线', value: fmt(frozenNeckline) },
        { label: '要求收盘', value: fmt(requiredClose) },
        {
          label: '确认收盘',
          value:
            confirmationClose === undefined
              ? '待确认'
              : `${fmt(confirmationClose)}${confirmationDate ? `（${confirmationDate}）` : ''}`,
        },
        { label: '测幅目标', value: targetText },
      ],
    },
  ];
}

export function buildPatternEvidenceSections(pattern: EvidencePatternLike): EvidenceSection[] {
  switch (pattern.pattern_type) {
    case 'bull_flag':
      return bullFlagSections(pattern);
    case 'support_spring':
      return supportSpringSections(pattern);
    case 'pure_neckline_bottom':
    case 'triangle_bottom':
      return mainBottomSections(pattern);
    default:
      return [];
  }
}
