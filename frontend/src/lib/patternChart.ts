import type { EChartsOption } from 'echarts';
import { viewportForWindow, viewportToDataZoom } from './chartViewport';
import { formatNumber, stateLabel } from './patternCatalog';
import { formatPatternStatusLine } from './patternFormation';

export interface ChartBar {
  date: string;
  open?: number;
  high?: number;
  low?: number;
  close: number;
  volume?: number;
}

export interface LineEquation {
  slope: number;
  intercept: number;
}

export interface ChartPoint {
  index: number;
  price: number;
}

export interface ChartAnchor extends ChartPoint {
  name: string;
}

export interface ChartMarker extends ChartPoint {
  name: string;
}

export interface BoundarySegment {
  name: string;
  color?: string;
  width?: number;
  type?: 'solid' | 'dashed' | 'dotted';
  points: ChartPoint[];
}

export interface EvidenceEntry {
  code?: string;
  value?: unknown;
}

export interface JointLifecycleEvent {
  instance_id?: string;
  boundary_version_id?: string;
  kind?: string;
  occurred_at?: string;
  recorded_at?: string;
  date?: string;
  close?: number;
  price?: number;
  boundary?: number;
}

export interface JointLifecycleValue {
  instance_id?: string;
  boundary_version_id?: string;
  line_known_at?: string;
  instance_discovered_at?: string;
  paired_at?: string;
  paired_at_status?: string;
  canonical_confirmation_date?: string;
  confirmed_at?: string;
  expired_at?: string;
  invalidated_at?: string;
  target_reached_at?: string;
  boundary?: LineEquation;
  state_at?: string;
  events?: JointLifecycleEvent[];
}

export interface PatternLike {
  pattern_id?: string;
  code?: string;
  timeframe?: string;
  pattern_type: string;
  direction?: string;
  state?: string;
  formed_at?: string;
  formation_start?: string | null;
  formation_end?: string | null;
  formation_bars?: number | null;
  confirmation_date?: string | null;
  last_observed_date?: string | null;
  chart_offset?: number;
  invalidation?: number | null;
  key_points?: Record<string, unknown>;
  neckline?: LineEquation | null;
  evidence?: EvidenceEntry[];
  targets?: number[];
}

export interface PatternChartInput {
  _bars?: ChartBar[];
  _chart_offset?: number;
  code?: string;
  timeframe?: string;
  chart_is_preview?: boolean;
  patterns?: PatternLike[];
}

export interface PatternGeometryResult {
  anchors: ChartAnchor[];
  markers: ChartMarker[];
  neckline: ChartPoint[];
  boundaries: BoundarySegment[];
  lifecycle: JointLifecycleValue | null;
  start: number;
  end: number;
  first: number;
  last: number;
}

const ATR14_PERIOD = 14;
const PURE_NECKLINE_DYNAMIC_EXIT_ATR_MULTIPLE = 2.5;
const TRIANGLE_BOTTOM_INVALIDATION_ATR_MULTIPLE = 0.5;
const CONFIRMED_STRUCTURE_EXIT_FLOOR_FRACTION = 0.85;
const DYNAMIC_STRUCTURE_EXIT_NAME = '动态结构退出价';

const POINT_LABELS: Record<string, string[]> = {
  bull_flag: ['推动起点', '前高', '整理低点1', '整理高点', '整理低点2'],
  bear_flag: ['推动起点', '前低', '整理高点1', '整理低点', '整理高点2'],
  m_top: ['左顶', '颈线拐点', '右顶'],
  head_shoulders: ['左肩', '颈线左点', '头部', '颈线右点', '右肩'],
};

const BULL_FLAG_V2_LABELS: Record<number, string[]> = {
  3: ['推动起点', '前高', '整理低点'],
  4: ['推动起点', '前高', '整理低点', '通道冻结'],
};

const MAIN_POINT_LABELS: Record<string, string[]> = {
  triangle_bottom: ['左底', '上折点1', '中底', '上折点2', '右底'],
};

type AnyRecord = Record<string, unknown>;

function asRecord(value: unknown): AnyRecord | undefined {
  return value && typeof value === 'object' ? (value as AnyRecord) : undefined;
}

export function patternGeometry(
  data: PatternChartInput,
  pattern: PatternLike,
): PatternGeometryResult {
  const bars = data._bars ?? [];
  const points = (pattern.key_points ?? {}) as AnyRecord;
  const evidence = pattern.evidence ?? [];
  const values: Record<string, unknown> = Object.fromEntries(
    evidence.map((e) => [e.code ?? '', e.value]),
  );
  const main = evidence.some(
    (item) => item.code === 'main_structure' && asRecord(item.value)?.role === 'main',
  );
  const flagGeom = asRecord(values.flag_geometry);
  const triGeom = asRecord(values.triangle_geometry);
  const isFlagV2 =
    pattern.pattern_type === 'bull_flag' &&
    (points.pivot_scale === 'flag_v2' || flagGeom?.version === 'v2');
  const isTriangleTopV8 = pattern.pattern_type === 'triangle_top' && Boolean(triGeom);
  const pointLabels = main
    ? MAIN_POINT_LABELS[pattern.pattern_type]
    : POINT_LABELS[pattern.pattern_type];
  const byDate = new Map<string, number>(bars.map((bar, i) => [bar.date, i]));

  // Historical and current patterns can store indices in different windows.
  // Recover the line's origin from anchors that contain both a date and an index.
  const anchorOffsets = new Set<number>();
  for (const [key, value] of Object.entries(points)) {
    if (!/^pivot_\d+_index$/.test(key) || !Number.isInteger(value)) continue;
    const base = key.slice(0, -6);
    const pointObj = asRecord(points[base]);
    const date = (points[`${base}_date`] as string | undefined) || (pointObj?.date as string | undefined);
    const chartIndex = date ? byDate.get(date) : undefined;
    if (chartIndex !== undefined && Number.isInteger(chartIndex)) {
      anchorOffsets.add(chartIndex - (value as number));
    }
  }
  const fallbackOffset = Number.isInteger(pattern.chart_offset)
    ? (pattern.chart_offset as number)
    : data._chart_offset ?? 0;
  const offset =
    anchorOffsets.size === 1 ? (anchorOffsets.values().next().value as number) : fallbackOffset;

  const indexOf = (value: unknown): number | undefined => {
    const rec = asRecord(value);
    if (!rec) return undefined;
    if (typeof rec.date === 'string' && rec.date) return byDate.get(rec.date);
    if (Number.isInteger(rec.index)) return (rec.index as number) + offset;
    return undefined;
  };

  const isSupportSpring = pattern.pattern_type === 'support_spring';
  const rawAnchors = Object.entries(points)
    .filter(([key, value]) => /^pivot_\d+_index$/.test(key) && Number.isInteger(value))
    .map(([key, value]) => {
      const base = key.slice(0, -6);
      const ordinal = Number(key.match(/\d+/)![0]) - 1;
      const pointObj = asRecord(points[base]);
      const date = (points[`${base}_date`] as string | undefined) || (pointObj?.date as string | undefined);
      const index = date ? byDate.get(date) : (value as number) + offset;
      const price = Number(pointObj?.price ?? points[base] ?? points[`${base}_price`]);
      const kind = (points[`${base}_kind`] as string | undefined) || (pointObj?.kind as string | undefined) || null;
      return { index: index ?? -1, price, kind, ordinal };
    })
    .sort((a, b) => a.index - b.index || a.ordinal - b.ordinal);

  let upperTouch = 0;
  let lowerTouch = 0;
  const anchors: ChartAnchor[] = rawAnchors.map((item) => {
    let name: string;
    if (isSupportSpring) {
      name = `支撑触点${item.ordinal + 1}`;
    } else if (isFlagV2 && BULL_FLAG_V2_LABELS[rawAnchors.length]) {
      name = BULL_FLAG_V2_LABELS[rawAnchors.length][item.ordinal] || `结构点${item.ordinal + 1}`;
    } else if (isTriangleTopV8 && item.kind === 'high') {
      name = `上轨触点${++upperTouch}`;
    } else if (isTriangleTopV8 && item.kind === 'low') {
      name = `下轨触点${++lowerTouch}`;
    } else {
      name =
        (pointLabels?.length === rawAnchors.length ? pointLabels[item.ordinal] : null) ||
        `结构点${item.ordinal + 1}`;
    }
    return { index: item.index, price: item.price, name };
  });

  if (!anchors.length || anchors.some((p) => !bars[p.index] || !Number.isFinite(p.price))) {
    throw new Error('缺少该历史形态对应的K线或结构点');
  }

  const lifecycle = (asRecord(values.joint_lifecycle) as JointLifecycleValue | undefined) ?? null;
  const markers: ChartMarker[] = [];

  if (isSupportSpring) {
    const sr = asRecord(values.spring_reclaim);
    const sb = asRecord(values.spring_breakdown);
    if (sr) {
      const startIdx = typeof sr.breakdown_start_date === 'string' ? byDate.get(sr.breakdown_start_date) : undefined;
      const lowIdx = typeof sr.breakdown_min_low_date === 'string' ? byDate.get(sr.breakdown_min_low_date) : undefined;
      const recIdx = typeof sr.reclaim_date === 'string' ? byDate.get(sr.reclaim_date) : undefined;
      if (startIdx !== undefined && bars[startIdx]) {
        markers.push({ index: startIdx, price: bars[startIdx].close, name: '跌破起始' });
      }
      if (lowIdx !== undefined && bars[lowIdx]) {
        markers.push({
          index: lowIdx,
          price: Number(sr.breakdown_min_low ?? bars[lowIdx].low),
          name: '破底最低',
        });
      }
      if (recIdx !== undefined && bars[recIdx]) {
        markers.push({
          index: recIdx,
          price: Number(sr.reclaim_close ?? bars[recIdx].close),
          name: '收盘收回',
        });
      }
    } else if (sb) {
      const startIdx = typeof sb.breakdown_start_date === 'string' ? byDate.get(sb.breakdown_start_date) : undefined;
      const lowIdx = typeof sb.breakdown_min_low_date === 'string' ? byDate.get(sb.breakdown_min_low_date) : undefined;
      if (startIdx !== undefined && bars[startIdx]) {
        markers.push({ index: startIdx, price: bars[startIdx].close, name: '跌破起始' });
      }
      if (lowIdx !== undefined && bars[lowIdx]) {
        markers.push({
          index: lowIdx,
          price: Number(sb.breakdown_min_low ?? bars[lowIdx].low),
          name: '破底最低',
        });
      }
    }
    if (pattern.state === 'invalidated' && values.structure_invalidation) {
      const inv = asRecord(values.structure_invalidation);
      const invIdx = indexOf(inv);
      if (invIdx !== undefined && bars[invIdx]) {
        markers.push({
          index: invIdx,
          price: Number(inv?.price ?? inv?.level ?? bars[invIdx].close),
          name: '结构失效',
        });
      }
    }
  } else if (!lifecycle) {
    const confirmation = evidence.find((e) => e.code === 'close_confirmation')?.value;
    const ci = pattern.confirmation_date ? byDate.get(pattern.confirmation_date) : undefined;
    if (ci !== undefined && confirmation !== false) {
      markers.push({ index: ci, price: bars[ci].close, name: '价格确认' });
    }
    const terminalNames: Record<string, string> = {
      target_reached: '目标已达',
      structure_invalidation: '结构失效',
      neckline_invalidation: '颈线失效',
      neckline_projection_invalidation: '颈线失效',
      followthrough_confirmed: '后续边界确认',
    };
    for (const e of evidence) {
      const code = e.code ?? '';
      if (!terminalNames[code]) continue;
      const index = indexOf(e.value);
      if (index === undefined || !bars[index]) {
        throw new Error('缺少该形态结束位置的K线');
      }
      const val = asRecord(e.value);
      markers.push({
        index,
        price: Number(val?.price ?? val?.level ?? bars[index].close),
        name: terminalNames[code],
      });
    }
  }

  for (const e of evidence) {
    const val = e.value;
    const tests: AnyRecord[] =
      e.code === 'neckline_test' && asRecord(val)
        ? [asRecord(val)!]
        : e.code === 'neckline_tests' && Array.isArray(val)
          ? (val.filter((t) => Boolean(asRecord(t))) as AnyRecord[])
          : [];
    for (const test of tests) {
      const d = (test.pivot_date as string | undefined) || (test.date as string | undefined);
      const index = d ? byDate.get(d) : undefined;
      if (index !== undefined) {
        markers.push({
          index,
          price: Number(test.level ?? bars[index].close),
          name: `颈线测试 · ${(test.group_id as string | undefined) || '未分组'}`,
        });
      }
    }
    if (!lifecycle && e.code === 'neckline_selection') {
      const older = asRecord(val)?.older_pressure_tests;
      if (Array.isArray(older)) {
        for (const test of older) {
          const rec = asRecord(test);
          const index = typeof rec?.date === 'string' ? byDate.get(rec.date) : undefined;
          if (index !== undefined) {
            markers.push({
              index,
              price: Number(rec?.level ?? bars[index].close),
              name: '更早压力参考',
            });
          }
        }
      }
    }
    if (!lifecycle && e.code === 'neckline_breakout') {
      const rec = asRecord(val);
      const index = typeof rec?.date === 'string' ? byDate.get(rec.date) : undefined;
      if (
        index !== undefined &&
        !markers.some((marker) => marker.index === index && marker.name.includes('确认'))
      ) {
        markers.push({
          index,
          price: Number(rec?.close ?? bars[index].close),
          name: '颈线收盘确认',
        });
      }
    }
    if (!lifecycle && e.code === 'weak_crossings' && Array.isArray(val)) {
      for (const crossing of val) {
        const rec = asRecord(crossing);
        const index = typeof rec?.date === 'string' ? byDate.get(rec.date) : undefined;
        if (index !== undefined) {
          markers.push({
            index,
            price: Number(rec?.close ?? rec?.price ?? bars[index].close),
            name: '弱穿越',
          });
        }
      }
    }
  }

  if (
    !lifecycle &&
    pattern.state === 'invalidated' &&
    !markers.some((m) => m.name.includes('失效'))
  ) {
    const value = asRecord(evidence.find((e) => e.code === 'data_discontinuity')?.value);
    const index = indexOf(value);
    if (index !== undefined && bars[index]) {
      markers.push({
        index,
        price: Number(value?.level ?? bars[index].close),
        name: '行情分段结束',
      });
    }
  }

  if (lifecycle && !isSupportSpring) {
    const lifecycleDates: Array<[string | undefined, string]> = [
      [lifecycle.line_known_at, '边界已知'],
      [
        lifecycle.instance_discovered_at || lifecycle.paired_at,
        lifecycle.paired_at_status === 'unknown_legacy_discovery_date'
          ? '实例发现时间未知'
          : '实例配对',
      ],
    ];
    for (const [date, label] of lifecycleDates) {
      const index = date ? byDate.get(date) : undefined;
      if (index !== undefined) {
        markers.push({ index, price: bars[index].close, name: `${label} ${date}` });
      }
    }
    const eventLabels: Record<string, string> = {
      confirmed: '形态确认',
      expired: '形态过期',
      invalidated: '结构失效',
      target_reached: '目标已达',
      weak_crossing: '弱穿越',
      rejected_too_early: '过早突破拒绝',
    };
    const seenKinds = new Set<string>();
    for (const event of lifecycle.events ?? []) {
      if (!lifecycle.instance_id || !lifecycle.boundary_version_id) continue;
      if (
        event.instance_id !== lifecycle.instance_id ||
        event.boundary_version_id !== lifecycle.boundary_version_id
      ) {
        continue;
      }
      const kind = event.kind ?? '';
      const label = eventLabels[kind];
      if (!label) continue;
      seenKinds.add(kind);
      const occurredAt = event.occurred_at || event.date || '';
      const recordedAt = event.recorded_at || event.date || '';
      const index = occurredAt ? byDate.get(occurredAt) : undefined;
      if (index === undefined) continue;
      markers.push({
        index,
        price: Number(event.close ?? event.price ?? event.boundary ?? bars[index].close),
        name: `${label} · 发生 ${occurredAt} · 记录 ${recordedAt}`,
      });
    }
    const topLevelTerminal: Array<[string, string | undefined]> = [
      ['confirmed', lifecycle.confirmed_at],
      ['expired', lifecycle.expired_at],
      ['invalidated', lifecycle.invalidated_at],
      ['target_reached', lifecycle.target_reached_at],
    ];
    for (const [kind, date] of topLevelTerminal) {
      if (seenKinds.has(kind) || !date) continue;
      const index = byDate.get(date);
      const label = eventLabels[kind];
      if (index !== undefined) {
        markers.push({
          index,
          price: bars[index].close,
          name: `${label} · 发生 ${date} · 记录 ${date}`,
        });
      }
    }
  }

  const flagBreakout = asRecord(values.flag_breakout);
  if (isFlagV2 && flagBreakout) {
    const flagLifecycle = asRecord(values.flag_lifecycle);
    const flEvents = Array.isArray(flagLifecycle?.events) ? flagLifecycle!.events : [];
    const exit = flEvents
      .map((ev) => asRecord(ev))
      .find((ev) => ev?.reason === 'close_below_dynamic_structure_exit');
    const exitIndex = typeof exit?.date === 'string' ? byDate.get(exit.date) : undefined;
    if (exitIndex !== undefined && Number.isFinite(exit?.threshold)) {
      markers.push({
        index: exitIndex,
        price: exit!.threshold as number,
        name: '动态结构退出 · 收盘触发',
      });
    }
    if (
      flagBreakout.flag_breakout_stage === 'prior_high_cleared' ||
      flagBreakout.measured_target_locked === false
    ) {
      const unlockDate =
        (flagBreakout.target_unlocked_date as string | undefined) ||
        (flagBreakout.date as string | undefined);
      const unlockIdx = unlockDate ? byDate.get(unlockDate) : undefined;
      if (unlockIdx !== undefined && bars[unlockIdx]) {
        markers.push({
          index: unlockIdx,
          price: Number(flagBreakout.prior_high ?? bars[unlockIdx].close),
          name: '站上前高 · 目标解锁',
        });
      }
    }
  }

  if (isTriangleTopV8 && triGeom) {
    const rLoIdx =
      typeof triGeom.rally_lo0_date === 'string' ? byDate.get(triGeom.rally_lo0_date) : undefined;
    const rHiIdx =
      typeof triGeom.rally_hi0_date === 'string' ? byDate.get(triGeom.rally_hi0_date) : undefined;
    if (rLoIdx !== undefined && bars[rLoIdx]) {
      markers.push({
        index: rLoIdx,
        price: Number(bars[rLoIdx].low ?? bars[rLoIdx].close),
        name: '前推起点',
      });
    }
    if (rHiIdx !== undefined && bars[rHiIdx] && !anchors.some((a) => a.index === rHiIdx)) {
      markers.push({
        index: rHiIdx,
        price: Number(bars[rHiIdx].high ?? bars[rHiIdx].close),
        name: '前推高点',
      });
    }
  }

  const start = Math.min(...anchors.map((p) => p.index), ...markers.map((p) => p.index));
  const end = Math.max(...anchors.map((p) => p.index), ...markers.map((p) => p.index));
  const pad = Math.max(10, Math.ceil((end - start + 1) * 0.12));
  const hasLifecycle = evidence.some((item) => item.code === 'joint_lifecycle');

  let neckline: ChartPoint[] =
    pattern.neckline && !hasLifecycle
      ? Array.from({ length: end - start + 1 }, (_, i) => ({
          index: start + i,
          price: pattern.neckline!.slope * (start + i - offset) + pattern.neckline!.intercept,
        }))
      : [];
  const boundaries: BoundarySegment[] = neckline.length
    ? [{ name: '颈线 / 边界', points: neckline }]
    : [];

  const supportFloor = asRecord(values.support_floor);
  if (isSupportSpring && Number.isFinite(Number(supportFloor?.floor))) {
    const floor = Number(supportFloor!.floor);
    const floorEnd = pattern.state === 'forming' ? Math.max(end, bars.length - 1) : end;
    boundaries.length = 0;
    boundaries.push({
      name: '水平支撑底',
      color: '#1f7a6d',
      width: 2,
      type: 'solid',
      points: [
        { index: start, price: floor },
        { index: floorEnd, price: floor },
      ],
    });
  }

  const selection = asRecord(values.neckline_selection);
  const mainStructure = asRecord(values.main_structure) ?? {};
  const instanceBoundary = lifecycle?.boundary;
  const selectedLine = (lifecycle ? instanceBoundary : asRecord(selection?.selected_line)) as
    | LineEquation
    | undefined;

  if (selectedLine && !isSupportSpring) {
    const coverage = asRecord(selection?.coverage);
    const indepTests = Array.isArray(selection?.independent_tests)
      ? (selection!.independent_tests as AnyRecord[])
      : [];
    const startIndex =
      (typeof selection?.effective_start_date === 'string'
        ? byDate.get(selection.effective_start_date)
        : undefined) ??
      (Number.isInteger(coverage?.start_index) ? (coverage!.start_index as number) + offset : start);
    const coverageEndDate =
      (coverage?.end_date as string | undefined) ||
      (indepTests[0]?.coverage_end_date as string | undefined);
    const coverageEndIndex =
      (coverageEndDate ? byDate.get(coverageEndDate) : undefined) ??
      (Number.isInteger(coverage?.end_index) ? (coverage!.end_index as number) + offset : startIndex);
    const lineKnownAt =
      lifecycle?.line_known_at ||
      (selection?.line_frozen_at as string | undefined) ||
      (selection?.freeze_date as string | undefined);
    const lineKnownIndex = (lineKnownAt ? byDate.get(lineKnownAt) : undefined) ?? coverageEndIndex;

    const lifecycleEndIndices = (lifecycle?.events ?? [])
      .filter(
        (event) =>
          Boolean(lifecycle?.instance_id) &&
          Boolean(lifecycle?.boundary_version_id) &&
          event.instance_id === lifecycle?.instance_id &&
          event.boundary_version_id === lifecycle?.boundary_version_id,
      )
      .filter((event) =>
        ['expired', 'invalidated', 'target_reached'].includes(event.kind ?? ''),
      )
      .map((event) => {
        const d = event.occurred_at || event.date;
        return d ? byDate.get(d) : undefined;
      })
      .filter((idx): idx is number => Number.isInteger(idx));

    const lifecycleEnd = lifecycleEndIndices.length ? Math.max(...lifecycleEndIndices) : undefined;
    const lifecycleTerminalDate =
      lifecycle?.expired_at ||
      lifecycle?.invalidated_at ||
      lifecycle?.target_reached_at;
    const terminalEvidenceCodes = [
      'neckline_invalidation',
      'structure_invalidation',
      'neckline_projection_invalidation',
      'structure_window_invalidation',
      'target_reached',
      'followthrough_confirmed',
    ];
    const terminalEvidenceIndices = terminalEvidenceCodes
      .map((code) => {
        const value = asRecord(evidence.find((item) => item.code === code)?.value);
        return typeof value?.date === 'string' ? byDate.get(value.date) : undefined;
      })
      .filter((index): index is number => Number.isInteger(index));
    const terminalEvidenceEnd = terminalEvidenceIndices.length
      ? Math.max(...terminalEvidenceIndices)
      : undefined;
    const lastObservedIndex =
      typeof pattern.last_observed_date === 'string'
        ? byDate.get(pattern.last_observed_date)
        : undefined;
    const isTerminal = ['expired', 'invalidated', 'target_reached', 'followthrough_confirmed'].includes(
      pattern.state ?? '',
    );
    const confirmedFallback = pattern.confirmation_date
      ? byDate.get(pattern.confirmation_date)
      : typeof mainStructure.observed_date === 'string'
        ? byDate.get(mainStructure.observed_date)
        : undefined;
    const eventEnd = lifecycle
      ? lifecycleEnd ??
        (lifecycleTerminalDate ? byDate.get(lifecycleTerminalDate) : undefined) ??
        (isTerminal ? terminalEvidenceEnd ?? lastObservedIndex ?? confirmedFallback : undefined)
      : isTerminal
        ? terminalEvidenceEnd ?? lastObservedIndex ?? confirmedFallback
        : undefined;
    const projectedEnd = eventEnd ?? bars.length - 1;
    const priceAt = (index: number) => Number(selectedLine.slope) * (index - offset) + Number(selectedLine.intercept);
    const makeSegment = (
      from: number,
      to: number,
      name: string,
      color: string,
      width: number,
      type: 'solid' | 'dashed' | 'dotted',
    ): BoundarySegment => ({
      name,
      color,
      width,
      type,
      points: [
        { index: from, price: priceAt(from) },
        { index: to, price: priceAt(to) },
      ],
    });
    neckline = [];
    boundaries.length = 0;
    if (coverageEndIndex >= startIndex) {
      boundaries.push(makeSegment(startIndex, coverageEndIndex, '已验证压力区间', '#5d4eaa', 3, 'solid'));
    }
    if (projectedEnd > lineKnownIndex) {
      boundaries.push(
        makeSegment(
          lineKnownIndex,
          projectedEnd,
          lifecycle?.line_known_at ? `颈线延伸（边界已知 ${lifecycle.line_known_at}）` : '冻结颈线延伸',
          '#7b73ae',
          2,
          'dashed',
        ),
      );
    }
    const candidates = Array.isArray(selection?.candidates) ? (selection!.candidates as AnyRecord[]) : [];
    for (const candidate of lifecycle ? [] : candidates.filter((item) => !item.selected).slice(0, 3)) {
      const from =
        typeof candidate.coverage_start_date === 'string'
          ? byDate.get(candidate.coverage_start_date)
          : undefined;
      const to =
        typeof candidate.coverage_end_date === 'string'
          ? byDate.get(candidate.coverage_end_date)
          : undefined;
      const candLine = asRecord(candidate.line);
      if (from === undefined || to === undefined || to < from || !candLine) continue;
      const altAt = (index: number) =>
        Number(candLine.slope) * (index - offset) + Number(candLine.intercept);
      boundaries.push({
        name: `备选压力线 ${String(candidate.rank ?? '')}`,
        color: '#94a0aa',
        width: 1,
        type: 'dotted',
        points: [
          { index: from, price: altAt(from) },
          { index: to, price: altAt(to) },
        ],
      });
    }
    const retiredList = Array.isArray(selection?.retired_segments)
      ? (selection!.retired_segments as AnyRecord[])
      : [];
    for (const retired of lifecycle ? [] : retiredList.slice(-3)) {
      const candidate = asRecord(retired.candidate);
      const tests = Array.isArray(candidate?.tests) ? (candidate!.tests as AnyRecord[]) : [];
      const candLine = asRecord(candidate?.line);
      if (!candLine || !tests.length) continue;
      const from =
        typeof tests[0].coverage_start_date === 'string'
          ? byDate.get(tests[0].coverage_start_date)
          : undefined;
      const to =
        typeof tests[0].coverage_end_date === 'string'
          ? byDate.get(tests[0].coverage_end_date)
          : undefined;
      if (from === undefined || to === undefined || to < from) continue;
      const oldAt = (index: number) =>
        Number(candLine.slope) * (index - offset) + Number(candLine.intercept);
      boundaries.push({
        name: `失效压力段 ${String(retired.breakout_date || '')}`,
        color: '#d27a73',
        width: 1,
        type: 'dotted',
        points: [
          { index: from, price: oldAt(from) },
          { index: to, price: oldAt(to) },
        ],
      });
    }
  }

  if (Number.isFinite(values.box_upper) && Number.isFinite(values.box_lower)) {
    boundaries.length = 0;
    for (const [key, name] of [
      ['box_upper', '箱体上沿'],
      ['box_lower', '箱体下沿'],
    ] as const) {
      boundaries.push({
        name,
        points: [
          { index: start, price: Number(values[key]) },
          { index: end, price: Number(values[key]) },
        ],
      });
    }
  } else if (
    (isFlagV2 && asRecord(flagGeom?.lower_rail) && pattern.neckline) ||
    (isTriangleTopV8 &&
      asRecord(triGeom?.lower_rail) &&
      (asRecord(triGeom?.upper_rail) || pattern.neckline))
  ) {
    const railEnd = pattern.state === 'forming' ? Math.max(end, bars.length - 1) : end;
    const buildRail = (
      railStart: number,
      name: string,
      line: LineEquation,
      color: string,
      type: 'solid' | 'dashed',
    ): BoundarySegment => ({
      name,
      color,
      width: 2,
      type,
      points: Array.from({ length: Math.max(1, railEnd - railStart + 1) }, (_, i) => ({
        index: railStart + i,
        price: Number(line.slope) * (railStart + i - offset) + Number(line.intercept),
      })),
    });
    boundaries.length = 0;
    if (isFlagV2 && flagGeom) {
      const hi0Idx =
        (typeof flagGeom.pole_hi0_date === 'string'
          ? byDate.get(flagGeom.pole_hi0_date)
          : undefined) ??
        anchors[1]?.index ??
        start;
      boundaries.push(buildRail(hi0Idx, '旗形上轨', pattern.neckline!, '#176b87', 'solid'));
      boundaries.push(
        buildRail(
          hi0Idx,
          '旗形下轨',
          flagGeom.lower_rail as unknown as LineEquation,
          '#5d4eaa',
          'dashed',
        ),
      );
      const dynamicExit = asRecord(flagBreakout?.dynamic_structure_exit);
      if (dynamicExit && typeof flagBreakout?.date === 'string') {
        const confirmedIndex = byDate.get(flagBreakout.date);
        const projectionEnd =
          pattern.state === 'confirmed' ? Math.min(bars.length - 1, end + pad) : railEnd;
        const upper = dynamicExit.upper_rail as LineEquation;
        let atr = Number(dynamicExit.confirmation_atr14);
        let previousClose = Number(dynamicExit.confirmation_close);
        const tickSize = Number(dynamicExit.tick_size);
        const confIndex = Number(dynamicExit.confirmation_index);
        const dynPoints: ChartPoint[] = [];
        if (confirmedIndex !== undefined) {
          for (let index = confirmedIndex + 1; index <= projectionEnd; index++) {
            const railIndex = confIndex + index - confirmedIndex;
            const price = upper.slope * railIndex + upper.intercept - Math.max(2 * tickSize, atr);
            dynPoints.push({ index, price });
            const bar = bars[index];
            atr = advanceAtr14(atr, bar, previousClose);
            previousClose = Number(bar.close);
          }
        }
        if (dynPoints.length) {
          boundaries.push(dynamicExitBoundary(dynPoints));
        }
      } else if (Number.isFinite(flagBreakout?.structure_exit_price)) {
        const attemptIdx =
          (typeof flagBreakout?.attempt_started_at === 'string'
            ? byDate.get(flagBreakout.attempt_started_at)
            : undefined) ?? hi0Idx;
        boundaries.push(
          buildRail(
            attemptIdx,
            '固定结构退出价',
            { slope: 0, intercept: Number(flagBreakout!.structure_exit_price) },
            '#b45309',
            'dashed',
          ),
        );
      }
    } else if (triGeom) {
      const triStart = Math.min(...anchors.map((a) => a.index));
      boundaries.push(
        buildRail(
          triStart,
          '三角形上轨',
          (triGeom.upper_rail as LineEquation | undefined) || pattern.neckline!,
          '#176b87',
          'solid',
        ),
      );
      boundaries.push(
        buildRail(
          triStart,
          '三角形下轨',
          triGeom.lower_rail as LineEquation,
          '#5d4eaa',
          'dashed',
        ),
      );
    }
  } else if (
    pattern.pattern_type.startsWith('triangle_') ||
    (pattern.pattern_type.endsWith('_flag') && anchors.length === 5)
  ) {
    const a = pattern.pattern_type.endsWith('_flag') ? anchors[2] : anchors[0];
    const b = anchors[anchors.length - 1];
    if (b.index > a.index) {
      const slope = (b.price - a.price) / (b.index - a.index);
      boundaries.push({
        name: '另一侧结构边界',
        points: Array.from({ length: end - start + 1 }, (_, i) => ({
          index: start + i,
          price: a.price + slope * (start + i - a.index),
        })),
      });
    }
  }

  if (mainStructure.support_lower !== undefined && mainStructure.support_upper !== undefined) {
    for (const [price, name] of [
      [mainStructure.support_lower, '主结构支撑下沿'],
      [mainStructure.support_upper, '主结构支撑上沿'],
    ] as const) {
      boundaries.push({
        name,
        points: [
          { index: start, price: Number(price) },
          { index: end, price: Number(price) },
        ],
      });
    }
  }

  if (Number.isFinite(Number(mainStructure.neckline)) && !pattern.neckline && !lifecycle) {
    boundaries.push({
      name: '冻结颈线',
      points: [
        { index: start, price: Number(mainStructure.neckline) },
        { index: end, price: Number(mainStructure.neckline) },
      ],
    });
  }

  if (pattern.pattern_type === 'pure_neckline_bottom' || pattern.pattern_type === 'triangle_bottom') {
    const breakout = asRecord(values.neckline_breakout);
    if (breakout) {
      const projectionEnd = pattern.state === 'confirmed' ? bars.length - 1 : end;
      const dynamicLine = buildMainBottomDynamicExit(
        bars,
        byDate,
        pattern,
        breakout,
        projectionEnd,
        offset,
        asRecord(mainStructure.neckline),
      );
      if (dynamicLine) boundaries.push(dynamicLine);
    }
  }

  return {
    anchors,
    markers,
    neckline,
    boundaries,
    lifecycle,
    start,
    end,
    first: Math.max(0, start - pad),
    last: Math.min(bars.length - 1, end + pad),
  };
}



function trueRangeAt(bar: ChartBar, previousClose: number): number {
  const high = Number(bar.high ?? bar.close);
  const low = Number(bar.low ?? bar.close);
  return Math.max(
    high - low,
    Math.abs(high - previousClose),
    Math.abs(low - previousClose),
  );
}

function advanceAtr14(atr: number, bar: ChartBar, previousClose: number): number {
  return atr + (trueRangeAt(bar, previousClose) - atr) / ATR14_PERIOD;
}

function dynamicExitBoundary(points: ChartPoint[]): BoundarySegment {
  return {
    name: DYNAMIC_STRUCTURE_EXIT_NAME,
    color: '#b45309',
    width: 2,
    type: 'dashed',
    points,
  };
}

function rollAtrToConfirmation(
  bars: ChartBar[],
  byDate: Map<string, number>,
  breakout: AnyRecord,
  confirmationIndex: number,
  offset: number,
  previousAtr: number,
): number | null {
  const attemptStartDate =
    typeof breakout.attempt_started_date === 'string'
      ? breakout.attempt_started_date
      : typeof breakout.attempt_started_at === 'string'
        ? breakout.attempt_started_at
        : undefined;
  const attemptStartLocal = Number(breakout.attempt_started_index ?? breakout.started_index);
  let start = attemptStartDate ? byDate.get(attemptStartDate) : undefined;
  if (start === undefined && Number.isFinite(attemptStartLocal)) {
    start = attemptStartLocal + offset;
  }
  if (start === undefined || start < 0 || start > confirmationIndex) {
    start = confirmationIndex;
  }
  const beforeBar = bars[start - 1];
  let previousClose = beforeBar
    ? Number(beforeBar.close)
    : Number(bars[start]?.close ?? bars[confirmationIndex].close);
  let atr = previousAtr;
  for (let index = start; index <= confirmationIndex; index++) {
    const bar = bars[index];
    if (!bar) return null;
    atr = advanceAtr14(atr, bar, previousClose);
    previousClose = Number(bar.close);
  }
  return atr;
}

function buildMainBottomDynamicExit(
  bars: ChartBar[],
  byDate: Map<string, number>,
  pattern: PatternLike,
  breakout: AnyRecord,
  projectionEnd: number,
  offset: number,
  fallbackLine: AnyRecord | undefined,
): BoundarySegment | null {
  const confirmationIndex =
    typeof breakout.date === 'string' ? byDate.get(breakout.date) : undefined;
  if (confirmationIndex === undefined || !bars[confirmationIndex]) return null;
  const isPureNeckline = pattern.pattern_type === 'pure_neckline_bottom';
  const dynamic = asRecord(breakout.dynamic_structure_exit);
  const line = (
    isPureNeckline ? asRecord(dynamic?.neckline) : undefined
  ) ?? pattern.neckline ?? fallbackLine;
  if (!line || !Number.isFinite(Number(line.slope)) || !Number.isFinite(Number(line.intercept))) {
    return null;
  }

  const confirmationBar = bars[confirmationIndex];
  const confirmationClose = Number(
    isPureNeckline
      ? dynamic?.confirmation_close ?? breakout.close ?? confirmationBar.close
      : breakout.close ?? confirmationBar.close,
  );
  if (!Number.isFinite(confirmationClose)) return null;

  let atr: number | null;
  let atrMultiple: number;
  let floor: number | null = null;
  let confirmationLocalIndex: number;
  if (isPureNeckline) {
    const storedAtr = Number(dynamic?.confirmation_atr14);
    if (Number.isFinite(storedAtr) && storedAtr > 0) {
      atr = storedAtr;
    } else {
      const previousAtr = Number(breakout.atr14_previous);
      atr = Number.isFinite(previousAtr) && previousAtr > 0
        ? rollAtrToConfirmation(
            bars,
            byDate,
            breakout,
            confirmationIndex,
            offset,
            previousAtr,
          )
        : null;
    }
    atrMultiple = Number(dynamic?.atr_multiple ?? PURE_NECKLINE_DYNAMIC_EXIT_ATR_MULTIPLE);
    const floorValue = Number(dynamic?.structure_exit_floor);
    const floorFraction = Number(
      dynamic?.floor_fraction ?? CONFIRMED_STRUCTURE_EXIT_FLOOR_FRACTION,
    );
    floor = Number.isFinite(floorValue)
      ? floorValue
      : confirmationClose * (Number.isFinite(floorFraction) ? floorFraction : 0.85);
    confirmationLocalIndex = Number(dynamic?.confirmation_index ?? breakout.index);
  } else {
    const previousAtr = Number(breakout.atr14_previous);
    atr = Number.isFinite(previousAtr) && previousAtr > 0
      ? rollAtrToConfirmation(
          bars,
          byDate,
          breakout,
          confirmationIndex,
          offset,
          previousAtr,
        )
      : null;
    atrMultiple = TRIANGLE_BOTTOM_INVALIDATION_ATR_MULTIPLE;
    confirmationLocalIndex = Number(breakout.index);
  }
  if (atr === null || !Number.isFinite(atr)) return null;
  if (!Number.isFinite(confirmationLocalIndex)) {
    confirmationLocalIndex = confirmationIndex - offset;
  }

  const firstIndex = confirmationIndex + 1;
  if (firstIndex > projectionEnd) return null;
  const points: ChartPoint[] = [];
  let previousClose = confirmationClose;
  for (let index = firstIndex; index <= projectionEnd; index++) {
    const localIndex = confirmationLocalIndex + (index - confirmationIndex);
    const dynamicPrice =
      Number(line.slope) * localIndex + Number(line.intercept) - atrMultiple * atr;
    points.push({
      index,
      price: floor !== null ? Math.max(dynamicPrice, floor) : dynamicPrice,
    });
    const bar = bars[index];
    if (!bar) break;
    atr = advanceAtr14(atr, bar, previousClose);
    previousClose = Number(bar.close);
  }
  return points.length ? dynamicExitBoundary(points) : null;
}

function denseBoundaryPoints(points: ChartPoint[]): ChartPoint[] {
  if (points.length !== 2) return points;
  const [first, second] = points;
  if (!Number.isFinite(first.index) || !Number.isFinite(second.index)
      || !Number.isFinite(first.price) || !Number.isFinite(second.price)
      || first.index === second.index) {
    return points;
  }
  const left = first.index < second.index ? first : second;
  const right = first.index < second.index ? second : first;
  const span = right.index - left.index;
  return Array.from({ length: span + 1 }, (_, offset) => ({
    index: left.index + offset,
    price: left.price + ((right.price - left.price) * offset) / span,
  }));
}

export function visibleBoundaryPoints(
  points: ChartPoint[],
  first: number,
  last: number,
): ChartPoint[] {
  if (!points.length) return [];
  const a = points[0];
  const b = points[points.length - 1];
  const from = Math.max(first, a.index);
  const to = Math.min(last, b.index);
  if (to < from) return [];
  if (a.index === b.index) return [a];
  if (points.length === b.index - a.index + 1) {
    return points.slice(from - a.index, to - a.index + 1);
  }
  const at = (index: number) => ({
    index,
    price: a.price + ((b.price - a.price) * (index - a.index)) / (b.index - a.index),
  });
  const sampled: ChartPoint[] = [];
  for (let index = from; index <= to; ++index) sampled.push(at(index));
  return sampled;
}

export function formatChartPatternSummary(
  selectedPattern: PatternLike | null,
  lifecycleOverride?: JointLifecycleValue | null,
): string {
  if (!selectedPattern) return '当前图示：仅显示行情';
  const pattern = lifecycleOverride
    ? {
        ...selectedPattern,
        evidence: [
          ...(selectedPattern.evidence ?? []).filter((item) => item.code !== 'joint_lifecycle'),
          { code: 'joint_lifecycle', value: lifecycleOverride },
        ],
      }
    : selectedPattern;
  return [`当前图示：${stateLabel(pattern)}`, formatPatternStatusLine(pattern, ' ｜ ')]
    .filter(Boolean)
    .join(' ｜ ');
}

export interface DetailChartBuildParams {
  data: PatternChartInput;
  visibleCount: number;
  chartCenter: number | null;
  selectedPattern: PatternLike | null;
  geometryOverride?: PatternGeometryResult;
}

export function buildDetailChartOption({
  data,
  visibleCount,
  chartCenter,
  selectedPattern,
  geometryOverride,
}: DetailChartBuildParams): {
  option: EChartsOption;
  allBars: ChartBar[];
  first: number;
  last: number;
  patternSummary: string;
} {
  const allBars = data._bars ?? [];
  const viewport = viewportForWindow(allBars.length, visibleCount, chartCenter);
  const first = viewport.start;
  const last = viewport.end;
  const zoomRange = viewportToDataZoom(viewport, allBars.length);
  const dates = allBars.map((item) => item.date);
  const levels: Array<{ name: string; yAxis: number; label: unknown; lineStyle: unknown }> = [];

  const series: NonNullable<EChartsOption['series']> = [
    {
      type: 'candlestick',
      name: 'K线',
      xAxisIndex: 0,
      yAxisIndex: 0,
      data: allBars.map((item) => [
        item.open ?? item.close,
        item.close,
        item.low ?? item.close,
        item.high ?? item.close,
      ]),
    },
  ];

  let geometry: PatternGeometryResult | undefined;
  if (selectedPattern) {
    geometry = geometryOverride ?? patternGeometry(data, selectedPattern);
    const anchorData = geometry.anchors.map((p, index) => ({
      value: [p.index, p.price],
      name: `${p.name} · ${allBars[p.index]?.date ?? ''} · ${formatNumber(p.price)}`,
      label: { position: (index % 2 ? 'top' : 'bottom') as 'top' | 'bottom' },
    }));

    series.push({
      type: 'line',
      name: '形态结构',
      data: anchorData,
      showSymbol: false,
      lineStyle: { width: 2, color: '#b47518' },
      z: 5,
    });
    series.push({
      type: 'scatter',
      name: '结构点',
      data: anchorData,
      symbolSize: 8,
      itemStyle: { color: '#b47518' },
      label: {
        show: true,
        formatter: (p) => (p as { name?: string }).name ?? '',
        color: '#7d4f05',
        backgroundColor: 'rgba(255,255,255,.92)',
        padding: 3,
      },
      labelLayout: { hideOverlap: true },
      z: 7,
    });

    for (const boundary of geometry.boundaries) {
      if (/^(备选压力线|失效压力段|主结构支撑)/.test(boundary.name)) continue;
      if (!boundary.points.length) continue;
      const label =
        boundary.name === '已验证压力区间'
          ? '颈线 · 压力区间'
          : /^(冻结颈线延伸|颈线延伸)/.test(boundary.name)
            ? '颈线 · 冻结后延伸'
            : boundary.name;
      series.push({
        type: 'line',
        name: label,
        data: denseBoundaryPoints(boundary.points).map((p) => [p.index, p.price]),
        showSymbol: false,
        lineStyle: {
          type: boundary.type || 'solid',
          color: boundary.color || '#176b87',
          width: boundary.width || 2,
        },
        endLabel: { show: true, formatter: label, fontSize: 10 },
      });
    }

    const markers = geometry.markers.filter(
      (p) => !/^(颈线测试|更早压力|弱穿越|过早突破)/.test(p.name),
    );
    if (markers.length) {
      series.push({
        type: 'scatter',
        name: '形态事件',
        data: markers.map((p, index) => ({
          value: [p.index, p.price],
          name: p.name.includes(allBars[p.index]?.date ?? '')
            ? p.name
            : `${p.name} · ${allBars[p.index]?.date ?? ''}`,
          label: { position: (index % 2 ? 'bottom' : 'top') as 'top' | 'bottom' },
        })),
        symbol: 'diamond',
        symbolSize: 11,
        itemStyle: { color: '#a53d62' },
        label: {
          show: true,
          formatter: (p) => ((p as { name?: string }).name ?? '').split(' · 记录')[0],
        },
        labelLayout: { hideOverlap: true },
        z: 6,
      });
    }

    const flagBreakout = asRecord(
      selectedPattern.evidence?.find((item) => item.code === 'flag_breakout')?.value,
    );
    const dynamicExit = flagBreakout?.dynamic_structure_exit;
    const mainStructure = asRecord(
      selectedPattern.evidence?.find((item) => item.code === 'main_structure')?.value,
    );
    const supportLower = Number(mainStructure?.support_lower);
    const isBottomReferenceLine =
      ['pure_neckline_bottom', 'triangle_bottom'].includes(selectedPattern.pattern_type) &&
      selectedPattern.state === 'confirmed' &&
      Number.isFinite(supportLower) &&
      Math.abs(Number(selectedPattern.invalidation) - supportLower) < 1e-9;
    if (!dynamicExit && Number.isFinite(selectedPattern.invalidation) && selectedPattern.invalidation != null) {
      levels.push({
        name: isBottomReferenceLine ? '结构底部参考' : '结构失效参考',
        yAxis: Number(selectedPattern.invalidation),
        label: { formatter: '{b} {c}', fontSize: 10 },
        lineStyle: { color: '#c04d48', type: 'dashed' },
      });
    }
  }

  if (levels.length && Array.isArray(series) && series[0]) {
    (series[0] as { markLine?: unknown }).markLine = {
      symbol: ['none', 'none'],
      data: levels,
    };
  }

  series.push({
    type: 'bar',
    name: '成交量',
    xAxisIndex: 1,
    yAxisIndex: 1,
    data: allBars.map((item) => item.volume ?? 0),
    itemStyle: { color: '#91a8b8' },
  });

  const option: EChartsOption = {
    animation: false,
    title: {
      text: `${data.code ?? ''} · ${data.timeframe === '1w' ? '周线' : '日线'}`,
      left: 8,
      textStyle: { fontSize: 14 },
    },
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'cross', crossStyle: { color: '#697781' } },
    },
    axisPointer: {
      link: [{ xAxisIndex: 'all' }],
      label: { backgroundColor: '#43515a' },
    },
    legend: {
      type: 'scroll',
      top: 27,
      left: 8,
      right: 8,
      itemWidth: 12,
      itemHeight: 8,
      textStyle: { fontSize: 11 },
    },
    grid: [
      { left: 120, right: 130, top: 66, height: '55%' },
      { left: 120, right: 130, top: '74%', height: '14%' },
    ],
    xAxis: [
      { type: 'category', data: dates, gridIndex: 0, boundaryGap: true, axisLabel: { show: false } },
      {
        type: 'category',
        data: dates,
        gridIndex: 1,
        boundaryGap: true,
        axisLabel: { hideOverlap: true, fontSize: 10 },
      },
    ],
    yAxis: [
      { scale: true, gridIndex: 0, splitLine: { lineStyle: { color: '#e8edf0' } } },
      { scale: true, gridIndex: 1, splitNumber: 2, splitLine: { show: false } },
    ],
    dataZoom: [
      {
        type: 'inside',
        xAxisIndex: [0, 1],
        start: zoomRange.start,
        end: zoomRange.end,
        zoomOnMouseWheel: false,
        moveOnMouseMove: true,
        moveOnMouseWheel: false,
        preventDefaultMouseMove: true,
      },
      {
        type: 'slider',
        xAxisIndex: [0, 1],
        start: zoomRange.start,
        end: zoomRange.end,
        bottom: 2,
        height: 17,
        show: true,
        brushSelect: false,
        showDataShadow: false,
        borderColor: '#d7dfe5',
        fillerColor: 'rgba(23,107,135,.16)',
        handleStyle: { color: '#176b87' },
      },
    ],
    series,
  };

  return {
    option,
    allBars,
    first,
    last,
    patternSummary: formatChartPatternSummary(selectedPattern, geometry?.lifecycle),
  };
}
