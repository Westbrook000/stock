import { describe, expect, it } from 'vitest';
import {
  buildDetailChartOption,
  formatChartPatternSummary,
  patternGeometry,
  visibleBoundaryPoints,
  type ChartBar,
  type PatternLike,
} from '../patternChart';

function makeUtcBars(length: number, startYear = 2025, defaultClose = 10): ChartBar[] {
  return Array.from({ length }, (_, i) => ({
    date: new Date(Date.UTC(startYear, 0, 1 + i)).toISOString().slice(0, 10),
    close: defaultClose,
  }));
}

describe('patternChart geometry', () => {
  it('maps historical pattern geometry, dates, terminal states, viewport, and immutability', () => {
    const bars = makeUtcBars(300, 2025, 10);
    const shape: PatternLike = {
      pattern_type: 'm_top',
      state: 'target_reached',
      key_points: {
        pivot_1_index: 4,
        pivot_1: 8,
        pivot_2_index: 20,
        pivot_2: 12,
        pivot_3_index: 34,
        pivot_3: 9,
      },
      neckline: { slope: 0.01, intercept: 12 },
      confirmation_date: bars[60].date,
      targets: [16],
      evidence: [{ code: 'target_reached', value: { index: 70, price: 16, date: bars[90].date } }],
    };
    const before = JSON.stringify(shape);
    const g = patternGeometry({ _bars: bars, _chart_offset: 20 }, shape);
    expect(g.anchors.map((p) => p.index)).toEqual([24, 40, 54]);
    expect(g.anchors.map((p) => p.name)).toEqual(['左顶', '颈线拐点', '右顶']);
    expect(g.end).toBe(90);
    expect(g.first).toBeLessThan(24);
    expect(g.last).toBeGreaterThan(90);
    expect(g.last).toBeLessThan(180);
    expect(g.markers.find((p) => p.name === '目标已达')?.price).toBe(16);
    expect(g.markers.find((p) => p.name === '价格确认')?.index).toBe(60);
    expect(g.neckline[0].price).toBe(12.04);
    expect(JSON.stringify(shape)).toBe(before);

    for (const [code, state] of [
      ['structure_invalidation', 'invalidated'],
      ['followthrough_confirmed', 'followthrough_confirmed'],
    ] as const) {
      const p: PatternLike = {
        ...shape,
        state,
        evidence: [{ code, value: { index: 70, date: bars[90].date, level: 7 } }],
      };
      expect(patternGeometry({ _bars: bars, _chart_offset: 20 }, p).markers.at(-1)?.price).toBe(7);
    }

    expect(() => patternGeometry({ _bars: bars, _chart_offset: 400 }, shape)).toThrow(/缺少/);

    const tri: PatternLike = { ...shape, pattern_type: 'triangle_bottom' };
    expect(patternGeometry({ _bars: bars, _chart_offset: 20 }, tri).boundaries.length).toBe(2);

    const box: PatternLike = {
      ...shape,
      pattern_type: 'spring',
      evidence: [
        ...(shape.evidence ?? []),
        { code: 'box_upper', value: 14 },
        { code: 'box_lower', value: 8 },
      ],
    };
    expect(patternGeometry({ _bars: bars, _chart_offset: 20 }, box).boundaries.length).toBe(2);

    const broken: PatternLike = {
      ...shape,
      state: 'invalidated',
      evidence: [{ code: 'data_discontinuity', value: { index: 70, date: bars[90].date, level: 9 } }],
    };
    expect(patternGeometry({ _bars: bars, _chart_offset: 20 }, broken).markers.at(-1)?.name).toBe(
      '行情分段结束',
    );
  });

  it('maps main-bottom actual dates, grouped neckline tests, frozen breakout, and alternatives', () => {
    const bars = makeUtcBars(300, 2025, 10);
    const main: PatternLike = {
      pattern_type: 'pure_neckline_bottom',
      state: 'confirmed',
      chart_offset: 100,
      key_points: {
        pivot_1_index: 2,
        pivot_1: 8,
        pivot_2_index: 20,
        pivot_2: 12,
        pivot_3_index: 38,
        pivot_3: 9,
      },
      evidence: [
        {
          code: 'main_structure',
          value: { role: 'main', family: 'pure_neckline_bottom', support_lower: 8, support_upper: 9, neckline: 12 },
        },
        {
          code: 'neckline_tests',
          value: [
            { group_id: 'touch-1', pivot_date: bars[125].date, known_date: bars[130].date, level: 12, valid: true },
            { group_id: 'touch-2', pivot_date: bars[132].date, known_date: bars[137].date, level: 12.1, valid: true },
          ],
        },
        {
          code: 'neckline_breakout',
          value: { date: bars[150].date, close: 12.5, frozen_neckline: 12, required_close: 12.2 },
        },
      ],
    };
    const mg = patternGeometry({ _bars: bars, _chart_offset: 20 }, main);
    expect(mg.anchors.map((p) => p.index)).toEqual([102, 120, 138]);
    expect(mg.markers.filter((p) => p.name.includes('颈线测试')).map((p) => p.index)).toEqual([125, 132]);
    expect(mg.markers.filter((p) => p.name.includes('颈线测试')).length).toBe(2);
    expect(mg.markers.find((p) => p.name.includes('确认'))?.index).toBe(150);
    expect(mg.markers.find((p) => p.name.includes('确认'))?.price).toBe(12.5);

    const segmented: PatternLike = {
      ...main,
      chart_offset: 100,
      confirmation_date: bars[150].date,
      evidence: [
        ...(main.evidence ?? []),
        {
          code: 'neckline_selection',
          value: {
            selected_candidate_id: 'selected',
            selected_line: { slope: 0, intercept: 12 },
            effective_start_date: bars[125].date,
            freeze_date: bars[137].date,
            line_frozen_at: bars[131].date,
            coverage: { end_date: bars[131].date },
            candidates: [
              {
                rank: 1,
                selected: true,
                line: { slope: 0, intercept: 12 },
                coverage_start_date: bars[125].date,
                coverage_end_date: bars[131].date,
              },
              {
                rank: 2,
                selected: false,
                line: { slope: 0, intercept: 13 },
                coverage_start_date: bars[140].date,
                coverage_end_date: bars[145].date,
              },
            ],
            retired_segments: [],
          },
        },
      ],
    };
    const sg = patternGeometry({ _bars: bars, _chart_offset: 20 }, segmented);
    expect(
      sg.boundaries.some(
        (item) => item.name === '已验证压力区间' && item.points[0].index === 125 && item.points[1].index === 131,
      ),
    ).toBe(true);
    expect(
      sg.boundaries.some(
        (item) => item.name === '冻结颈线延伸' && item.points[0].index === 131 && item.points[1].index === 299,
      ),
    ).toBe(true);
    expect(sg.boundaries.some((item) => item.name === '备选压力线 2')).toBe(true);

    const mainW: PatternLike = {
      ...main,
      chart_offset: 100,
      key_points: {
        pivot_1_index: 2,
        pivot_1_date: bars[102].date,
        pivot_1: 8,
        pivot_2_index: 38,
        pivot_2_date: bars[138].date,
        pivot_2: 9,
      },
      evidence: [{ code: 'main_structure', value: { role: 'main', support_lower: 8, support_upper: 9 } }],
    };
    expect(patternGeometry({ _bars: bars, _chart_offset: 20 }, mainW).anchors.map((p) => p.name)).toEqual([
      '结构点1',
      '结构点2',
    ]);

    // Joint lifecycle overrides legacy geometry and filters out other instances
    const joint: PatternLike = {
      ...segmented,
      state: 'invalidated',
      evidence: [
        ...(segmented.evidence ?? []),
        {
          code: 'joint_lifecycle',
          value: {
            instance_id: 'instance-a',
            line_known_at: bars[131].date,
            boundary_version_id: 'boundary-a',
            instance_discovered_at: bars[145].date,
            paired_at: bars[145].date,
            paired_at_status: 'observed',
            boundary: { slope: 0, intercept: 11 },
            state_at: 'invalidated',
            events: [
              {
                instance_id: 'instance-a',
                boundary_version_id: 'boundary-a',
                kind: 'paired',
                occurred_at: bars[145].date,
                recorded_at: bars[145].date,
              },
              {
                instance_id: 'instance-a',
                boundary_version_id: 'boundary-a',
                kind: 'confirmed',
                occurred_at: bars[150].date,
                recorded_at: bars[150].date,
              },
              {
                instance_id: 'instance-a',
                boundary_version_id: 'boundary-a',
                kind: 'invalidated',
                occurred_at: bars[160].date,
                recorded_at: bars[160].date,
              },
              {
                instance_id: 'other-instance',
                kind: 'confirmed',
                occurred_at: bars[170].date,
                recorded_at: bars[170].date,
              },
            ],
          },
        },
      ],
    };
    const jg = patternGeometry({ _bars: bars, _chart_offset: 20 }, joint);
    expect(jg.boundaries.find((item) => item.name === '已验证压力区间')?.points[0].price).toBe(11);
    expect(jg.boundaries.find((item) => item.name === '颈线延伸（边界已知 2025-05-12）')?.points[0].index).toBe(131);
    expect(jg.markers.some((item) => item.index === 170)).toBe(false);
    expect(jg.markers.some((item) => item.name.includes('边界已知 2025-05-12'))).toBe(true);
    expect(jg.markers.some((item) => item.name.includes('实例配对 2025-05-26'))).toBe(true);
    expect(jg.markers.some((item) => item.name.includes('形态确认 · 发生 2025-05-31 · 记录 2025-05-31'))).toBe(true);
    expect(jg.markers.some((item) => item.name.includes('结构失效 · 发生 2025-06-10 · 记录 2025-06-10'))).toBe(true);
    expect(jg.markers.some((item) => item.name.includes('备选压力线'))).toBe(false);

    const jointTriangle = patternGeometry(
      { _bars: bars, _chart_offset: 20 },
      { ...joint, pattern_type: 'triangle_bottom' },
    );
    expect(jointTriangle.boundaries.some((item) => item.name === '另一侧结构边界')).toBe(true);

    const lifeWithoutBoundary: PatternLike = {
      ...segmented,
      evidence: [
        ...(segmented.evidence ?? []),
        {
          code: 'joint_lifecycle',
          value: {
            instance_id: 'instance-no-boundary',
            line_known_at: bars[95].date,
            invalidated_at: bars[160].date,
            events: [],
          },
        },
      ],
    };
    const noBoundaryGeometry = patternGeometry({ _bars: bars, _chart_offset: 20 }, lifeWithoutBoundary);
    expect(noBoundaryGeometry.boundaries.some((item) => item.name === '已验证压力区间')).toBe(false);
    expect(noBoundaryGeometry.boundaries.some((item) => item.name === '冻结颈线')).toBe(false);
    expect(noBoundaryGeometry.start).toBe(95);
    expect(noBoundaryGeometry.first).toBeLessThan(95);
    expect(noBoundaryGeometry.markers.some((item) => item.name.includes('结构失效 · 发生 2025-06-10'))).toBe(true);

    const legacyJoint: PatternLike = {
      ...segmented,
      evidence: (segmented.evidence ?? []).filter((item) => item.code !== 'joint_lifecycle'),
    };
    expect(
      patternGeometry({ _bars: bars, _chart_offset: 20 }, legacyJoint).boundaries.some(
        (item) => item.name === '备选压力线 2',
      ),
    ).toBe(true);

    const expiredConflict: PatternLike = {
      ...segmented,
      state: 'expired',
      confirmation_date: bars[250].date,
      evidence: [
        ...(segmented.evidence ?? []),
        {
          code: 'neckline_breakout',
          value: { date: bars[250].date, close: 14, frozen_neckline: 12, required_close: 12.2 },
        },
        { code: 'weak_crossings', value: [{ date: bars[251].date, close: 14.1 }] },
        {
          code: 'joint_lifecycle',
          value: {
            instance_id: 'instance-expired',
            boundary_version_id: 'boundary-a',
            line_known_at: bars[131].date,
            paired_at: bars[145].date,
            instance_discovered_at: bars[145].date,
            boundary: { slope: 0, intercept: 12 },
            events: [
              {
                instance_id: 'instance-expired',
                boundary_version_id: 'boundary-a',
                kind: 'weak_crossing',
                occurred_at: bars[180].date,
                recorded_at: bars[181].date,
                close: 12.1,
              },
              {
                instance_id: 'instance-expired',
                boundary_version_id: 'boundary-a',
                kind: 'rejected_too_early',
                occurred_at: bars[190].date,
                recorded_at: bars[195].date,
              },
              {
                instance_id: 'instance-expired',
                boundary_version_id: 'boundary-a',
                kind: 'expired',
                occurred_at: bars[200].date,
                recorded_at: bars[201].date,
              },
              {
                instance_id: 'instance-expired',
                boundary_version_id: 'other-boundary',
                kind: 'confirmed',
                occurred_at: bars[205].date,
                recorded_at: bars[205].date,
              },
              {
                instance_id: 'different-instance',
                boundary_version_id: 'boundary-a',
                kind: 'confirmed',
                occurred_at: bars[210].date,
                recorded_at: bars[210].date,
              },
            ],
          },
        },
      ],
    };
    const expiredGeometry = patternGeometry({ _bars: bars, _chart_offset: 20 }, expiredConflict);
    expect(
      expiredGeometry.markers.some((item) => item.name === '价格确认' || item.name === '颈线收盘确认'),
    ).toBe(false);
    expect(expiredGeometry.markers.some((item) => item.name.includes('弱穿越') && item.index === 251)).toBe(false);
    expect(expiredGeometry.markers.some((item) => item.name.includes('弱穿越') && item.index === 180)).toBe(true);
    expect(
      expiredGeometry.markers.some((item) =>
        item.name.includes('过早突破拒绝 · 发生 2025-07-10 · 记录 2025-07-15'),
      ),
    ).toBe(true);
    expect(
      expiredGeometry.markers.some((item) => item.name.includes('形态过期 · 发生 2025-07-20 · 记录 2025-07-21')),
    ).toBe(true);
    expect(expiredGeometry.markers.some((item) => item.index === 205 || item.index === 210)).toBe(false);
    expect(expiredGeometry.end).toBe(200);
    expect(expiredGeometry.last).toBeGreaterThan(expiredGeometry.end);
    expect(expiredGeometry.last).toBeLessThan(250);
    expect(
      expiredGeometry.boundaries.some(
        (item) => item.name.startsWith('备选压力线') || item.name.startsWith('失效压力段'),
      ),
    ).toBe(false);

    const rejectedOnly = structuredClone(expiredConflict);
    const rejectedLifecycle = rejectedOnly.evidence!.find((item) => item.code === 'joint_lifecycle')!.value as {
      events: Array<{ kind: string }>;
    };
    rejectedLifecycle.events = rejectedLifecycle.events.filter((event) => event.kind !== 'expired');
    const rejectedGeometry = patternGeometry({ _bars: bars, _chart_offset: 20 }, rejectedOnly);
    expect(rejectedGeometry.boundaries.at(-1)?.points.at(-1)?.index).toBe(190);
  });

  it('recovers coordinate origin for historical 600715 triangle regardless of slice offset', () => {
    const fullHistory = makeUtcBars(7037, 2000, 2.5);
    const triangleLine = { slope: -0.0002836879432624116, intercept: 4.252482269503547 };
    const kp: Record<string, unknown> = {};
    [
      [3664, 1.86],
      [3710, 3.2],
      [3805, 1.92],
      [3992, 3.12],
      [4095, 2.17],
    ].forEach(([index, price], i) => {
      kp[`pivot_${i + 1}_index`] = index;
      kp[`pivot_${i + 1}_date`] = fullHistory[index].date;
      kp[`pivot_${i + 1}`] = price;
    });
    const historical: PatternLike = {
      pattern_type: 'triangle_bottom',
      chart_offset: 5828,
      key_points: kp,
      evidence: [
        { code: 'main_structure', value: { role: 'main' } },
        {
          code: 'neckline_selection',
          value: {
            effective_start_date: fullHistory[3710].date,
            coverage: { end_date: fullHistory[3996].date },
          },
        },
        {
          code: 'joint_lifecycle',
          value: { boundary: triangleLine, line_known_at: fullHistory[3996].date, events: [] },
        },
      ],
    };
    for (const first of [0, 3500]) {
      const result = patternGeometry({ _bars: fullHistory.slice(first) }, historical);
      const pressure = result.boundaries.find((x) => x.name === '已验证压力区间')!.points;
      const extension = result.boundaries.find((x) => x.name.startsWith('颈线延伸'))!.points;
      expect(pressure[0].index).toBe(3710 - first);
      expect(Math.abs(pressure[0].price - 3.2)).toBeLessThan(1e-9);
      expect(Math.abs(pressure[1].price - (3.12 + 4 * triangleLine.slope))).toBeLessThan(1e-9);
      expect(pressure[1]).toEqual(extension[0]);
    }
  });

  it('renders Support Spring horizontal support floor, touch anchors, and breakdown/reclaim markers (1d & 1w)', () => {
    const springBars: ChartBar[] = Array.from({ length: 60 }, (_, i) => ({
      date: new Date(Date.UTC(2025, 0, 1 + i)).toISOString().slice(0, 10),
      open: 10.3,
      high: 10.6,
      low: 10.0,
      close: 10.4,
    }));
    const springConfirmed: PatternLike = {
      pattern_type: 'support_spring',
      timeframe: '1d',
      state: 'confirmed',
      confirmation_date: springBars[42].date,
      key_points: {
        pivot_1_index: 10,
        pivot_1_date: springBars[10].date,
        pivot_1: 10.0,
        pivot_2_index: 28,
        pivot_2_date: springBars[28].date,
        pivot_2: 10.02,
      },
      neckline: { slope: 0, intercept: 10.01 },
      evidence: [
        { code: 'support_floor', value: { floor: 10.01, touch_count: 2 } },
        {
          code: 'spring_reclaim',
          value: {
            breakdown_start_date: springBars[38].date,
            breakdown_min_low: 9.55,
            breakdown_min_low_date: springBars[40].date,
            reclaim_date: springBars[42].date,
            reclaim_close: 10.2,
          },
        },
      ],
    };
    const geom = patternGeometry({ _bars: springBars }, springConfirmed);
    expect(geom.anchors.map((a) => a.name)).toEqual(['支撑触点1', '支撑触点2']);
    const floorLine = geom.boundaries.find((b) => b.name === '水平支撑底');
    expect(floorLine).toBeTruthy();
    expect(floorLine?.points[0].price).toBe(10.01);
    expect(geom.markers.map((m) => m.name)).toEqual(['跌破起始', '破底最低', '收盘收回']);

    const springFormingWeekly: PatternLike = {
      pattern_type: 'support_spring',
      timeframe: '1w',
      state: 'forming',
      key_points: {
        pivot_1_index: 10,
        pivot_1_date: springBars[10].date,
        pivot_1: 10.0,
        pivot_2_index: 28,
        pivot_2_date: springBars[28].date,
        pivot_2: 10.02,
      },
      neckline: { slope: 0, intercept: 10.01 },
      evidence: [
        { code: 'support_floor', value: { floor: 10.01, touch_count: 2 } },
        {
          code: 'spring_breakdown',
          value: {
            breakdown_start_date: springBars[38].date,
            breakdown_min_low: 9.55,
            breakdown_min_low_date: springBars[40].date,
          },
        },
      ],
    };
    const geomW = patternGeometry({ _bars: springBars }, springFormingWeekly);
    const floorW = geomW.boundaries.find((b) => b.name === '水平支撑底');
    expect(floorW?.points.at(-1)?.index).toBe(springBars.length - 1);
    expect(geomW.markers.map((m) => m.name)).toEqual(['跌破起始', '破底最低']);

    const springConfirmedLifecycle: PatternLike = {
      ...springConfirmed,
      evidence: [
        ...(springConfirmed.evidence ?? []),
        {
          code: 'joint_lifecycle',
          value: {
            state_at: 'confirmed',
            canonical_confirmation_date: springBars[42].date,
            boundary: { slope: 0, intercept: 10.01 },
            events: [],
          },
        },
      ],
    };
    const geomLc = patternGeometry({ _bars: springBars }, springConfirmedLifecycle);
    expect(geomLc.anchors.map((a) => a.name)).toEqual(['支撑触点1', '支撑触点2']);
    expect(geomLc.boundaries.some((b) => b.name === '水平支撑底')).toBe(true);
    expect(geomLc.boundaries.some((b) => b.name === '已验证压力区间' || b.name === '冻结颈线延伸')).toBe(false);
    expect(geomLc.markers.map((m) => m.name)).toEqual(['跌破起始', '破底最低', '收盘收回']);
    expect(geomLc.last).toBeGreaterThanOrEqual(42);
  });

  it('renders Bull Flag V2 anchors, fitted upper+lower channel rails, dynamic exit, and prior-high-cleared markers', () => {
    const v2Bars: ChartBar[] = Array.from({ length: 60 }, (_, i) => ({
      date: new Date(Date.UTC(2025, 0, 1 + i)).toISOString().slice(0, 10),
      open: 10,
      high: 10.5,
      low: 9.8,
      close: 10.2,
    }));
    const flagV2: PatternLike = {
      pattern_type: 'bull_flag',
      timeframe: '1d',
      state: 'confirmed',
      confirmation_date: v2Bars[36].date,
      key_points: {
        pivot_1_index: 15,
        pivot_1_date: v2Bars[15].date,
        pivot_1: 10.0,
        pivot_1_kind: 'low',
        pivot_2_index: 27,
        pivot_2_date: v2Bars[27].date,
        pivot_2: 12.0,
        pivot_2_kind: 'high',
        pivot_3_index: 35,
        pivot_3_date: v2Bars[35].date,
        pivot_3: 11.2,
        pivot_3_kind: 'low',
        pivot_scale: 'flag_v2',
      },
      neckline: { slope: -0.05, intercept: 13.2 },
      evidence: [
        {
          code: 'flag_geometry',
          value: {
            version: 'v2',
            pole_lo0_index: 15,
            pole_lo0_date: v2Bars[15].date,
            pole_hi0_index: 27,
            pole_hi0_date: v2Bars[27].date,
            lower_rail: { slope: -0.05, intercept: 12.9 },
            known_at: v2Bars[35].date,
          },
        },
        {
          code: 'flag_breakout',
          value: {
            date: v2Bars[36].date,
            close: 11.9,
            prior_high: 12.0,
            measured_target_locked: false,
            flag_breakout_stage: 'prior_high_cleared',
            target_unlocked_date: v2Bars[39].date,
          },
        },
      ],
    };
    const fg = patternGeometry({ _bars: v2Bars }, flagV2);
    expect(fg.anchors.map((a) => a.name)).toEqual(['推动起点', '前高', '整理低点']);
    expect(fg.boundaries.some((b) => b.name === '旗形上轨')).toBe(true);
    expect(fg.boundaries.some((b) => b.name === '旗形下轨')).toBe(true);
    expect(fg.boundaries.find((b) => b.name === '旗形上轨')?.points[0].index).toBe(27);
    expect(fg.markers.some((m) => m.name === '站上前高 · 目标解锁' && m.index === 39)).toBe(true);

    const breakout = flagV2.evidence!.find((item) => item.code === 'flag_breakout')!.value as Record<
      string,
      unknown
    >;
    breakout.structure_exit_price = 11.2;
    breakout.dynamic_structure_exit = {
      upper_rail: flagV2.neckline,
      confirmation_index: 36,
      confirmation_atr14: 0.42,
      confirmation_close: 10.2,
      tick_size: 0.01,
    };
    const triggerDate = v2Bars[39].date;
    flagV2.state = 'invalidated';
    flagV2.evidence!.push({
      code: 'flag_lifecycle',
      value: {
        events: [
          {
            date: triggerDate,
            kind: 'invalidated',
            reason: 'close_below_dynamic_structure_exit',
            threshold: 10.79142857142857,
          },
        ],
      },
    });
    const dynamicChart = patternGeometry({ _bars: v2Bars }, flagV2);
    expect(dynamicChart.boundaries.some((b) => b.name === '固定结构退出价')).toBe(false);
    const dynamic = dynamicChart.boundaries.find((b) => b.name === '动态结构退出价')!;
    const points = visibleBoundaryPoints(dynamic.points, 37, 39);
    expect(points[0].index).toBe(37);
    expect(Math.abs(points[0].price - 10.93)).toBeLessThan(1e-10);
    expect(Math.abs(points[1].price - 10.86)).toBeLessThan(1e-10);
    expect(Math.abs(points[2].price - 10.79142857142857)).toBeLessThan(1e-10);
    expect(dynamicChart.markers.some((m) => m.name === '动态结构退出 · 收盘触发' && m.index === 39)).toBe(
      true,
    );
  });

  it('renders Bullish Triangle Top touch labels, Prior Rally markers, and dual QP upper+lower rails', () => {
    const triBars: ChartBar[] = Array.from({ length: 70 }, (_, i) => ({
      date: new Date(Date.UTC(2025, 0, 1 + i)).toISOString().slice(0, 10),
      open: 11,
      high: 11.4,
      low: 10.6,
      close: 11.1,
    }));
    const triTop: PatternLike = {
      pattern_type: 'triangle_top',
      direction: 'bullish',
      timeframe: '1d',
      state: 'confirmed',
      confirmation_date: triBars[47].date,
      key_points: {
        pivot_1_index: 30,
        pivot_1_date: triBars[30].date,
        pivot_1: 12.4,
        pivot_1_kind: 'high',
        pivot_2_index: 34,
        pivot_2_date: triBars[34].date,
        pivot_2: 10.9,
        pivot_2_kind: 'low',
        pivot_3_index: 39,
        pivot_3_date: triBars[39].date,
        pivot_3: 12.04,
        pivot_3_kind: 'high',
        pivot_4_index: 44,
        pivot_4_date: triBars[44].date,
        pivot_4: 11.15,
        pivot_4_kind: 'low',
        pivot_scale: 'triangle_top_v8',
      },
      neckline: { slope: -0.04, intercept: 13.6 },
      evidence: [
        {
          code: 'triangle_geometry',
          value: {
            version: 'v8',
            rally_lo0_index: 15,
            rally_lo0_date: triBars[15].date,
            rally_hi0_index: 30,
            rally_hi0_date: triBars[30].date,
            upper_rail: { slope: -0.04, intercept: 13.6 },
            lower_rail: { slope: 0.025, intercept: 10.05 },
            known_at: triBars[46].date,
          },
        },
        {
          code: 'neckline_breakout',
          value: { date: triBars[47].date, close: 12.17, frozen_neckline: 11.72, required_close: 11.82 },
        },
      ],
    };
    const tg = patternGeometry({ _bars: triBars }, triTop);
    expect(tg.anchors.map((a) => a.name)).toEqual(['上轨触点1', '下轨触点1', '上轨触点2', '下轨触点2']);
    expect(tg.boundaries.some((b) => b.name === '三角形上轨')).toBe(true);
    expect(tg.boundaries.some((b) => b.name === '三角形下轨')).toBe(true);
    expect(tg.boundaries.some((b) => b.name === '另一侧结构边界')).toBe(false);
    const lower = tg.boundaries.find((b) => b.name === '三角形下轨')!;
    expect(Math.abs(lower.points[0].price - (0.025 * lower.points[0].index + 10.05))).toBeLessThan(1e-9);
    expect(tg.markers.some((m) => m.name === '前推起点' && m.index === 15)).toBe(true);
    expect(tg.markers.some((m) => m.name.includes('确认') && m.index === 47)).toBe(true);
  });
});

describe('detailChart option builder', () => {
  const bars = Array.from({ length: 8 }, (_, i) => ({
    date: `2026-01-0${i + 1}`,
    close: 18,
  }));
  const selected: PatternLike = {
    pattern_id: 'chosen',
    pattern_type: 'pure_neckline_bottom',
    state: 'confirmed',
    formed_at: '2026-01-02',
    formation_start: '2026-01-02',
    formation_end: '2026-01-03',
    formation_bars: 2,
    confirmation_date: '2026-01-06',
    invalidation: 15,
  };
  const geometryOverride = {
    anchors: [
      { index: 1, price: 16, name: '左底' },
      { index: 5, price: 17, name: '右底' },
    ],
    boundaries: [
      {
        name: '颈线',
        points: [
          { index: 2, price: 20 },
          { index: 6, price: 18 },
        ],
      },
    ],
    markers: [],
    neckline: [],
    start: 1,
    end: 6,
    first: 0,
    last: 7,
    lifecycle: { line_known_at: '2026-01-03' },
  };
  const input = {
    _bars: bars,
    timeframe: '1d',
    code: '603233',
    patterns: [selected, { pattern_type: 'pure_neckline_bottom', invalidation: 14 }],
  };

  it('keeps full history in ECharts data and drives viewport through dataZoom start/end', () => {
    const res = buildDetailChartOption({
      data: input,
      visibleCount: 4,
      chartCenter: 6,
      selectedPattern: selected,
      geometryOverride,
    });
    const series = res.option.series as Array<Record<string, unknown>>;
    const markLine = series[0].markLine as { data: Array<{ yAxis: number }> };
    expect(markLine.data.map((item) => item.yAxis)).toEqual([15]);
    expect((series[0].data as unknown[]).length).toBe(8);
    expect((series.find((s) => s.name === '成交量')?.data as unknown[]).length).toBe(8);
    const boundary = series.find((s) => s.name === '颈线');
    expect(JSON.stringify(boundary?.data)).toBe('[[2,20],[3,19.5],[4,19],[5,18.5],[6,18]]');
    const xAxis = res.option.xAxis as Array<{ data: string[] }>;
    expect(xAxis[0].data).toEqual(bars.map((item) => item.date));
    const dataZoom = res.option.dataZoom as Array<Record<string, unknown>>;
    expect(dataZoom[0]).toMatchObject({
      type: 'inside',
      start: 50,
      end: 100,
      zoomOnMouseWheel: false,
      moveOnMouseMove: true,
    });
    expect(dataZoom[1]).toMatchObject({ type: 'slider', start: 50, end: 100 });
    expect(res.first).toBe(4);
    expect(res.last).toBe(7);
    expect(res.allBars).toHaveLength(8);
    expect(res.patternSummary).toContain('形成 2026-01-02 ~ 2026-01-03（2根K）');
    expect(res.patternSummary).toContain('首次确认 2026-01-06');
  });

  it('maps range presets to full-history dataZoom windows', () => {
    const res = buildDetailChartOption({
      data: input,
      visibleCount: 8,
      chartCenter: null,
      selectedPattern: null,
    });
    const dataZoom = res.option.dataZoom as Array<Record<string, unknown>>;
    expect(dataZoom[0]).toMatchObject({ start: 0, end: 100 });
    expect((res.option.series as Array<{ data: unknown[] }>)[0].data).toHaveLength(8);
  });

  it('dynamic flag exit suppresses the fixed invalidation overlay', () => {
    const withDynamic: PatternLike = {
      ...selected,
      evidence: [
        {
          code: 'flag_breakout',
          value: {
            structure_exit_price: 15,
            dynamic_structure_exit: { upper_rail: { slope: -0.1, intercept: 20 } },
          },
        },
      ],
    };
    const res = buildDetailChartOption({
      data: input,
      visibleCount: 4,
      chartCenter: 6,
      selectedPattern: withDynamic,
      geometryOverride,
    });
    const series = res.option.series as Array<Record<string, unknown>>;
    expect(series[0].markLine).toBeUndefined();
  });

  it('uses an explicit lifecycle override ahead of embedded lifecycle evidence', () => {
    const summary = formatChartPatternSummary(
      {
        ...selected,
        evidence: [
          {
            code: 'joint_lifecycle',
            value: { canonical_confirmation_date: '2026-01-04' },
          },
        ],
      },
      { canonical_confirmation_date: '2026-01-09' },
    );
    expect(summary).toContain('首次确认 2026-01-09');
    expect(summary).not.toContain('首次确认 2026-01-04');
  });

  it('no selected shape means no unlabeled overlapping overlays', () => {
    const res = buildDetailChartOption({
      data: input,
      visibleCount: 4,
      chartCenter: 6,
      selectedPattern: null,
    });
    const series = res.option.series as Array<Record<string, unknown>>;
    expect(series.map((item) => item.name)).toEqual(['K线', '成交量']);
    const title = res.option.title as { text?: string };
    expect(title.text).not.toMatch(/未核验/);
  });
});

describe('confirmed neckline invalidation display', () => {
  const bars = makeUtcBars(10, 2025, 10);
  const lifecyclePattern: PatternLike = {
    pattern_type: 'pure_neckline_bottom',
    state: 'confirmed',
    key_points: {
      pivot_1_index: 0,
      pivot_1_date: bars[0].date,
      pivot_1: 9,
      pivot_2_index: 2,
      pivot_2_date: bars[2].date,
      pivot_2: 10,
      first_trough_index: 0,
      latest_anchor_index: 2,
    },
    neckline: { slope: 0, intercept: 10 },
    confirmation_date: bars[3].date,
    evidence: [
      { code: 'main_structure', value: { role: 'main', support_lower: 8, support_upper: 10 } },
      {
        code: 'neckline_selection',
        value: {
          selected_line: { slope: 0, intercept: 10 },
          line_frozen_at: bars[2].date,
          freeze_date: bars[2].date,
          structure_known_at: bars[2].date,
          effective_start_date: bars[0].date,
          coverage: { start_index: 0, end_index: 2, end_date: bars[2].date },
          independent_tests: [],
        },
      },
      {
        code: 'joint_lifecycle',
        value: {
          instance_id: 'instance-1',
          boundary_version_id: 'boundary-1',
          line_known_at: bars[2].date,
          boundary: { slope: 0, intercept: 10 },
          events: [
            {
              kind: 'confirmed',
              date: bars[3].date,
              instance_id: 'instance-1',
              boundary_version_id: 'boundary-1',
            },
          ],
        },
      },
    ],
  };

  it('extends the frozen neckline past confirmation to the latest available bar', () => {
    const geometry = patternGeometry({ _bars: bars }, lifecyclePattern);
    const extension = geometry.boundaries.find((boundary) => boundary.name.includes('颈线延伸'))!;
    expect(extension.points.at(-1)?.index).toBe(9);
  });

  it('stops the extension at a terminal event date', () => {
    const terminal = {
      ...lifecyclePattern,
      state: 'invalidated',
      evidence: [
        ...(lifecyclePattern.evidence ?? []),
        {
          code: 'joint_lifecycle',
          value: {
            ...(lifecyclePattern.evidence![2].value as Record<string, unknown>),
            events: [
              ...((lifecyclePattern.evidence![2].value as { events: unknown[] }).events),
              {
                kind: 'invalidated',
                date: bars[6].date,
                instance_id: 'instance-1',
                boundary_version_id: 'boundary-1',
              },
            ],
          },
        },
      ],
    };
    const normalized = {
      ...terminal,
      evidence: [
        ...(lifecyclePattern.evidence ?? []).slice(0, 2),
        terminal.evidence![3],
      ],
    };
    const geometry = patternGeometry({ _bars: bars }, normalized);
    const extension = geometry.boundaries.find((boundary) => boundary.name.includes('颈线延伸'))!;
    expect(extension.points.at(-1)?.index).toBe(6);
  });

  it('keeps boundary lines visible without disabling dataZoom filtering', () => {
    const result = buildDetailChartOption({
      data: { _bars: bars, timeframe: '1d', code: '000001' },
      visibleCount: 4,
      chartCenter: 2,
      selectedPattern: lifecyclePattern,
      geometryOverride: patternGeometry({ _bars: bars }, lifecyclePattern),
    });
    expect(result.last).toBeLessThan(9);
    const dataZoom = result.option.dataZoom as Array<Record<string, unknown>>;
    expect(dataZoom[0].filterMode).not.toBe('none');
    expect(dataZoom[1].filterMode).not.toBe('none');
    const series = result.option.series as Array<{ name?: string; data?: number[][] }>;
    const extension = series.find((item) => item.name === '颈线 · 冻结后延伸');
    expect(extension?.data?.map((point) => point[0])).toEqual([2, 3, 4, 5, 6, 7, 8, 9]);
  });

  it('renames a confirmed main-bottom bottom reference instead of calling it structure invalidation', () => {
    const selected = {
      ...lifecyclePattern,
      invalidation: 8,
    };
    const result = buildDetailChartOption({
      data: { _bars: bars, timeframe: '1d', code: '000001' },
      visibleCount: 10,
      chartCenter: null,
      selectedPattern: selected,
      geometryOverride: patternGeometry({ _bars: bars }, selected),
    });
    const series = result.option.series as Array<Record<string, unknown>>;
    const markLine = series[0].markLine as { data: Array<{ name?: string; yAxis: number }> };
    expect(markLine.data.find((item) => item.yAxis === 8)?.name).toBe('结构底部参考');
  });

  it('stops terminal patterns without terminal lifecycle events at last observed date', () => {
    const terminal = {
      ...lifecyclePattern,
      state: 'target_reached',
      last_observed_date: bars[6].date,
    };
    const geometry = patternGeometry({ _bars: bars }, terminal);
    const extension = geometry.boundaries.find((boundary) => boundary.name.includes('颈线延伸'))!;
    expect(extension.points.at(-1)?.index).toBe(6);
  });

  it('extends active patterns without lifecycle evidence to the latest bar', () => {
    const noLifecycle = {
      ...lifecyclePattern,
      evidence: lifecyclePattern.evidence!.filter((item) => item.code !== 'joint_lifecycle'),
    };
    const geometry = patternGeometry({ _bars: bars }, noLifecycle);
    const extension = geometry.boundaries.find((boundary) => boundary.name.includes('颈线延伸'))!;
    expect(extension.points.at(-1)?.index).toBe(9);
  });

  it('keeps structure invalidation label when confirmed triangle invalidation is not the bottom reference', () => {
    const triangle = {
      ...lifecyclePattern,
      pattern_type: 'triangle_bottom',
      invalidation: 9.2,
    };
    const result = buildDetailChartOption({
      data: { _bars: bars, timeframe: '1d', code: '000001' },
      visibleCount: 10,
      chartCenter: null,
      selectedPattern: triangle as PatternLike,
      geometryOverride: patternGeometry({ _bars: bars }, triangle as PatternLike),
    });
    const series = result.option.series as Array<Record<string, unknown>>;
    const markLine = series[0].markLine as { data: Array<{ name?: string; yAxis: number }> };
    expect(markLine.data.find((item) => item.yAxis === 9.2)?.name).toBe('结构失效参考');
  });
});


describe('main-bottom dynamic structure exit lines', () => {
  function flatBars(length: number, close = 10.5): ChartBar[] {
    return Array.from({ length }, (_, index) => ({
      date: new Date(Date.UTC(2025, 0, 1 + index)).toISOString().slice(0, 10),
      open: close,
      high: close + 0.5,
      low: close - 0.5,
      close,
      volume: 1000,
    }));
  }

  function mainPattern(bars: ChartBar[], confirmationIndex: number): PatternLike {
    return {
      pattern_type: 'pure_neckline_bottom',
      state: 'confirmed',
      key_points: {
        pivot_1_index: 0,
        pivot_1_date: bars[0].date,
        pivot_1: 10.5,
        pivot_2_index: 2,
        pivot_2_date: bars[2].date,
        pivot_2: 10.5,
      },
      neckline: { slope: 0, intercept: 12 },
      confirmation_date: bars[confirmationIndex].date,
      evidence: [
        { code: 'main_structure', value: { role: 'main', support_lower: 8, support_upper: 12 } },
      ],
    };
  }

  it('draws pure-neckline dynamic exit as 2.5x previous ATR with the 0.85 confirmation floor', () => {
    const bars = flatBars(14, 10.5);
    const pattern = mainPattern(bars, 5);
    pattern.evidence = [
      ...(pattern.evidence ?? []),
      {
        code: 'neckline_breakout',
        value: {
          date: bars[5].date,
          close: 10.5,
          dynamic_structure_exit: {
            neckline: { slope: 0, intercept: 12 },
            confirmation_index: 5,
            confirmation_atr14: 1,
            confirmation_close: 10.5,
            structure_exit_floor: 8.925,
            atr_multiple: 2.5,
            tick_size: 0.01,
          },
        },
      },
    ];
    const geometry = patternGeometry({ _bars: bars }, pattern);
    const dynamic = geometry.boundaries.find((item) => item.name === '动态结构退出价')!;
    expect(dynamic).toBeTruthy();
    expect(dynamic.points.map((point) => point.index)).toEqual([6, 7, 8, 9, 10, 11, 12, 13]);
    for (const point of dynamic.points) {
      expect(point.price).toBeCloseTo(9.5, 10);
    }
    expect(dynamic.color).toBe('#b45309');
    expect(dynamic.type).toBe('dashed');

    const floorBars = flatBars(14, 11.6);
    const floored = mainPattern(floorBars, 5);
    floored.evidence = [
      ...(floored.evidence ?? []),
      {
        code: 'neckline_breakout',
        value: {
          date: floorBars[5].date,
          close: 11.6,
          dynamic_structure_exit: {
            neckline: { slope: 0, intercept: 12 },
            confirmation_index: 5,
            confirmation_atr14: 1,
            confirmation_close: 11.6,
            structure_exit_floor: 9.86,
            atr_multiple: 2.5,
            tick_size: 0.01,
          },
        },
      },
    ];
    const flooredGeometry = patternGeometry({ _bars: floorBars }, floored);
    const flooredLine = flooredGeometry.boundaries.find(
      (item) => item.name === '动态结构退出价',
    )!;
    for (const point of flooredLine.points) {
      expect(point.price).toBeCloseTo(9.86, 10);
    }
  });

  it('derives triangle confirmation ATR and updates ATR causally bar by bar', () => {
    const bars = flatBars(10, 10.5);
    bars[5] = { ...bars[5], high: 12, low: 10, close: 10.5 };
    bars[6] = { ...bars[6], high: 11.5, low: 9.5, close: 10.5 };
    bars[7] = { ...bars[7], high: 11.5, low: 9.5, close: 10.5 };
    const pattern = mainPattern(bars, 5);
    pattern.pattern_type = 'triangle_bottom';
    pattern.evidence = [
      ...(pattern.evidence ?? []),
      { code: 'neckline_breakout', value: { date: bars[5].date, close: 10.5, atr14_previous: 1 } },
    ];
    const geometry = patternGeometry({ _bars: bars }, pattern);
    const dynamic = geometry.boundaries.find((item) => item.name === '动态结构退出价')!;
    expect(dynamic.points.find((point) => point.index === 6)?.price).toBeCloseTo(
      11.464285714285714,
      10,
    );
    expect(dynamic.points.find((point) => point.index === 7)?.price).toBeCloseTo(
      11.431122448979592,
      10,
    );
  });

  it('reconstructs pure-neckline dynamic exit and 0.85 floor from breakout evidence when metadata is absent', () => {
    const bars = flatBars(14, 11.6);
    const pattern = mainPattern(bars, 5);
    pattern.neckline = { slope: 0, intercept: 12 };
    pattern.evidence = [
      ...(pattern.evidence ?? []),
      {
        code: 'neckline_breakout',
        value: {
          date: bars[5].date,
          index: 5,
          close: 11.6,
          atr14_previous: 1,
        },
      },
    ];
    const geometry = patternGeometry({ _bars: bars }, pattern);
    const dynamic = geometry.boundaries.find((item) => item.name === '动态结构退出价')!;
    expect(dynamic).toBeTruthy();
    expect(dynamic.points.map((point) => point.index)).toEqual([6, 7, 8, 9, 10, 11, 12, 13]);
    for (const point of dynamic.points) {
      expect(point.price).toBeCloseTo(9.86, 10);
    }
  });

  it('rolls triangle-bottom ATR from attempt start when confirmation is delayed', () => {
    const bars = flatBars(10, 10.5);
    bars[4] = { ...bars[4], high: 12, low: 9, close: 10.5 };
    bars[5] = { ...bars[5], high: 12, low: 10, close: 10.5 };
    const pattern = mainPattern(bars, 5);
    pattern.pattern_type = 'triangle_bottom';
    pattern.evidence = [
      ...(pattern.evidence ?? []),
      {
        code: 'neckline_breakout',
        value: {
          date: bars[5].date,
          index: 5,
          close: 10.5,
          atr14_previous: 1,
          attempt_started_index: 4,
          attempt_started_date: bars[4].date,
        },
      },
    ];
    const geometry = patternGeometry({ _bars: bars }, pattern);
    const dynamic = geometry.boundaries.find((item) => item.name === '动态结构退出价')!;
    expect(dynamic.points[0].index).toBe(6);
    expect(dynamic.points[0].price).toBeCloseTo(11.39795918367347, 10);
  });

  it('draws triangle-bottom 0.5x ATR invalidation trajectory as a chart-only dynamic exit through the terminal date', () => {
    const bars = flatBars(14, 10.5);
    const pattern = mainPattern(bars, 5);
    pattern.pattern_type = 'triangle_bottom';
    pattern.state = 'invalidated';
    pattern.evidence = [
      ...(pattern.evidence ?? []),
      {
        code: 'neckline_breakout',
        value: { date: bars[5].date, index: 5, close: 10.5, atr14_previous: 1 },
      },
      {
        code: 'neckline_invalidation',
        value: { date: bars[8].date, level: 12, threshold: 11 },
      },
    ];
    const geometry = patternGeometry({ _bars: bars }, pattern);
    const dynamic = geometry.boundaries.find((item) => item.name === '动态结构退出价')!;
    expect(dynamic).toBeTruthy();
    expect(dynamic.points.map((point) => point.index)).toEqual([6, 7, 8]);
    for (const point of dynamic.points) {
      expect(point.price).toBeCloseTo(11.5, 10);
    }
  });
});
