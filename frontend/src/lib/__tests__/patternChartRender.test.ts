// @vitest-environment node
import * as echarts from 'echarts';
import { describe, expect, it } from 'vitest';
import {
  buildDetailChartOption,
  patternGeometry,
  type ChartBar,
  type PatternLike,
} from '../patternChart';

function renderChart(option: Record<string, unknown>): { svg: string; yExtent: number[] } {
  const chart = echarts.init(null, null, {
    renderer: 'svg',
    ssr: true,
    width: 900,
    height: 500,
  });
  chart.setOption(option as never, true);
  const svg = chart.renderToSVGString();
  const model = (
    chart as unknown as {
      getModel: () => {
        getComponent: (
          name: string,
          index: number,
        ) => { axis: { scale: { getExtent: () => number[] } } };
      };
    }
  ).getModel();
  const yExtent = [...model.getComponent('yAxis', 0).axis.scale.getExtent()];
  chart.dispose();
  return { svg, yExtent };
}

function trendBars(count: number): ChartBar[] {
  return Array.from({ length: count }, (_, index) => {
    const close = 1 + index * 0.3;
    return {
      date: `2026-01-${String(index + 1).padStart(2, '0')}`,
      open: close,
      high: close + 0.5,
      low: close - 0.5,
      close: close + 0.1,
      volume: 1000,
    };
  });
}

function necklinePattern(bars: ChartBar[]): PatternLike {
  return {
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
}

describe('detail chart rendered behavior', () => {
  it('scales the Y axis to the visible window instead of full history', () => {
    const bars = trendBars(200);
    const result = buildDetailChartOption({
      data: { _bars: bars, timeframe: '1d', code: '000001' },
      visibleCount: 10,
      chartCenter: null,
      selectedPattern: null,
    });
    const { svg, yExtent } = renderChart(result.option as unknown as Record<string, unknown>);
    expect(svg).toContain('<svg');
    expect(yExtent[0]).toBeGreaterThan(50);
    expect(yExtent[1]).toBeLessThan(80);
  });

  it('renders the visible segment of a frozen neckline whose far endpoint is off-screen', () => {
    const bars = trendBars(10);
    const pattern = necklinePattern(bars);
    const result = buildDetailChartOption({
      data: { _bars: bars, timeframe: '1d', code: '000001' },
      visibleCount: 4,
      chartCenter: 2,
      selectedPattern: pattern,
      geometryOverride: patternGeometry({ _bars: bars }, pattern),
    });
    expect(result.last).toBeLessThan(9);
    const { svg } = renderChart(result.option as unknown as Record<string, unknown>);
    const paths = [...svg.matchAll(/<path[^>]*stroke="#7b73ae"[^>]*>/g)]
      .map((match) => match[0].match(/\bd="([^"]+)"/)?.[1])
      .filter((value): value is string => Boolean(value));
    expect(paths.length).toBeGreaterThan(0);
    expect(paths.some((path) => /M[^L]+L/.test(path))).toBe(true);
  });
});
