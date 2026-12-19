export interface ChartViewport {
  start: number;
  end: number;
}

export interface ChartWindowViewport extends ChartViewport {
  count: number;
}

export interface ChartWheelIntent {
  kind: 'zoom' | 'pan';
  delta: number;
}

export const CHART_RANGE_PRESETS = [60, 120, 250, 500] as const;

export function chartVisibleBarsForPreset(
  timeframe: string,
  total: number,
  preset: string | number,
): number {
  if (total <= 0) return 0;
  const value = Number(preset) || 120;
  const requested = timeframe === '1w' ? Math.max(13, Math.round(value / 5)) : value;
  return Math.min(total, Math.floor(requested));
}

export function chartVisibleCount(
  rangePreset: string,
  timeframe: string,
  total: number,
  customWindowBars: number,
): number {
  if (total <= 0) return 0;
  if (rangePreset === 'all') return total;
  if (rangePreset === 'custom') {
    return Math.min(total, Math.max(1, Math.floor(customWindowBars)));
  }
  return chartVisibleBarsForPreset(timeframe, total, rangePreset);
}

export function chartRangePresetForCount(
  count: number,
  total: number,
  timeframe: string,
): string {
  if (count >= total) return 'all';
  const matched = CHART_RANGE_PRESETS.find(
    (preset) => chartVisibleBarsForPreset(timeframe, total, preset) === count,
  );
  return matched === undefined ? 'custom' : String(matched);
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

export function resolveChartWheelIntent(event: {
  deltaX: number;
  deltaY: number;
  deltaMode?: number;
  ctrlKey?: boolean;
  shiftKey?: boolean;
}): ChartWheelIntent | null {
  const scale = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? 400 : 1;
  const dx = (event.deltaX || 0) * scale;
  const dy = (event.deltaY || 0) * scale;
  if (event.ctrlKey) {
    return dy !== 0 ? { kind: 'zoom', delta: dy * 2 } : null;
  }
  if (event.shiftKey) {
    const delta = dy !== 0 ? dy : dx;
    return delta !== 0 ? { kind: 'pan', delta } : null;
  }
  if (Math.abs(dy) >= Math.abs(dx)) {
    return dy !== 0 ? { kind: 'zoom', delta: dy } : null;
  }
  return dx !== 0 ? { kind: 'pan', delta: dx } : null;
}

export function zoomChartViewport(params: {
  start: number;
  end: number;
  total: number;
  delta: number;
  anchorRatio?: number;
}): ChartViewport {
  const total = Math.max(1, Math.floor(params.total));
  let start = clamp(Math.floor(params.start), 0, total - 1);
  let end = clamp(Math.floor(params.end), start, total - 1);
  const span = end - start + 1;
  const minSpan = Math.min(total, 10);
  const factor = clamp(Math.exp(params.delta * 0.0015), 0.05, 100);
  const nextSpan = clamp(Math.round(span * factor), minSpan, total);
  const anchorRatio = clamp(params.anchorRatio ?? 0.5, 0, 1);
  const anchorIndex = start + anchorRatio * (span - 1);
  start = clamp(Math.round(anchorIndex - anchorRatio * (nextSpan - 1)), 0, total - nextSpan);
  end = start + nextSpan - 1;
  return { start, end };
}

export function panChartViewport(params: {
  start: number;
  end: number;
  total: number;
  deltaBars: number;
}): ChartViewport {
  const total = Math.max(1, Math.floor(params.total));
  const start = clamp(Math.floor(params.start), 0, total - 1);
  const end = clamp(Math.floor(params.end), start, total - 1);
  const span = end - start + 1;
  const nextStart = clamp(start + Math.round(params.deltaBars), 0, total - span);
  return { start: nextStart, end: nextStart + span - 1 };
}

export function viewportForWindow(
  total: number,
  visibleCount: number,
  chartCenter: number | null,
): ChartWindowViewport {
  if (total <= 0) return { start: 0, end: -1, count: 0 };
  const count = Math.max(1, Math.min(total, Math.floor(visibleCount)));
  const start =
    chartCenter === null
      ? Math.max(0, total - count)
      : Math.max(0, Math.min(total - count, Math.floor(chartCenter - count / 2)));
  return { start, end: start + count - 1, count };
}

export function viewportToDataZoom(
  viewport: ChartViewport,
  total: number,
): { start: number; end: number } {
  if (total <= 0 || viewport.end < viewport.start) return { start: 0, end: 100 };
  const start = clamp((viewport.start / total) * 100, 0, 100);
  const end = clamp(((viewport.end + 1) / total) * 100, 0, 100);
  return { start, end };
}

export function dataZoomToViewport(startPct: number, endPct: number, total: number): ChartViewport {
  if (total <= 1) return { start: 0, end: Math.max(0, total - 1) };
  const rawStart = Math.round((clamp(startPct, 0, 100) / 100) * total);
  const rawEndExclusive = Math.round((clamp(endPct, 0, 100) / 100) * total);
  const start = clamp(rawStart, 0, total - 1);
  const end = clamp(rawEndExclusive - 1, start, total - 1);
  return { start, end };
}
