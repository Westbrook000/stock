import { describe, expect, it } from 'vitest';
import {
  chartRangePresetForCount,
  chartVisibleCount,
  dataZoomToViewport,
  panChartViewport,
  resolveChartWheelIntent,
  viewportForWindow,
  viewportToDataZoom,
  zoomChartViewport,
} from '../chartViewport';

describe('chart viewport interaction helpers', () => {
  it('resolves trackpad/wheel intents and keeps vertical/pinch as zoom, horizontal/shift as pan', () => {
    expect(resolveChartWheelIntent({ deltaX: 0, deltaY: -100 })).toEqual({
      kind: 'zoom',
      delta: -100,
    });
    expect(resolveChartWheelIntent({ deltaX: 12, deltaY: 0 })).toEqual({
      kind: 'pan',
      delta: 12,
    });
    expect(resolveChartWheelIntent({ deltaX: 0, deltaY: 40, shiftKey: true })).toEqual({
      kind: 'pan',
      delta: 40,
    });
    expect(resolveChartWheelIntent({ deltaX: 0, deltaY: -4, ctrlKey: true })?.kind).toBe('zoom');
    expect(resolveChartWheelIntent({ deltaX: 0, deltaY: 0 })).toBeNull();
  });

  it('zooms around the cursor anchor and clamps to available history', () => {
    const zoomedIn = zoomChartViewport({ start: 100, end: 199, total: 500, delta: -100, anchorRatio: 0.25 });
    expect(zoomedIn.end - zoomedIn.start + 1).toBeLessThan(100);
    const relativeAnchor = (100 + 0.25 * 99 - zoomedIn.start) / (zoomedIn.end - zoomedIn.start);
    expect(relativeAnchor).toBeGreaterThan(0.2);
    expect(relativeAnchor).toBeLessThan(0.3);
    expect(zoomedIn.start).toBeLessThanOrEqual(125);
    expect(zoomedIn.end).toBeGreaterThanOrEqual(125);

    const zoomedOut = zoomChartViewport({ start: 100, end: 149, total: 500, delta: 100, anchorRatio: 0.5 });
    expect(zoomedOut.end - zoomedOut.start + 1).toBeGreaterThan(50);
    expect(zoomedOut.end).toBeLessThan(500);

    const clamped = zoomChartViewport({ start: 0, end: 9, total: 500, delta: 5000, anchorRatio: 0 });
    expect(clamped.start).toBe(0);
    expect(clamped.end - clamped.start + 1).toBe(500);
  });

  it('pans across full history and clamps at both ends', () => {
    expect(panChartViewport({ start: 100, end: 199, total: 500, deltaBars: 25 })).toEqual({
      start: 125,
      end: 224,
    });
    expect(panChartViewport({ start: 0, end: 99, total: 500, deltaBars: -50 })).toEqual({
      start: 0,
      end: 99,
    });
    expect(panChartViewport({ start: 400, end: 499, total: 500, deltaBars: 50 })).toEqual({
      start: 400,
      end: 499,
    });
  });

  it('converts window presets to dataZoom percentages round-trip', () => {
    const viewport = viewportForWindow(500, 120, null);
    expect(viewport).toEqual({ start: 380, end: 499, count: 120 });
    const zoom = viewportToDataZoom(viewport, 500);
    expect(zoom.start).toBeCloseTo(76);
    expect(zoom.end).toBe(100);
    expect(dataZoomToViewport(zoom.start, zoom.end, 500)).toEqual({ start: 380, end: 499 });

    const all = viewportForWindow(500, 500, null);
    expect(viewportToDataZoom(all, 500)).toEqual({ start: 0, end: 100 });
    expect(dataZoomToViewport(0, 100, 500)).toEqual({ start: 0, end: 499 });
  });
});

describe('chart range preset matching', () => {
  it('keeps weekly custom counts instead of collapsing to a smaller preset window', () => {
    expect(chartVisibleCount('60', '1w', 355, 120)).toBe(13);
    expect(chartVisibleCount('120', '1w', 355, 120)).toBe(24);
    expect(chartRangePresetForCount(60, 355, '1w')).toBe('custom');
    expect(chartVisibleCount('custom', '1w', 355, 60)).toBe(60);

    expect(chartRangePresetForCount(13, 355, '1w')).toBe('60');
    expect(chartRangePresetForCount(24, 355, '1w')).toBe('120');
    expect(chartVisibleCount('120', '1w', 355, 120)).toBe(24);
    expect(chartRangePresetForCount(60, 355, '1d')).toBe('60');
    expect(chartRangePresetForCount(355, 355, '1w')).toBe('all');
  });
});
