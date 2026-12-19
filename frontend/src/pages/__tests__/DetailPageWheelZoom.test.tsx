import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { WorkbenchLayout } from '../../components/WorkbenchLayout';
import { DetailPage } from '../DetailPage';

const chartInstance = vi.hoisted(() => ({
  setOption: vi.fn(),
  resize: vi.fn(),
  dispose: vi.fn(),
  getOption: vi.fn(() => undefined),
  dispatchAction: vi.fn(),
}));

vi.mock('echarts', () => ({
  init: () => chartInstance,
  getInstanceByDom: () => null,
}));

function makeWeeklyBars(count = 355) {
  return Array.from({ length: count }, (_, i) => ({
    date: new Date(Date.UTC(2020, 0, 5 + i * 7)).toISOString().slice(0, 10),
    open: 10,
    high: 10.6,
    low: 9.8,
    close: 10.2,
    volume: 1000,
  }));
}

describe('DetailPage weekly wheel zoom', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    chartInstance.setOption.mockClear();
    chartInstance.dispatchAction.mockClear();
  });

  it('does not collapse the visible weekly window when wheel zoom reaches a daily preset count', async () => {
    const bars = makeWeeklyBars();
    const payload = {
      code: '000089',
      kind: 'stock',
      timeframe: '1w',
      _bars: bars,
      _chart_offset: 0,
      chart_is_preview: false,
      strategy_version: 'daily_four_patterns_measured_target_v2',
      target_method: 'signal_pattern_first_measured_target',
      display_derivation_version: 'v1',
      recognition_experiment: 'baseline',
      timeframe_comparison: {
        requested: '1w',
        other_timeframe: '1d',
        other_confirmed_patterns: [],
        conflict: false,
      },
      patterns: [],
      decision: {
        action: 'WAIT',
        explanation: '等待',
        reason_codes: [],
        patterns: [],
        timeframe_conflict: false,
        rank: { confirmed_timeframes: 0 },
      },
    };
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes('/api/v1/analysis')) {
          return { ok: true, status: 200, text: async () => JSON.stringify(payload) };
        }
        return {
          ok: true,
          status: 200,
          text: async () => JSON.stringify({ status: 'ok', rule_version: 'test', research_snapshot_date: '2026-01-01' }),
        };
      }),
    );
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const { container } = render(
      <QueryClientProvider client={client}>
        <MemoryRouter initialEntries={['/detail?code=000089&kind=stock&timeframe=1w']}>
          <Routes>
            <Route element={<WorkbenchLayout />}>
              <Route path="/detail" element={<DetailPage />} />
            </Route>
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    );

    await waitFor(() => expect(chartInstance.setOption.mock.calls.length).toBeGreaterThan(0));
    const chart = container.querySelector('div[class*="h-[460px]"]');
    expect(chart).not.toBeNull();
    const initialOption = chartInstance.setOption.mock.calls.at(-1)?.[0] as {
      dataZoom?: Array<{ start?: number; end?: number }>;
    };
    const initialZoom = initialOption.dataZoom?.[0];
    expect(initialZoom?.end! - initialZoom?.start!).toBeCloseTo((13 / bars.length) * 100, 1);

    // Weekly default 13-bar window; delta 1020 grows the window to exactly 60 bars.
    fireEvent.wheel(chart!, { deltaY: 1020, clientX: 0 });
    await waitFor(() => expect(chartInstance.setOption.mock.calls.length).toBeGreaterThan(1));
    const afterOption = chartInstance.setOption.mock.calls.at(-1)?.[0] as {
      dataZoom?: Array<{ start?: number; end?: number }>;
    };
    const afterZoom = afterOption.dataZoom?.[0];
    const visibleBars = ((afterZoom?.end! - afterZoom?.start!) / 100) * bars.length;
    expect(visibleBars).toBeGreaterThan(50);

    fireEvent.wheel(chart!, { deltaY: 1020, clientX: 0 });
    await waitFor(() => expect(chartInstance.setOption.mock.calls.length).toBeGreaterThan(2));
    const expandedOption = chartInstance.setOption.mock.calls.at(-1)?.[0] as {
      dataZoom?: Array<{ start?: number; end?: number }>;
    };
    const expandedZoom = expandedOption.dataZoom?.[0];
    const expandedBars = ((expandedZoom?.end! - expandedZoom?.start!) / 100) * bars.length;
    expect(expandedBars).toBeGreaterThan(visibleBars);
  });
});
