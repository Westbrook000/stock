import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { WorkbenchLayout } from '../../components/WorkbenchLayout';
import { DetailPage } from '../DetailPage';

vi.mock('echarts', () => ({
  init: () => ({
    setOption: vi.fn(),
    resize: vi.fn(),
    dispose: vi.fn(),
  }),
  getInstanceByDom: () => null,
}));

function makeBars(count = 40) {
  return Array.from({ length: count }, (_, i) => ({
    date: new Date(Date.UTC(2025, 0, 1 + i)).toISOString().slice(0, 10),
    open: 10,
    high: 10.6,
    low: 9.8,
    close: 10.2,
    volume: 1000,
  }));
}

function renderDetail(initialEntry = '/detail?code=000001&kind=stock&timeframe=1d') {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[initialEntry]}>
        <Routes>
          <Route element={<WorkbenchLayout />}>
            <Route path="/scan" element={<div>市场扫描页</div>} />
            <Route path="/detail" element={<DetailPage />} />
          </Route>
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe('DetailPage', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('switches timeframe when clicking historical pattern, clears on 回到最新, and navigates back to scan', async () => {
    const bars = makeBars(40);
    const weeklyPattern = {
      pattern_id: 'hist-w-1',
      code: '000001',
      kind: 'stock',
      timeframe: '1w',
      pattern_type: 'pure_neckline_bottom',
      direction: 'bullish',
      state: 'target_reached',
      formed_at: bars[5].date,
      confirmation_date: bars[25].date,
      key_points: {
        pivot_1_index: 5,
        pivot_1_date: bars[5].date,
        pivot_1: 9.8,
        pivot_2_index: 12,
        pivot_2_date: bars[12].date,
        pivot_2: 10.6,
        pivot_3_index: 20,
        pivot_3_date: bars[20].date,
        pivot_3: 9.9,
      },
      evidence: [
        { code: 'target_reached', value: { index: 30, date: bars[30].date, price: 11.4 } },
      ],
    };

    const dailyResponse = {
      code: '000001',
      kind: 'stock',
      timeframe: '1d',
      _bars: bars,
      _chart_offset: 0,
      chart_is_preview: false,
      strategy_version: 'daily_four_patterns_measured_target_v2',
      target_method: 'signal_pattern_first_measured_target',
      display_derivation_version: 'v1',
      recognition_experiment: 'baseline',
      timeframe_comparison: {
        requested: '1d',
        other_timeframe: '1w',
        other_confirmed_patterns: [],
        conflict: false,
      },
      patterns: [weeklyPattern],
      decision: {
        action: 'WAIT',
        explanation: '等待有效突破',
        reason_codes: ['no_confirmed_actionable_pattern'],
        patterns: [weeklyPattern],
        timeframe_conflict: false,
        rank: { confirmed_timeframes: 0 },
      },
    };

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      const tf = url.includes('timeframe=1w') ? '1w' : '1d';
      return {
        ok: true,
        status: 200,
        text: async () => JSON.stringify({ ...dailyResponse, timeframe: tf }),
      };
    });
    vi.stubGlobal('fetch', fetchMock);

    renderDetail();

    await waitFor(() => {
      expect(screen.getByText(/已结束的历史形态（1）/)).toBeInTheDocument();
    });

    // Click 查看该形态 on the weekly historical pattern
    const showBtn = screen.getByRole('button', { name: '查看该形态' });
    fireEvent.click(showBtn);

    // Should switch to 1w analysis and show the pattern summary
    await waitFor(() => {
      expect(
        fetchMock.mock.calls.some(([url]) => String(url).includes('timeframe=1w')),
      ).toBe(true);
    });
    await waitFor(() => {
      expect(screen.getByText(/当前图示：纯颈线大底，目标已达/)).toBeInTheDocument();
    });

    // Click 回到最新 to clear selection
    fireEvent.click(screen.getByRole('button', { name: '回到最新' }));
    await waitFor(() => {
      expect(screen.getByText('当前图示：仅显示行情')).toBeInTheDocument();
    });

    // Click ← 返回市场扫描
    fireEvent.click(screen.getByRole('button', { name: '← 返回市场扫描' }));
    await waitFor(() => {
      expect(screen.getByText('市场扫描页')).toBeInTheDocument();
    });
  });

  it('refreshes single symbol market data, re-analyzes, and displays provenance report', async () => {
    const bars = makeBars(20);
    let analysisCalls = 0;

    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes('/api/v1/analysis')) {
          analysisCalls += 1;
          return {
            ok: true,
            status: 200,
            text: async () =>
              JSON.stringify({
                code: '000001',
                kind: 'stock',
                timeframe: '1d',
                _bars: bars,
                _chart_offset: 0,
                chart_is_preview: false,
                strategy_version: 'daily_four_patterns_measured_target_v2',
                target_method: 'signal_pattern_first_measured_target',
                display_derivation_version: 'v1',
                recognition_experiment: 'baseline',
                timeframe_comparison: {
                  requested: '1d',
                  other_timeframe: '1w',
                  other_confirmed_patterns: [],
                  conflict: false,
                },
                patterns: [],
                decision: {
                  action: 'WAIT',
                  explanation: '暂无形态',
                  reason_codes: ['no_current_pattern'],
                  patterns: [],
                  timeframe_conflict: false,
                  rank: { confirmed_timeframes: 0 },
                },
              }),
          };
        }
        if (url.includes('/api/v1/data/refresh')) {
          return {
            ok: true,
            status: 202,
            text: async () => JSON.stringify({ job_id: 'ref-1', status: 'queued', scope: 'single' }),
          };
        }
        if (url.includes('/api/v1/jobs/ref-1')) {
          return {
            ok: true,
            status: 200,
            text: async () =>
              JSON.stringify({
                job_id: 'ref-1',
                status: 'completed',
                success_count: 1,
                failure_count: 0,
                results: [
                  {
                    code: '000001',
                    kind: 'stock',
                    first_date: '1991-04-03',
                    last_date: '2026-10-23',
                    source: 'AkShare Sina daily history',
                    provider_attempts: 2,
                  },
                ],
                failures: [],
              }),
          };
        }
        throw new Error(`Unexpected fetch: ${url}`);
      }),
    );

    renderDetail();
    await waitFor(() => expect(analysisCalls).toBe(1));

    fireEvent.click(screen.getByRole('button', { name: '更新当前行情' }));

    await waitFor(() => {
      expect(screen.getByText(/行情更新完成：成功 1 个，失败 0 个/)).toBeInTheDocument();
    });
    expect(analysisCalls).toBeGreaterThanOrEqual(2);
    expect(screen.getAllByText(/AkShare Sina daily history/).length).toBeGreaterThanOrEqual(2);
  });
});
