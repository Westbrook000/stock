import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { WorkbenchLayout } from '../../components/WorkbenchLayout';
import { DailyBacktestPage } from '../DailyBacktestPage';

function renderBacktest(initialEntry = '/daily-backtest') {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[initialEntry]}>
        <Routes>
          <Route element={<WorkbenchLayout />}>
            <Route path="/daily-backtest" element={<DailyBacktestPage />} />
          </Route>
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe('DailyBacktestPage', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('submits backtest, polls until completion, and renders per-shape quality metrics and history', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const method = init?.method || 'GET';
        if (url.includes('/api/v1/health')) {
          return {
            ok: true,
            status: 200,
            text: async () =>
              JSON.stringify({
                status: 'ok',
                system: 'caisen',
                rule_version: 'caisen-v17',
                app_version: '0.1.0',
                broker_orders: false,
                scan_pattern_types: ['pure_neckline_bottom'],
                recognition_experiment: 'unified_bull_flag_market',
                source_identity: {},
                pid: 1,
                research_snapshot_date: '2026-12-07',
              }),
          };
        }
        if (url.includes('/api/v1/backtests?page=1')) {
          return {
            ok: true,
            status: 200,
            text: async () =>
              JSON.stringify({
                items: [
                  {
                    job_id: 'bt-old',
                    status: 'completed',
                    progress: 1,
                    completed: 1000,
                    total: 1000,
                    created_at: '2026-12-10T10:00:00',
                    summary: { trade_count: 42 },
                    report_url: '/api/v1/backtests/bt-old/report',
                  },
                ],
                total: 1,
                page: 1,
                page_size: 50,
              }),
          };
        }
        if (url.endsWith('/api/v1/backtests') && method === 'POST') {
          return {
            ok: true,
            status: 202,
            text: async () =>
              JSON.stringify({
                job_id: 'bt-new',
                status: 'queued',
                params: {},
                strategy_version: 'daily_four_patterns_measured_target_v2',
                recognizer_version: 'v8',
                engine_version: 'backtrader-v1',
                source_rule_version: 'caisen-rules-v7',
                versions: {},
              }),
          };
        }
        if (url.includes('/api/v1/backtests/bt-new')) {
          return {
            ok: true,
            status: 200,
            text: async () =>
              JSON.stringify({
                job_id: 'bt-new',
                status: 'completed',
                progress: 1,
                completed: 1000,
                total: 1000,
                strategy_version: 'daily_four_patterns_measured_target_v2',
                engine_version: 'backtrader-v1',
                source_rule_version: 'caisen-rules-v7',
                report_url: '/api/v1/backtests/bt-new/report',
                trading_rules: {
                  target_method: 'signal_pattern_first_measured_target',
                  stop_fraction: 0.08,
                  initial_cash_per_symbol: 100000,
                },
                summary: {
                  account_count: 1000,
                  trade_count: 120,
                  win_rate: 0.55,
                  avg_return_pct: 0.042,
                  avg_r_multiple: 1.35,
                  take_profit_rate: 0.45,
                  stop_loss_rate: 0.3,
                  by_shape: {
                    pure_neckline_bottom: {
                      trade_count: 50,
                      win_rate: 0.6,
                      avg_return_pct: 0.05,
                      avg_r_multiple: 1.5,
                      take_profit_rate: 0.5,
                      stop_loss_rate: 0.25,
                    },
                  },
                },
              }),
          };
        }
        throw new Error(`Unexpected fetch: ${method} ${url}`);
      }),
    );

    renderBacktest();

    await waitFor(() => {
      expect(screen.getByText('2026-12-10 10:00:00')).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole('button', { name: '运行日线回测' }));

    await waitFor(() => {
      expect(screen.getByText('纯颈线大底')).toBeInTheDocument();
    });
    expect(screen.getByText('60.00%')).toBeInTheDocument();
    expect(screen.getByText(/信号形态首个有效等幅目标（旗形等收盘突破前高）/)).toBeInTheDocument();
    expect(screen.getByRole('link', { name: '打开完整回测报告' })).toHaveAttribute(
      'href',
      '/api/v1/backtests/bt-new/report',
    );
  });
});
