import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { WorkbenchLayout } from '../../components/WorkbenchLayout';
import { DetailPage } from '../DetailPage';
import { ScanPage } from '../ScanPage';

function renderWorkbench(initialEntry = '/scan') {
  const client = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
    },
  });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[initialEntry]}>
        <Routes>
          <Route element={<WorkbenchLayout />}>
            <Route path="/scan" element={<ScanPage />} />
            <Route path="/detail" element={<DetailPage />} />
          </Route>
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe('ScanPage workbench slice', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('renders health status, loads history runs, and navigates to detail on click', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes('/api/v1/health')) {
          return {
            ok: true,
            status: 200,
            text: async () =>
              JSON.stringify({
                status: 'ok',
                system: 'caisen-volume-price',
                rule_version: 'caisen-v17',
                app_version: '0.1.0',
                broker_orders: false,
                scan_pattern_types: ['pure_neckline_bottom', 'bull_flag', 'support_spring'],
                recognition_experiment: 'unified_bull_flag_market',
                source_identity: {},
                pid: 1,
                research_snapshot_date: '2026-12-07',
              }),
          };
        }
        if (url.includes('/api/v1/scans?page=1')) {
          return {
            ok: true,
            status: 200,
            text: async () =>
              JSON.stringify({
                items: [
                  {
                    run_id: 'scan-001',
                    status: 'completed',
                    scanned: 2,
                    total: 2,
                    created_at: '2026-12-10T10:00:00',
                    inventory: { stock_count: 1, etf_count: 1 },
                    params: { timeframes: ['1d', '1w'] },
                  },
                ],
                total: 1,
                page: 1,
                page_size: 50,
              }),
          };
        }
        if (url.includes('/api/v1/scans/scan-001/results')) {
          return {
            ok: true,
            status: 200,
            text: async () =>
              JSON.stringify({
                items: [
                  {
                    code: '000001',
                    kind: 'stock',
                    name: '平安银行',
                    action: 'CONSIDER_BUY',
                    latest_close: 12.34,
                    latest_date: '2026-12-10',
                    patterns: [
                      {
                        pattern_id: 'p1',
                        pattern_type: 'pure_neckline_bottom',
                        timeframe: '1d',
                        state: 'confirmed',
                        confirmation_date: '2026-12-10',
                      },
                    ],
                  },
                ],
                total: 1,
                page: 1,
                page_size: 50,
                detail_notice: '',
              }),
          };
        }
        return { ok: false, status: 404, text: async () => '{"detail":"not found"}' };
      }),
    );

    renderWorkbench('/scan');

    await waitFor(() => {
      expect(screen.getByText('服务在线')).toBeInTheDocument();
    });

    await waitFor(() => {
      expect(screen.getByText('平安银行')).toBeInTheDocument();
    });

    const detailBtn = screen.getByRole('button', { name: '查看 000001 的最新详情' });
    fireEvent.click(detailBtn);

    await waitFor(() => {
      expect(screen.getByLabelText('代码')).toHaveValue('000001');
    });
  });

  it('starts a new scan and polls job status until completion', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.includes('/api/v1/health')) {
          return {
            ok: true,
            status: 200,
            text: async () =>
              JSON.stringify({
                status: 'ok',
                system: 'caisen-volume-price',
                rule_version: 'caisen-v17',
                app_version: '0.1.0',
                broker_orders: false,
                scan_pattern_types: ['pure_neckline_bottom', 'bull_flag'],
                recognition_experiment: 'unified_bull_flag_market',
                source_identity: {},
                pid: 1,
                research_snapshot_date: '2026-12-07',
              }),
          };
        }
        if (url.endsWith('/api/v1/scans') && init?.method === 'POST') {
          return {
            ok: true,
            status: 202,
            text: async () => JSON.stringify({ job_id: 'job-99', status: 'queued' }),
          };
        }
        if (url.includes('/api/v1/jobs/job-99')) {
          return {
            ok: true,
            status: 200,
            text: async () =>
              JSON.stringify({
                job_id: 'job-99',
                status: 'completed',
                progress: 1,
                scanned: 1,
                total: 1,
                result_count: 1,
                pattern_types: ['pure_neckline_bottom', 'bull_flag'],
              }),
          };
        }
        if (url.includes('/api/v1/scans/job-99/results')) {
          return {
            ok: true,
            status: 200,
            text: async () =>
              JSON.stringify({
                items: [
                  {
                    code: '159718',
                    kind: 'etf',
                    name: '中概ETF',
                    action: 'WATCH',
                    latest_close: 0.91,
                    latest_date: '2026-12-10',
                    patterns: [],
                  },
                ],
                total: 1,
                page: 1,
                page_size: 50,
                detail_notice: '',
              }),
          };
        }
        return { ok: true, status: 200, text: async () => '{"items":[],"total":0,"page":1,"page_size":50}' };
      }),
    );

    renderWorkbench('/scan?tab=new');

    const startBtn = await screen.findByRole('button', { name: '开始扫描' });
    await waitFor(() => expect(startBtn).not.toBeDisabled());
    fireEvent.click(startBtn);

    await waitFor(() => {
      expect(screen.getByText('中概ETF')).toBeInTheDocument();
    });
  });
});
