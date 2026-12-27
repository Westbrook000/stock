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
                research_snapshot_id: 'caisen-full1000-20261207-v1',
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
      expect(screen.getByText('快照：caisen-full1000-20261207-v1 · 2026-12-07')).toBeInTheDocument();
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

  it('restores history list filters and scroll position after returning from detail', async () => {
    const scrollTo = vi.fn();
    Object.defineProperty(window, 'scrollY', { configurable: true, value: 420 });
    Object.defineProperty(window, 'scrollTo', { configurable: true, value: scrollTo });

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
                scan_pattern_types: ['w_bottom'],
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
                    scanned: 60,
                    total: 60,
                    created_at: '2026-12-10T10:00:00',
                    inventory: { stock_count: 60, etf_count: 0 },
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
                    patterns: [],
                  },
                ],
                total: 60,
                page: 2,
                page_size: 50,
                detail_notice: '',
              }),
          };
        }
        return { ok: false, status: 404, text: async () => '{"detail":"not found"}' };
      }),
    );

    renderWorkbench(
      '/scan?tab=history&run_id=scan-001&q=%E5%B9%B3%E5%AE%89&page=2',
    );

    await waitFor(() => {
      expect(screen.getByText('平安银行')).toBeInTheDocument();
    });
    expect(screen.getByRole('searchbox')).toHaveValue('平安');
    expect(screen.getByText(/第 2 页/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: '查看 000001 的最新详情' }));
    await waitFor(() => {
      expect(screen.getByLabelText('代码')).toHaveValue('000001');
    });

    fireEvent.click(screen.getByRole('button', { name: '← 返回市场扫描' }));

    await waitFor(() => {
      expect(screen.getByText('平安银行')).toBeInTheDocument();
    });
    expect(screen.getByRole('searchbox')).toHaveValue('平安');
    expect(screen.getByText(/第 2 页/)).toBeInTheDocument();
    expect(scrollTo).toHaveBeenCalledWith(0, 420);
  });


  it('filters history results with multi-select watch-label and pattern tags', async () => {
    const requestedUrls: string[] = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        requestedUrls.push(url);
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
                    inventory: { stock_count: 2, etf_count: 0 },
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
                    action: 'WATCH',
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
                    watch: [
                      {
                        pattern_id: 'p1',
                        pattern_type: 'pure_neckline_bottom',
                        timeframe: '1d',
                        labels: [{ label_kind: 'pullback_to_neckline' }],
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

    renderWorkbench(
      '/scan?tab=history&run_id=scan-001&page=2&action=WATCH&watch_label_kinds=pullback_to_neckline&pattern_types=pure_neckline_bottom',
    );

    const necklineLabel = await screen.findByRole('button', { name: '回调至颈线附近' });
    const pendingLabel = screen.getByRole('button', { name: '站上颈线待确认' });
    const necklinePattern = screen.getByRole('button', { name: '纯颈线大底' });
    const flagPattern = screen.getByRole('button', { name: '下飘旗形上涨中继' });
    expect(screen.getByText('关注标签')).toBeInTheDocument();
    expect(screen.getByText('形态标签')).toBeInTheDocument();
    expect(necklineLabel).toHaveAttribute('aria-pressed', 'true');
    expect(pendingLabel).toHaveAttribute('aria-pressed', 'false');
    expect(necklinePattern).toHaveAttribute('aria-pressed', 'true');
    expect(flagPattern).toHaveAttribute('aria-pressed', 'false');

    fireEvent.click(pendingLabel);

    await waitFor(() => {
      const filtered = requestedUrls.find(
        (url) =>
          url.includes('/api/v1/scans/scan-001/results') &&
          url.includes('pending_breakout_confirmation'),
      );
      expect(filtered).toBeTruthy();
      const params = new URL(filtered!, 'http://localhost').searchParams;
      expect(params.get('page')).toBe('1');
      expect(params.get('action')).toBe('WATCH');
      expect(params.get('watch_label_kinds')).toBe(
        'pullback_to_neckline,pending_breakout_confirmation',
      );
      expect(params.get('pattern_types')).toBe('pure_neckline_bottom');
    });

    fireEvent.click(flagPattern);

    await waitFor(() => {
      const filtered = requestedUrls.find(
        (url) =>
          url.includes('/api/v1/scans/scan-001/results') &&
          url.includes('pullback_to_neckline%2Cpending_breakout_confirmation') &&
          url.includes('bull_flag'),
      );
      expect(filtered).toBeTruthy();
      const params = new URL(filtered!, 'http://localhost').searchParams;
      expect(params.get('pattern_types')).toBe('pure_neckline_bottom,bull_flag');
      expect(params.get('watch_label_kinds')).toBe(
        'pullback_to_neckline,pending_breakout_confirmation',
      );
    });

    fireEvent.click(screen.getByRole('button', { name: '回调至颈线附近' }));
    await waitFor(() => {
      const filtered = requestedUrls.find((url) => {
        if (!url.includes('/api/v1/scans/scan-001/results')) return false;
        const params = new URL(url, 'http://localhost').searchParams;
        return (
          params.get('watch_label_kinds') === 'pending_breakout_confirmation' &&
          params.get('pattern_types') === 'pure_neckline_bottom,bull_flag'
        );
      });
      expect(filtered).toBeTruthy();
    });
  });

  it('restores new scan results filters, page, and scroll position after returning from detail', async () => {
    const scrollTo = vi.fn();
    Object.defineProperty(window, 'scrollY', { configurable: true, value: 300 });
    Object.defineProperty(window, 'scrollTo', { configurable: true, value: scrollTo });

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
                scan_pattern_types: ['w_bottom'],
                recognition_experiment: 'unified_bull_flag_market',
                source_identity: {},
                pid: 1,
                research_snapshot_date: '2026-12-07',
              }),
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
                scanned: 60,
                total: 60,
                result_count: 60,
                pattern_types: ['w_bottom'],
              }),
          };
        }
        if (url.includes('/api/v1/scans/job-99/results')) {
          const isSecondPage = url.includes('page=2');
          return {
            ok: true,
            status: 200,
            text: async () =>
              JSON.stringify({
                items: [
                  {
                    code: isSecondPage ? '000002' : '000001',
                    kind: 'stock',
                    name: isSecondPage ? '第二页标的' : '第一页标的',
                    action: isSecondPage ? 'CONSIDER_BUY' : 'WATCH',
                    latest_close: 10,
                    latest_date: '2026-12-10',
                    patterns: [],
                  },
                ],
                total: 60,
                page: isSecondPage ? 2 : 1,
                page_size: 50,
                detail_notice: '',
              }),
          };
        }
        return { ok: false, status: 404, text: async () => '{"detail":"not found"}' };
      }),
    );

    renderWorkbench('/scan?tab=new&job_id=job-99');

    await waitFor(() => {
      expect(screen.getByText('第一页标的')).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole('button', { name: '只看可考虑买入' }));
    const nextPageButton = await screen.findByRole('button', { name: '下一页' });
    fireEvent.click(nextPageButton);

    await waitFor(() => {
      expect(screen.getByText('第二页标的')).toBeInTheDocument();
    });
    expect(screen.getByText(/第 2 页/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: '查看 000002 的最新详情' }));
    await waitFor(() => {
      expect(screen.getByLabelText('代码')).toHaveValue('000002');
    });

    fireEvent.click(screen.getByRole('button', { name: '← 返回市场扫描' }));

    await waitFor(() => {
      expect(screen.getByText('第二页标的')).toBeInTheDocument();
    });
    expect(screen.getByRole('button', { name: '只看可考虑买入' })).toHaveAttribute(
      'aria-pressed',
      'true',
    );
    expect(screen.getByText(/第 2 页/)).toBeInTheDocument();
    expect(scrollTo).toHaveBeenCalledWith(0, 300);
  });
});
