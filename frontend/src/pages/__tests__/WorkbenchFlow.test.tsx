import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { WorkbenchLayout } from '../../components/WorkbenchLayout';
import { DailyBacktestPage } from '../DailyBacktestPage';
import { DetailPage } from '../DetailPage';
import { ScanPage } from '../ScanPage';

vi.mock('echarts', () => ({
  init: () => ({
    setOption: vi.fn(),
    resize: vi.fn(),
    dispose: vi.fn(),
  }),
  getInstanceByDom: () => null,
}));

function makeBars(count = 30) {
  return Array.from({ length: count }, (_, i) => ({
    date: new Date(Date.UTC(2025, 0, 1 + i)).toISOString().slice(0, 10),
    open: 10,
    high: 10.6,
    low: 9.8,
    close: 10.2,
    volume: 1000,
  }));
}

function renderApp(initialEntry = '/scan') {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[initialEntry]}>
        <Routes>
          <Route element={<WorkbenchLayout />}>
            <Route path="/scan" element={<ScanPage />} />
            <Route path="/detail" element={<DetailPage />} />
            <Route path="/daily-backtest" element={<DailyBacktestPage />} />
          </Route>
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe('AAC Workbench task flow & accessibility', () => {
  beforeEach(() => {
    window.sessionStorage.clear();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('supports scan -> compare drawer -> detail queue -> backtest shape spotlight flow', async () => {
    const bars = makeBars(30);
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
                system: 'caisen',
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
                    action: 'CONSIDER_BUY',
                    latest_close: 12.34,
                    latest_date: '2026-12-10',
                    selected_plan: { planned_risk_pct: 0.08, reward_risk: 2.1, measured_target_price: 15.0 },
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
                  {
                    code: '000002',
                    kind: 'stock',
                    name: '万科A',
                    action: 'WATCH',
                    latest_close: 9.8,
                    latest_date: '2026-12-10',
                    patterns: [
                      {
                        pattern_id: 'p2',
                        pattern_type: 'bull_flag',
                        timeframe: '1d',
                        state: 'forming',
                      },
                    ],
                  },
                ],
                total: 2,
                page: 1,
                page_size: 50,
                detail_notice: '',
              }),
          };
        }
        if (url.includes('/api/v1/analysis')) {
          const isSecond = url.includes('code=000002');
          return {
            ok: true,
            status: 200,
            text: async () =>
              JSON.stringify({
                code: isSecond ? '000002' : '000001',
                kind: 'stock',
                timeframe: '1d',
                _bars: bars,
                _chart_offset: 0,
                chart_is_preview: false,
                patterns: [
                  {
                    pattern_id: isSecond ? 'p2' : 'p1',
                    code: isSecond ? '000002' : '000001',
                    kind: 'stock',
                    timeframe: '1d',
                    pattern_type: isSecond ? 'bull_flag' : 'pure_neckline_bottom',
                    direction: 'bullish',
                    state: 'confirmed',
                    formed_at: bars[5].date,
                    confirmation_date: bars[20].date,
                    key_points: {
                      pivot_1_index: 5,
                      pivot_1_date: bars[5].date,
                      pivot_1: 9.8,
                      pivot_2_index: 12,
                      pivot_2_date: bars[12].date,
                      pivot_2: 10.6,
                      pivot_3_index: 18,
                      pivot_3_date: bars[18].date,
                      pivot_3: 9.9,
                    },
                    evidence: [],
                  },
                ],
                decision: {
                  action: isSecond ? 'WATCH' : 'CONSIDER_BUY',
                  explanation: isSecond ? '关注旗形突破' : '确认突破买入',
                  reason_codes: [],
                  patterns: [],
                  timeframe_conflict: false,
                  rank: { confirmed_timeframes: 1 },
                },
              }),
          };
        }
        if (url.includes('/api/v1/backtests?page=1')) {
          return {
            ok: true,
            status: 200,
            text: async () => JSON.stringify({ items: [], total: 0, page: 1, page_size: 50 }),
          };
        }
        return { ok: false, status: 404, text: async () => '{}' };
      }),
    );

    renderApp('/scan');

    // Skip link & tablist semantics
    expect(screen.getByRole('link', { name: '跳到主内容' })).toHaveAttribute('href', '#main-content');
    expect(screen.getByRole('tablist', { name: '扫描视图切换' })).toBeInTheDocument();
    expect(screen.getByRole('tab', { name: '历史结果' })).toHaveAttribute('aria-selected', 'true');

    await waitFor(() => {
      expect(screen.getByText('平安银行')).toBeInTheDocument();
    });

    // Toggleable action KPI button (click on -> chip visible -> click off)
    const buyKpi = screen.getByRole('button', { name: /可考虑买入/ });
    fireEvent.click(buyKpi);
    expect(buyKpi).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByText('已生效筛选：')).toBeInTheDocument();
    fireEvent.click(buyKpi);
    expect(buyKpi).toHaveAttribute('aria-pressed', 'false');

    // Add to compare drawer & close via Escape
    fireEvent.click(screen.getByRole('button', { name: '加入对比 000001' }));
    fireEvent.click(screen.getByRole('button', { name: '加入对比 000002' }));
    fireEvent.click(screen.getByRole('button', { name: '打开对比' }));
    const dialog = screen.getByRole('dialog');
    expect(dialog).toHaveAttribute('aria-modal', 'true');
    expect(screen.getByText('候选对比（2 / 4）')).toBeInTheDocument();
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();

    // Enter Detail -> verify review queue (1 / 2) and keyboard ] navigation
    fireEvent.click(screen.getByRole('button', { name: '查看 000001 的最新详情' }));
    await waitFor(() => {
      expect(screen.getByText('1 / 2')).toBeInTheDocument();
      expect(screen.getByText('确认突破买入')).toBeInTheDocument();
    });

    // Ensure keyboard shortcut ] is ignored when input is focused
    const codeInput = screen.getByLabelText('代码');
    codeInput.focus();
    fireEvent.keyDown(codeInput, { key: ']' });
    expect(screen.getByText('1 / 2')).toBeInTheDocument();

    // Now trigger ] outside input to advance to 2 / 2
    codeInput.blur();
    fireEvent.keyDown(window, { key: ']' });
    await waitFor(() => {
      expect(screen.getByText('2 / 2')).toBeInTheDocument();
      expect(screen.getByText('关注旗形突破')).toBeInTheDocument();
    });

    // Jump to backtest carrying focused shape
    fireEvent.click(screen.getByRole('button', { name: '回测此形态 →' }));
    await waitFor(() => {
      expect(screen.getByText('聚焦形态：下飘旗形上涨中继')).toBeInTheDocument();
    });
  });

  it('uses non-blocking ConfirmDialog for full data refresh on New Scan tab', async () => {
    const confirmSpy = vi.spyOn(window, 'confirm');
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
        return { ok: true, status: 200, text: async () => '{"items":[],"total":0,"page":1,"page_size":50}' };
      }),
    );

    renderApp('/scan?tab=new');
    fireEvent.click(await screen.findByRole('button', { name: '更新全部行情' }));
    expect(confirmSpy).not.toHaveBeenCalled();
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: '取消' }));
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    confirmSpy.mockRestore();
  });

  it('supports groups.shape fallback, row highlight, and error retry on DailyBacktestPage', async () => {
    let failOnce = true;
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
          return { ok: true, status: 200, text: async () => '{"items":[],"total":0,"page":1,"page_size":50}' };
        }
        if (url.includes('/api/v1/backtests/bt-groups')) {
          if (failOnce) {
            failOnce = false;
            return { ok: false, status: 500, text: async () => '{"detail":"server error"}' };
          }
          return {
            ok: true,
            status: 200,
            text: async () =>
              JSON.stringify({
                job_id: 'bt-groups',
                status: 'completed',
                progress: 1,
                completed: 1000,
                total: 1000,
                summary: { trade_count: 80, win_rate: 0.5 },
                groups: {
                  shape: {
                    pure_neckline_bottom: {
                      trade_count: 30,
                      win_rate: 0.65,
                      avg_return_pct: 0.08,
                      avg_r_multiple: 1.9,
                      take_profit_rate: 0.55,
                      stop_loss_rate: 0.2,
                    },
                  },
                },
              }),
          };
        }
        return { ok: false, status: 404, text: async () => '{}' };
      }),
    );

    renderApp('/daily-backtest?job_id=bt-groups&shape=pure_neckline_bottom');

    await waitFor(() => {
      expect(screen.getByRole('alert')).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole('button', { name: '重试' }));

    await waitFor(() => {
      expect(screen.getByText('当前聚焦')).toBeInTheDocument();
    });
    expect(screen.getAllByText('65.00%').length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText('聚焦形态：纯颈线大底')).toBeInTheDocument();
  });

  it('auto-selects latest backtest run when navigating to /daily-backtest?shape=... without job_id', async () => {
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
                items: [{ job_id: 'bt-latest', status: 'completed', progress: 1, completed: 1000, total: 1000 }],
                total: 1,
                page: 1,
                page_size: 50,
              }),
          };
        }
        if (url.includes('/api/v1/backtests/bt-latest')) {
          return {
            ok: true,
            status: 200,
            text: async () =>
              JSON.stringify({
                job_id: 'bt-latest',
                status: 'completed',
                progress: 1,
                completed: 1000,
                total: 1000,
                summary: {
                  trade_count: 50,
                  by_shape: {
                    pure_neckline_bottom: {
                      trade_count: 18,
                      win_rate: 0.72,
                      avg_return_pct: 0.09,
                      avg_r_multiple: 2.2,
                      take_profit_rate: 0.6,
                      stop_loss_rate: 0.15,
                    },
                  },
                },
              }),
          };
        }
        return { ok: false, status: 404, text: async () => '{}' };
      }),
    );

    renderApp('/daily-backtest?shape=pure_neckline_bottom');

    await waitFor(() => {
      expect(screen.getByText('当前聚焦')).toBeInTheDocument();
    });
    expect(screen.getAllByText('72.00%').length).toBeGreaterThanOrEqual(1);
  });

  it('persists pattern_id=none on reload and restores default pattern on click', async () => {
    const bars = makeBars(30);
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
        if (url.includes('/api/v1/analysis')) {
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
                patterns: [
                  {
                    pattern_id: 'p1',
                    code: '000001',
                    kind: 'stock',
                    timeframe: '1d',
                    pattern_type: 'pure_neckline_bottom',
                    direction: 'bullish',
                    state: 'confirmed',
                    formed_at: bars[5].date,
                    confirmation_date: bars[20].date,
                    key_points: {
                      pivot_1_index: 5,
                      pivot_1_date: bars[5].date,
                      pivot_1: 9.8,
                      pivot_2_index: 12,
                      pivot_2_date: bars[12].date,
                      pivot_2: 10.6,
                      pivot_3_index: 18,
                      pivot_3_date: bars[18].date,
                      pivot_3: 9.9,
                    },
                    evidence: [],
                  },
                ],
                decision: {
                  action: 'CONSIDER_BUY',
                  explanation: '确认突破',
                  reason_codes: [],
                  patterns: [],
                  timeframe_conflict: false,
                  rank: { confirmed_timeframes: 1 },
                },
              }),
          };
        }
        return { ok: false, status: 404, text: async () => '{}' };
      }),
    );

    renderApp('/detail?code=000001&kind=stock&timeframe=1d&pattern_id=none');

    await waitFor(() => {
      expect(screen.getByRole('button', { name: '定位到默认形态' })).toBeInTheDocument();
    });
    expect(screen.getByText('当前图示：仅显示行情')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: '定位到默认形态' }));
    await waitFor(() => {
      expect(screen.queryByRole('button', { name: '定位到默认形态' })).not.toBeInTheDocument();
    });
  });

  it('hydrates shared compare URL in a fresh session without sessionStorage', async () => {
    const bars = makeBars(20);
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
        if (url.includes('/api/v1/scans?page=1')) {
          return { ok: true, status: 200, text: async () => '{"items":[],"total":0,"page":1,"page_size":50}' };
        }
        if (url.includes('/api/v1/analysis')) {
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
                patterns: [],
                decision: {
                  action: 'CONSIDER_BUY',
                  explanation: '买入',
                  reason_codes: [],
                  patterns: [],
                  selected_plan: { planned_risk_pct: 0.08, reward_risk: 2.5 },
                  timeframe_conflict: false,
                  rank: { confirmed_timeframes: 1 },
                },
              }),
          };
        }
        return { ok: false, status: 404, text: async () => '{}' };
      }),
    );

    renderApp('/scan?compare=stock:000001');
    fireEvent.click(await screen.findByRole('button', { name: '打开对比' }));
    await waitFor(() => {
      expect(screen.getByText('2.50R')).toBeInTheDocument();
    });
  });

  it('toggles curated quality preset, scopes quality reset, shows smart chips, and avoids nested labels', async () => {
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
                system: 'caisen',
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
        if (url.includes('/api/v1/scans?page=1')) {
          return {
            ok: true,
            status: 200,
            text: async () =>
              JSON.stringify({
                items: [
                  {
                    run_id: 'scan-q1',
                    status: 'completed',
                    scanned: 1,
                    total: 1,
                    created_at: '2026-12-10T10:00:00',
                    inventory: { stock_count: 1, etf_count: 0 },
                    params: { timeframes: ['1d'] },
                  },
                ],
                total: 1,
                page: 1,
                page_size: 50,
              }),
          };
        }
        if (url.includes('/api/v1/scans/scan-q1/results')) {
          return {
            ok: true,
            status: 200,
            text: async () =>
              JSON.stringify({ items: [], total: 0, page: 1, page_size: 50, detail_notice: '' }),
          };
        }
        return { ok: false, status: 404, text: async () => '{}' };
      }),
    );

    const { container } = renderApp('/scan?tab=history&run_id=scan-q1&action=CONSIDER_BUY');

    const buyBtn = await screen.findByRole('button', { name: /^可考虑买入/ });
    expect(buyBtn).toHaveAttribute('aria-pressed', 'true');

    // Single unified <details> panel on History tab
    const detailsEls = container.querySelectorAll('details');
    expect(detailsEls).toHaveLength(1);
    expect(detailsEls[0].querySelector('summary')).toHaveTextContent(/高级筛选与质量阈值/);

    // Zero nested <label> elements (WCAG fix)
    expect(container.querySelectorAll('label label')).toHaveLength(0);

    // 严格小于 disabled when 旗面回撤 is empty
    const exclusiveCheckbox = screen.getByRole('checkbox', { name: '严格小于' });
    expect(exclusiveCheckbox).toBeDisabled();

    // Activate 优质精选 -> aria-pressed=true, single summary chip
    const presetBtn = screen.getByRole('button', { name: '优质精选' });
    expect(presetBtn).toHaveAttribute('aria-pressed', 'false');
    fireEvent.click(presetBtn);
    await waitFor(() => {
      expect(presetBtn).toHaveAttribute('aria-pressed', 'true');
    });
    expect(screen.getByRole('button', { name: /质量：优质精选/ })).toBeInTheDocument();

    // Second click on 优质精选 toggles OFF quality filters ONLY (keeps 可考虑买入)
    fireEvent.click(presetBtn);
    await waitFor(() => {
      expect(presetBtn).toHaveAttribute('aria-pressed', 'false');
    });
    expect(screen.queryByRole('button', { name: /质量：优质精选/ })).not.toBeInTheDocument();
    expect(buyBtn).toHaveAttribute('aria-pressed', 'true');

    // Activate preset again, then edit one threshold -> preset deactivates & individual chip appears
    fireEvent.click(presetBtn);
    await waitFor(() => expect(presetBtn).toHaveAttribute('aria-pressed', 'true'));
    const bottomDaysInput = screen.getByPlaceholderText('365');
    fireEvent.change(bottomDaysInput, { target: { value: '180' } });
    fireEvent.blur(bottomDaysInput);
    await waitFor(() => {
      expect(presetBtn).toHaveAttribute('aria-pressed', 'false');
      expect(screen.getByRole('button', { name: /大底形成 ≥ 180天/ })).toBeInTheDocument();
    });

    // 清空质量筛选 clears ONLY quality params, keeping action=CONSIDER_BUY
    fireEvent.click(screen.getByRole('button', { name: '清空质量筛选' }));
    await waitFor(() => {
      expect(screen.queryByRole('button', { name: /大底形成 ≥ 180天/ })).not.toBeInTheDocument();
    });
    expect(buyBtn).toHaveAttribute('aria-pressed', 'true');

    // Race check: typing then immediately clicking 优质精选 must NOT be clobbered after 350ms
    fireEvent.change(bottomDaysInput, { target: { value: '999' } });
    fireEvent.click(presetBtn);
    await new Promise((resolve) => window.setTimeout(resolve, 400));
    expect(presetBtn).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByRole('button', { name: /质量：优质精选/ })).toBeInTheDocument();
  });

  it('announces scan run deletion success via dismissible aria-live status banner', async () => {
    let deleted = false;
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
        if (url.includes('/api/v1/scans/scan-del') && method === 'DELETE') {
          deleted = true;
          return {
            ok: true,
            status: 200,
            text: async () => JSON.stringify({ run_id: 'scan-del', deleted: true }),
          };
        }
        if (url.includes('/api/v1/scans?page=1')) {
          return {
            ok: true,
            status: 200,
            text: async () =>
              JSON.stringify({
                items: deleted
                  ? []
                  : [
                      {
                        run_id: 'scan-del',
                        status: 'completed',
                        scanned: 10,
                        total: 10,
                        created_at: '2026-12-10T10:00:00',
                        inventory: { stock_count: 10, etf_count: 0 },
                        params: { timeframes: ['1d'] },
                      },
                    ],
                total: deleted ? 0 : 1,
                page: 1,
                page_size: 50,
              }),
          };
        }
        if (url.includes('/results')) {
          return {
            ok: true,
            status: 200,
            text: async () =>
              JSON.stringify({ items: [], total: 0, page: 1, page_size: 50, detail_notice: '' }),
          };
        }
        return { ok: false, status: 404, text: async () => '{}' };
      }),
    );

    renderApp('/scan?tab=history&run_id=scan-del');
    const delBtn = await screen.findByRole('button', { name: '删除任务' });
    await waitFor(() => expect(delBtn).not.toBeDisabled());
    fireEvent.click(delBtn);
    fireEvent.click(screen.getByRole('button', { name: '确认删除' }));

    await waitFor(() => {
      expect(screen.getByText(/已删除扫描任务/)).toBeInTheDocument();
    });
    const statusBanner = screen.getByText(/已删除扫描任务/).closest('[role="status"]');
    expect(statusBanner).toHaveAttribute('aria-live', 'polite');
    fireEvent.click(screen.getByRole('button', { name: '关闭删除提示' }));
    expect(screen.queryByText(/已删除扫描任务/)).not.toBeInTheDocument();
  });
});
