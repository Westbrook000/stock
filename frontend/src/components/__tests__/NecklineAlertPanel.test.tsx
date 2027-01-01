import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { NecklineAlertPanel } from '../NecklineAlertPanel';
import { AlertPoolPage } from '../../pages/AlertPoolPage';

const mockFetchRecs = vi.fn();
const mockFetchPool = vi.fn();
const mockFetchMonitor = vi.fn();
const mockSetMonitorEnabled = vi.fn();
const mockSaveMonitorSymbol = vi.fn();
const mockDeleteMonitorSymbol = vi.fn();
const mockEnroll = vi.fn();
const mockEnrollBatch = vi.fn();
const mockRemove = vi.fn();
const mockUpdateConfig = vi.fn();

vi.mock('../../api/caisenApi', () => ({
  fetchNecklineRecommendations: (...args: unknown[]) => mockFetchRecs(...args),
  fetchAlertPool: (...args: unknown[]) => mockFetchPool(...args),
  fetchUnifiedMonitorPool: (...args: unknown[]) => mockFetchMonitor(...args),
  setMonitorEnabled: (...args: unknown[]) => mockSetMonitorEnabled(...args),
  saveMonitorSymbol: (...args: unknown[]) => mockSaveMonitorSymbol(...args),
  deleteMonitorSymbol: (...args: unknown[]) => mockDeleteMonitorSymbol(...args),
  enrollAlertPoolSymbol: (...args: unknown[]) => mockEnroll(...args),
  enrollAlertPoolBatch: (...args: unknown[]) => mockEnrollBatch(...args),
  removeAlertPoolSymbol: (...args: unknown[]) => mockRemove(...args),
  updateAlertPoolConfig: (...args: unknown[]) => mockUpdateConfig(...args),
}));

function renderPanel() {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <MemoryRouter>
        <NecklineAlertPanel runId="run_1" />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe('NecklineAlertPanel', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockFetchRecs.mockResolvedValue({
      run_id: 'run_1',
      latest_date: '2026-12-24',
      has_frozen_snapshots: true,
      config: {
        confirmed_use_curated_filter: false,
        watch_use_curated_filter: true,
        watch_max_distance_atr: 2.0,
        buffer_pct: 0.005,
        expire_trading_days: 10,
        min_bottom_formation_days: 365,
        min_annualized_slope: -0.1,
        max_bottom_position_ratio: 0.35,
        min_bottom_touch_count: 3,
      },
      confirmed_pullback: [
        {
          run_id: 'run_1',
          code: '605080',
          kind: 'stock',
          name: '浙江自然',
          action: 'CONSIDER_BUY',
          mode: 'confirmed_pullback',
          latest_date: '2026-12-24',
          entry_price: 24.0,
          stop_price: 22.08,
          structure_exit_price: 20.4,
          measured_target_price: 30.0,
          pullback_upper_edge: 23.45,
          geometry: {
            thumbnail: {
              close: [[0, 150], [255, 200]],
              lines: [[[20, 170], [255, 130]]],
              anchors: [[20, 170], [180, 140]],
              events: [[230, 185]],
            },
            neckline_anchors: [
              { date: '2025-03-10', price: 26.2 },
              { date: '2026-11-18', price: 23.4 },
            ],
            structure_bottom_price: 18.5,
          },
        },
      ],
      pre_breakout_watch: [
        {
          run_id: 'run_1',
          code: '000100',
          kind: 'stock',
          name: '优质待突破',
          action: 'WATCH',
          mode: 'pre_breakout_watch',
          latest_date: '2026-12-24',
          trigger_upper_price: 10.05,
          distance_atr: 0.65,
        },
      ],
      raw_confirmed_pullback: [],
      raw_pre_breakout_watch: [],
    });
    mockFetchPool.mockResolvedValue({ total: 0, items: [] });
    mockFetchMonitor.mockResolvedValue({
      reachable: true,
      enabled: false,
      schedule_summary: '每 60 秒',
      data_source: 'auto',
      total: 2,
      items: [
        {
          code: '515450',
          name: '红利低波ETF',
          upper: null,
          lower: 1.488,
          enabled: true,
          note: '手动监控',
          source: 'manual',
          sync_status: 'manual',
        },
        {
          code: '600999',
          name: '托管标的',
          upper: 12.5,
          lower: null,
          enabled: true,
          note: '[Caisen 待突破·非收盘确认]',
          source: 'caisen_watch',
          sync_status: 'synced',
        },
      ],
    });
    mockSetMonitorEnabled.mockResolvedValue({ ok: true, enabled: true });
    mockSaveMonitorSymbol.mockResolvedValue({ ok: true, code: '600519' });
    mockDeleteMonitorSymbol.mockResolvedValue({ ok: true, code: '515450' });
    mockEnroll.mockResolvedValue({ code: '605080', sync_status: 'synced' });
    mockEnrollBatch.mockResolvedValue({ run_id: 'run_1', enrolled: [{ code: '605080' }], conflicts: [] });
    mockUpdateConfig.mockResolvedValue({
      confirmed_use_curated_filter: false,
      watch_use_curated_filter: true,
      watch_max_distance_atr: 2.0,
      buffer_pct: 0.01,
      expire_trading_days: 10,
      min_bottom_formation_days: 365,
      min_annualized_slope: -0.1,
      max_bottom_position_ratio: 0.35,
      min_bottom_touch_count: 3,
    });
  });

  it('renders thumbnails, drawing anchors, unified monitor pool, and supports full management actions', async () => {
    renderPanel();

    expect(await screen.findByText(/浙江自然（605080）/)).toBeInTheDocument();
    expect(screen.getByText(/颈线：25-03-10\(26.20\) → 26-11-18\(23.40\) · 底 18.50/)).toBeInTheDocument();
    expect(screen.getByRole('img', { name: /纯颈线大底/ })).toBeInTheDocument();
    expect(screen.getByText(/红利低波ETF（515450）/)).toBeInTheDocument();
    expect(screen.getByText('手动添加')).toBeInTheDocument();
    expect(screen.getByText('Caisen · 待突破')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: '启用监控' }));
    await waitFor(() => expect(mockSetMonitorEnabled).toHaveBeenCalledWith(true));

    fireEvent.click(screen.getByRole('button', { name: /一键批量纳入今日推荐/ }));
    await waitFor(() => expect(mockEnrollBatch).toHaveBeenCalledWith({ run_id: 'run_1', enrolled_via: 'web' }));

    fireEvent.click(screen.getByRole('button', { name: '+ 手动添加标的' }));
    fireEvent.change(screen.getByPlaceholderText('6位代码'), { target: { value: '600519' } });
    fireEvent.click(screen.getByRole('button', { name: '保存添加' }));
    await waitFor(() => expect(mockSaveMonitorSymbol).toHaveBeenCalledWith('600519', expect.objectContaining({ name: '600519' })));

    const enrollButtons = screen.getAllByRole('button', { name: '纳入提醒池' });
    fireEvent.click(enrollButtons[0]);
    await waitFor(() => expect(mockEnroll).toHaveBeenCalledWith({ code: '605080', run_id: 'run_1', enrolled_via: 'web' }));

    fireEvent.click(screen.getByRole('button', { name: '保存配置' }));
    await waitFor(() => expect(mockUpdateConfig).toHaveBeenCalledTimes(1));
  });

  it('renders dedicated AlertPoolPage header with query run_id', async () => {
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter initialEntries={['/alert-pool?run_id=run_1']}>
          <AlertPoolPage />
        </MemoryRouter>
      </QueryClientProvider>,
    );

    expect(screen.getByRole('heading', { name: '颈线提醒池' })).toBeInTheDocument();
    expect(await screen.findByText(/浙江自然（605080）/)).toBeInTheDocument();
  });
});
