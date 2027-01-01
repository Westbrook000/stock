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

  it('filters pattern lists by current timeframe, keeps historical selection flow, and navigates back to scan', async () => {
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
    const dailyPattern = {
      ...weeklyPattern,
      pattern_id: 'active-d-1',
      timeframe: '1d',
      state: 'confirmed',
      evidence: [],
    };

    const baseResponse = {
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
      patterns: [dailyPattern, weeklyPattern],
      decision: {
        action: 'WAIT',
        explanation: '等待有效突破',
        reason_codes: ['no_confirmed_actionable_pattern'],
        patterns: [dailyPattern, weeklyPattern],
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
        text: async () => JSON.stringify({ ...baseResponse, timeframe: tf }),
      };
    });
    vi.stubGlobal('fetch', fetchMock);

    renderDetail();

    await waitFor(() => {
      expect(screen.getAllByText('查看识别依据')).toHaveLength(1);
    });
    // Daily page only shows daily patterns; weekly historical pattern is hidden.
    expect(screen.getAllByText('查看识别依据')).toHaveLength(1);
    expect(screen.queryByText(/已结束的历史形态/)).not.toBeInTheDocument();

    // Switching to weekly shows only the weekly pattern.
    fireEvent.click(screen.getByRole('button', { name: '周线' }));
    await waitFor(() => {
      expect(screen.getByText(/周线 · 纯颈线大底，目标已达/)).toBeInTheDocument();
    });
    expect(screen.getByText(/已结束的历史形态（1）/)).toBeInTheDocument();
    expect(screen.getAllByText('查看识别依据')).toHaveLength(1);
    expect(screen.queryByText(/日线 · 纯颈线大底，价格确认/)).not.toBeInTheDocument();

    // Click 查看该形态 on the weekly historical pattern.
    fireEvent.click(screen.getByRole('button', { name: '查看该形态' }));
    await waitFor(() => {
      expect(
        fetchMock.mock.calls.some(
          ([url]) => String(url).includes('timeframe=1w') && String(url).includes('code=000001'),
        ),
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
                name: '1',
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
    await waitFor(() => expect(screen.getByText('暂无形态')).toBeInTheDocument());
    expect(screen.getByTestId('detail-symbol-label').textContent).toBe('000001');

    fireEvent.click(screen.getByRole('button', { name: '更新当前行情' }));

    await waitFor(() => {
      expect(screen.getByText(/行情更新完成：成功 1 个，失败 0 个/)).toBeInTheDocument();
    });
    expect(analysisCalls).toBeGreaterThanOrEqual(2);
    expect(screen.getAllByText(/AkShare Sina daily history/).length).toBeGreaterThanOrEqual(2);
  });

  it('shows the resolved stock name with its code in the page header', async () => {
    const bars = makeBars(20);
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes('/api/v1/analysis')) {
          return {
            ok: true,
            status: 200,
            text: async () =>
              JSON.stringify({
                code: '000001',
                kind: 'stock',
                name: '平安银行',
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
        if (url.includes('/api/v1/health')) {
          return {
            ok: true,
            status: 200,
            text: async () =>
              JSON.stringify({
                status: 'ok',
                rule_version: 'test',
                research_snapshot_date: '2026-01-01',
              }),
          };
        }
        throw new Error(`Unexpected fetch: ${url}`);
      }),
    );

    renderDetail();

    await waitFor(() => {
      expect(screen.getByTestId('detail-symbol-label')).toHaveTextContent('平安银行（000001）');
    });
  });
});

describe('DetailPage optimization behaviors', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  function stubAnalysis(payload: unknown) {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes('/api/v1/analysis')) {
          return { ok: true, status: 200, text: async () => JSON.stringify(payload) };
        }
        if (url.includes('/api/v1/health')) {
          return {
            ok: true,
            status: 200,
            text: async () => JSON.stringify({ status: 'ok', rule_version: 'test', research_snapshot_date: '2026-01-01' }),
          };
        }
        throw new Error(`Unexpected fetch: ${url}`);
      }),
    );
  }

  function analysisPayload(overrides: Record<string, unknown> = {}) {
    const bars = makeBars(30);
    return {
      code: '001313',
      kind: 'stock',
      timeframe: '1d',
      _bars: bars,
      _chart_offset: 0,
      chart_is_preview: false,
      data_quality: { quality_status: 'insufficient' },
      strategy_version: 'daily_four_patterns_measured_target_v2',
      target_method: 'signal_pattern_first_measured_target',
      display_derivation_version: 'v1',
      recognition_experiment: 'baseline',
      timeframe_comparison: {
        requested: '1d',
        other_timeframe: '1w',
        other_confirmed_patterns: [],
        conflict: true,
      },
      patterns: [],
      decision: {
        action: 'WAIT',
        explanation: '等待',
        reason_codes: [],
        patterns: [],
        data_warnings: [
          '1w: weekly calendar uses observed-Friday fallback; holiday sessions are not verified',
          '1d: rejected 2 malformed OHLCV row(s)',
        ],
        timeframe_conflict: true,
        rank: { confirmed_timeframes: 0 },
      },
      ...overrides,
    };
  }

  it('groups tiered top alerts and removes noise/chart-note/volume boilerplate', async () => {
    const bars = makeBars(30);
    const flag = {
      pattern_id: 'flag-1',
      code: '001313',
      kind: 'stock',
      timeframe: '1d',
      pattern_type: 'bull_flag',
      direction: 'bullish',
      state: 'confirmed',
      formed_at: bars[2].date,
      formation_start: bars[2].date,
      formation_end: bars[10].date,
      formation_bars: 9,
      confirmation_date: bars[12].date,
      key_points: {
        pivot_1_index: 2,
        pivot_1_date: bars[2].date,
        pivot_1: 6.43,
        pivot_2_index: 6,
        pivot_2_date: bars[6].date,
        pivot_2: 8.78,
        pivot_3_index: 9,
        pivot_3_date: bars[9].date,
        pivot_3: 8.13,
        latest_anchor_index: 10,
      },
      neckline: { slope: 0, intercept: 8.78 },
      evidence: [
        {
          code: 'flag_geometry',
          value: {
            pole_lo0_date: bars[2].date,
            pole_hi0_date: bars[6].date,
            pole_bars: 5,
            pole_gain_pct: 0.3,
            pole_er: 0.8,
            flag_bars: 4,
            correction_ratio: 0.25,
            channel_width_ratio: 0.2,
            max_wick_pierce_atr: 0.4,
            known_at: bars[10].date,
          },
        },
        {
          code: 'flag_breakout',
          value: {
            date: bars[12].date,
            close: 9.1,
            frozen_boundary: 8.78,
            required_close: 8.94,
            prior_high: 8.78,
            flag_breakout_stage: 'channel_breakout',
            measured_target_locked: true,
          },
        },
        { code: 'unknown_debug_payload', value: { secret: 'raw-json-should-not-render' } },
      ],
    };
    const payload = analysisPayload({ patterns: [flag], decision: { ...analysisPayload().decision, patterns: [flag] } });
    stubAnalysis(payload);

    renderDetail('/detail?code=001313&kind=stock&timeframe=1d&pattern_id=flag-1');

    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent('当前行情数据不足，暂不用于正式判断');
    });
    const alerts = screen.getByLabelText('详情提示');
    expect(alerts).toHaveTextContent('日线：剔除 2 条无效 OHLCV 记录');
    expect(alerts).toHaveTextContent(
      '下飘旗形已收盘突破通道上轨，等待收盘站上前高 8.78以解锁测幅目标',
    );
    expect(alerts).not.toHaveTextContent('observed-Friday');
    expect(screen.queryByText(/日线与周线方向冲突/)).not.toBeInTheDocument();
    expect(screen.queryByText(/量能仅作辅助/)).not.toBeInTheDocument();
    expect(screen.queryByText(/显示 \d+ \/ \d+ 根/)).not.toBeInTheDocument();
    const evidenceSummary = screen.getByText('查看识别依据');
    expect(evidenceSummary.closest('details')).not.toHaveAttribute('open');
    fireEvent.click(evidenceSummary);
    expect(evidenceSummary.closest('details')).toHaveAttribute('open');
    expect(screen.getByText('旗杆区间')).toBeInTheDocument();
    expect(screen.getAllByText(/形成 .* ~ .*（9根K）/).length).toBeGreaterThanOrEqual(2);
    expect(screen.queryByText(/引擎 |规则集 |raw-json-should-not-render|unknown_debug_payload/)).not.toBeInTheDocument();
  });

  it('collapses all pattern evidence by default and expands on click', async () => {
    const bars = makeBars(30);
    const base = {
      code: '001313',
      kind: 'stock',
      timeframe: '1d',
      direction: 'bullish',
      state: 'confirmed',
      formed_at: bars[2].date,
      formation_start: bars[2].date,
      formation_end: bars[10].date,
      formation_bars: 9,
      confirmation_date: bars[12].date,
      key_points: {
        pivot_1_index: 2,
        pivot_1_date: bars[2].date,
        pivot_1: 6.43,
        pivot_2_index: 6,
        pivot_2_date: bars[6].date,
        pivot_2: 8.78,
        pivot_3_index: 9,
        pivot_3_date: bars[9].date,
        pivot_3: 8.13,
        latest_anchor_index: 10,
      },
      neckline: { slope: 0, intercept: 7.23 },
      evidence: [],
    };
    const flag = {
      ...base,
      pattern_id: 'flag-1',
      pattern_type: 'bull_flag',
      evidence: [{ code: 'flag_geometry', value: { pole_lo0_date: bars[2].date, pole_hi0_date: bars[6].date, known_at: bars[10].date, pole_bars: 5, pole_gain_pct: 0.3, pole_er: 0.8, flag_bars: 4, correction_ratio: 0.25, channel_width_ratio: 0.2, max_wick_pierce_atr: 0.4 } }],
    };
    const spring = {
      ...base,
      pattern_id: 'spring-1',
      pattern_type: 'support_spring',
      evidence: [
        { code: 'support_floor', value: { floor: 7.23, touch_count: 2 } },
        { code: 'spring_reclaim', value: { breakdown_start_date: bars[8].date, breakdown_min_low: 6.43, breakdown_depth_ratio: 0.11, base_duration_days: 78, reclaim_date: bars[12].date, reclaim_close: 7.56, reclaim_required_close: 7.42 } },
      ],
    };
    stubAnalysis(
      analysisPayload({
        data_quality: { quality_status: 'usable' },
        decision: {
          action: 'WAIT',
          explanation: '等待',
          reason_codes: [],
          patterns: [flag, spring],
          data_warnings: [],
          timeframe_conflict: false,
          rank: { confirmed_timeframes: 0 },
        },
        patterns: [flag, spring],
      }),
    );

    renderDetail('/detail?code=001313&kind=stock&timeframe=1d&pattern_id=flag-1');

    await waitFor(() => expect(screen.getAllByText('查看识别依据')).toHaveLength(2));
    const summaries = screen.getAllByText('查看识别依据');
    expect(summaries[0].closest('details')).not.toHaveAttribute('open');
    expect(summaries[1].closest('details')).not.toHaveAttribute('open');
    fireEvent.click(summaries[0]);
    expect(summaries[0].closest('details')).toHaveAttribute('open');
    expect(screen.getByText('旗杆')).toBeInTheDocument();
    expect(screen.getByText('支撑底价').closest('details')).toBe(summaries[1].closest('details'));
    expect(screen.getByText('支撑底价').closest('details')).not.toHaveAttribute('open');
  });

  it('renders baseline bull flag fixed structure exit invalidation reference', async () => {
    const bars = makeBars(30);
    const flag = {
      pattern_id: 'flag-floor',
      code: '001313',
      kind: 'stock',
      timeframe: '1d',
      pattern_type: 'bull_flag',
      direction: 'bullish',
      state: 'confirmed',
      formed_at: bars[2].date,
      formation_start: bars[2].date,
      formation_end: bars[10].date,
      formation_bars: 9,
      confirmation_date: bars[12].date,
      key_points: {
        pivot_1_index: 2,
        pivot_1_date: bars[2].date,
        pivot_1: 6.43,
        pivot_2_index: 6,
        pivot_2_date: bars[6].date,
        pivot_2: 8.78,
        pivot_3_index: 9,
        pivot_3_date: bars[9].date,
        pivot_3: 8.13,
        latest_anchor_index: 10,
      },
      neckline: { slope: 0, intercept: 8.78 },
      evidence: [
        {
          code: 'flag_geometry',
          value: {
            pole_lo0_date: bars[2].date,
            pole_hi0_date: bars[6].date,
            known_at: bars[10].date,
            pole_bars: 5,
            pole_gain_pct: 0.3,
            pole_er: 0.8,
            flag_bars: 4,
            correction_ratio: 0.25,
            channel_width_ratio: 0.2,
            max_wick_pierce_atr: 0.4,
          },
        },
        {
          code: 'invalidation_reference',
          value: {
            boundary_kind: 'structure_exit_price',
            boundary: 11.4724,
            threshold: 11.4724,
            buffer: 0.0,
            buffer_rule: 'fixed_structure_exit',
          },
        },
      ],
    };
    stubAnalysis(
      analysisPayload({
        data_quality: { quality_status: 'usable' },
        patterns: [flag],
        decision: {
          ...analysisPayload().decision,
          patterns: [flag],
        },
      }),
    );

    renderDetail('/detail?code=001313&kind=stock&timeframe=1d&pattern_id=flag-floor');

    await waitFor(() => {
      expect(
        screen.getByText('确认后失效参考：收盘跌破 11.47（结构退出价 11.47）'),
      ).toBeInTheDocument();
    });
  });
});

describe('DetailPage watch labels', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('renders every colored watch label with level and tolerance details', async () => {
    const bars = makeBars(20);
    const response = {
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
        action: 'WATCH',
        explanation:
          '突破后回调至颈线附近，观察回踩企稳；突破后回调至突破K线低点附近，观察回踩企稳。',
        reason_codes: [
          'post_breakout_pullback_to_neckline',
          'post_breakout_pullback_to_breakout_low',
        ],
        patterns: [
          {
            pattern_id: 'w-1',
            code: '000001',
            kind: 'stock',
            pattern_type: 'pure_neckline_bottom',
            direction: 'bullish',
            state: 'confirmed',
            timeframe: '1d',
            formed_at: '2025-01-02',
            confirmation_date: '2025-01-10',
            neckline: { slope: 0, intercept: 10 },
            key_points: {
              pivot_1_index: 2,
              pivot_1_date: bars[2].date,
              pivot_1: 9.5,
              pivot_2_index: 8,
              pivot_2_date: bars[8].date,
              pivot_2: 10,
              first_trough_index: 2,
              latest_anchor_index: 8,
            },
            evidence: [
              {
                code: 'invalidation_reference',
                value: {
                  boundary_kind: 'frozen_neckline',
                  boundary: 6.0,
                  atr14_previous: 0.2768,
                  atr_multiple: 2.5,
                  buffer: 0.692,
                  dynamic_structure_exit_price: 5.308,
                  structure_exit_floor: 5.2,
                  confirmation_close: 6.1176,
                  floor_fraction: 0.85,
                  threshold: 5.308,
                  threshold_basis: 'dynamic',
                  buffer_rule: 'previous_atr14',
                },
              },
            ],
          },
          {
            pattern_id: 'w-2',
            code: '000001',
            kind: 'stock',
            pattern_type: 'pure_neckline_bottom',
            direction: 'bullish',
            state: 'confirmed',
            timeframe: '1d',
            formed_at: '2025-01-02',
            confirmation_date: '2025-01-11',
            neckline: { slope: 0, intercept: 10.5 },
            key_points: {
              pivot_1_index: 3,
              pivot_1_date: bars[3].date,
              pivot_1: 9.5,
              pivot_2_index: 9,
              pivot_2_date: bars[9].date,
              pivot_2: 10.5,
              first_trough_index: 3,
              latest_anchor_index: 9,
            },
            evidence: [],
          },
        ],
        timeframe_conflict: false,
        rank: { confirmed_timeframes: 0 },
        watch: [
          {
            pattern_id: 'w-1',
            pattern_type: 'pure_neckline_bottom',
            timeframe: '1d',
            observed_date: '2025-01-20',
            boundary: 10,
            close: 10.02,
            distance_atr: 0.02,
            labels: [
              {
                label_kind: 'pullback_to_neckline',
                label: '回调至颈线附近',
                level: 10,
                tolerance: 0.5,
                distance_atr: 0.02,
              },
              {
                label_kind: 'pullback_to_breakout_bar_low',
                label: '回调至突破K线低点附近',
                level: 9.7,
                tolerance: 0.5,
                distance_atr: 0.32,
              },
            ],
          },
        ],
      },
    };
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes('/api/v1/analysis')) {
          return { ok: true, status: 200, text: async () => JSON.stringify(response) };
        }
        if (url.includes('/api/v1/health')) {
          return {
            ok: true,
            status: 200,
            text: async () => JSON.stringify({ status: 'ok', rule_version: 'test', research_snapshot_date: '2026-01-01' }),
          };
        }
        return { ok: false, status: 404, text: async () => '{"detail":"not found"}' };
      }),
    );

    renderDetail();

    await waitFor(() => {
      expect(screen.getAllByText('查看识别依据')).toHaveLength(2);
    });
    const pullbackNeckline = screen.getByText('回调至颈线附近', { selector: 'span' });
    const pullbackLow = screen.getByText('回调至突破K线低点附近', { selector: 'span' });
    expect(pullbackNeckline).toHaveAttribute('data-label-kind', 'pullback_to_neckline');
    expect(pullbackNeckline.className).toContain('bg-violet-50');
    expect(pullbackLow).toHaveAttribute('data-label-kind', 'pullback_to_breakout_bar_low');
    expect(pullbackLow.className).toContain('bg-teal-50');

    const matchedCard = pullbackNeckline.closest('article');
    expect(matchedCard).not.toBeNull();
    expect(matchedCard).toBe(pullbackLow.closest('article'));
    expect(matchedCard).toHaveTextContent(
      '回调至颈线附近：颈线 10.000 · 容差 ±0.500（9.500–10.500） · 当前收盘 10.020，高于颈线 0.020',
    );
    expect(matchedCard).toHaveTextContent(
      '回调至突破K线低点附近：突破K线低点 9.700 · 容差 ±0.500（9.200–10.200） · 当前收盘 10.020，高于突破K线低点 0.320',
    );
    expect(matchedCard).toHaveTextContent(
      '确认后失效参考：收盘跌破 5.31（max(冻结颈线 6.00 − 2.5×前日 ATR 0.28, 确认日收盘×0.85)，动态结构价生效）',
    );
    expect(matchedCard).not.toHaveTextContent('距水平');

    const decisionCard = screen.getByText(/原因：/).closest('section');
    expect(decisionCard).not.toBeNull();
    expect(decisionCard).toHaveTextContent(
      '突破后回调至颈线附近，观察回踩企稳；突破后回调至突破K线低点附近，观察回踩企稳。',
    );
    expect(decisionCard?.textContent).not.toMatch(/。；|；。|。。|；；/);
    expect(decisionCard?.querySelector('[data-label-kind]')).toBeNull();
    expect(decisionCard).not.toHaveTextContent('容差');
    expect(decisionCard).not.toHaveTextContent('颈线 10.000');
    const cards = screen.getAllByRole('article');
    expect(cards).toHaveLength(2);
    const unmatchedCard = cards.find((card) => card !== matchedCard);
    expect(unmatchedCard).not.toHaveTextContent('回调至颈线附近');
    expect(unmatchedCard).not.toHaveTextContent('回调至突破K线低点附近');
  });

  it('identifies when an overall WATCH signal comes from another timeframe than the chart', async () => {
    const bars = makeBars(40);
    const dailyPattern = {
      pattern_id: 'daily-neckline-forming',
      code: '002780',
      kind: 'stock',
      timeframe: '1d',
      pattern_type: 'pure_neckline_bottom',
      direction: 'bullish',
      state: 'forming',
      formed_at: bars[5].date,
      confirmation_date: null,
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
      evidence: [],
    };
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        const tf = url.includes('timeframe=1w') ? '1w' : '1d';
        return {
          ok: true,
          status: 200,
          text: async () =>
            JSON.stringify({
              code: '002780',
              kind: 'stock',
              timeframe: tf,
              _bars: bars,
              _chart_offset: 0,
              chart_is_preview: false,
              strategy_version: 'daily_four_patterns_measured_target_v2',
              target_method: 'signal_pattern_first_measured_target',
              display_derivation_version: 'v1',
              recognition_experiment: 'baseline',
              patterns: tf === '1d' ? [dailyPattern] : [],
              decision: {
                action: 'WATCH',
                explanation: '收盘已站上冻结边界，等待达到冻结确认价。',
                reason_codes: ['pending_breakout_confirmation'],
                patterns: [dailyPattern],
                watch: [
                  {
                    pattern_id: 'weekly-spring',
                    timeframe: '1w',
                    pattern_type: 'support_spring',
                    observed_date: '2026-12-11',
                    boundary: 11.83,
                    close: 12.7,
                    labels: [
                      {
                        label_kind: 'pending_breakout_confirmation',
                        label: '站上颈线待确认',
                        level: 11.83,
                        required_close: 12.8327,
                      },
                    ],
                  },
                ],
                timeframe_conflict: false,
                rank: { confirmed_timeframes: 0 },
              },
            }),
        };
      }),
    );

    renderDetail('/detail?code=002780&kind=stock&timeframe=1d');

    await waitFor(() => {
      expect(screen.getByText(/周线信号：收盘已站上冻结边界/)).toBeInTheDocument();
    });
    expect(screen.getByText(/当前为日线视图；该信号来自周线/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: '周线' }));
    await waitFor(() => {
      expect(screen.queryByText(/当前为日线视图/)).not.toBeInTheDocument();
      expect(
        screen.getByText('收盘已站上冻结边界，等待达到冻结确认价。'),
      ).toBeInTheDocument();
    });
  });

  it('keeps second pattern selected after the 300ms debounced viewport URL sync fires', async () => {
    const bars = makeBars(40);
    const pat1 = {
      pattern_id: 'p-1',
      code: '159838',
      kind: 'etf',
      timeframe: '1d',
      pattern_type: 'pure_neckline_bottom',
      direction: 'bullish',
      state: 'forming',
      formed_at: bars[2].date,
      key_points: {
        pivot_1_index: 2,
        pivot_1_date: bars[2].date,
        pivot_1: 10.6,
        pivot_2_index: 8,
        pivot_2_date: bars[8].date,
        pivot_2: 10.5,
        pivot_3_index: 15,
        pivot_3_date: bars[15].date,
        pivot_3: 10.4,
      },
      evidence: [],
    };
    const pat2 = {
      pattern_id: 'p-2',
      code: '159838',
      kind: 'etf',
      timeframe: '1d',
      pattern_type: 'pure_neckline_bottom',
      direction: 'bullish',
      state: 'confirmed',
      formed_at: bars[18].date,
      confirmation_date: bars[35].date,
      key_points: {
        pivot_1_index: 18,
        pivot_1_date: bars[18].date,
        pivot_1: 10.6,
        pivot_2_index: 25,
        pivot_2_date: bars[25].date,
        pivot_2: 10.5,
        pivot_3_index: 35,
        pivot_3_date: bars[35].date,
        pivot_3: 10.4,
      },
      evidence: [],
    };

    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({
        ok: true,
        status: 200,
        text: async () =>
          JSON.stringify({
            code: '159838',
            kind: 'etf',
            timeframe: '1d',
            _bars: bars,
            _chart_offset: 0,
            chart_is_preview: false,
            strategy_version: 'daily_four_patterns_measured_target_v2',
            target_method: 'signal_pattern_first_measured_target',
            display_derivation_version: 'v1',
            recognition_experiment: 'unified_bull_flag_market',
            timeframe_comparison: {
              requested: '1d',
              other_timeframe: '1w',
              other_confirmed_patterns: [],
              conflict: false,
            },
            patterns: [pat1, pat2],
            decision: {
              action: 'WAIT',
              explanation: '等待有效突破',
              reason_codes: [],
              patterns: [pat1, pat2],
              timeframe_conflict: false,
              rank: { confirmed_timeframes: 0 },
            },
          }),
      })),
    );

    renderDetail('/detail?code=159838&kind=etf&timeframe=1d');

    await waitFor(() => {
      expect(screen.getByRole('button', { name: '定位到该形态' })).toBeInTheDocument();
      expect(screen.getByRole('button', { name: '查看该形态' })).toBeInTheDocument();
    });

    // Click the second pattern card's button
    fireEvent.click(screen.getByRole('button', { name: '查看该形态' }));

    // Immediately switches to p-2
    expect(screen.getAllByRole('button', { name: '定位到该形态' })).toHaveLength(1);
    const secondCardBtnBefore = screen.getByRole('button', { name: '定位到该形态' });
    expect(secondCardBtnBefore.closest('article')?.textContent).toContain('价格确认');

    // Wait past the 300ms debounced viewport URL sync timer
    await new Promise((resolve) => window.setTimeout(resolve, 450));

    // Bug: stale searchParams closure overwrote pattern_id and snapped back to p-1!
    const selectedBtnAfter = screen.getByRole('button', { name: '定位到该形态' });
    expect(selectedBtnAfter.closest('article')?.textContent).toContain('价格确认');
  });

});
