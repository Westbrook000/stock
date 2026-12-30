import { describe, expect, it } from 'vitest';
import {
  CURATED_QUALITY_PRESET,
  breakoutStatus,
  buildScanResultsQuery,
  decodeMiniCandles,
  buildQualityFilterChips,
  isCuratedQualityPreset,
  formatPatternQualityLine,
  historyPatterns,
  thumbnailPattern,
} from '../scanResults';

describe('scanResults helpers', () => {
  it('scan result query sends display filters to the paged result endpoint', () => {
    const query = new URLSearchParams(
      buildScanResultsQuery({
        page: 3,
        action: 'CONSIDER_BUY',
        patternTypes: ['pure_neckline_bottom', 'triangle_bottom'],
        watchLabelKinds: ['pullback_to_neckline', 'pending_breakout_confirmation'],
      }),
    );
    expect(query.get('page')).toBe('3');
    expect(query.get('sort')).toBe('rank');
    expect(query.get('order')).toBe('asc');
    expect(query.get('action')).toBe('CONSIDER_BUY');
    expect(query.get('pattern_types')).toBe('pure_neckline_bottom,triangle_bottom');
    expect(query.get('watch_label_kinds')).toBe(
      'pullback_to_neckline,pending_breakout_confirmation',
    );
  });

  it('scan result query leaves optional filters empty when showing all results', () => {
    const query = new URLSearchParams(buildScanResultsQuery({ page: 1 }));
    expect(query.get('page')).toBe('1');
    expect(query.has('action')).toBe(false);
    expect(query.has('pattern_types')).toBe(false);
    expect(query.has('watch_label_kinds')).toBe(false);
  });

  it('history shows one representative per timeframe and keeps the actual signal', () => {
    const buy = { pattern_id: 'buy', timeframe: '1d', state: 'confirmed', confirmation_date: '2026-11-20' };
    const duplicate = { pattern_id: 'duplicate', timeframe: '1d', state: 'forming', formed_at: '2026-11-21' };
    const weekly = {
      pattern_id: 'weekly',
      timeframe: '1w',
      state: 'forming',
      formed_at: '2026-11-01',
      is_main_structure: true,
    };
    const history = { pattern_id: 'ended', timeframe: '1w', state: 'invalidated', formed_at: '2026-11-19' };
    const row = {
      action: 'CONSIDER_BUY',
      selected_plan: { pattern_id: 'buy' },
      patterns: [...Array(100).fill(duplicate), history, weekly, buy],
    };

    expect(historyPatterns(row)).toEqual([buy, weekly]);
    expect(historyPatterns({ ...row, patterns: [history] })).toEqual([]);
    expect(historyPatterns({ ...row, action: 'WATCH', watch: [{ pattern_id: 'duplicate' }] })).toEqual([
      duplicate,
      weekly,
    ]);
  });

  it('scan representatives follow the selected shape and requested timeframe', () => {
    const row = {
      patterns: [
        { pattern_type: 'pure_neckline_bottom', timeframe: '1d', state: 'confirmed', confirmation_date: '2026-12-01' },
        {
          pattern_type: 'bull_flag',
          timeframe: '1d',
          state: 'forming',
          formed_at: '2026-12-02',
          breakout_attempt: {
            state: 'waiting_confirmation',
            started_at: '2026-12-08',
            required_close: 10.5,
          },
        },
        { pattern_type: 'triangle_top', timeframe: '1w', state: 'forming', formed_at: '2026-11-01' },
      ],
    };

    expect(historyPatterns(row, { patternTypes: ['bull_flag'], timeframes: ['1d'] })).toEqual([
      row.patterns[1],
    ]);
  });

  it('scan status exposes frozen pending price and terminal attempt outcome', () => {
    expect(
      breakoutStatus({
        breakout_attempt: {
          state: 'waiting_confirmation',
          started_at: '2026-12-08',
          required_close: 10.5,
        },
      }),
    ).toBe('待确认 · 首次越界 2026-12-08 · 冻结确认价 10.500');
    expect(
      breakoutStatus({
        breakout_attempt: {
          state: 'confirmed',
          started_at: '2026-12-05',
          confirmed_at: '2026-12-09',
          required_close: 11.8,
        },
      }),
    ).toBe('已确认 · 2026-12-05 · 冻结确认价 11.800');
    expect(
      breakoutStatus({
        breakout_attempt: {
          state: 'confirmed',
          required_close: 11.8,
        },
      }),
    ).toBe('已确认 · 日期未记录 · 冻结确认价 11.800');
    expect(breakoutStatus({ breakout_attempt: { state: 'cancelled' } })).toBe('尝试已取消');
    expect(
      breakoutStatus({
        breakout_attempt: { state: 'waiting_confirmation', required_close: null },
      }),
    ).toBe('待确认 · 首次越界 日期未记录 · 冻结确认价 —');
    expect(breakoutStatus({})).toBe('');
  });

  it('compact candle coordinates decode in OHLC drawing order', () => {
    const encoded = btoa(String.fromCharCode(10, 25, 0, 255, 25, 20, 14, 30));
    expect(decodeMiniCandles(encoded)).toEqual([
      { open: 10, close: 25, low: 0, high: 255 },
      { open: 25, close: 20, low: 14, high: 30 },
    ]);
    const oversized = btoa(String.fromCharCode(...new Array(100).fill(0)));
    expect(decodeMiniCandles(oversized)).toEqual([]);
  });

  it('thumbnailPattern prioritizes decision_pattern for matching filters', () => {
    const first = { pattern_type: 'pure_neckline_bottom', timeframe: '1d', decision_pattern: false };
    const preferred = { pattern_type: 'bull_flag', timeframe: '1d', decision_pattern: true };
    expect(thumbnailPattern({ patterns: [first, preferred] }, ['pure_neckline_bottom', 'bull_flag'], '1d')).toEqual(
      preferred,
    );
  });

  it('builds quality preset query params and formats per-pattern quality lines', () => {
    const qs = buildScanResultsQuery({
      page: 1,
      sort: 'formation_days',
      order: 'desc',
      ...CURATED_QUALITY_PRESET,
    });
    expect(qs).toContain('min_bottom_formation_days=365');
    expect(qs).toContain('min_annualized_slope=-0.10');
    expect(qs).toContain('max_bottom_position_ratio=0.35');
    expect(qs).toContain('min_bottom_touch_count=3');
    expect(qs).toContain('max_spring_position_ratio=0.25');
    expect(qs).toContain('min_spring_touch_count=2');
    expect(qs).not.toContain('min_spring_formation_days');
    expect(qs).toContain('max_correction_ratio=0.25');
    expect(qs).toContain('max_correction_ratio_exclusive=true');
    expect(qs).toContain('max_channel_width_ratio=0.25');
    expect(qs).not.toContain('min_volume_ratio');

    expect(
      formatPatternQualityLine({
        pattern_type: 'pure_neckline_bottom',
        quality: {
          formation_days: 412,
          annualized_slope: -0.042,
          position_ratio: 0.18,
          touch_count: 3,
          volume_ratio: 1.8,
        },
      }),
    ).toBe('412天 · 斜率 -4.2%/年 · 位阶 18% · 3触点 · 量比 1.8x');

    expect(
      formatPatternQualityLine({
        pattern_type: 'support_spring',
        quality: { position_ratio: 0.14, touch_count: 2, formation_days: 95 },
      }),
    ).toBe('位阶 14% · 2触点 · 95天');

    expect(
      formatPatternQualityLine({
        pattern_type: 'bull_flag',
        quality: { correction_ratio: 0.19, channel_width_ratio: 0.17, pole_gain_pct: 0.24, pole_er: 0.78 },
      }),
    ).toBe('回撤 19% · 宽度 17% · 杆涨 +24% · ER 0.78');
  });

  it('historyPatterns falls back to decision_pattern when selected_plan omits pattern_id', () => {
    const formingBottom = {
      pattern_id: 'pnb-1',
      pattern_type: 'pure_neckline_bottom',
      timeframe: '1d',
      state: 'forming',
      decision_pattern: false,
      formed_at: '2026-12-01',
    };
    const confirmedFlag = {
      pattern_id: 'flg-1',
      pattern_type: 'bull_flag',
      timeframe: '1d',
      state: 'confirmed',
      decision_pattern: true,
      formed_at: '2026-11-01',
      confirmation_date: '2026-12-02',
    };
    const picked = historyPatterns(
      {
        action: 'CONSIDER_BUY',
        selected_plan: {},
        patterns: [formingBottom, confirmedFlag],
      },
      { timeframes: ['1d'], patternTypes: ['pure_neckline_bottom', 'bull_flag'] },
    );
    expect(picked.map((p) => p.pattern_id)).toEqual(['pnb-1', 'flg-1']);
    expect(picked.find((p) => p.pattern_id === 'flg-1')?.decision_pattern).toBe(true);
  });

  it('compares preset numerically and formats IEEE-754 ratios cleanly in chips', () => {
    expect(
      isCuratedQualityPreset({
        ...CURATED_QUALITY_PRESET,
        min_annualized_slope: '-0.1',
        max_channel_width_ratio: '0.250',
      }),
    ).toBe(true);

    const chips = buildQualityFilterChips(
      { max_bottom_position_ratio: '0.29', min_pole_gain_pct: '0.14' },
      () => {},
    );
    expect(chips.map((c) => c.label)).toEqual(['大底位阶 ≤ 29%', '旗杆涨幅 ≥ 14%']);
  });

  it('includes max_touch_gap_ratio in curated preset, query builder, and preset comparison', () => {
    expect(CURATED_QUALITY_PRESET.max_touch_gap_ratio).toBe('0.72');
    const query = new URLSearchParams(
      buildScanResultsQuery({
        page: 1,
        sort: 'max_touch_gap_ratio',
        order: 'asc',
        qualityFilters: { max_touch_gap_ratio: '0.72' },
      }),
    );
    expect(query.get('max_touch_gap_ratio')).toBe('0.72');
    expect(query.get('sort')).toBe('max_touch_gap_ratio');
    expect(query.get('order')).toBe('asc');

    expect(
      isCuratedQualityPreset({
        ...CURATED_QUALITY_PRESET,
        max_touch_gap_ratio: '0.80',
      }),
    ).toBe(false);
    expect(
      isCuratedQualityPreset({
        ...CURATED_QUALITY_PRESET,
        max_touch_gap_ratio: '',
      }),
    ).toBe(false);
  });
});
