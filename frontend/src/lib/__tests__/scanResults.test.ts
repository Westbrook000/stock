import { describe, expect, it } from 'vitest';
import {
  breakoutStatus,
  buildScanResultsQuery,
  decodeMiniCandles,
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
});
