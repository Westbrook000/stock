import { describe, expect, it } from 'vitest';
import { renderFixedBacktestReport } from '../fixedBacktestReport';

describe('fixedBacktestReport', () => {
  it('renders trades and escapes untrusted pattern labels', () => {
    const html = renderFixedBacktestReport({
      summary: {
        security_timeframe_accounts: 1,
        trade_count: 1,
        signal_count: 1,
        distinct_traded_patterns: 1,
        overlapping_multi_pattern_signals: 0,
      },
      groups: [],
      patterns: [],
      trades: [
        {
          code: 'AAA',
          kind: 'stock',
          timeframe: '1d',
          pattern_labels: ['<img src=x>'],
          signal_date: '2024-01-01',
          entry_date: '2024-01-02',
          entry_price: 10,
          exit_date: '2024-01-03',
          exit_price: 9.2,
          exit_reason: 'stop_loss',
          pnl: -800,
          pattern_ids: ['p1'],
        },
      ],
    });
    expect(html).toMatch(/止损/);
    expect(html).toMatch(/&lt;img src=x&gt;/);
    expect(html).not.toMatch(/<img src=x>/);
  });

  it('translates display labels without changing source enums', () => {
    const html = renderFixedBacktestReport({
      summary: {
        security_timeframe_accounts: 1,
        trade_count: 1,
        signal_count: 1,
        distinct_traded_patterns: 1,
        overlapping_multi_pattern_signals: 0,
        equal_initial_cash_portfolio: {
          starting_capital: 100000,
          metrics: { profit_factor: 1.2 },
        },
      },
      groups: [
        { dimension: 'kind', value: 'stock', trade_count: 1, win_rate: 1, net_pnl: 10, profit_factor: 1.2 },
        { dimension: 'shape', value: 'pure_neckline_bottom', trade_count: 1, win_rate: 1, net_pnl: 10, profit_factor: 1.2 },
      ],
      patterns: [],
      results: [],
      trades: [
        {
          code: 'AAA',
          kind: 'etf',
          timeframe: '1d',
          pattern_types: ['pure_neckline_bottom'],
          signal_date: '2024-01-01',
          entry_date: '2024-01-02',
          entry_price: 10,
          exit_date: '2024-01-03',
          exit_price: 9.2,
          exit_reason: 'stop_loss',
          pnl: -800,
          pattern_ids: ['p1'],
        },
      ],
    });
    expect(html).toMatch(/盈利因子/);
    expect(html).toMatch(/股票/);
    expect(html).toMatch(/ETF/);
    expect(html).toMatch(/日线/);
    expect(html).toMatch(/纯颈线大底/);
    expect(html).toMatch(/止损/);
    expect(html).not.toMatch(/stock|pure_neckline_bottom|stop_loss|\b1d\b/);
  });

  it('explains measured target entry refusals and overshoot exits', () => {
    const reasons = [
      'missing_measured_target',
      'measured_target_not_above_entry',
      'measured_target_already_passed',
    ];
    const html = renderFixedBacktestReport({
      summary: {},
      groups: [],
      patterns: [],
      results: [],
      trades: reasons.map((exit_reason) => ({
        code: 'AAA',
        kind: 'stock',
        timeframe: '1d',
        signal_date: '2024-01-01',
        entry_date: '2024-01-02',
        entry_price: 10,
        exit_date: '2024-01-03',
        exit_price: 10,
        exit_reason,
        pnl: 0,
      })),
    });
    expect(html).toMatch(/缺少可用形态测算目标/);
    expect(html).toMatch(/测算目标不高于实际入场价/);
    expect(html).toMatch(/测算目标已越过，次日开盘退出/);
  });
});
