import { describe, expect, it } from 'vitest';
import { filterScanRows, type FilterableScanRow } from '../scanFilters';

const rows: Array<FilterableScanRow & { code: string }> = [
  { code: '000001', action: 'CONSIDER_BUY', patterns: [{ pattern_type: 'pure_neckline_bottom', state: 'confirmed' }] },
  { code: '000002', action: 'WAIT', patterns: [{ pattern_type: 'triangle_bottom', state: 'forming' }] },
  { code: '000003', action: 'CONSIDER_BUY', patterns: [{ pattern_type: 'triangle_bottom', state: 'confirmed' }] },
  { code: '000004', action: 'CONSIDER_BUY', patterns: [{ pattern_type: 'triangle_bottom', state: 'target_reached' }] },
  { code: '000005', action: 'SELL_IF_HELD', patterns: [{ pattern_type: 'false_breakout', state: 'confirmed' }] },
];

describe('filterScanRows', () => {
  it('combines action and active-pattern filters without changing scan order', () => {
    const filtered = filterScanRows(rows, { action: 'CONSIDER_BUY', patternType: 'triangle_bottom' });
    expect(filtered.map((row) => row.code)).toEqual(['000003']);
  });

  it('filters by an active pattern and ignores terminal historical shapes', () => {
    const filtered = filterScanRows(rows, { patternType: 'triangle_bottom' });
    expect(filtered.map((row) => row.code)).toEqual(['000002', '000003']);
  });

  it('empty filters preserve all rows and original order', () => {
    expect(filterScanRows(rows)).toEqual(rows);
  });

  it('a filter with no matches returns an empty list', () => {
    expect(filterScanRows(rows, { action: 'CONSIDER_BUY', patternType: 'bear_flag' })).toEqual([]);
  });

  it('filters active support_spring rows and excludes invalidated ones', () => {
    const springRows = [
      { code: '000010', action: 'CONSIDER_BUY', patterns: [{ pattern_type: 'support_spring', state: 'confirmed' }] },
      { code: '000011', action: 'WATCH', patterns: [{ pattern_type: 'support_spring', state: 'forming' }] },
      { code: '000012', action: 'WAIT', patterns: [{ pattern_type: 'support_spring', state: 'invalidated' }] },
    ];
    const filtered = filterScanRows(springRows, { patternType: 'support_spring' });
    expect(filtered.map((r) => r.code)).toEqual(['000010', '000011']);
  });

  it('excludes expired terminal patterns when filtering by patternType', () => {
    const expiredRows = [
      { code: '000020', action: 'CONSIDER_BUY', patterns: [{ pattern_type: 'bull_flag', state: 'confirmed' }] },
      { code: '000021', action: 'WAIT', patterns: [{ pattern_type: 'bull_flag', state: 'expired' }] },
    ];
    const filtered = filterScanRows(expiredRows, { patternType: 'bull_flag' });
    expect(filtered.map((r) => r.code)).toEqual(['000020']);
  });
});
