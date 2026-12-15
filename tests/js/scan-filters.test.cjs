const test = require('node:test');
const assert = require('node:assert/strict');
const { filterScanRows } = require('../../caisen/static/scan-filters.js');

const rows = [
  { code: '000001', action: 'CONSIDER_BUY', patterns: [{ pattern_type: 'w_bottom', state: 'confirmed' }] },
  { code: '000002', action: 'WAIT', patterns: [{ pattern_type: 'triangle_bottom', state: 'forming' }] },
  { code: '000003', action: 'CONSIDER_BUY', patterns: [{ pattern_type: 'triangle_bottom', state: 'confirmed' }] },
  { code: '000004', action: 'CONSIDER_BUY', patterns: [{ pattern_type: 'triangle_bottom', state: 'target_reached' }] },
  { code: '000005', action: 'SELL_IF_HELD', patterns: [{ pattern_type: 'false_breakout', state: 'confirmed' }] },
];

test('combines action and active-pattern filters without changing scan order', () => {
  const filtered = filterScanRows(rows, { action: 'CONSIDER_BUY', patternType: 'triangle_bottom' });
  assert.deepEqual(filtered.map(row => row.code), ['000003']);
});

test('filters by an active pattern and ignores terminal historical shapes', () => {
  const filtered = filterScanRows(rows, { patternType: 'triangle_bottom' });
  assert.deepEqual(filtered.map(row => row.code), ['000002', '000003']);
});

test('empty filters preserve all rows and original order', () => {
  assert.deepEqual(filterScanRows(rows), rows);
});

test('a filter with no matches returns an empty list', () => {
  assert.deepEqual(filterScanRows(rows, { action: 'CONSIDER_BUY', patternType: 'bear_flag' }), []);
});

test('filters active support_spring rows and excludes invalidated ones', () => {
  const springRows = [
    { code: '000010', action: 'CONSIDER_BUY', patterns: [{ pattern_type: 'support_spring', state: 'confirmed' }] },
    { code: '000011', action: 'WATCH', patterns: [{ pattern_type: 'support_spring', state: 'forming' }] },
    { code: '000012', action: 'WAIT', patterns: [{ pattern_type: 'support_spring', state: 'invalidated' }] },
  ];
  const filtered = filterScanRows(springRows, { patternType: 'support_spring' });
  assert.deepEqual(filtered.map(r => r.code), ['000010', '000011']);
});

test('excludes expired terminal patterns when filtering by patternType', () => {
  const expiredRows = [
    { code: '000020', action: 'CONSIDER_BUY', patterns: [{ pattern_type: 'bull_flag', state: 'confirmed' }] },
    { code: '000021', action: 'WAIT', patterns: [{ pattern_type: 'bull_flag', state: 'expired' }] },
  ];
  const filtered = filterScanRows(expiredRows, { patternType: 'bull_flag' });
  assert.deepEqual(filtered.map(r => r.code), ['000020']);
});
