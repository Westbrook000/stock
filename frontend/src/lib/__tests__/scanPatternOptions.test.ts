import { describe, expect, it } from 'vitest';
import {
  HISTORY_PATTERN_OPTIONS,
  getScanPatternOptions,
  patternName,
} from '../patternCatalog';

describe('scan pattern options', () => {
  it('market scan historyPatterns excludes merged triangle_top option while keeping bull_flag and triangle_bottom', () => {
    expect(HISTORY_PATTERN_OPTIONS.includes('triangle_top')).toBe(false);
    expect(HISTORY_PATTERN_OPTIONS.includes('bull_flag')).toBe(true);
    expect(HISTORY_PATTERN_OPTIONS.includes('triangle_bottom')).toBe(true);
    expect(patternName({ pattern_type: 'triangle_top', direction: 'bullish' })).toBe('收敛三角形');
  });

  it('getScanPatternOptions excludes retired triangle_top from health scan_pattern_types', () => {
    expect(
      getScanPatternOptions(['w_bottom', 'bull_flag', 'triangle_top', 'support_spring']),
    ).toEqual(['w_bottom', 'bull_flag', 'support_spring']);
  });
});
