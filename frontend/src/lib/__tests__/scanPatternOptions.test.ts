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
    expect(HISTORY_PATTERN_OPTIONS.includes('w_bottom')).toBe(false);
    expect(HISTORY_PATTERN_OPTIONS.includes('inverse_head_shoulders')).toBe(false);
    expect(patternName({ pattern_type: 'triangle_top', direction: 'bullish' })).toBe('收敛三角形');
  });

  it('getScanPatternOptions excludes retired triangle_top from health scan_pattern_types', () => {
    expect(
      getScanPatternOptions(['pure_neckline_bottom', 'bull_flag', 'triangle_top', 'support_spring']),
    ).toEqual(['pure_neckline_bottom', 'bull_flag', 'support_spring']);
  });

  it('only treats pure_neckline_bottom and triangle_bottom as Main Structures', () => {
    const evidence = [{ code: 'main_structure', value: { role: 'main' } }];
    expect(patternName({ pattern_type: 'pure_neckline_bottom', evidence })).toBe(
      '主结构 · 纯颈线大底',
    );
    expect(patternName({ pattern_type: 'triangle_bottom', evidence })).toBe(
      '主结构 · 收敛三角形底部',
    );
    expect(patternName({ pattern_type: 'w_bottom', evidence })).toBe('w_bottom');
    expect(patternName({ pattern_type: 'inverse_head_shoulders', evidence })).toBe(
      'inverse_head_shoulders',
    );
  });
});
