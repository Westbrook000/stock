import { describe, expect, it } from 'vitest';
import {
  formatFirstConfirmation,
  formatFormationSpan,
  formatPatternTerminal,
} from '../patternFormation';
import { formatChartPatternSummary, type PatternLike } from '../patternChart';

describe('Formation Span and status formatting', () => {
  it('formats canonical formation span, first confirmation, and terminal state', () => {
    const pattern: PatternLike = {
      pattern_type: 'bull_flag',
      state: 'invalidated',
      formed_at: '2026-03-23',
      formation_start: '2026-03-23',
      formation_end: '2026-05-07',
      formation_bars: 30,
      confirmation_date: '2026-05-08',
      evidence: [
        {
          code: 'joint_lifecycle',
          value: {
            canonical_confirmation_date: '2026-05-08',
            invalidated_at: '2026-06-10',
          },
        },
      ],
    };
    expect(formatFormationSpan(pattern)).toBe('形成 2026-03-23 ~ 2026-05-07（30根K）');
    expect(formatFirstConfirmation(pattern)).toBe('首次确认 2026-05-08');
    expect(formatPatternTerminal(pattern)).toBe('失效');

    const summary = formatChartPatternSummary(pattern);
    expect(summary).toContain('形成 2026-03-23 ~ 2026-05-07（30根K）');
    expect(summary).toContain('首次确认 2026-05-08');
    expect(summary).toContain('失效');
    expect(summary).not.toContain('边界冻结');

    const pending: PatternLike = {
      pattern_type: 'triangle_bottom',
      state: 'forming',
      formed_at: '2026-03-23',
      formation_start: '2026-03-23',
      formation_end: '2026-10-21',
      formation_bars: 142,
    };
    expect(formatFirstConfirmation(pending)).toBe('首次确认 待确认');
    expect(formatPatternTerminal(pending)).toBe('');

    const target: PatternLike = {
      pattern_type: 'pure_neckline_bottom',
      state: 'target_reached',
      formed_at: '2025-03-27',
      formation_start: '2025-03-27',
      formation_end: '2025-12-11',
      formation_bars: 175,
      confirmation_date: '2026-05-08',
      evidence: [{ code: 'target_reached', value: { date: '2026-06-18', price: 12.2 } }],
    };
    expect(formatPatternTerminal(target)).toBe('目标达成 2026-06-18');
    expect(formatChartPatternSummary(target)).toContain('目标达成 2026-06-18');
  });
});
