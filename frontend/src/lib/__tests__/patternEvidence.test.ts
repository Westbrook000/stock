import { describe, expect, it } from 'vitest';
import { patternName } from '../patternCatalog';
import { evidenceLabel, isInternalEvidence } from '../patternEvidence';

describe('patternEvidence', () => {
  it('renders concise Chinese pattern quality evidence using observed dates before confirmation', () => {
    const mature = evidenceLabel({
      code: 'structure_duration',
      value: {
        start_date: '2025-01-01',
        observed_date: '2025-05-01',
        duration_days: 120,
        first_valid_break_date: '2025-05-01',
        eligible: true,
      },
    });
    expect(mature).toMatch(/结构起点 2025-01-01 → 首次突破 2025-05-01/);
    expect(mature).toMatch(/持续 120 天 · 超过3自然月/);

    const pending = evidenceLabel({
      code: 'structure_duration',
      value: {
        start_date: '2025-01-01',
        observed_date: '2025-04-15',
        duration_days: 104,
        first_valid_break_date: null,
        eligible: true,
      },
    });
    expect(pending).toMatch(/观察日 2025-04-15/);
    expect(pending).toMatch(/尚未突破/);
    expect(pending).not.toMatch(/首次突破 2025-04-15/);
  });

  it('explains low-position and drawdown evidence percentiles, thresholds, and passing branch', () => {
    const position = evidenceLabel({
      code: 'low_position',
      value: {
        position_ratio: 0.25,
        position_pass: true,
        drawdown_pass: false,
        passed: true,
      },
    });
    expect(position).toMatch(/区间位置 25\.0%（门槛≤30%）/);
    expect(position).toMatch(/通过分支：历史价格低位/);

    const drawdown = evidenceLabel({
      code: 'prepattern_drawdown',
      value: {
        high: 100,
        drawdown: 0.35,
        threshold: 0.3,
        passed: true,
      },
    });
    expect(drawdown).toMatch(/前高 100\.00 · 回撤 35\.0%（门槛≥30\.0%，通过）/);
    expect(evidenceLabel({ code: 'pattern_quality_pass', value: true })).toBe('形态质量门槛：通过');
    expect(evidenceLabel({ code: 'first_valid_break', value: '2025-05-01' })).toBe(
      '首次有效突破：2025-05-01',
    );
  });

  it('renders Chinese labels for bullish triangle_top and V2/V8 geometry evidence', () => {
    expect(patternName({ pattern_type: 'triangle_top', direction: 'bullish' })).toBe('收敛三角形');
    expect(patternName({ pattern_type: 'triangle_top', direction: 'bearish' })).toBe('收敛三角形头部');

    const flagEv = evidenceLabel({
      code: 'flag_geometry',
      value: {
        version: 'v2',
        pole_bars: 12,
        pole_gain_pct: 0.2,
        pole_er: 0.85,
        flag_bars: 8,
        correction_ratio: 0.35,
        channel_width_ratio: 0.14,
      },
    });
    expect(flagEv).toMatch(/旗形通道 V2/);
    expect(flagEv).toMatch(/ER 0\.85/);

    const triEv = evidenceLabel({
      code: 'triangle_geometry',
      value: {
        version: 'v8',
        rally_bars: 15,
        rally_gain_pct: 0.24,
        rally_er: 0.8,
        wedge_bars: 16,
        convergence_at_frozen: 0.62,
        base_width: 1.6,
      },
    });
    expect(triEv).toMatch(/收敛三角形 V8/);
    expect(triEv).toMatch(/收敛度 62\.0%/);
  });

  it('silently ignores unknown codes and never falls back to raw JSON debug output', () => {
    expect(evidenceLabel({ code: 'unknown_internal_code', value: { secret: 'raw' } })).toBe('');
    expect(evidenceLabel({ code: 'unknown_internal_code', value: 42 })).toBe('');
    expect(evidenceLabel({ code: 'pattern_quality_pass', value: false })).toBe('形态质量门槛：未通过');
  });

  it('filters internal position-history and cache evidence entries', () => {
    expect(
      isInternalEvidence({
        code: 'position_history_cache',
        value: { _position_history: true, dates: [1, 2] },
      }),
    ).toBe(true);
    expect(
      isInternalEvidence({
        code: 'quality_evidence',
        value: { _cache: [1, 2] },
      }),
    ).toBe(true);
  });
});
