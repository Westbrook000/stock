import { describe, expect, it } from 'vitest';
import { patternName } from '../patternCatalog';
import {
  evidenceLabel,
  formatWatchLabelDetail,
  isInternalEvidence,
  patternEndSummary,
  watchLabelClass,
  watchLabels,
} from '../patternEvidence';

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

describe('patternEndSummary', () => {
  it('describes the confirmed structure-exit threshold instead of the legacy 0.5 ATR copy', () => {
    const text = patternEndSummary({
      state: 'invalidated',
      evidence: [
        {
          code: 'joint_lifecycle',
          value: {
            events: [
              {
                kind: 'invalidated',
                date: '2026-12-10',
                occurred_at: '2026-12-10',
                reason: 'close_below_instance_frozen_boundary',
              },
            ],
          },
        },
      ],
    });
    expect(text).toBe('失效 2026-12-10 · 收盘跌破冻结颈线结构退出阈值');
    expect(text).not.toContain('−0.5 ATR');
  });
});

describe('watch labels', () => {
  it('keeps all watch labels, formats their details, and gives each kind a distinct color', () => {
    const watch = {
      pattern_type: 'pure_neckline_bottom',
      timeframe: '1d',
      boundary: 10,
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
    };
    const labels = watchLabels(watch);
    expect(labels.map((label) => label.label_kind)).toEqual([
      'pullback_to_neckline',
      'pullback_to_breakout_bar_low',
    ]);
    expect(formatWatchLabelDetail(labels[0], 10.02)).toBe(
      '颈线 10.000 · 容差 ±0.500（9.500–10.500） · 当前收盘 10.020，高于颈线 0.020',
    );
    expect(formatWatchLabelDetail(labels[1], 9.38)).toBe(
      '突破K线低点 9.700 · 容差 ±0.500（9.200–10.200） · 当前收盘 9.380，低于突破K线低点 0.320',
    );

    const kinds = [
      'pending_breakout_confirmation',
      'pullback_to_neckline',
      'pullback_to_breakout_bar_low',
      'below_boundary_proximity',
    ];
    expect(new Set(kinds.map((kind) => watchLabelClass(kind))).size).toBe(4);
  });

  it('falls back to a legacy label when historical watch rows have no labels array', () => {
    expect(watchLabels({
      pattern_type: 'pure_neckline_bottom',
      boundary: 10,
      distance_atr: 0.5,
    })).toEqual([
      {
        label_kind: 'below_boundary_proximity',
        label: '颈线下2ATR内接近',
        level: 10,
        distance_atr: 0.5,
      },
    ]);
    expect(watchLabels({ pattern_type: 'support_spring', boundary: 10 })[0].label_kind).toBe(
      'pending_breakout_confirmation',
    );
  });
});

describe('watch price hints', () => {
  it('formats pending confirmation and below-boundary hints with concrete prices and no ATR wording', () => {
    expect(
      formatWatchLabelDetail(
        {
          label_kind: 'pending_breakout_confirmation',
          label: '站上颈线待确认',
          level: 10,
          required_close: 10.8,
        },
        10.3,
      ),
    ).toBe('冻结边界 10.000 · 确认价 10.800 · 当前收盘 10.300，距确认价 0.500');
    expect(
      formatWatchLabelDetail(
        {
          label_kind: 'below_boundary_proximity',
          label: '颈线下2ATR内接近',
          level: 7.195,
        },
        6.73,
      ),
    ).toBe('冻结边界 7.195 · 当前收盘 6.730，低于边界 0.465');
    expect(
      formatWatchLabelDetail(
        {
          label_kind: 'pullback_to_neckline',
          label: '回调至颈线附近',
          level: 10,
          tolerance: 0.5,
        },
        undefined,
      ),
    ).toBe('颈线 10.000 · 容差 ±0.500（9.500–10.500）');
    expect(
      formatWatchLabelDetail(
        {
          label_kind: 'pullback_to_neckline',
          label: '回调至颈线附近',
          level: 10,
          tolerance: 0.5,
        },
        10,
      ),
    ).toBe('颈线 10.000 · 容差 ±0.500（9.500–10.500） · 当前收盘 10.000，与颈线持平');
    expect(
      formatWatchLabelDetail({ label_kind: 'pullback_to_breakout_bar_low', level: 9.7 }, 9.8),
    ).not.toContain('ATR');
  });
});

describe('formatInvalidationReference', () => {
  it('formats confirmed main-bottom invalidation reference with concrete prices', async () => {
    const { formatInvalidationReference } = await import('../patternEvidence');
    const text = formatInvalidationReference({
      timeframe: '1w',
      evidence: [
        {
          code: 'invalidation_reference',
          value: {
            boundary_kind: 'frozen_neckline',
            boundary: 5.577681858493427,
            atr14_previous: 0.2767657530379925,
            atr_multiple: 1,
            buffer: 0.2767657530379925,
            dynamic_structure_exit_price: 5.300916105455435,
            structure_exit_floor: 5.1,
            confirmation_close: 6.0,
            floor_fraction: 0.85,
            threshold: 5.300916105455435,
            threshold_basis: 'dynamic',
            buffer_rule: 'previous_atr14',
          },
        },
      ],
    });
    expect(text).toBe(
      '确认后失效参考：收盘跌破 5.30（max(冻结颈线 5.58 − 1×前周 ATR 0.28, 确认日收盘×0.85)，动态结构价生效）',
    );

    const floorText = formatInvalidationReference({
      timeframe: '1d',
      evidence: [
        {
          code: 'invalidation_reference',
          value: {
            boundary_kind: 'frozen_neckline',
            boundary: 5.5777,
            atr14_previous: 0.2768,
            atr_multiple: 1,
            buffer: 0.2768,
            dynamic_structure_exit_price: 5.3009,
            structure_exit_floor: 5.45,
            confirmation_close: 6.4118,
            floor_fraction: 0.85,
            threshold: 5.45,
            threshold_basis: 'floor',
            buffer_rule: 'previous_atr14',
          },
        },
      ],
    });
    expect(floorText).toBe(
      '确认后失效参考：收盘跌破 5.45（max(冻结颈线 5.58 − 1×前日 ATR 0.28, 确认日收盘×0.85)，固定底线生效）',
    );

    expect(
      formatInvalidationReference({
        timeframe: '1d',
        evidence: [
          {
            code: 'invalidation_reference',
            value: {
              boundary_kind: 'breakdown_min_low',
              boundary: 9.5,
              atr14_previous: 0.2,
              buffer: 0.1,
              threshold: 9.4,
              buffer_rule: 'half_previous_atr14',
            },
          },
        ],
      }),
    ).toBe('确认后失效参考：收盘跌破 9.40（破底最低 9.50 − 0.5×前日 ATR 0.20）');

    expect(
      formatInvalidationReference({
        timeframe: '1d',
        evidence: [
          {
            code: 'invalidation_reference',
            value: {
              boundary_kind: 'structure_exit_price',
              boundary: 11.4724,
              threshold: 11.4724,
              buffer: 0,
              buffer_rule: 'fixed_structure_exit',
            },
          },
        ],
      }),
    ).toBe('确认后失效参考：收盘跌破 11.47（结构退出价 11.47）');
    expect(formatInvalidationReference({ evidence: [] })).toBe('');

    expect(
      formatInvalidationReference({
        timeframe: '1w',
        evidence: [
          {
            code: 'invalidation_reference',
            value: {
              boundary_kind: 'dynamic_structure_exit',
              boundary: 12.5,
              atr14_previous: null,
              buffer: 0.02,
              threshold: 12.48,
              buffer_rule: 'max_two_ticks_or_previous_atr14',
            },
          },
        ],
      }),
    ).toBe('确认后失效参考：收盘跌破 12.48（动态上轨 12.50 − max(2跳, 前周 ATR)）');

    expect(
      formatInvalidationReference({
        timeframe: '1d',
        evidence: [
          {
            code: 'invalidation_reference',
            value: {
              boundary_kind: 'dynamic_structure_exit',
              boundary: 9.75,
              atr14_previous: 0.1,
              buffer: 0.1,
              dynamic_structure_exit_price: 9.65,
              structure_exit_floor: 10.115,
              confirmation_close: 11.9,
              floor_fraction: 0.85,
              threshold: 10.115,
              threshold_basis: 'floor',
              buffer_rule: 'max_two_ticks_or_previous_atr14',
            },
          },
        ],
      }),
    ).toBe(
      '确认后失效参考：收盘跌破 10.12（max(动态上轨 9.75 − max(2跳, 前日 ATR 0.10), 确认日收盘×0.85)，固定底线生效）',
    );

    expect(
      formatInvalidationReference({
        timeframe: '1d',
        evidence: [
          {
            code: 'invalidation_reference',
            value: {
              boundary_kind: 'dynamic_structure_exit',
              boundary: 11.53,
              atr14_previous: 0.24,
              buffer: 0.24,
              dynamic_structure_exit_price: 11.29,
              structure_exit_floor: 10.115,
              confirmation_close: 11.9,
              floor_fraction: 0.85,
              threshold: 11.29,
              threshold_basis: 'dynamic',
              buffer_rule: 'max_two_ticks_or_previous_atr14',
            },
          },
        ],
      }),
    ).toBe(
      '确认后失效参考：收盘跌破 11.29（max(动态上轨 11.53 − max(2跳, 前日 ATR 0.24), 确认日收盘×0.85)，动态结构价生效）',
    );
  });
});
