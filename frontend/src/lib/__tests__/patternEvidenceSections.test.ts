import { describe, expect, it } from 'vitest';
import { buildPatternEvidenceSections } from '../patternEvidenceSections';

function flatten(pattern: Parameters<typeof buildPatternEvidenceSections>[0]): string {
  return buildPatternEvidenceSections(pattern)
    .flatMap((section) => [section.title, ...section.items.map((item) => `${item.label}:${item.value}`)])
    .join('|');
}

describe('structured recognition evidence', () => {
  it('renders Bull Flag pole, channel, breakout and target sections without debug metadata', () => {
    const pattern = {
      pattern_type: 'bull_flag',
      evidence: [
        {
          code: 'flag_geometry',
          value: {
            pole_lo0_date: '2026-03-23',
            pole_hi0_date: '2026-04-17',
            pole_bars: 18,
            pole_gain_pct: 0.3029,
            pole_er: 0.6667,
            flag_bars: 10,
            correction_ratio: 0.2766,
            channel_width_ratio: 0.2355,
            max_wick_pierce_atr: 0.4827,
            known_at: '2026-05-07',
          },
        },
        {
          code: 'flag_breakout',
          value: {
            date: '2026-05-08',
            close: 9.59,
            frozen_boundary: 8.78,
            required_close: 8.936,
            prior_high: 8.78,
            flag_breakout_stage: 'prior_high_cleared',
            measured_target_locked: false,
            target: 10.48,
          },
        },
        { code: 'recognition_context', value: { engine_version: 'debug-secret' } },
        { code: 'unknown_internal_code', value: { raw: 'should-not-appear' } },
      ],
    };
    const sections = buildPatternEvidenceSections(pattern);
    expect(sections.map((section) => section.title)).toEqual(['旗杆', '旗面', '突破与目标']);
    const raw = flatten(pattern);
    expect(raw).toContain('旗杆区间:2026-03-23 ~ 2026-04-17');
    expect(raw).toContain('旗杆K数:18 根');
    expect(raw).toContain('旗杆涨幅:+30.3%');
    expect(raw).toContain('效率比 ER:0.67');
    expect(raw).toContain('旗面K数:10 根');
    expect(raw).toContain('回撤比例:27.7%');
    expect(raw).toContain('通道宽度比:23.5%');
    expect(raw).toContain('最大影线刺破:0.48 ATR');
    expect(raw).toContain('冻结上轨:8.78');
    expect(raw).toContain('要求收盘:8.94');
    expect(raw).toContain('确认收盘:9.59（2026-05-08）');
    expect(raw).toContain('前高:8.78');
    expect(raw).toContain('测幅目标:10.48');
    expect(raw).toContain('解锁状态:已解锁');
    expect(raw).not.toMatch(/debug-secret|should-not-appear|recognition_context|unknown_internal_code|JSON/);

    const locked = flatten({
      pattern_type: 'bull_flag',
      key_points: { latest_anchor_index: 1021 },
      neckline: { slope: 0, intercept: 8.78 },
      evidence: [
        {
          code: 'flag_geometry',
          value: {
            pole_lo0_date: '2026-03-23',
            pole_hi0_date: '2026-04-17',
            pole_bars: 18,
            flag_bars: 10,
            known_at: '2026-05-07',
          },
        },
        {
          code: 'flag_breakout',
          value: {
            close: 9.1,
            prior_high: 8.78,
            flag_breakout_stage: 'channel_breakout',
            measured_target_locked: true,
          },
        },
      ],
    });
    expect(locked).toContain('冻结上轨:8.78');
    expect(locked).toContain('解锁状态:待破前高解锁');
  });

  it('renders Support Spring floor, breakdown/reclaim evidence, position, and fixed target rule', () => {
    const confirmed = flatten({
      pattern_type: 'support_spring',
      evidence: [
        { code: 'support_floor', value: { floor: 7.23, touch_count: 2 } },
        {
          code: 'spring_reclaim',
          value: {
            breakdown_start_date: '2026-03-19',
            breakdown_min_low: 6.43,
            breakdown_depth_ratio: 0.11065,
            base_duration_days: 78,
            reclaim_date: '2026-03-27',
            reclaim_close: 7.56,
            reclaim_required_close: 7.4166,
          },
        },
        { code: 'low_position', value: { pos_ratio: 0.1408 } },
        {
          code: 'targets',
          value: { prices: [], method: 'fixed_20pct_entry_target', target_fraction: 0.2 },
        },
      ],
    });
    expect(confirmed).toContain('支撑底|支撑底价:7.230|支撑触点数:2 次|基期天数:78 天');
    expect(confirmed).toContain('破底与站回');
    expect(confirmed).toContain('破底起始:2026-03-19');
    expect(confirmed).toContain('破底最低:6.430');
    expect(confirmed).toContain('破底幅度:-11.1%');
    expect(confirmed).toContain('站回要求收盘:7.417');
    expect(confirmed).toContain('站回收盘:7.560（2026-03-27）');
    expect(confirmed).toContain('位置与目标|历史位置:14.1%|目标规则:固定止盈 +20%');

    const forming = flatten({
      pattern_type: 'support_spring',
      evidence: [
        { code: 'support_floor', value: { floor: 7.23, touch_count: 2 } },
        {
          code: 'spring_breakdown',
          value: {
            in_breakdown: true,
            breakdown_start_date: '2026-03-19',
            breakdown_min_low: 6.43,
            breakdown_depth_ratio: 0.11065,
            base_duration_days: 78,
            reclaim_required_close: 7.4166,
            bars_since_breakdown: 2,
            reclaim_window_bars: 25,
          },
        },
      ],
    });
    expect(forming).toContain('破底进度:2 / 25 根K');
    expect(forming).not.toContain('站回收盘');
  });

  it.each(['pure_neckline_bottom', 'triangle_bottom'])(
    'renders %s structure and breakout sections',
    (patternType) => {
      const raw = flatten({
        pattern_type: patternType,
        evidence: [
          {
            code: 'main_structure',
            value: {
              role: 'main',
              first_trough_date: '2026-03-23',
              frozen_at: '2026-10-21',
              frozen_at_index: 1133,
              neckline: { slope: -0.018875, intercept: 29.269125 },
              neckline_independent_test_count: 2,
              low_position: { position_ratio: 0.0864, prepattern_drawdown: 0.3751 },
            },
          },
          {
            code: 'neckline_selection',
            value: {
              independent_tests: [
                { pivot_date: '2026-05-11', coverage_end_index: 1105 },
                { pivot_date: '2026-09-01', coverage_end_index: 1105 },
              ],
              coverage: { end_index: 1133 },
              selected_line: { slope: -0.018875, intercept: 29.269125 },
              line_frozen_at: '2026-09-03',
            },
          },
          {
            code: 'neckline_breakout',
            value: {
              date: '2026-10-22',
              close: 8.95,
              frozen_neckline: 7.88,
              required_close: 8.2,
            },
          },
          { code: 'low_position', value: { position_ratio: 0.0864, prepattern_drawdown: 0.3751 } },
          { code: 'targets', value: { prices: [12.18, 14.77], available: true } },
          { code: 'neckline_selection_debug', value: { secret: 'raw-json' } },
        ],
      });
      expect(raw).toContain('结构与颈线');
      expect(raw).toContain('独立触点数:2 次');
      expect(raw).toContain('触点跨度:113 天');
      expect(raw).toContain('区间位置:8.6%');
      expect(raw).toContain('前高回撤:37.5%');
      expect(raw).toContain('突破与目标');
      expect(raw).toContain('冻结颈线:7.88');
      expect(raw).toContain('要求收盘:8.20');
      expect(raw).toContain('确认收盘:8.95（2026-10-22）');
      expect(raw).toContain('测幅目标:12.18 / 14.77');
      expect(raw).not.toMatch(/secret|raw-json/);
    },
  );
});
