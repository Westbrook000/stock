import { describe, expect, it } from 'vitest';
import { buildDetailAlerts } from '../detailAlerts';

describe('detail alert tiers', () => {
  it('groups blocking errors, substantive warnings, preview mode, and selected pattern progress', () => {
    const alerts = buildDetailAlerts({
      isError: true,
      errorMessage: 'network down',
      geometryError: '缺少该历史形态对应的K线或结构点',
      data: {
        timeframe: '1w',
        chart_is_preview: true,
        data_quality: {
          quality_status: 'insufficient',
          warnings: ['rejected 3 malformed OHLCV row(s)'],
        },
        decision: {
          data_warnings: [
            '1d: unverified price discontinuity split 2 segment(s)',
            '1w: weekly calendar uses observed-Friday fallback; holiday sessions are not verified',
            '1w: rejected 3 malformed OHLCV row(s)',
          ],
        },
      },
      selectedPattern: {
        pattern_type: 'support_spring',
        evidence: [
          {
            code: 'spring_breakdown',
            value: {
              in_breakdown: true,
              reclaim_required_close: 7.42,
              bars_since_breakdown: 2,
              reclaim_window_bars: 25,
            },
          },
        ],
      },
    });
    expect(alerts.filter((item) => item.severity === 'red').map((item) => item.message)).toEqual([
      '分析失败：network down',
      '形态几何解析失败：缺少该历史形态对应的K线或结构点',
      '当前行情数据不足，暂不用于正式判断',
    ]);
    expect(alerts.filter((item) => item.severity === 'amber').map((item) => item.message)).toEqual([
      '周线为预览数据，不产生正式信号',
      '周线：剔除 3 条无效 OHLCV 记录',
    ]);
    expect(alerts.filter((item) => item.severity === 'blue').map((item) => item.message)).toEqual([
      '水平破底翻破底观察中，等待收盘站回 7.420（已破底 2/25 根K）',
    ]);
  });

  it('never escalates timeframe conflict, calendar noise, or chart notes', () => {
    const alerts = buildDetailAlerts({
      isError: false,
      data: {
        timeframe: '1d',
        chart_is_preview: false,
        data_quality: { quality_status: 'usable' },
        decision: {
          timeframe_conflict: true,
          data_warnings: [
            '1w: weekly calendar uses observed-Friday fallback; holiday sessions are not verified',
            '1w: rejected 2 malformed OHLCV row(s)',
            '1d: verified exchange calendar unavailable; weekly bars are preview-only',
            '1d: 成交量单位或复权口径尚未核验',
          ],
        },
      },
      selectedPattern: {
        pattern_type: 'bull_flag',
        evidence: [
          {
            code: 'flag_breakout',
            value: {
              date: '2026-05-08',
              close: 9.59,
              prior_high: 8.78,
              flag_breakout_stage: 'channel_breakout',
              measured_target_locked: true,
            },
          },
        ],
      },
    });
    expect(alerts.map((item) => item.message)).toEqual([
      '下飘旗形已收盘突破通道上轨，等待收盘站上前高 8.78以解锁测幅目标',
    ]);
    expect(JSON.stringify(alerts)).not.toMatch(/conflict|observed-Friday|显示 \d+ \/ \d+/);
  });

  it('reads timeframe quality status from decision data when top-level quality has no status', () => {
    const alerts = buildDetailAlerts({
      isError: false,
      data: {
        timeframe: '1d',
        data_quality: {},
        decision: { data_quality: { '1d': 'unavailable', '1w': 'usable' } },
      },
    });
    expect(alerts).toEqual([{ severity: 'red', message: '当前行情数据不可用' }]);
  });

  it('does not show transition progress for terminal historical patterns', () => {
    const alerts = buildDetailAlerts({
      isError: false,
      data: {
        timeframe: '1d',
        data_quality: { quality_status: 'usable' },
        decision: { data_warnings: [] },
      },
      selectedPattern: {
        pattern_type: 'support_spring',
        state: 'invalidated',
        evidence: [
          {
            code: 'spring_breakdown',
            value: { in_breakdown: true, reclaim_required_close: 7.42 },
          },
        ],
      },
    });
    expect(alerts).toEqual([]);
  });

  it('renders no alerts when nothing is wrong or transitional', () => {
    expect(
      buildDetailAlerts({
        isError: false,
        data: {
          timeframe: '1d',
          data_quality: { quality_status: 'usable' },
          decision: { data_warnings: [] },
        },
        selectedPattern: {
          pattern_type: 'bull_flag',
          evidence: [
            {
              code: 'flag_breakout',
              value: {
                prior_high: 8.78,
                flag_breakout_stage: 'prior_high_cleared',
                measured_target_locked: false,
              },
            },
          ],
        },
      }),
    ).toEqual([]);
  });
});
