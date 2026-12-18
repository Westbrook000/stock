export const UNIFIED_FLAG_EXPERIMENTS = [
  'unified_bull_flag',
  'unified_bull_flag_complete_pole',
  'unified_bull_flag_dynamic_exit',
  'unified_bull_flag_pole_gain_2atr',
  'unified_bull_flag_stop_reentry',
  'unified_bull_flag_market',
] as const;

export const PATTERN_NAMES: Record<string, string> = {
  spring: '破底翻',
  support_spring: '水平破底翻',
  bull_flag: '下飘旗形上涨中继',
  triangle_bottom: '收敛三角形底部',
  pure_neckline_bottom: '纯颈线大底',
  m_top: 'M头',
  false_breakout: '假突破',
  bear_flag: '上飘旗形下跌中继',
  head_shoulders: '头肩顶',
  triangle_top: '收敛三角形头部',
};

export const LEGACY_PATTERN_NAMES: Record<string, string> = {
  w_bottom_spring: 'W底破底翻',
  false_breakout_head_shoulders: '假突破（头肩顶）',
};

export const HISTORY_PATTERN_OPTIONS: string[] = Object.keys(PATTERN_NAMES).filter(
  (type) => type !== 'triangle_top',
);

export const ACTION_LABELS: Record<string, string> = {
  CONSIDER_BUY: '可考虑买入',
  WATCH: '重点关注',
  WAIT: '等待',
  HOLD: '持有观察',
  SELL_IF_HELD: '如持有可考虑卖出',
  INSUFFICIENT_DATA: '数据不足',
};

export const REASON_LABELS: Record<string, string> = {
  forming_near_frozen_boundary: '收盘在冻结边界下方 2 ATR 内，等待有效突破',
  forming_support_spring_reclaiming: '破底后已站回支撑底，等待有效确认',
  pending_breakout_confirmation: '收盘已站上冻结边界，等待达到冻结确认价',
  post_breakout_pullback_to_neckline: '突破后回调至颈线附近',
  post_breakout_pullback_to_breakout_low: '突破后回调至突破K线低点附近',
  pattern_not_buy_candidate: '该形态不属于四种买入候选',
  timeframe_direction_conflict: '日线与周线确认方向冲突，请分别复核',
  ambiguous_structure: '多个候选形态共用结构点，暂不生成买卖计划',
  pattern_waiting_for_breakout: '形态已成型，等待颈线或结构边界收盘突破',
  bull_flag_target_locked: '旗形边界已突破，但前高尚未收盘突破，测幅目标未解锁',
  bull_flag_prior_high_cleared: '旗形已有效站上前高，等幅目标已确认',
  missing_confirmation_date: '缺少首次确认日期，不能生成入场候选',
  confirmation_bars_unavailable: '缺少确认日行情，不能生成入场候选',
  confirmation_context_unavailable: '缺少最新周期日期，不能判断是否首次确认',
  historical_confirmation: '该形态不是本周期首次确认，仅展示历史测幅目标',
  missing_measured_target: '形态没有有效的冻结测幅目标',
  measured_target_not_above_reference_entry: '参考收盘价已不低于测幅目标',
  no_confirmed_actionable_pattern: '当前没有通过确认的买入候选',
  no_current_pattern: '当前周期没有识别到有效形态',
  confirmed_bearish_structure_sell_warning_if_held: '已确认顶部或空头结构；如有持仓，请复核退出计划',
  bullish_structure_exists_without_new_entry: '存在多头结构，但当前没有新的入场信号',
  pattern_not_confirmed_bullish: '形态尚未确认为多头结构',
  volume_data_unverified: '成交量单位或企业行动未核验，形态仅作研究观察',
  invalid_structural_stop: '无法建立有效止损',
  no_verified_target: '没有可用于计划的目标位',
  insufficient_cash_or_liquidity: '现金或流动性不足以形成有效委托',
  buy_gates_not_met: '买入条件未全部满足',
};

export const HISTORY_STATUS_LABELS: Record<string, string> = {
  completed: '完成',
  partial_failed: '部分失败',
  failed: '全部失败',
  interrupted: '已中断',
  running: '扫描中',
  queued: '排队中',
};

const LEGACY_METADATA_WARNINGS = new Set([
  'volume unit is not verified for this file hash',
  'corporate-action adjustment is not verified for this file hash',
  'instrument registry is not bound to the current file hash',
  'volume unit or corporate-action adjustment is unverified',
  'instrument trading rules are unverified',
  '成交量单位或复权口径尚未核验',
  '复权口径尚未核验',
  '标的交易制度资料未与当前行情文件绑定',
]);

export interface PatternDisplayInput {
  pattern_type?: string;
  direction?: string | null;
  state?: string | null;
  flags?: string[];
  evidence?: Array<{ code?: string; value?: unknown }>;
}

export const MAIN_STRUCTURE_TYPES = ['pure_neckline_bottom', 'triangle_bottom'] as const;

export function isMainBottom(pattern?: PatternDisplayInput | null): boolean {
  if (!pattern || !MAIN_STRUCTURE_TYPES.includes(pattern.pattern_type as (typeof MAIN_STRUCTURE_TYPES)[number])) {
    return false;
  }
  return (pattern.evidence ?? []).some(
    (item) =>
      item.code === 'main_structure' &&
      item.value &&
      typeof item.value === 'object' &&
      (item.value as { role?: string }).role === 'main',
  );
}

export function patternName(pattern?: PatternDisplayInput | null): string {
  const type = pattern?.pattern_type ?? '';
  const base =
    type === 'triangle_top' && pattern?.direction === 'bullish'
      ? '收敛三角形'
      : PATTERN_NAMES[type] || LEGACY_PATTERN_NAMES[type] || type || '暂无形态';
  return isMainBottom(pattern) ? `主结构 · ${base}` : base;
}

export function stateLabel(pattern: PatternDisplayInput): string {
  let label: string;
  const name = patternName(pattern);
  if (pattern.state === 'forming') {
    if (
      pattern.pattern_type === 'support_spring' &&
      (pattern.evidence ?? []).some((item) => item.code === 'spring_breakdown')
    ) {
      label = `${name}，已站回支撑底，等待有效确认`;
    } else {
      label = `${name}，未确认`;
    }
  } else if (pattern.state === 'confirmed') {
    label = `${name}，价格确认`;
  } else if (pattern.state === 'expired') {
    const joint = (pattern.evidence ?? []).find((item) => item.code === 'joint_lifecycle')?.value as
      | { events?: Array<{ kind?: string }> }
      | undefined;
    if (joint?.events?.some((event) => event.kind === 'rejected_too_early')) {
      label = `${name}，已失效（过早突破）`;
    } else {
      label = `${name}，已过期`;
    }
  } else if (pattern.state === 'invalidated') {
    label = `${name}，已失效`;
  } else if (pattern.state === 'target_reached') {
    label = `${name}，目标已达`;
  } else if (pattern.state === 'followthrough_confirmed') {
    label = `${name}，箱体后续边界已确认（历史）`;
  } else {
    label = `${name}，${pattern.state || '状态未知'}`;
  }
  if (pattern.flags?.includes('ambiguous_structure')) {
    label += '，结构存在歧义';
  }
  return label;
}

export function actionLabel(action?: string | null): string {
  return (action && ACTION_LABELS[action]) || action || '状态未知';
}

export function reasonLabel(reason?: string | null): string {
  return (reason && REASON_LABELS[reason]) || reason || '条件暂未满足';
}

export function dataWarningLabel(warning: unknown): string {
  let value = String(warning ?? '');
  let timeframe = '';
  const status = value.match(/^(1d|1w) data status:\s*(.*)$/);
  if (status) {
    timeframe = status[1] === '1d' ? '日线：' : '周线：';
    value = `data status: ${status[2]}`;
  } else {
    const prefix = value.match(/^(1d|1w):\s*/);
    if (prefix) {
      timeframe = prefix[1] === '1d' ? '日线：' : '周线：';
      value = value.slice(prefix[0].length);
    }
  }
  if (LEGACY_METADATA_WARNINGS.has(value)) return '';
  if (value === 'verified exchange calendar unavailable; weekly bars are preview-only') {
    value = '缺少已核验的交易日历，周线仅作预览';
  } else if (value === 'no completed weekly bars; latest week is preview-only') {
    value = '尚无已完成周线，当前周仅作预览';
  } else if (value === 'data status: insufficient') {
    value = '数据量不足，暂不用于正式判断';
  } else {
    const split = value.match(/^unverified price discontinuity split (\d+) segment\(s\)$/);
    const malformed = value.match(/^rejected (\d+) malformed OHLCV row\(s\)$/);
    const duplicate = value.match(/^removed (\d+) duplicate date row\(s\), keeping last$/);
    if (split) {
      value = `发现未核验的价格断点，已分成 ${split[1]} 段分析`;
    } else if (malformed) {
      value = `剔除 ${malformed[1]} 条无效 OHLCV 记录`;
    } else if (duplicate) {
      value = `合并 ${duplicate[1]} 条重复日期记录（保留最后一条）`;
    }
  }
  return timeframe + value;
}

export function getScanPatternOptions(
  healthPatternTypes: string[] = [],
  experiment?: string | null,
): string[] {
  return healthPatternTypes.filter(
    (type) => type !== 'triangle_top' && (!experiment || type !== 'triangle_top'),
  );
}

export function formatNumber(value: unknown, digits = 2): string {
  if (value === null || value === undefined || value === '') return '—';
  const num = Number(value);
  return Number.isFinite(num) ? num.toFixed(digits) : '—';
}

export function formatTimestamp(raw?: string | null): string {
  if (!raw) return '';
  const s = String(raw).trim();
  const m = s.match(/^(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2})/);
  return m ? `${m[1]} ${m[2]}` : s;
}
