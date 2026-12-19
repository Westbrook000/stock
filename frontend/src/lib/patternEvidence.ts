import { formatNumber, reasonLabel } from './patternCatalog';
import type { EvidenceEntry } from './patternChart';

type AnyRecord = Record<string, unknown>;

function asRecord(value: unknown): AnyRecord | undefined {
  return value && typeof value === 'object' ? (value as AnyRecord) : undefined;
}

export function isInternalEvidence(item: EvidenceEntry): boolean {
  const code = item.code || '';
  const value = item.value;
  return Boolean(
    [
      'competing_topology_labels',
      'confirmed_date',
      'confirmation_index',
      'break_index',
      'structure_uncertainty',
      'execution_suppression',
      'main_children',
    ].includes(code) ||
      code.endsWith('_pattern_id') ||
      /^inner_spring_(break_index|confirmation_index)$/.test(code) ||
      /cache|position_history|^_/.test(code) ||
      (value &&
        typeof value === 'object' &&
        ((value as AnyRecord)._position_history || (value as AnyRecord)._cache)),
  );
}

const NECKLINE_REASON_NAMES: Record<string, string> = {
  selected_by_ordered_evidence: '主线',
  fewer_independent_tests: '独立测试较少',
  shorter_test_span: '测试跨度较短',
  larger_normalized_residual: '触点偏差较大',
  older_latest_test: '最近测试较早',
  anchor_date_tie_break: '锚点日期决胜',
  ordered_after_selected: '排序靠后',
  slope_limit_exceeded: '斜率超限',
  slope_limit_exceeded_after_horizontal_conversion: '水平化复检未通过',
  whole_interval_high_crossed: '区间高点越界',
  neckline_not_in_historical_low_range: '颈线中间价超过历史低位上限',
  neckline_relative_height_out_of_range: '颈线相对高度超出范围',
  insufficient_independent_tests: '独立测试不足',
  tests_do_not_match_triangle_upper_boundary: '未匹配三角形上沿',
  triangle_upper_envelope_crossed: '三角形上沿被穿越',
  w_intervening_rim_not_covered: '未覆盖W中间反弹',
  shoulder_geometry_not_supported_by_boundary: '未匹配头肩几何',
  missing_ihs_reaction_side_test: '缺少左右反弹段颈线测试',
  neckline_below_ihs_structure: '颈线低于头肩结构点',
};

const EVIDENCE_LABELS: Record<string, string> = {
  pivot_topology: '结构点顺序',
  neckline: '颈线',
  neckline_left: '左侧颈线',
  neckline_right: '右侧颈线',
  close_confirmation: '收盘突破确认',
  close_reclaim: '收盘收复',
  reclaim_level: '收复价位',
  break_level: '越界价位',
  volume_verified: '量能已核验',
  box_lower: '箱体下缘',
  box_upper: '箱体上缘',
  box_first_touch: '箱体起始触点',
  box_last_touch: '箱体末端触点',
  box_width_atr: '箱体宽度（ATR）',
  followthrough_confirmed: '后续边界确认',
  target_reached: '首目标触达',
  structure_invalidation: '结构极值失效',
  outer_w_invalidation: '外层W底失效',
  neckline_projection_invalidation: '颈线外推失效',
  neckline_invalidation: '颈线失效',
  w_geometry_metrics: 'W底几何特征',
  structure_duration: '结构时间',
  first_valid_break: '首次有效突破',
  low_position: '历史价格位置',
  prepattern_drawdown: '形态前高回撤',
  pattern_quality_pass: '形态质量门槛',
};

function fmtPercent(num: unknown): string {
  if (num === null || num === undefined || !Number.isFinite(Number(num))) return '未记录';
  return `${(Number(num) * 100).toFixed(1)}%`;
}

export function evidenceLabel(item: EvidenceEntry): string {
  let code = item.code || '';
  let value: unknown = item.value;
  const rec = asRecord(value);

  if (code === 'neckline_selection' && rec) {
    const candidates = Array.isArray(rec.candidates) ? (rec.candidates as AnyRecord[]) : [];
    const alternatives = candidates.filter((c) => !c.selected).length;
    const rejectedList = Array.isArray(rec.rejected_candidates)
      ? (rec.rejected_candidates as AnyRecord[])
      : [];
    const rejected = rejectedList.slice(0, 3).map((rej) => {
      const reason = String(rej.reason ?? '');
      let text = NECKLINE_REASON_NAMES[reason] || reason;
      const relH = asRecord(rej.neckline_relative_height);
      const lowPos = asRecord(rej.neckline_low_position);
      if (relH) {
        text += ` 相对高度 ${formatNumber(100 * Number(relH.relative_height))}% / 上限 ${formatNumber(100 * Number(relH.maximum_ratio), 0)}%`;
      } else if (lowPos) {
        text += ` 中间价 ${formatNumber(lowPos.midpoint_price, 3)} / 上限 ${formatNumber(lowPos.maximum_price, 3)}`;
      } else if (rej.crossing_date) {
        text += ` ${String(rej.crossing_date)}高${formatNumber(rej.crossing_high)} 超容差${formatNumber(rej.maximum_excess)}`;
      } else if (Array.isArray(rej.anchor_dates)) {
        text += ` ${rej.anchor_dates.join(' / ')}`;
      } else if (Array.isArray(rej.test_dates)) {
        text += ` ${rej.test_dates.join('、')}`;
      }
      return text;
    });
    const rejectionCounts = Object.entries(asRecord(rec.rejection_counts) ?? {})
      .map(([reason, count]) => `${NECKLINE_REASON_NAMES[reason] || reason} ${String(count)}`)
      .join('、');
    const ranked = candidates
      .slice(0, 4)
      .map(
        (candidate) =>
          `#${String(candidate.rank ?? '')} ${candidate.selected ? '主线' : NECKLINE_REASON_NAMES[String(candidate.reason ?? '')] || String(candidate.reason ?? '')} ${String(candidate.independent_test_count ?? 0)}测/${String(candidate.test_span_bars ?? 0)}K/偏差${Number(candidate.normalized_residual || 0).toFixed(2)}`,
      )
      .join('；');
    const coverage = asRecord(rec.coverage);
    const indepTests = Array.isArray(rec.independent_tests) ? rec.independent_tests : [];
    let summary = `颈线选线：${String(rec.selected_candidate_id || '无ID')} · 已验证压力段 ${String(rec.effective_start_date || '起点未知')} → ${String(coverage?.end_date || '终点未知')} · ${indepTests.length} 次测试 · 线冻结 ${String(rec.line_frozen_at || rec.freeze_date || '未知')} · 结构可知 ${String(rec.structure_known_at || '未知')} · ${alternatives} 条备选；排序按测试数、跨度、偏差、最新测试及锚点日期；不参考价格高低、当前收盘或目标表现`;
    const relHeight = asRecord(rec.neckline_relative_height);
    const lowPos = asRecord(rec.neckline_low_position);
    if (relHeight) {
      summary += `；相对高度 ${formatNumber(100 * Number(relHeight.relative_height))}%（上限 ${formatNumber(100 * Number(relHeight.maximum_ratio), 0)}%）· ${String(relHeight.reference_date ?? '')} 颈线 ${formatNumber(relHeight.neckline_price, 3)} · ${relHeight.base_kind === 'mean_of_two_lows' ? '双底均价' : '最低结构点'} ${formatNumber(relHeight.base_price, 3)}`;
    } else if (lowPos) {
      summary += `；颈线中间价 ${formatNumber(lowPos.midpoint_price, 3)}，低位上限 ${formatNumber(lowPos.maximum_price, 3)}（${String(lowPos.before_date ?? '')} 前历史区间的下方 ${formatNumber(100 * Number(lowPos.maximum_range_position), 0)}%）`;
    }
    if (ranked) summary += ` · 排序证据 ${ranked}`;
    if (rejectionCounts) summary += ` · 淘汰统计 ${rejectionCounts}`;
    if (rejected.length) summary += ` · 淘汰示例 ${rejected.join('；')}`;
    return summary;
  }

  if (code === 'main_structure' && rec && rec.neckline_rule_version) {
    const duration =
      rec.scale === '5y' ? '日线近5自然年' : rec.scale === '10y' ? '周线近10自然年' : String(rec.scale || '长周期');
    const support =
      rec.support_lower !== undefined && rec.support_upper !== undefined
        ? `支撑 ${formatNumber(rec.support_lower)}–${formatNumber(rec.support_upper)}`
        : '';
    const eligReason = rec.eligibility_reason
      ? `（${
          ({ awaiting_fresh_neckline_breakout: '等待后续有效颈线突破' } as Record<string, string>)[
            String(rec.eligibility_reason)
          ] || String(rec.eligibility_reason)
        }）`
      : '';
    return `主结构：${duration} · ${support} · 压力段 ${String(rec.neckline_effective_start || '未记录')} 起 · ${String(rec.neckline_independent_test_count || 0)} 次独立测试 · ${rec.signal_eligible ? '价格确认可参与' : '等待有效价格确认'}${eligReason}`;
  }

  if (code === 'main_structure' && rec) {
    const duration =
      rec.scale === '5y' ? '日线近5自然年' : rec.scale === '10y' ? '周线近10自然年' : String(rec.scale || '长周期');
    const support =
      rec.support_lower !== undefined && rec.support_upper !== undefined
        ? `支撑 ${formatNumber(rec.support_lower)}–${formatNumber(rec.support_upper)}`
        : '';
    const neckObj = asRecord(rec.neckline);
    const neckline = neckObj
      ? `颈线 ${formatNumber(neckObj.slope)}·x+${formatNumber(neckObj.intercept)}`
      : rec.neckline !== undefined
        ? `颈线 ${formatNumber(rec.neckline)}`
        : '';
    const eligReason = rec.eligibility_reason
      ? `（${
          ({ awaiting_fresh_neckline_breakout: '等待后续有效颈线突破' } as Record<string, string>)[
            String(rec.eligibility_reason)
          ] || String(rec.eligibility_reason)
        }）`
      : '';
    return `主结构：${duration} · ${support} · ${neckline} · ${rec.signal_eligible ? '价格确认可参与' : '等待有效价格确认'}${eligReason}`;
  }

  if (code === 'neckline_tests' && Array.isArray(value)) {
    return `颈线测试：${value
      .map((t) => {
        const test = asRecord(t) ?? {};
        return `${String(test.group_id || '分组未知')} ${String(test.pivot_date || '日期未知')} / 知晓 ${String(test.known_date || '未记录')} @ ${formatNumber(test.level)}（${test.valid ? '有效' : '无效'}）`;
      })
      .join('；')}`;
  }

  if (code === 'support_tests' && Array.isArray(value)) {
    return `支撑测试：${
      value
        .map((t) => {
          const test = asRecord(t) ?? {};
          return `${String(test.date || test.pivot_date || '日期未知')} @ ${formatNumber(test.level ?? test.price)} ${String(test.group_id || '')}`;
        })
        .join('；') || '无'
    }`;
  }

  if (code === 'neckline_breakout' && rec) {
    return `颈线收盘确认：${String(rec.date || '日期未知')} 收盘 ${formatNumber(rec.close)} · 冻结颈线 ${formatNumber(rec.frozen_neckline)} · 要求收盘 ${formatNumber(rec.required_close)}`;
  }

  if (code === 'weak_crossings' && Array.isArray(value)) {
    return `颈线弱穿越：${
      value
        .map((w) => {
          const itemRec = asRecord(w) ?? {};
          return `${String(itemRec.date || '日期未知')} 收盘 ${formatNumber(itemRec.close)} / 要求 ${formatNumber(itemRec.required_close)}`;
        })
        .join('；') || '无'
    }`;
  }

  if (code === 'volume_support' && rec) {
    const statusText =
      rec.status === 'supportive' ? '支持' : rec.status === 'unknown' ? '未记录' : '不支持';
    const ratioText =
      rec.ratio === null || rec.ratio === undefined ? '' : ` · 比率 ${formatNumber(rec.ratio)}`;
    const dateText = rec.date ? ` · ${String(rec.date)}` : '';
    return `量能辅助证据：${statusText}${ratioText}${dateText}（不作买入门槛）`;
  }

  if (code === 'main_bottom_reference' && rec) {
    return `实际底部参考 ${formatNumber(rec.support_lower)}–${formatNumber(rec.support_upper)} · ${String(rec.first_trough_date || '日期未知')} 至 ${String(rec.latest_anchor_date || '日期未知')} · 冻结颈线 ${formatNumber(rec.neckline_at_observed)}（观察日 ${String(rec.observed_date || '未知')}）`;
  }

  if (code === 'main_selection' && rec) {
    return `${rec.selected ? '已选主结构' : '未选主结构'} · 截至 ${String(rec.decided_at || '未知日期')} · ${String(rec.reason || '排序原因未记录')}`;
  }

  if (code === 'support_floor' && rec) {
    const touches = Array.isArray(rec.touches) ? (rec.touches as AnyRecord[]) : [];
    const touchDates = touches.map((t) => t.date).filter(Boolean).join('、');
    return `水平支撑底：${formatNumber(rec.floor, 3)} · ${String(rec.touch_count || 0)} 次支撑触点${touchDates ? `（${touchDates}）` : ''}`;
  }

  if (code === 'spring_reclaim' && rec) {
    return `破底收回：${String(rec.breakdown_start_date || '日期未知')} 跌破 · 最低 ${formatNumber(rec.breakdown_min_low, 3)}（-${((Number(rec.breakdown_depth_ratio) || 0) * 100).toFixed(1)}%） · ${String(rec.reclaim_date || '日期未知')} 收盘 ${formatNumber(rec.reclaim_close, 3)} 收回`;
  }

  if (code === 'spring_breakdown' && rec) {
    return `破底观察中：${String(rec.breakdown_start_date || '日期未知')} 跌破 · 最低 ${formatNumber(rec.breakdown_min_low, 3)}（-${((Number(rec.breakdown_depth_ratio) || 0) * 100).toFixed(1)}%） · 已跌破 ${String(rec.bars_since_breakdown ?? '—')}/${String(rec.reclaim_window_bars ?? '—')} 根K线`;
  }

  if (code === 'flag_geometry' && rec) {
    const gainText = Number.isFinite(Number(rec.pole_gain_pct))
      ? `（+${(Number(rec.pole_gain_pct) * 100).toFixed(1)}%）`
      : '';
    const erText = Number.isFinite(Number(rec.pole_er)) ? ` · ER ${formatNumber(rec.pole_er)}` : '';
    const corrText = Number.isFinite(Number(rec.correction_ratio))
      ? `${(Number(rec.correction_ratio) * 100).toFixed(1)}%`
      : '—';
    const widthText = Number.isFinite(Number(rec.channel_width_ratio))
      ? ` · 通道宽 ${(Number(rec.channel_width_ratio) * 100).toFixed(1)}%`
      : '';
    return `${rec.version === 'v2' ? '旗形通道 V2' : '旗形几何'}：旗杆 ${String(rec.pole_bars ?? '—')}K${gainText}${erText} · 旗面 ${String(rec.flag_bars ?? '—')}K · 回撤 ${corrText}${widthText}`;
  }

  if (code === 'flag_breakout' && rec) {
    const unlocked =
      rec.flag_breakout_stage === 'prior_high_cleared' || rec.measured_target_locked === false;
    return `旗形突破：${String(rec.date || '日期未知')} 收盘 ${formatNumber(rec.close)} · 前高 ${formatNumber(rec.prior_high)} · ${unlocked ? '已站上前高，目标已解锁' : '待突破前高解锁目标'}`;
  }

  if (code === 'flag_lifecycle' && rec) {
    const targetText = Number.isFinite(Number(rec.target)) ? ` · 目标 ${formatNumber(rec.target)}` : '';
    return `旗形生命周期：${String(rec.state || '—')} · 边界已知 ${String(rec.known_at || '—')}${targetText}`;
  }

  if (code === 'triangle_geometry' && rec) {
    const gainText = Number.isFinite(Number(rec.rally_gain_pct))
      ? `（+${(Number(rec.rally_gain_pct) * 100).toFixed(1)}%）`
      : '';
    const erText = Number.isFinite(Number(rec.rally_er)) ? ` · ER ${formatNumber(rec.rally_er)}` : '';
    const convText = Number.isFinite(Number(rec.convergence_at_frozen))
      ? `${(Number(rec.convergence_at_frozen) * 100).toFixed(1)}%`
      : '—';
    return `收敛三角形 ${String(rec.version || '').toUpperCase()}：前推 ${String(rec.rally_bars ?? '—')}K${gainText}${erText} · 楔形 ${String(rec.wedge_bars ?? '—')}K · 收敛度 ${convText} · 口径宽 ${formatNumber(rec.base_width)}`;
  }

  if (code === 'targets' && rec) {
    const prices = Array.isArray(rec.prices) ? rec.prices : [];
    return `测幅目标：${prices.length ? prices.map((p) => formatNumber(p)).join(' / ') : '待解锁'}`;
  }

  let prefix = '';
  if (code.startsWith('inner_spring_')) {
    prefix = '内层';
    code = code.slice('inner_spring_'.length);
  }

  if (code === 'pivot_topology' && Array.isArray(value)) {
    value = value
      .map((point) => (point === 'high' ? '高点' : point === 'low' ? '低点' : String(point)))
      .join(' → ');
  } else if (code === 'w_geometry_metrics' && rec) {
    value = `左段 ${String(rec.first_leg_bars)} 根 · 右段 ${String(rec.second_leg_bars)} 根 · 时长比 ${String(rec.leg_duration_ratio)} · 两底差 ${String(rec.trough_gap_pct)}%`;
  } else if (code === 'structure_duration' && rec) {
    const hasBreak = Boolean(rec.first_valid_break_date);
    const end = String(rec.first_valid_break_date || rec.observed_date || '观察日未知');
    value = `结构起点 ${String(rec.start_date || '日期未知')} → ${hasBreak ? '首次突破' : '观察日'} ${end} · 持续 ${String(rec.duration_days ?? '—')} 天 · ${rec.eligible ? '超过3自然月' : '未超过3自然月'}${!hasBreak ? '，尚未突破' : ''}`;
  } else if (code === 'first_valid_break') {
    value = value || '未发生';
  } else if (code === 'low_position' && rec) {
    const branches: string[] = [];
    if (rec.position_pass) branches.push('历史价格低位');
    if (rec.drawdown_pass) branches.push('前高回撤');
    const posRatio = rec.position_ratio ?? rec.pos_ratio;
    const threshold = rec.pos_ratio !== undefined && rec.position_ratio === undefined ? '35%' : '30%';
    value = `区间位置 ${fmtPercent(posRatio)}（门槛≤${threshold}） · 通过分支：${branches.join('、') || '无'}`;
  } else if (code === 'prepattern_drawdown' && rec) {
    value = `前高 ${rec.high === null || rec.high === undefined ? '未记录' : formatNumber(rec.high)} · 回撤 ${fmtPercent(rec.drawdown)}（门槛≥${fmtPercent(rec.threshold)}，${rec.passed ? '通过' : '未通过'}）`;
  } else if (code === 'pattern_quality_pass') {
    value = value ? '通过' : '未通过';
  } else if ((code === 'followthrough_confirmed' || code === 'target_reached') && rec) {
    value = `${String(rec.date || '日期未知')} · 价位 ${formatNumber(rec.level ?? rec.price)}`;
  } else if (
    (code === 'structure_invalidation' ||
      code === 'outer_w_invalidation' ||
      code === 'neckline_projection_invalidation') &&
    rec
  ) {
    value = `${String(rec.date || '日期未知')} · ${code === 'neckline_projection_invalidation' ? '颈线' : '失效价位'} ${formatNumber(rec.level)}`;
  } else if (typeof value === 'boolean') {
    value = value ? '是' : '否';
  } else if (rec) {
    return '';
  } else if (typeof value === 'number') {
    value = formatNumber(value);
  }

  const label = EVIDENCE_LABELS[code];
  if (!label) return '';
  return `${prefix}${label}：${String(value ?? '—')}`;
}

export const LIFECYCLE_END_REASONS: Record<string, string> = {
  structure_window_ended: '超出结构识别窗口',
  flag_search_window_exceeded: '超过旗形有效窗口',
  triangle_first_breakout_outside_window: '首次突破位置不合格',
  triangle_breakout_window_ended: '突破窗口结束',
  close_below_instance_structural_support: '收盘跌破结构支撑（−0.5 ATR）',
  close_below_instance_frozen_boundary: '收盘跌破冻结颈线结构退出阈值',
};

export function patternEndSummary(pattern: {
  state?: string;
  evidence?: EvidenceEntry[];
}): string {
  if (pattern.state !== 'invalidated') return '';
  const events = (asRecord(
    pattern.evidence?.find((item) => item.code === 'joint_lifecycle')?.value,
  )?.events ?? []) as AnyRecord[];
  const event = events.find((item) => item.kind === 'invalidated');
  const label = event?.reason ? LIFECYCLE_END_REASONS[String(event.reason)] : undefined;
  if (label && event) {
    return `失效 ${String(event.occurred_at || event.date || '')} · ${label}`;
  }
  const structInv = asRecord(
    pattern.evidence?.find((item) => item.code === 'structure_invalidation')?.value,
  );
  if (structInv?.date) {
    const r =
      structInv.reason === 'close_below_spring_low'
        ? '收盘跌破破底最低（−0.5 ATR）'
        : structInv.reason === 'close_below_support_floor'
          ? '收盘跌破支撑底'
          : '结构失效';
    return `失效 ${String(structInv.date)} · ${r}`;
  }
  return '';
}

export interface WatchLabelLike {
  label_kind?: string | null;
  label?: string | null;
  level?: number | null;
  distance_atr?: number | null;
  tolerance?: number | null;
  required_close?: number | null;
  pullback_level?: string | null;
  confirmation_date?: string | null;
}

export interface WatchLike {
  pattern_id?: string | null;
  timeframe?: string | null;
  pattern_type?: string | null;
  observed_date?: string | null;
  boundary?: number | null;
  close?: number | null;
  previous_atr?: number | null;
  distance_atr?: number | null;
  labels?: WatchLabelLike[] | null;
}

export const WATCH_LABEL_NAMES: Record<string, string> = {
  pending_breakout_confirmation: '站上颈线待确认',
  pullback_to_neckline: '回调至颈线附近',
  pullback_to_breakout_bar_low: '回调至突破K线低点附近',
  below_boundary_proximity: '颈线下2ATR内接近',
};

export const WATCH_LABEL_CLASSES: Record<string, string> = {
  pending_breakout_confirmation: 'bg-sky-50 text-sky-800 border-sky-200',
  pullback_to_neckline: 'bg-violet-50 text-violet-800 border-violet-200',
  pullback_to_breakout_bar_low: 'bg-teal-50 text-teal-800 border-teal-200',
  below_boundary_proximity: 'bg-amber-50 text-amber-800 border-amber-200',
};

export function watchLabelClass(kind?: string | null): string {
  return WATCH_LABEL_CLASSES[kind ?? ''] ?? 'bg-slate-100 text-slate-700 border-slate-200';
}

export function watchLabels(watch?: WatchLike | null): WatchLabelLike[] {
  if (!watch) return [];
  const labels = (watch.labels ?? []).filter(
    (label): label is WatchLabelLike => Boolean(label && label.label_kind),
  );
  if (labels.length > 0) return labels;
  const fallbackKind =
    watch.pattern_type === 'support_spring'
      ? 'pending_breakout_confirmation'
      : 'below_boundary_proximity';
  return [
    {
      label_kind: fallbackKind,
      label: WATCH_LABEL_NAMES[fallbackKind],
      level: watch.boundary ?? undefined,
      distance_atr: watch.distance_atr ?? undefined,
    },
  ];
}

const INVALIDATION_BOUNDARY_NAMES: Record<string, string> = {
  frozen_neckline: '冻结颈线',
  breakdown_min_low: '破底最低',
  frozen_upper_rail: '冻结上轨',
  structure_exit_price: '结构退出价',
  dynamic_structure_exit: '动态上轨',
  consolidation_low: '整理低点',
};

export function formatInvalidationReference(pattern?: {
  timeframe?: string | null;
  evidence?: Array<{ code?: string; value?: unknown }>;
} | null): string {
  if (!pattern) return '';
  const reference = asRecord(
    pattern.evidence?.find((item) => item.code === 'invalidation_reference')?.value,
  );
  if (!reference) return '';
  const threshold = watchNumber(reference.threshold);
  if (threshold === null) return '';
  const boundary = watchNumber(reference.boundary);
  if (boundary === null) {
    return `确认后失效参考：收盘跌破 ${formatNumber(threshold)}`;
  }
  const boundaryKind = typeof reference.boundary_kind === 'string' ? reference.boundary_kind : '';
  const boundaryName = INVALIDATION_BOUNDARY_NAMES[boundaryKind] ?? '边界';
  const periodLabel = pattern.timeframe === '1w' ? '前周' : '前日';
  const rule = typeof reference.buffer_rule === 'string' ? reference.buffer_rule : '';
  const atr = watchNumber(reference.atr14_previous);
  const buffer = watchNumber(reference.buffer);
  const multiple = watchNumber(reference.atr_multiple) ?? (rule === 'previous_atr14' ? 2.5 : 0.5);
  const multipleText = Number.isInteger(multiple) ? String(multiple) : String(Number(multiple.toFixed(3)));
  const dynamicFormula =
    rule === 'max_two_ticks_or_previous_atr14'
      ? `${boundaryName} ${formatNumber(boundary)} − max(2跳, ${periodLabel} ATR${atr === null ? '' : ` ${formatNumber(atr)}`})`
      : atr !== null && buffer !== 0
        ? `${boundaryName} ${formatNumber(boundary)} − ${multipleText}×${periodLabel} ATR ${formatNumber(atr)}`
        : `${boundaryName} ${formatNumber(boundary)}`;
  const dynamicThreshold = watchNumber(reference.dynamic_structure_exit_price);
  const structureFloor = watchNumber(reference.structure_exit_floor);
  if (dynamicThreshold !== null && structureFloor !== null) {
    const fraction = watchNumber(reference.floor_fraction);
    const basis = reference.threshold_basis === 'floor' ? '固定底线生效' : '动态结构价生效';
    const floorFormula =
      fraction === null
        ? `固定底线 ${formatNumber(structureFloor)}`
        : `确认日收盘×${String(Number(fraction.toFixed(4)))}`;
    const formula = `max(${dynamicFormula}, ${floorFormula})`;
    return `确认后失效参考：收盘跌破 ${formatNumber(threshold)}（${formula}，${basis}）`;
  }
  let formula = `${boundaryName} ${formatNumber(boundary)}`;
  if (rule === 'fixed_structure_exit' || buffer === 0) {
    formula = `${boundaryName} ${formatNumber(boundary)}`;
  } else if (rule === 'max_two_ticks_or_previous_atr14') {
    const atrText = atr === null ? '' : ` ${formatNumber(atr)}`;
    formula = `${boundaryName} ${formatNumber(boundary)} − max(2跳, ${periodLabel} ATR${atrText})`;
  } else if (atr !== null) {
    formula = `${boundaryName} ${formatNumber(boundary)} − ${multipleText}×${periodLabel} ATR ${formatNumber(atr)}`;
  }
  return `确认后失效参考：收盘跌破 ${formatNumber(threshold)}（${formula}）`;
}

function watchNumber(value: unknown): number | null {
  if (value === null || value === undefined || value === '') return null;
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

function formatWatchPrice(value: number): string {
  return formatNumber(value, 3);
}

function formatCloseAgainstLevel(close: number, level: number, levelName: string): string {
  const difference = close - level;
  if (Math.abs(difference) < 0.0005) {
    return `当前收盘 ${formatWatchPrice(close)}，与${levelName}持平`;
  }
  return `当前收盘 ${formatWatchPrice(close)}，${difference > 0 ? '高于' : '低于'}${levelName} ${formatWatchPrice(Math.abs(difference))}`;
}

function formatPullbackHint(
  label: WatchLabelLike,
  close: number | null,
  levelName: string,
): string {
  const parts: string[] = [];
  const level = watchNumber(label.level);
  const tolerance = watchNumber(label.tolerance);
  if (level !== null) parts.push(`${levelName} ${formatWatchPrice(level)}`);
  if (level !== null && tolerance !== null) {
    parts.push(
      `容差 ±${formatWatchPrice(tolerance)}（${formatWatchPrice(level - tolerance)}–${formatWatchPrice(level + tolerance)}）`,
    );
  }
  if (close !== null && level !== null) {
    parts.push(formatCloseAgainstLevel(close, level, levelName));
  }
  return parts.join(' · ');
}

export function formatWatchLabelDetail(label: WatchLabelLike, close?: number | null): string {
  const labelKind = label.label_kind ?? '';
  const closeValue = watchNumber(close);
  const level = watchNumber(label.level);
  if (labelKind === 'pullback_to_neckline') {
    return formatPullbackHint(label, closeValue, '颈线');
  }
  if (labelKind === 'pullback_to_breakout_bar_low') {
    return formatPullbackHint(label, closeValue, '突破K线低点');
  }
  if (labelKind === 'pending_breakout_confirmation') {
    const parts: string[] = [];
    const requiredClose = watchNumber(label.required_close);
    if (level !== null) parts.push(`冻结边界 ${formatWatchPrice(level)}`);
    if (requiredClose !== null) parts.push(`确认价 ${formatWatchPrice(requiredClose)}`);
    if (closeValue !== null) {
      if (requiredClose !== null) {
        const gap = requiredClose - closeValue;
        parts.push(
          gap > 0
            ? `当前收盘 ${formatWatchPrice(closeValue)}，距确认价 ${formatWatchPrice(gap)}`
            : `当前收盘 ${formatWatchPrice(closeValue)}，已达到确认价`,
        );
      } else if (level !== null) {
        parts.push(formatCloseAgainstLevel(closeValue, level, '冻结边界'));
      } else {
        parts.push(`当前收盘 ${formatWatchPrice(closeValue)}`);
      }
    }
    return parts.join(' · ');
  }
  if (labelKind === 'below_boundary_proximity') {
    const parts: string[] = [];
    if (level !== null) parts.push(`冻结边界 ${formatWatchPrice(level)}`);
    if (closeValue !== null) {
      parts.push(
        level !== null
          ? formatCloseAgainstLevel(closeValue, level, '边界')
          : `当前收盘 ${formatWatchPrice(closeValue)}`,
      );
    }
    return parts.join(' · ');
  }
  const parts: string[] = [];
  const tolerance = watchNumber(label.tolerance);
  const requiredClose = watchNumber(label.required_close);
  if (level !== null) parts.push(`价位 ${formatWatchPrice(level)}`);
  if (requiredClose !== null) parts.push(`确认价 ${formatWatchPrice(requiredClose)}`);
  if (tolerance !== null) parts.push(`容差 ±${formatWatchPrice(tolerance)}`);
  if (closeValue !== null && level !== null) {
    parts.push(formatCloseAgainstLevel(closeValue, level, '该价位'));
  }
  return parts.join(' · ');
}

export interface TradePlanLike {
  strategy_version?: string;
  decision?: string | null;
  reason_codes?: string[];
  measured_target_method?: string;
  measured_target_status?: string | null;
  measured_target_price?: number | null;
  targets?: number[];
  entry_price?: number | null;
  stop?: number | null;
  stop_price?: number | null;
  planned_risk_pct?: number | null;
  reward_risk?: number | null;
  structure_level?: number | null;
  main_bottom_reference?: {
    support_lower?: number;
    support_upper?: number;
  };
}

export function formatTradePlanLines(plan?: TradePlanLike | null): {
  title: string;
  summary: string;
  reference: string | null;
  reasons: string;
} | null {
  if (!plan) return null;
  const current = plan.strategy_version === 'daily_four_patterns_measured_target_v2';
  const reasons =
    (plan.reason_codes ?? []).map((code) => reasonLabel(code)).join('；') || '首个有效等幅目标';
  const target = current
    ? plan.measured_target_method === 'fixed_20pct_entry_target'
      ? plan.measured_target_price == null
        ? '固定止盈 +20%'
        : `固定止盈 +20%（首目标 ${formatNumber(plan.measured_target_price)}）`
      : plan.measured_target_status === 'pending_prior_high'
        ? '测幅目标待突破前高解锁'
        : plan.measured_target_price == null
          ? '测幅目标 —'
          : `首目标 ${formatNumber(plan.measured_target_price)}`
    : `历史策略目标参考 ${plan.targets?.[0] == null ? '—' : formatNumber(plan.targets[0])}`;
  const reference =
    current && plan.main_bottom_reference
      ? `结构参考：确认日冻结颈线 ${formatNumber(plan.structure_level)} · 底部参考 ${formatNumber(plan.main_bottom_reference.support_lower)}–${formatNumber(plan.main_bottom_reference.support_upper)}`
      : null;
  const stopVal = plan.stop ?? plan.stop_price;
  const entry = current
    ? `收盘参考价 ${formatNumber(plan.entry_price)} · 指示止损 ${formatNumber(stopVal)}（实际成交价−8%，实际成交价未知）`
    : `计划入场 ${formatNumber(plan.entry_price)} · 计划保护价 ${formatNumber(stopVal)}`;
  const riskPart = current
    ? `风险 ${formatNumber((plan.planned_risk_pct || 0) * 100)}% · 指示 R ${plan.reward_risk == null ? '—' : formatNumber(plan.reward_risk)}`
    : `R ${plan.reward_risk == null ? '—' : formatNumber(plan.reward_risk)}`;
  return {
    title: current ? '计划参考' : '历史策略计划参考',
    summary: `${plan.decision ?? ''} · ${entry} · ${target} · ${riskPart}`,
    reference,
    reasons,
  };
}
