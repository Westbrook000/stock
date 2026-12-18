import { dataWarningLabel, formatNumber } from './patternCatalog';
import type { PatternLike } from './patternChart';
import { isTerminalPattern } from './scanFilters';

export type DetailAlertSeverity = 'red' | 'amber' | 'blue';

export interface DetailAlert {
  severity: DetailAlertSeverity;
  message: string;
}

export interface DetailAlertInput {
  isError: boolean;
  errorMessage?: string;
  geometryError?: string | null;
  data?: {
    timeframe?: string;
    chart_is_preview?: boolean;
    data_quality?: unknown;
    data_warnings?: unknown;
    decision?: {
      data_quality?: unknown;
      data_warnings?: unknown;
      timeframe_conflict?: boolean;
    } | null;
  } | null;
  selectedPattern?: PatternLike | null;
}

type AnyRecord = Record<string, unknown>;

function asRecord(value: unknown): AnyRecord | undefined {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as AnyRecord)
    : undefined;
}

function evidenceRecord(pattern: PatternLike, code: string): AnyRecord | undefined {
  const value = pattern.evidence?.find((item) => item.code === code)?.value;
  return asRecord(value);
}

const NON_SUBSTANTIVE_WARNING = /calendar|observed-Friday|preview-only|data status:|交易日历|仅作预览/i;

function stripWarningPrefix(raw: string): { timeframe?: string; body: string } {
  const prefixed = raw.match(/^(1d|1w):\s*(.*)$/);
  if (prefixed) return { timeframe: prefixed[1], body: prefixed[2] };
  const status = raw.match(/^(1d|1w) data status:\s*(.*)$/);
  if (status) return { timeframe: status[1], body: `data status: ${status[2]}` };
  return { body: raw };
}

function isSubstantiveWarning(body: string): boolean {
  if (NON_SUBSTANTIVE_WARNING.test(body)) return false;
  return Boolean(dataWarningLabel(body));
}

function collectDataWarnings(data: NonNullable<DetailAlertInput['data']>): string[] {
  const activeTimeframe = data.timeframe === '1w' ? '1w' : '1d';
  const decision = data.decision;
  const qualityWarnings = asRecord(data.data_quality)?.warnings;
  const candidates: string[] = [
    ...(Array.isArray(decision?.data_warnings) ? (decision!.data_warnings as unknown[]) : []),
    ...(Array.isArray(data.data_warnings) ? (data.data_warnings as unknown[]) : []),
    ...(Array.isArray(qualityWarnings) ? (qualityWarnings as unknown[]) : []),
  ]
    .map((item) => String(item ?? ''))
    .filter(Boolean);
  const results: string[] = [];
  const seenBodies = new Set<string>();
  for (const raw of candidates) {
    const { timeframe, body } = stripWarningPrefix(raw);
    if (timeframe && timeframe !== activeTimeframe) continue;
    if (seenBodies.has(body)) continue;
    if (!isSubstantiveWarning(body)) continue;
    seenBodies.add(body);
    const label = dataWarningLabel(raw);
    if (label && !results.includes(label)) results.push(label);
  }
  return results;
}

function selectedPatternProgress(pattern?: PatternLike | null): string[] {
  if (!pattern || isTerminalPattern(pattern)) return [];
  if (pattern.pattern_type === 'bull_flag') {
    const breakout = evidenceRecord(pattern, 'flag_breakout');
    if (!breakout) return [];
    const unlocked =
      breakout.flag_breakout_stage === 'prior_high_cleared' ||
      breakout.measured_target_locked === false;
    if (unlocked) return [];
    if (
      breakout.flag_breakout_stage === 'channel_breakout' ||
      breakout.measured_target_locked === true
    ) {
      const priorHigh = Number(breakout.prior_high);
      const priorLabel =
        breakout.prior_high !== null &&
        breakout.prior_high !== undefined &&
        Number.isFinite(priorHigh)
          ? `前高 ${formatNumber(priorHigh)}`
          : '前高';
      return [`下飘旗形已收盘突破通道上轨，等待收盘站上${priorLabel}以解锁测幅目标`];
    }
    return [];
  }
  if (pattern.pattern_type === 'support_spring') {
    if (evidenceRecord(pattern, 'spring_reclaim')) return [];
    const breakdown = evidenceRecord(pattern, 'spring_breakdown');
    if (!breakdown) return [];
    const required = Number(breakdown.reclaim_required_close);
    const requiredText =
      breakdown.reclaim_required_close !== null &&
      breakdown.reclaim_required_close !== undefined &&
      Number.isFinite(required)
        ? ` ${formatNumber(required, 3)}`
        : '';
    const barsSince = Number(breakdown.bars_since_breakdown);
    const windowBars = Number(breakdown.reclaim_window_bars);
    const progress =
      Number.isFinite(barsSince) && Number.isFinite(windowBars)
        ? `（已破底 ${barsSince}/${windowBars} 根K）`
        : '';
    return [`水平破底翻破底观察中，等待收盘站回${requiredText}${progress}`];
  }
  return [];
}

export function buildDetailAlerts(input: DetailAlertInput): DetailAlert[] {
  const alerts: DetailAlert[] = [];
  const push = (severity: DetailAlertSeverity, message: string) => {
    if (!alerts.some((item) => item.severity === severity && item.message === message)) {
      alerts.push({ severity, message });
    }
  };

  if (input.isError) {
    push('red', `分析失败：${input.errorMessage || '未知错误'}`);
  }
  if (input.geometryError) {
    push('red', `形态几何解析失败：${input.geometryError}`);
  }
  const data = input.data;
  const quality = asRecord(data?.data_quality);
  const timeframe = data?.timeframe === '1w' ? '1w' : '1d';
  const decisionQuality = asRecord(data?.decision?.data_quality);
  const decisionQualityValue = decisionQuality?.[timeframe];
  const decisionQualityStatus =
    typeof decisionQualityValue === 'string'
      ? decisionQualityValue
      : typeof asRecord(decisionQualityValue)?.quality_status === 'string'
        ? (asRecord(decisionQualityValue)!.quality_status as string)
        : undefined;
  const qualityStatus =
    typeof quality?.quality_status === 'string'
      ? quality.quality_status
      : decisionQualityStatus;
  if (qualityStatus === 'insufficient') {
    push('red', '当前行情数据不足，暂不用于正式判断');
  } else if (qualityStatus === 'unavailable') {
    push('red', '当前行情数据不可用');
  }

  if (data) {
    if (data.timeframe === '1w' && data.chart_is_preview === true) {
      push('amber', '周线为预览数据，不产生正式信号');
    }
    for (const warning of collectDataWarnings(data)) {
      push('amber', warning);
    }
  }

  for (const message of selectedPatternProgress(input.selectedPattern)) {
    push('blue', message);
  }
  return alerts;
}
