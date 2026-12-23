import { useLocation, useNavigate } from 'react-router-dom';
import type { ScanResultRow } from '../api/caisenApi';
import type { ScanRowLike } from '../lib/scanResults';
import type { ScanReturnLocationState } from '../lib/scanReturn';
import {
  dataWarningLabel,
  formatNumber,
  patternName,
  reasonLabel,
} from '../lib/patternCatalog';
import {
  formatWatchLabelDetail,
  watchLabels,
  type WatchLike,
} from '../lib/patternEvidence';
import { isTerminalPattern } from '../lib/scanFilters';
import {
  breakoutStatus,
  formatPatternQualityLine,
  historyPatterns,
  thumbnailPattern,
} from '../lib/scanResults';
import { displaySymbolName } from '../lib/symbolName';
import { ActionPill } from './ActionPill';
import { ShapeThumbnail } from './ShapeThumbnail';
import { WatchLabelPills } from './WatchLabelPills';

export function ScanResultRowCard({
  row,
  selectedPatternTypes = [],
  selectedTimeframe = '',
  defaultTimeframe = '1d',
}: {
  row: ScanResultRow;
  selectedPatternTypes?: string[];
  selectedTimeframe?: string;
  defaultTimeframe?: string;
}) {
  const navigate = useNavigate();
  const location = useLocation();
  const timeframeList = selectedTimeframe ? [selectedTimeframe] : ['1d', '1w'];
  const shapes = historyPatterns(row as unknown as ScanRowLike & { patterns?: NonNullable<ScanResultRow['patterns']> }, {
    patternTypes: selectedPatternTypes,
    timeframes: timeframeList,
  });
  const thumbPattern = thumbnailPattern(
    row as unknown as ScanRowLike & { patterns?: NonNullable<ScanResultRow['patterns']> },
    selectedPatternTypes,
    selectedTimeframe,
  );
  const activePatterns = (row.patterns ?? []).filter((p) => !isTerminalPattern(p));
  const watchEntries: WatchLike[] = row.action === 'WATCH'
    ? (row.watch ?? [])
    : [];
  const watch = watchEntries[0];
  const labels = watchEntries.flatMap((entry) => watchLabels(entry));
  const bestLabel = watch ? watchLabels(watch)[0] : undefined;
  const bestWatchHint = bestLabel ? formatWatchLabelDetail(bestLabel, watch?.close) : '';
  const plan = row.selected_plan;

  const displayName = displaySymbolName(row.name, row.code);

  const rowWarnings = Array.isArray(row.data_warnings) ? row.data_warnings : [];
  const planWarnings = Array.isArray(plan?.data_warnings) ? plan.data_warnings : [];
  const warnings = [...rowWarnings, ...planWarnings]
    .map(dataWarningLabel)
    .filter(Boolean);

  const targetTimeframe =
    thumbPattern?.timeframe ||
    plan?.timeframe ||
    watch?.timeframe ||
    row.patterns?.[0]?.timeframe ||
    defaultTimeframe;

  const analysisWindow =
    row.analysis_window && typeof row.analysis_window === 'object'
      ? (row.analysis_window as { to?: string })
      : undefined;
  const cutoff = analysisWindow?.to || row.latest_date;

  const openDetail = () => {
    const params = new URLSearchParams({
      code: row.code,
      kind: row.kind,
      timeframe: targetTimeframe,
    });
    const state: ScanReturnLocationState = {
      fromScan: {
        pathname: location.pathname,
        search: location.search,
        scrollY: window.scrollY,
      },
    };
    navigate(`/detail?${params.toString()}`, { state });
  };

  return (
    <article
      className="grid grid-cols-1 items-center gap-4 rounded-xl border border-slate-200 bg-white p-4 shadow-2xs transition-colors hover:border-[#176b87]/40 md:grid-cols-[1.2fr_0.9fr_1.6fr_170px_0.8fr_auto]"
    >
      <div className="min-w-0">
        <div className="truncate font-semibold text-slate-900">
          {displayName ?? row.code}
        </div>
        <div className="mt-0.5 text-xs text-slate-500">
          {displayName ? `${row.code} · ` : ''}
          {row.kind === 'etf' ? 'ETF' : '股票'}
        </div>
      </div>

      <div className="flex flex-col items-start gap-1">
        <ActionPill action={row.action} />
        <WatchLabelPills labels={labels} />
        {bestWatchHint && (
          <span className="line-clamp-2 text-xs text-slate-500">{bestWatchHint}</span>
        )}
        {row.error && <span className="text-xs text-rose-600">{reasonLabel(row.error)}</span>}
        {!row.error && row.reason_codes && row.reason_codes.length > 0 && (
          <span className="line-clamp-2 text-xs text-slate-500">
            {row.reason_codes.map(reasonLabel).join('；')}
          </span>
        )}
      </div>

      <div className="min-w-0 space-y-1">
        {shapes.length > 0 ? (
          <ul className="space-y-1">
            {shapes.map((pattern, idx) => {
              const period = pattern.timeframe === '1w' ? '周线' : '日线';
              const eventText = pattern.confirmation_date
                ? `确认 ${pattern.confirmation_date}`
                : pattern.formed_at
                  ? `形成 ${pattern.formed_at}`
                  : '日期未记录';
              const status = breakoutStatus(pattern);
              const qualityLine = formatPatternQualityLine(pattern);
              const isDecisionPattern =
                (row.action === 'CONSIDER_BUY' || row.action === 'WATCH') &&
                pattern.decision_pattern === true;
              const priorHighCleared =
                pattern.pattern_type === 'bull_flag' &&
                typeof pattern.quality?.prior_high_cleared === 'boolean'
                  ? pattern.quality.prior_high_cleared
                  : null;
              return (
                <li
                  key={pattern.pattern_id || `${pattern.timeframe}-${pattern.pattern_type}-${idx}`}
                  className="space-y-0.5 text-xs"
                >
                  <div className="flex flex-wrap items-baseline gap-x-1.5 gap-y-0.5">
                    <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[11px] font-medium text-slate-600">
                      {period}
                    </span>
                    <strong className="font-medium text-slate-800">{patternName(pattern)}</strong>
                    {isDecisionPattern && (
                      <span className="rounded bg-emerald-50 px-1.5 py-0.5 text-[10px] font-medium text-emerald-700">
                        触发
                      </span>
                    )}
                    {priorHighCleared !== null && (
                      <span
                        className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                          priorHighCleared
                            ? 'bg-amber-50 text-amber-800'
                            : 'bg-slate-100 text-slate-600'
                        }`}
                      >
                        {priorHighCleared ? '已破前高' : '未破前高'}
                      </span>
                    )}
                    <span className="text-slate-500">
                      {eventText}
                      {status ? ` · ${status}` : ''}
                    </span>
                  </div>
                  {qualityLine && (
                    <div className="pl-0.5 text-[11px] text-slate-500">{qualityLine}</div>
                  )}
                </li>
              );
            })}
          </ul>
        ) : (
          <span className="text-xs text-slate-400">
            {activePatterns.length ? `${activePatterns.length} 个当前结构` : '无当前形态'}
          </span>
        )}
        {warnings.length > 0 && (
          <div className="text-[11px] text-amber-700">行情提示 · {warnings.length} 项</div>
        )}
      </div>

      <div className="flex items-center">
        <ShapeThumbnail row={row} pattern={thumbPattern} />
      </div>

      <div className="text-right md:text-left">
        <div className="font-semibold text-slate-900">{formatNumber(row.latest_close)}</div>
        {cutoff && <div className="text-xs text-slate-500">截至 {cutoff}</div>}
        {plan && (
          <div className="mt-1 text-[11px] text-slate-600">
            风险 {formatNumber((plan.planned_risk_pct ?? 0) * 100)}%
            {plan.reward_risk != null ? ` · ${formatNumber(plan.reward_risk)}R` : ''}
          </div>
        )}
      </div>

      <div className="flex justify-end">
        <button
          type="button"
          onClick={openDetail}
          aria-label={`查看 ${row.code} 的最新详情`}
          className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition-colors hover:border-[#176b87] hover:text-[#176b87]"
        >
          查看详情 →
        </button>
      </div>
    </article>
  );
}
