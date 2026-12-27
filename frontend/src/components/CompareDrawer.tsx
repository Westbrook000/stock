import { useQueries } from '@tanstack/react-query';
import { useId, useRef } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { getAnalysis } from '../api/caisenApi';
import { formatNumber, patternName } from '../lib/patternCatalog';
import {
  formatInvalidationReference,
  type TradePlanLike,
} from '../lib/patternEvidence';
import {
  MAX_COMPARE_ITEMS,
  applyCompareKeysToParams,
  parseCompareKey,
  parseCompareParam,
  readCompareSnapshots,
  saveCompareSnapshot,
  withWorkbenchContext,
  type CompareItemSnapshot,
} from '../lib/workbenchState';
import { ActionPill } from './ActionPill';
import { useModalDialog } from './useModalDialog';

export function CompareDrawer({
  open,
  onClose,
}: {
  open: boolean;
  onClose: () => void;
}) {
  const [searchParams, setSearchParams] = useSearchParams();
  const navigate = useNavigate();
  const titleId = useId();
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);

  useModalDialog(open, onClose, closeBtnRef);

  const compareKeys = parseCompareParam(searchParams.get('compare'));
  const snapshots = readCompareSnapshots();
  const experiment = searchParams.get('experiment');

  // Hydrate missing snapshots from API when opening a shared `?compare=...` URL
  const hydrationQueries = useQueries({
    queries: compareKeys.map((key) => {
      const { kind, code } = parseCompareKey(key);
      const hasSnapshot = Boolean(snapshots[key]);
      return {
        queryKey: ['compare-hydrate', kind, code, experiment],
        queryFn: async (): Promise<CompareItemSnapshot> => {
          const res = await getAnalysis({ code, kind, timeframe: '1d', experiment });
          const patterns = res.decision?.patterns?.length
            ? res.decision.patterns
            : res.patterns ?? [];
          const firstPattern = patterns[0];
          const plan = (res.decision?.selected_plan ?? firstPattern?.trade_plan) as unknown as
            | TradePlanLike
            | undefined;
          const bars = (res._bars ?? []) as Array<{ close?: number }>;
          const snap: CompareItemSnapshot = {
            key,
            code,
            kind,
            name: (res as { name?: string }).name || code,
            action: res.decision?.action,
            timeframe: '1d',
            patternType: firstPattern?.pattern_type,
            patternName: firstPattern ? patternName(firstPattern) : undefined,
            latestClose: bars.length ? bars[bars.length - 1].close ?? null : null,
            plannedRiskPct: plan?.planned_risk_pct ?? null,
            rewardRisk: plan?.reward_risk ?? null,
            targetText:
              plan?.measured_target_price != null
                ? `首目标 ${formatNumber(plan.measured_target_price)}`
                : undefined,
            invalidationText: firstPattern
              ? formatInvalidationReference(firstPattern as Parameters<typeof formatInvalidationReference>[0])
              : undefined,
          };
          saveCompareSnapshot(snap);
          return snap;
        },
        enabled: open && !hasSnapshot,
        staleTime: 60_000,
      };
    }),
  });

  if (!open) return null;

  const removeItem = (key: string) => {
    const nextKeys = compareKeys.filter((item) => item !== key);
    setSearchParams(applyCompareKeysToParams(searchParams, nextKeys), { replace: true });
  };

  const clearAll = () => {
    setSearchParams(applyCompareKeysToParams(searchParams, []), { replace: true });
  };

  return (
    <div
      className="fixed inset-0 z-40 flex items-end justify-center bg-slate-900/45 p-4 backdrop-blur-[2px] sm:items-center"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        onClick={(e) => e.stopPropagation()}
        className="w-full max-w-5xl rounded-2xl border border-slate-200 bg-white shadow-2xl"
      >
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-5 py-4">
          <div>
            <h2 id={titleId} className="text-base font-bold text-slate-900">
              候选对比（{compareKeys.length} / {MAX_COMPARE_ITEMS}）
            </h2>
            <p className="text-xs text-slate-600">
              对比清单已同步到 URL，可直接复制链接分享；按 Esc 关闭。
            </p>
          </div>
          <div className="flex items-center gap-2">
            {compareKeys.length > 0 && (
              <button
                type="button"
                onClick={clearAll}
                className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                清空对比
              </button>
            )}
            <button
              ref={closeBtnRef}
              type="button"
              onClick={onClose}
              className="rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-700"
            >
              关闭
            </button>
          </div>
        </div>

        <div className="max-h-[70vh] overflow-y-auto p-5">
          {compareKeys.length === 0 ? (
            <div className="rounded-xl border border-dashed border-slate-300 py-12 text-center text-sm text-slate-600">
              尚未加入任何对比标的。在市场扫描或形态详情页点击「+ 对比」即可添加（最多 4 个）。
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {compareKeys.map((key, idx) => {
                const hydrated = hydrationQueries[idx];
                const snap = snapshots[key] ?? hydrated?.data;
                const { kind, code } = parseCompareKey(key);
                const timeframe = snap?.timeframe || '1d';

                return (
                  <article
                    key={key}
                    className="flex flex-col justify-between rounded-xl border border-slate-200 bg-slate-50/70 p-4 text-xs"
                  >
                    <div className="space-y-3">
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <div className="truncate text-sm font-bold text-slate-900">
                            {snap?.name || code}
                          </div>
                          <div className="text-[11px] text-slate-600">
                            {code} · {kind === 'etf' ? 'ETF' : '股票'} ·{' '}
                            {timeframe === '1w' ? '周线' : '日线'}
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => removeItem(key)}
                          aria-label={`移出对比 ${code}`}
                          className="rounded px-1.5 py-0.5 text-slate-500 hover:bg-slate-200 hover:text-slate-900"
                        >
                          ×
                        </button>
                      </div>

                      {snap?.action ? (
                        <ActionPill action={snap.action} />
                      ) : hydrated?.isLoading ? (
                        <span className="inline-block rounded-full bg-slate-200 px-2 py-0.5 text-[11px] text-slate-700">
                          正在补全摘要…
                        </span>
                      ) : (
                        <span className="inline-block rounded-full bg-slate-200 px-2 py-0.5 text-[11px] text-slate-700">
                          待加载摘要
                        </span>
                      )}

                      <dl className="space-y-1.5 border-t border-slate-200 pt-2.5 tabular-nums">
                        <div className="flex justify-between gap-2">
                          <dt className="text-slate-600">当前形态</dt>
                          <dd className="text-right font-medium text-slate-900">
                            {snap?.patternName || '—'}
                          </dd>
                        </div>
                        <div className="flex justify-between gap-2">
                          <dt className="text-slate-600">最新收盘</dt>
                          <dd className="font-semibold text-slate-900">
                            {snap?.latestClose != null
                              ? formatNumber(snap.latestClose)
                              : '—'}
                          </dd>
                        </div>
                        <div className="flex justify-between gap-2">
                          <dt className="text-slate-600">计划风险</dt>
                          <dd className="font-medium text-slate-900">
                            {snap?.plannedRiskPct != null
                              ? `${formatNumber(snap.plannedRiskPct * 100)}%`
                              : '—'}
                          </dd>
                        </div>
                        <div className="flex justify-between gap-2">
                          <dt className="text-slate-600">盈亏比</dt>
                          <dd className="font-semibold text-[#176b87]">
                            {snap?.rewardRisk != null
                              ? `${formatNumber(snap.rewardRisk)}R`
                              : '—'}
                          </dd>
                        </div>
                        {snap?.targetText && (
                          <div className="border-t border-slate-200/70 pt-1.5 text-[11px] text-slate-700">
                            目标：{snap.targetText}
                          </div>
                        )}
                        {snap?.invalidationText && (
                          <div className="text-[11px] text-slate-600">
                            失效：{snap.invalidationText}
                          </div>
                        )}
                        {snap?.cutoff && (
                          <div className="text-[10px] text-slate-500">
                            截至 {snap.cutoff}
                          </div>
                        )}
                      </dl>
                    </div>

                    <div className="mt-4 flex flex-col gap-1.5">
                      <button
                        type="button"
                        onClick={() => {
                          onClose();
                          navigate(
                            withWorkbenchContext('/detail', searchParams, {
                              code,
                              kind,
                              timeframe,
                            }),
                          );
                        }}
                        className="w-full rounded-lg bg-[#176b87] px-3 py-1.5 text-center font-medium text-white hover:bg-[#135970]"
                      >
                        打开详情
                      </button>
                      {snap?.patternType && (
                        <button
                          type="button"
                          onClick={() => {
                            onClose();
                            navigate(
                              withWorkbenchContext('/daily-backtest', searchParams, {
                                shape: snap.patternType,
                              }),
                            );
                          }}
                          className="w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-center font-medium text-slate-700 hover:bg-slate-50"
                        >
                          回测此形态 →
                        </button>
                      )}
                    </div>
                  </article>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
