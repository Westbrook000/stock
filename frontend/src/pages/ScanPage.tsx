import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect, useMemo, useRef, useState } from 'react';
import { useLocation, useSearchParams } from 'react-router-dom';
import {
  createScan,
  deleteScan,
  getHealth,
  getJob,
  getScanResults,
  listScans,
  startDataRefresh,
  type ScanRunItem,
} from '../api/caisenApi';
import { ScanQualityFilterBar } from '../components/ScanQualityFilterBar';
import { ScanResultRowCard } from '../components/ScanResultRowCard';
import {
  EMPTY_QUALITY_FILTERS,
  qualityFiltersToParamUpdates,
  readQualityFiltersFromSearch,
  type QualityFilterParams,
} from '../lib/scanResults';
import { JOB_TERMINAL_STATUSES } from '../lib/jobs';
import {
  ACTION_LABELS,
  HISTORY_PATTERN_OPTIONS,
  HISTORY_STATUS_LABELS,
  PATTERN_NAMES,
  UNIFIED_FLAG_EXPERIMENTS,
  formatTimestamp,
  getScanPatternOptions,
} from '../lib/patternCatalog';
import type { ScanRestoreLocationState } from '../lib/scanReturn';

function parseCsvParam(raw: string | null): string[] {
  if (!raw) return [];
  return raw
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);
}

export function ScanPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const location = useLocation();
  const queryClient = useQueryClient();
  const restoreScrollY = (location.state as ScanRestoreLocationState | null)?.scanScrollY;
  const scrollRestoredRef = useRef(false);

  const tab = searchParams.get('tab') === 'new' ? 'new' : 'history';
  const requestedExperiment = searchParams.get('experiment');
  const experiment = UNIFIED_FLAG_EXPERIMENTS.includes(
    requestedExperiment as (typeof UNIFIED_FLAG_EXPERIMENTS)[number],
  )
    ? requestedExperiment
    : null;

  // --- Shared health query for Scan Shape Scope ---
  const healthQuery = useQuery({
    queryKey: ['health'],
    queryFn: getHealth,
  });

  const availableScanPatterns = useMemo(
    () => getScanPatternOptions(healthQuery.data?.scan_pattern_types ?? [], experiment),
    [healthQuery.data?.scan_pattern_types, experiment],
  );

  // --- History tab URL-synced state ---
  const urlRunId = searchParams.get('run_id') ?? '';
  const historyPage = Math.max(1, Number(searchParams.get('page') ?? '1') || 1);
  const historyQ = searchParams.get('q') ?? '';
  const historyKind = searchParams.get('kind') ?? '';
  const historyAction = searchParams.get('action') ?? '';
  const historyTimeframes = searchParams.get('timeframes') ?? '';
  const historyCategory = searchParams.get('category') ?? '';
  const historySort = searchParams.get('sort') ?? 'rank';
  const historyOrder = searchParams.get('order') ?? 'asc';
  const includeSmallRuns = searchParams.get('include_small') === 'true';
  const historyPatterns = useMemo(
    () => parseCsvParam(searchParams.get('pattern_types')).filter((p) => p !== 'triangle_top'),
    [searchParams],
  );
  const historyQuality = useMemo(
    () => readQualityFiltersFromSearch(searchParams),
    [searchParams],
  );
  const historyQualityKey = useMemo(() => JSON.stringify(historyQuality), [historyQuality]);

  // Local draft inputs for the history filter form
  const [draftQ, setDraftQ] = useState(historyQ);
  const [draftKind, setDraftKind] = useState(historyKind);
  const [draftAction, setDraftAction] = useState(historyAction);
  const [draftTimeframes, setDraftTimeframes] = useState(historyTimeframes);
  const [draftCategory, setDraftCategory] = useState(historyCategory);
  const [draftSort, setDraftSort] = useState(historySort);
  const [draftOrder, setDraftOrder] = useState(historyOrder);
  const [draftPatterns, setDraftPatterns] = useState<string[]>(historyPatterns);
  const [draftQuality, setDraftQuality] = useState<QualityFilterParams>(historyQuality);

  useEffect(() => {
    setDraftQ(historyQ);
    setDraftKind(historyKind);
    setDraftAction(historyAction);
    setDraftTimeframes(historyTimeframes);
    setDraftCategory(historyCategory);
    setDraftSort(historySort);
    setDraftOrder(historyOrder);
    setDraftPatterns(historyPatterns);
    setDraftQuality(historyQuality);
  }, [
    historyQ,
    historyKind,
    historyAction,
    historyTimeframes,
    historyCategory,
    historySort,
    historyOrder,
    historyPatterns,
    historyQuality,
  ]);

  const scansListQuery = useQuery({
    queryKey: ['scans', 1, includeSmallRuns],
    queryFn: () => listScans(1, includeSmallRuns),
    enabled: tab === 'history',
  });

  const [deleteScanError, setDeleteScanError] = useState('');

  const deleteScanMutation = useMutation({
    mutationFn: (runId: string) => deleteScan(runId),
    onSuccess: (_res, deletedId) => {
      setDeleteScanError('');
      queryClient.invalidateQueries({ queryKey: ['scans'] });
      if (urlRunId === deletedId) {
        updateHistoryParams({ run_id: null });
      }
    },
    onError: (err: Error) => {
      setDeleteScanError(`删除任务失败：${err.message}`);
    },
  });

  const historyRuns = scansListQuery.data?.items ?? [];
  const activeRunId = useMemo(() => {
    if (urlRunId && historyRuns.some((r) => r.run_id === urlRunId)) return urlRunId;
    return historyRuns[0]?.run_id ?? '';
  }, [urlRunId, historyRuns]);

  const activeRun: ScanRunItem | undefined = useMemo(
    () => historyRuns.find((r) => r.run_id === activeRunId),
    [historyRuns, activeRunId],
  );

  const historyResultsQuery = useQuery({
    queryKey: [
      'scan-results',
      activeRunId,
      historyPage,
      historyQ,
      historyKind,
      historyCategory,
      historyAction,
      historyPatterns.join(','),
      historyTimeframes,
      historySort,
      historyOrder,
      historyQualityKey,
    ],
    queryFn: () =>
      getScanResults(activeRunId, {
        page: historyPage,
        q: historyQ,
        kind: historyKind,
        category: historyCategory,
        action: historyAction,
        patternTypes: historyPatterns,
        timeframes: historyTimeframes,
        sort: historySort,
        order: historyOrder,
        ...historyQuality,
      }),
    enabled: tab === 'history' && Boolean(activeRunId),
  });

  const buyCountQuery = useQuery({
    queryKey: ['scan-overview-count', activeRunId, 'CONSIDER_BUY'],
    queryFn: () => getScanResults(activeRunId, { action: 'CONSIDER_BUY', page: 1 }),
    enabled: tab === 'history' && Boolean(activeRunId),
  });

  const watchCountQuery = useQuery({
    queryKey: ['scan-overview-count', activeRunId, 'WATCH'],
    queryFn: () => getScanResults(activeRunId, { action: 'WATCH', page: 1 }),
    enabled: tab === 'history' && Boolean(activeRunId),
  });

  // --- New Scan tab state ---
  const [scanTimeframes, setScanTimeframes] = useState<string[]>(['1d', '1w']);
  const [scanKinds, setScanKinds] = useState<string[]>(['stock', 'etf']);
  const [scanLimit, setScanLimit] = useState('');
  const [scanDateFrom, setScanDateFrom] = useState('');
  const [scanDateTo, setScanDateTo] = useState('');
  const [scanPatterns, setScanPatterns] = useState<string[]>([]);
  const [scanPatternsInitialized, setScanPatternsInitialized] = useState(false);
  const [scanError, setScanError] = useState('');

  useEffect(() => {
    if (!scanPatternsInitialized && availableScanPatterns.length > 0) {
      setScanPatterns(availableScanPatterns);
      setScanPatternsInitialized(true);
    }
  }, [availableScanPatterns, scanPatternsInitialized]);

  const [activeJobId, setActiveJobId] = useState<string | null>(() => searchParams.get('job_id'));
  const newScanActionFilter = searchParams.get('new_action') ?? '';
  const newScanShapeFilter = useMemo(
    () => parseCsvParam(searchParams.get('new_pattern_types')),
    [searchParams],
  );
  const newScanSort = searchParams.get('new_sort') ?? 'rank';
  const newScanOrder = searchParams.get('new_order') ?? 'asc';
  const newScanQuality = useMemo(
    () => readQualityFiltersFromSearch(searchParams, 'new_'),
    [searchParams],
  );
  const newScanQualityKey = useMemo(() => JSON.stringify(newScanQuality), [newScanQuality]);
  const newScanPage = Math.max(1, Number(searchParams.get('new_page') ?? '1') || 1);

  const [refreshJobId, setRefreshJobId] = useState<string | null>(null);

  const jobQuery = useQuery({
    queryKey: ['job', activeJobId],
    queryFn: () => getJob(activeJobId!),
    enabled: Boolean(activeJobId),
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      if (status && JOB_TERMINAL_STATUSES.has(status)) return false;
      return 2000;
    },
  });

  const refreshJobQuery = useQuery({
    queryKey: ['job', refreshJobId],
    queryFn: () => getJob(refreshJobId!),
    enabled: Boolean(refreshJobId),
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      if (status && JOB_TERMINAL_STATUSES.has(status)) return false;
      return 2000;
    },
  });

  const jobData = jobQuery.data;
  const jobFinishedWithResults = Boolean(
    activeJobId &&
      jobData &&
      ['completed', 'partial_failed', 'interrupted'].includes(jobData.status) &&
      (jobData.status !== 'interrupted' || (jobData.result_count ?? 0) > 0),
  );

  const newScanResultsQuery = useQuery({
    queryKey: [
      'new-scan-results',
      activeJobId,
      newScanPage,
      newScanActionFilter,
      newScanShapeFilter.join(','),
      newScanSort,
      newScanOrder,
      newScanQualityKey,
    ],
    queryFn: () =>
      getScanResults(activeJobId!, {
        page: newScanPage,
        action: newScanActionFilter,
        patternTypes: newScanShapeFilter,
        sort: newScanSort,
        order: newScanOrder,
        ...newScanQuality,
      }),
    enabled: tab === 'new' && jobFinishedWithResults,
  });

  const startScanMutation = useMutation({
    mutationFn: createScan,
    onSuccess: (res) => {
      setScanError('');
      setActiveJobId(res.job_id);
      const next = new URLSearchParams(searchParams);
      next.set('tab', 'new');
      next.set('job_id', res.job_id);
      next.delete('new_action');
      next.delete('new_pattern_types');
      next.delete('new_page');
      setSearchParams(next, { replace: true });
    },
    onError: (err: Error) => {
      setScanError(`扫描无法启动：${err.message}`);
    },
  });

  const refreshAllMutation = useMutation({
    mutationFn: () => startDataRefresh({ scope: 'all' }),
    onSuccess: (res) => {
      setRefreshJobId(res.job_id);
    },
  });

  const switchTab = (nextTab: 'history' | 'new') => {
    const next = new URLSearchParams(searchParams);
    next.set('tab', nextTab);
    setSearchParams(next);
  };

  const updateHistoryParams = (updates: Record<string, string | null>, resetPage = true) => {
    const next = new URLSearchParams(searchParams);
    next.set('tab', 'history');
    if (activeRunId && !next.get('run_id')) next.set('run_id', activeRunId);
    if (resetPage) next.set('page', '1');
    for (const [k, v] of Object.entries(updates)) {
      if (v) next.set(k, v);
      else next.delete(k);
    }
    setSearchParams(next);
  };

  const updateNewScanParams = (updates: Record<string, string | null>, resetPage = true) => {
    const next = new URLSearchParams(searchParams);
    next.set('tab', 'new');
    if (resetPage) next.set('new_page', '1');
    for (const [k, v] of Object.entries(updates)) {
      if (v) next.set(k, v);
      else next.delete(k);
    }
    setSearchParams(next);
  };

  const handleStartScan = () => {
    if (!scanTimeframes.length) {
      setScanError('请至少选择一个分析周期。');
      return;
    }
    if (!scanKinds.length) {
      setScanError('请至少选择股票或 ETF。');
      return;
    }
    if (scanDateFrom && scanDateTo && scanDateFrom > scanDateTo) {
      setScanError('起始日期不能晚于截止日期。');
      return;
    }
    const filteredShapes = scanPatterns.filter((p) => p !== 'triangle_top');
    if (!filteredShapes.length) {
      setScanError('请至少选择一种扫描形态。');
      return;
    }
    setScanError('');
    startScanMutation.mutate({
      timeframes: scanTimeframes,
      kinds: scanKinds,
      pattern_types: filteredShapes,
      limit: scanLimit.trim() ? Number(scanLimit.trim()) : undefined,
      date_from: scanDateFrom || undefined,
      date_to: scanDateTo || undefined,
      experiment: experiment || undefined,
    });
  };

  const handleRefreshAll = () => {
    if (
      window.confirm(
        '逐个更新本地全部股票和 ETF 行情？上游可能限流；失败标的会保留旧文件。',
      )
    ) {
      refreshAllMutation.mutate();
    }
  };

  const toggleItem = (list: string[], value: string, setter: (next: string[]) => void) => {
    setter(list.includes(value) ? list.filter((x) => x !== value) : [...list, value]);
  };

  const inv = (activeRun?.inventory ?? {}) as {
    stock_count?: number;
    etf_count?: number;
    failed_count?: number;
  };
  const splitKnown = Number.isInteger(inv.stock_count) && Number.isInteger(inv.etf_count);
  const totalMix = (inv.stock_count ?? 0) + (inv.etf_count ?? 0);

  const isPollingScan = Boolean(
    activeJobId && (!jobData || !JOB_TERMINAL_STATUSES.has(jobData.status)),
  );

  const activeListReady =
    tab === 'history'
      ? Boolean(historyResultsQuery.data) || historyResultsQuery.isError
      : jobFinishedWithResults
        ? Boolean(newScanResultsQuery.data) || newScanResultsQuery.isError
        : false;

  useEffect(() => {
    if (
      scrollRestoredRef.current ||
      typeof restoreScrollY !== 'number' ||
      !activeListReady
    ) {
      return;
    }
    scrollRestoredRef.current = true;
    window.scrollTo(0, restoreScrollY);
  }, [restoreScrollY, activeListReady]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">市场扫描</h1>
          <p className="mt-1 text-sm text-slate-500">
            从股票与 ETF 中筛选买入机会，按日线和周线复核形态。
          </p>
        </div>

        <div className="inline-flex rounded-lg border border-slate-200 bg-white p-1 shadow-2xs">
          <button
            type="button"
            aria-pressed={tab === 'history'}
            onClick={() => switchTab('history')}
            className={`rounded-md px-4 py-1.5 text-sm font-medium transition-colors ${
              tab === 'history'
                ? 'bg-[#122e2d] text-white'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            历史结果
          </button>
          <button
            type="button"
            aria-pressed={tab === 'new'}
            onClick={() => switchTab('new')}
            className={`rounded-md px-4 py-1.5 text-sm font-medium transition-colors ${
              tab === 'new'
                ? 'bg-[#122e2d] text-white'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            新建扫描
          </button>
        </div>
      </div>

      {tab === 'history' ? (
        <div className="space-y-5">
          {/* History run picker */}
          <div className="flex flex-wrap items-end gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-2xs">
            <label className="flex min-w-72 flex-1 flex-col gap-1 text-xs font-medium text-slate-600">
              历史扫描任务
              <select
                value={activeRunId}
                onChange={(e) => updateHistoryParams({ run_id: e.target.value })}
                className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-800"
              >
                {historyRuns.length === 0 ? (
                  <option value="">尚无历史扫描任务</option>
                ) : (
                  historyRuns.map((run) => {
                    const params = (run.params ?? {}) as Record<string, unknown>;
                    const range = params._legacy_import
                      ? '旧任务参数未记录'
                      : `${String(params.date_from || '最早')} 至 ${String(params.date_to || '最新')}`;
                    const statusText = HISTORY_STATUS_LABELS[run.status] || run.status;
                    return (
                      <option key={run.run_id} value={run.run_id ?? ''}>
                        {formatTimestamp(run.created_at)} · {statusText} · {range} ·{' '}
                        {run.scanned ?? 0}/{run.total ?? 0}
                      </option>
                    );
                  })
                )}
              </select>
            </label>
            <label className="inline-flex items-center gap-1.5 text-xs text-slate-700">
              <input
                type="checkbox"
                checked={includeSmallRuns}
                onChange={(e) =>
                  updateHistoryParams({
                    include_small: e.target.checked ? 'true' : null,
                  })
                }
              />
              显示小样本/测试任务
            </label>
            <button
              type="button"
              onClick={() => queryClient.invalidateQueries({ queryKey: ['scans'] })}
              className="rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
            >
              刷新任务列表
            </button>
            <button
              type="button"
              disabled={
                !activeRun ||
                ['queued', 'running'].includes(activeRun.status) ||
                deleteScanMutation.isPending
              }
              onClick={() => {
                if (!activeRun?.run_id) return;
                if (window.confirm('确认删除当前历史扫描任务及其全部结果？此操作不可撤销。')) {
                  deleteScanMutation.mutate(activeRun.run_id);
                }
              }}
              className="rounded-lg border border-rose-300 bg-white px-3.5 py-2 text-sm font-medium text-rose-700 hover:bg-rose-50 disabled:opacity-40"
            >
              删除任务
            </button>
          </div>

          {deleteScanError && (
            <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-2.5 text-sm text-rose-700">
              {deleteScanError}
            </div>
          )}

          {/* Overview metrics */}
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <article className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs">
              <div className="text-xs font-medium text-slate-500">扫描覆盖</div>
              <strong className="mt-1 block text-2xl font-bold text-slate-900">
                {activeRun ? Number(activeRun.scanned ?? 0).toLocaleString('zh-CN') : '—'}
              </strong>
              {splitKnown && totalMix > 0 && (
                <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
                  <div
                    className="h-full bg-[#176b87]"
                    style={{ width: `${(100 * (inv.stock_count ?? 0)) / totalMix}%` }}
                  />
                </div>
              )}
              <small className="mt-1.5 block text-xs text-slate-500">
                {splitKnown
                  ? `股票 ${inv.stock_count?.toLocaleString('zh-CN')} · ETF ${inv.etf_count?.toLocaleString('zh-CN')}`
                  : activeRun
                    ? HISTORY_STATUS_LABELS[activeRun.status] || activeRun.status
                    : '等待任务数据'}
              </small>
            </article>

            <button
              type="button"
              disabled={!activeRun}
              aria-pressed={historyAction === 'CONSIDER_BUY'}
              onClick={() => updateHistoryParams({ action: 'CONSIDER_BUY' })}
              className={`rounded-xl border p-4 text-left shadow-2xs transition-colors ${
                historyAction === 'CONSIDER_BUY'
                  ? 'border-emerald-500 bg-emerald-50/60'
                  : 'border-slate-200 bg-white hover:border-emerald-300'
              } disabled:opacity-50`}
            >
              <div className="text-xs font-medium text-emerald-700">可考虑买入</div>
              <strong className="mt-1 block text-2xl font-bold text-slate-900">
                {buyCountQuery.data ? buyCountQuery.data.total.toLocaleString('zh-CN') : '—'}
              </strong>
              <small className="mt-1.5 block text-xs text-slate-500">查看买入候选 ↗</small>
            </button>

            <button
              type="button"
              disabled={!activeRun}
              aria-pressed={historyAction === 'WATCH'}
              onClick={() => updateHistoryParams({ action: 'WATCH' })}
              className={`rounded-xl border p-4 text-left shadow-2xs transition-colors ${
                historyAction === 'WATCH'
                  ? 'border-amber-500 bg-amber-50/60'
                  : 'border-slate-200 bg-white hover:border-amber-300'
              } disabled:opacity-50`}
            >
              <div className="text-xs font-medium text-amber-700">重点关注</div>
              <strong className="mt-1 block text-2xl font-bold text-slate-900">
                {watchCountQuery.data ? watchCountQuery.data.total.toLocaleString('zh-CN') : '—'}
              </strong>
              <small className="mt-1.5 block text-xs text-slate-500">查看临近突破的标的 ↗</small>
            </button>
          </div>

          {/* Filter sheet + results */}
          <section className="space-y-4 rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
            <div className="flex items-center justify-between">
              <h2 className="text-base font-semibold text-slate-900">标的列表</h2>
              <span className="text-xs text-slate-400">任务快照</span>
            </div>

            {activeRun && (
              <div className="rounded-lg bg-slate-50 px-3.5 py-2.5 text-xs text-slate-600">
                <strong className="font-semibold text-slate-800">
                  {HISTORY_STATUS_LABELS[activeRun.status] || activeRun.status}
                </strong>{' '}
                · 已扫描 {activeRun.scanned ?? 0} / {activeRun.total ?? 0}
                {typeof inv.failed_count === 'number' ? ` · 失败 ${inv.failed_count}` : ''} · 规则{' '}
                {activeRun.rule_version || '未记录'}（列表显示任务当时保存的结果；打开详情会加载最新行情）
              </div>
            )}

            <form
              onSubmit={(e) => {
                e.preventDefault();
                updateHistoryParams({
                  q: draftQ.trim() || null,
                  kind: draftKind || null,
                  action: draftAction || null,
                  timeframes: draftTimeframes || null,
                  category: draftCategory.trim() || null,
                  sort: draftSort !== 'rank' ? draftSort : null,
                  order: draftOrder !== 'asc' ? draftOrder : null,
                  pattern_types: draftPatterns.length ? draftPatterns.join(',') : null,
                  ...qualityFiltersToParamUpdates(draftQuality),
                });
              }}
              className="space-y-3"
            >
              <div className="flex flex-wrap items-end gap-3">
                <label className="flex flex-col gap-1 text-xs font-medium text-slate-600">
                  代码或名称
                  <input
                    type="search"
                    value={draftQ}
                    onChange={(e) => setDraftQ(e.target.value)}
                    placeholder="如 000001"
                    className="w-40 rounded-lg border border-slate-300 px-2.5 py-1.5 text-sm"
                  />
                </label>
                <label className="flex flex-col gap-1 text-xs font-medium text-slate-600">
                  标的
                  <select
                    value={draftKind}
                    onChange={(e) => setDraftKind(e.target.value)}
                    className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm"
                  >
                    <option value="">股票 + ETF</option>
                    <option value="stock">股票</option>
                    <option value="etf">ETF</option>
                  </select>
                </label>
                <label className="flex flex-col gap-1 text-xs font-medium text-slate-600">
                  行动
                  <select
                    value={draftAction}
                    onChange={(e) => setDraftAction(e.target.value)}
                    className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm"
                  >
                    <option value="">全部行动</option>
                    {Object.entries(ACTION_LABELS).map(([k, label]) => (
                      <option key={k} value={k}>
                        {label}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="flex flex-col gap-1 text-xs font-medium text-slate-600">
                  周期
                  <select
                    value={draftTimeframes}
                    onChange={(e) => setDraftTimeframes(e.target.value)}
                    className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm"
                  >
                    <option value="">日线 + 周线</option>
                    <option value="1d">日线</option>
                    <option value="1w">周线</option>
                  </select>
                </label>
                <button
                  type="submit"
                  className="rounded-lg bg-[#176b87] px-4 py-1.5 text-sm font-medium text-white hover:bg-[#135970]"
                >
                  筛选
                </button>
                <button
                  type="button"
                  onClick={() => {
                    updateHistoryParams({
                      q: null,
                      kind: null,
                      action: null,
                      timeframes: null,
                      category: null,
                      sort: null,
                      order: null,
                      pattern_types: null,
                      ...qualityFiltersToParamUpdates(EMPTY_QUALITY_FILTERS),
                    });
                  }}
                  className="rounded-lg border border-slate-300 bg-white px-3.5 py-1.5 text-sm font-medium text-slate-700 hover:bg-slate-50"
                >
                  清空
                </button>
              </div>

              <details className="rounded-lg border border-slate-200 bg-slate-50/70 p-3 text-xs">
                <summary className="cursor-pointer font-medium text-slate-700">
                  形态与排序{draftPatterns.length ? ` · 已选 ${draftPatterns.length}` : ''}
                </summary>
                <div className="mt-3 space-y-3">
                  <div className="flex flex-wrap gap-3">
                    {HISTORY_PATTERN_OPTIONS.map((type) => (
                      <label key={type} className="inline-flex items-center gap-1.5 text-slate-700">
                        <input
                          type="checkbox"
                          checked={draftPatterns.includes(type)}
                          onChange={() => toggleItem(draftPatterns, type, setDraftPatterns)}
                        />
                        {PATTERN_NAMES[type] || type}
                      </label>
                    ))}
                  </div>
                  <div className="flex flex-wrap gap-3 pt-1">
                    <label className="flex items-center gap-1.5 text-slate-600">
                      资产类别
                      <input
                        type="text"
                        value={draftCategory}
                        onChange={(e) => setDraftCategory(e.target.value)}
                        placeholder="如 equity、bond"
                        className="rounded border border-slate-300 bg-white px-2 py-1 text-xs"
                      />
                    </label>
                  </div>
                </div>
              </details>

              <ScanQualityFilterBar
                filters={draftQuality}
                sort={draftSort}
                order={draftOrder}
                onFiltersChange={(next) => {
                  setDraftQuality(next);
                  updateHistoryParams(qualityFiltersToParamUpdates(next));
                }}
                onSortChange={(nextSort, nextOrder) => {
                  setDraftSort(nextSort);
                  setDraftOrder(nextOrder);
                  updateHistoryParams({
                    sort: nextSort !== 'rank' ? nextSort : null,
                    order: nextOrder !== 'asc' ? nextOrder : null,
                  });
                }}
                onResetFilters={() => {
                  setDraftQuality(EMPTY_QUALITY_FILTERS);
                  updateHistoryParams(qualityFiltersToParamUpdates(EMPTY_QUALITY_FILTERS));
                }}
              />
            </form>

            {historyResultsQuery.isLoading ? (
              <p className="py-6 text-center text-sm text-slate-500">正在读取保存的扫描结果…</p>
            ) : historyResultsQuery.isError ? (
              <div className="rounded-lg border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700">
                无法读取保存结果：{(historyResultsQuery.error as Error).message}
              </div>
            ) : (historyResultsQuery.data?.items.length ?? 0) === 0 ? (
              <div className="rounded-lg border border-dashed border-slate-200 py-8 text-center text-sm text-slate-500">
                没有符合筛选条件的保存结果。可清空筛选后重试。
              </div>
            ) : (
              <div className="space-y-3">
                {historyResultsQuery.data!.items.map((row) => (
                  <ScanResultRowCard
                    key={`${row.kind}-${row.code}`}
                    row={row}
                    selectedPatternTypes={historyPatterns}
                    selectedTimeframe={historyTimeframes}
                  />
                ))}
              </div>
            )}

            <div className="flex items-center justify-between border-t border-slate-100 pt-3 text-xs text-slate-600">
              <button
                type="button"
                disabled={historyPage <= 1}
                onClick={() => updateHistoryParams({ page: String(historyPage - 1) }, false)}
                className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-medium disabled:opacity-40"
              >
                上一页
              </button>
              <span>
                {historyResultsQuery.data
                  ? `第 ${historyPage} 页 · 共 ${historyResultsQuery.data.total} 个标的`
                  : ''}
              </span>
              <button
                type="button"
                disabled={
                  !historyResultsQuery.data ||
                  historyPage * (historyResultsQuery.data.page_size || 50) >=
                    historyResultsQuery.data.total
                }
                onClick={() => updateHistoryParams({ page: String(historyPage + 1) }, false)}
                className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-medium disabled:opacity-40"
              >
                下一页
              </button>
            </div>
          </section>
        </div>
      ) : (
        <div className="space-y-5">
          <p className="text-xs text-slate-500">
            日线识别最近 5 年，周线识别最近 10
            年，交易日历核实完整的周线才参与正式判断。更早行情只用于低位参考；历史扫描以所选截止日为准。
          </p>

          <section className="space-y-4 rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
            <h2 className="text-base font-semibold text-slate-900">扫描范围</h2>
            <div className="flex flex-wrap items-end gap-4">
              <fieldset className="flex items-center gap-3 rounded-lg border border-slate-200 px-3 py-2 text-xs">
                <legend className="px-1 font-medium text-slate-500">分析周期</legend>
                {[
                  { value: '1d', label: '日线' },
                  { value: '1w', label: '周线' },
                ].map((tf) => (
                  <label key={tf.value} className="inline-flex items-center gap-1.5 text-slate-700">
                    <input
                      type="checkbox"
                      checked={scanTimeframes.includes(tf.value)}
                      onChange={() => toggleItem(scanTimeframes, tf.value, setScanTimeframes)}
                    />
                    {tf.label}
                  </label>
                ))}
              </fieldset>

              <fieldset className="flex items-center gap-3 rounded-lg border border-slate-200 px-3 py-2 text-xs">
                <legend className="px-1 font-medium text-slate-500">标的类型</legend>
                {[
                  { value: 'stock', label: '股票' },
                  { value: 'etf', label: 'ETF' },
                ].map((k) => (
                  <label key={k.value} className="inline-flex items-center gap-1.5 text-slate-700">
                    <input
                      type="checkbox"
                      checked={scanKinds.includes(k.value)}
                      onChange={() => toggleItem(scanKinds, k.value, setScanKinds)}
                    />
                    {k.label}
                  </label>
                ))}
              </fieldset>

              <label className="flex flex-col gap-1 text-xs font-medium text-slate-600">
                最多扫描
                <input
                  type="number"
                  min={1}
                  max={10000}
                  value={scanLimit}
                  onChange={(e) => setScanLimit(e.target.value)}
                  placeholder="不限"
                  className="w-24 rounded-lg border border-slate-300 px-2.5 py-1.5 text-sm"
                />
              </label>

              <label className="flex flex-col gap-1 text-xs font-medium text-slate-600">
                起始日期
                <input
                  type="date"
                  value={scanDateFrom}
                  onChange={(e) => setScanDateFrom(e.target.value)}
                  className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-sm"
                />
              </label>

              <label className="flex flex-col gap-1 text-xs font-medium text-slate-600">
                截止日期
                <input
                  type="date"
                  value={scanDateTo}
                  onChange={(e) => setScanDateTo(e.target.value)}
                  className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-sm"
                />
              </label>

              <button
                type="button"
                disabled={
                  !availableScanPatterns.length ||
                  startScanMutation.isPending ||
                  isPollingScan
                }
                onClick={handleStartScan}
                className="rounded-lg bg-[#122e2d] px-4 py-2 text-sm font-medium text-white hover:bg-[#19403e] disabled:opacity-50"
              >
                {startScanMutation.isPending ? '正在提交…' : '开始扫描'}
              </button>

              <button
                type="button"
                disabled={refreshAllMutation.isPending}
                onClick={handleRefreshAll}
                className="rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
              >
                更新全部行情
              </button>
            </div>

            <details className="rounded-lg border border-slate-200 bg-slate-50/70 p-3 text-xs">
              <summary className="cursor-pointer font-medium text-slate-700">
                扫描形态（可多选，当前启用 {scanPatterns.length} 种）
              </summary>
              <div className="mt-2.5 flex flex-wrap gap-3">
                {availableScanPatterns.map((type) => (
                  <label key={type} className="inline-flex items-center gap-1.5 text-slate-700">
                    <input
                      type="checkbox"
                      checked={scanPatterns.includes(type)}
                      onChange={() => toggleItem(scanPatterns, type, setScanPatterns)}
                    />
                    {PATTERN_NAMES[type] || type}
                  </label>
                ))}
              </div>
            </details>

            <p className="text-xs text-slate-500">
              本次只识别勾选的形态，并用它们生成扫描判断。起始日期筛选结果，截止日期限定可用行情。
            </p>
          </section>

          {scanError && (
            <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
              {scanError}
            </div>
          )}

          {refreshJobQuery.data && (
            <div className="rounded-lg border border-sky-200 bg-sky-50 px-4 py-3 text-xs text-sky-900">
              行情更新状态：{HISTORY_STATUS_LABELS[refreshJobQuery.data.status] || refreshJobQuery.data.status}{' '}
              · {Math.round((refreshJobQuery.data.progress ?? 0) * 100)}%（成功{' '}
              {refreshJobQuery.data.success_count ?? 0} / 失败{' '}
              {refreshJobQuery.data.failure_count ?? 0}）
            </div>
          )}

          {activeJobId && jobData && (
            <div
              role="status"
              className="rounded-xl border border-slate-200 bg-white px-4 py-3 text-sm text-slate-700 shadow-2xs"
            >
              <div className="flex items-center justify-between">
                <span>
                  {HISTORY_STATUS_LABELS[jobData.status] || '扫描中'} ·{' '}
                  {Math.round((jobData.progress ?? 0) * 100)}% · {jobData.scanned ?? 0}/
                  {jobData.total ?? 0}
                </span>
                {jobData.status === 'failed' && (
                  <span className="text-rose-600">{jobData.error || '未知错误'}</span>
                )}
              </div>
              <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
                <div
                  className="h-full bg-[#176b87] transition-all"
                  style={{ width: `${Math.min(100, Math.round((jobData.progress ?? 0) * 100))}%` }}
                />
              </div>
            </div>
          )}

          {jobFinishedWithResults && (
            <section className="space-y-4 rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-3">
                  <label className="flex items-center gap-1.5 text-xs font-medium text-slate-600">
                    行动
                    <select
                      value={newScanActionFilter}
                      onChange={(e) =>
                        updateNewScanParams({ new_action: e.target.value || null })
                      }
                      className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm"
                    >
                      <option value="">全部行动</option>
                      {Object.entries(ACTION_LABELS).map(([k, label]) => (
                        <option key={k} value={k}>
                          {label}
                        </option>
                      ))}
                    </select>
                  </label>

                  <button
                    type="button"
                    aria-pressed={newScanActionFilter === 'CONSIDER_BUY'}
                    onClick={() =>
                      updateNewScanParams({
                        new_action:
                          newScanActionFilter === 'CONSIDER_BUY' ? null : 'CONSIDER_BUY',
                      })
                    }
                    className={`rounded-lg border px-3 py-1.5 text-xs font-medium ${
                      newScanActionFilter === 'CONSIDER_BUY'
                        ? 'border-emerald-600 bg-emerald-50 text-emerald-800'
                        : 'border-slate-300 bg-white text-slate-700'
                    }`}
                  >
                    只看可考虑买入
                  </button>

                  <button
                    type="button"
                    onClick={() => {
                      updateNewScanParams({
                        new_action: null,
                        new_pattern_types: null,
                        new_sort: null,
                        new_order: null,
                        ...qualityFiltersToParamUpdates(EMPTY_QUALITY_FILTERS, 'new_'),
                      });
                    }}
                    className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50"
                  >
                    重置筛选
                  </button>
                </div>

                <span className="text-xs text-slate-500">
                  {newScanResultsQuery.data
                    ? `筛选后 ${newScanResultsQuery.data.total} 个标的`
                    : '正在读取扫描结果…'}
                </span>
              </div>

              {(jobData?.pattern_types?.length || availableScanPatterns.length) > 0 && (
                <div className="flex flex-wrap gap-3 rounded-lg bg-slate-50 p-3 text-xs">
                  {(jobData?.pattern_types ?? availableScanPatterns)
                    .filter((p) => p !== 'triangle_top')
                    .map((type) => (
                      <label key={type} className="inline-flex items-center gap-1.5 text-slate-700">
                        <input
                          type="checkbox"
                          checked={newScanShapeFilter.includes(type)}
                          onChange={() => {
                            const nextShapes = newScanShapeFilter.includes(type)
                              ? newScanShapeFilter.filter((item) => item !== type)
                              : [...newScanShapeFilter, type];
                            updateNewScanParams({
                              new_pattern_types: nextShapes.length ? nextShapes.join(',') : null,
                            });
                          }}
                        />
                        {PATTERN_NAMES[type] || type}
                      </label>
                    ))}
                </div>
              )}

              <ScanQualityFilterBar
                compact
                filters={newScanQuality}
                sort={newScanSort}
                order={newScanOrder}
                onFiltersChange={(next) => {
                  updateNewScanParams(qualityFiltersToParamUpdates(next, 'new_'));
                }}
                onSortChange={(nextSort, nextOrder) => {
                  updateNewScanParams({
                    new_sort: nextSort !== 'rank' ? nextSort : null,
                    new_order: nextOrder !== 'asc' ? nextOrder : null,
                  });
                }}
                onResetFilters={() => {
                  updateNewScanParams(qualityFiltersToParamUpdates(EMPTY_QUALITY_FILTERS, 'new_'));
                }}
              />

              {newScanResultsQuery.isLoading ? (
                <p className="py-6 text-center text-sm text-slate-500">正在加载扫描结果…</p>
              ) : (newScanResultsQuery.data?.items.length ?? 0) === 0 ? (
                <div className="rounded-lg border border-dashed border-slate-200 py-8 text-center text-sm text-slate-500">
                  没有标的符合当前筛选。可重置筛选查看完整扫描结果。
                </div>
              ) : (
                <div className="space-y-3">
                  {newScanResultsQuery.data!.items.map((row) => (
                    <ScanResultRowCard
                      key={`${row.kind}-${row.code}`}
                      row={row}
                      selectedPatternTypes={newScanShapeFilter}
                      defaultTimeframe={scanTimeframes[0] || '1d'}
                    />
                  ))}
                </div>
              )}

              {newScanResultsQuery.data && newScanResultsQuery.data.total > 0 && (
                <div className="flex items-center justify-between border-t border-slate-100 pt-3 text-xs text-slate-600">
                  <button
                    type="button"
                    disabled={newScanPage <= 1}
                    onClick={() =>
                      updateNewScanParams(
                        { new_page: String(Math.max(1, newScanPage - 1)) },
                        false,
                      )
                    }
                    className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-medium disabled:opacity-40"
                  >
                    上一页
                  </button>
                  <span>
                    第 {newScanPage} 页 · 共 {newScanResultsQuery.data.total} 个标的
                  </span>
                  <button
                    type="button"
                    disabled={
                      newScanPage * (newScanResultsQuery.data.page_size || 50) >=
                      newScanResultsQuery.data.total
                    }
                    onClick={() =>
                      updateNewScanParams({ new_page: String(newScanPage + 1) }, false)
                    }
                    className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-medium disabled:opacity-40"
                  >
                    下一页
                  </button>
                </div>
              )}
            </section>
          )}
        </div>
      )}
    </div>
  );
}
