import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect, useMemo, useRef, useState } from 'react';
import { useLocation, useNavigate, useSearchParams } from 'react-router-dom';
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
import { ActiveFilterChips, type FilterChipItem } from '../components/ActiveFilterChips';
import { CompareDrawer } from '../components/CompareDrawer';
import { ConfirmDialog } from '../components/ConfirmDialog';
import { NecklineAlertPanel } from '../components/NecklineAlertPanel';
import {
  ScanQualityThresholdsGrid,
  ScanQualityToolbarControls,
} from '../components/ScanQualityFilterBar';
import { ScanResultRowCard } from '../components/ScanResultRowCard';
import { EmptyState, ErrorBanner, TaskProgressCard } from '../components/StatusFeedback';
import { JOB_TERMINAL_STATUSES } from '../lib/jobs';
import { WATCH_LABEL_NAMES } from '../lib/patternEvidence';
import {
  ACTION_LABELS,
  HISTORY_PATTERN_OPTIONS,
  PATTERN_NAMES,
  UNIFIED_FLAG_EXPERIMENTS,
  formatTimestamp,
  getScanPatternOptions,
} from '../lib/patternCatalog';
import {
  EMPTY_QUALITY_FILTERS,
  buildQualityFilterChips,
  countActiveQualityFilters,
  qualityFiltersToParamUpdates,
  readQualityFiltersFromSearch,
} from '../lib/scanResults';
import type { ScanRestoreLocationState } from '../lib/scanReturn';
import {
  MAX_COMPARE_ITEMS,
  TASK_STATUS_LABELS,
  buildReviewQueueFromRows,
  consumeScanScrollY,
  parseCompareParam,
  readNewScanDraft,
  saveActiveTask,
  saveNewScanDraft,
  saveReviewQueue,
  withWorkbenchContext,
} from '../lib/workbenchState';

function parseCsvParam(raw: string | null): string[] {
  if (!raw) return [];
  return raw
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);
}

const WATCH_LABEL_FILTER_OPTIONS = Object.keys(WATCH_LABEL_NAMES);

const SORT_LABELS: Record<string, string> = {
  rank: '买入优先',
  code: '代码',
  name: '名称',
  category: '类别',
  action: '行动',
  formation_days: '形成周期',
  annualized_slope: '年化斜率',
  position_ratio: '历史位阶',
  touch_count: '触点数',
  volume_ratio: '突破量比',
  correction_ratio: '旗面回撤',
  channel_width_ratio: '通道宽度比',
};

interface HistoryTagOption {
  value: string;
  label: string;
}

function HistoryTagGroup({
  label,
  options,
  selected,
  onToggle,
}: {
  label: string;
  options: HistoryTagOption[];
  selected: string[];
  onToggle: (value: string) => void;
}) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      <span className="w-16 shrink-0 font-medium text-slate-600">{label}</span>
      {options.map((option) => {
        const active = selected.includes(option.value);
        return (
          <button
            key={option.value}
            type="button"
            aria-pressed={active}
            onClick={() => onToggle(option.value)}
            className={`rounded-full border px-2.5 py-1 font-medium transition-colors ${
              active
                ? 'border-[#176b87] bg-[#176b87] text-white'
                : 'border-slate-300 bg-white text-slate-700 hover:border-[#176b87]'
            }`}
          >
            {option.label}
          </button>
        );
      })}
    </div>
  );
}

export function ScanPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const location = useLocation();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const stateScrollY = (location.state as ScanRestoreLocationState | null)?.scanScrollY;
  const scrollRestoredRef = useRef(false);

  const [compareOpen, setCompareOpen] = useState(false);
  const [alertPanelOpen, setAlertPanelOpen] = useState(false);
  const [confirmRefreshOpen, setConfirmRefreshOpen] = useState(false);
  const [confirmDeleteRun, setConfirmDeleteRun] = useState<ScanRunItem | null>(null);
  const [deleteScanError, setDeleteScanError] = useState('');
  const [deleteSuccessNotice, setDeleteSuccessNotice] = useState('');

  const tab = searchParams.get('tab') === 'new' ? 'new' : 'history';
  const requestedExperiment = searchParams.get('experiment');
  const experiment = UNIFIED_FLAG_EXPERIMENTS.includes(
    requestedExperiment as (typeof UNIFIED_FLAG_EXPERIMENTS)[number],
  )
    ? requestedExperiment
    : null;
  const compareKeys = parseCompareParam(searchParams.get('compare'));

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
  const includeSmallRuns = searchParams.get('include_small') === 'true';
  const historyPage = Math.max(1, Number(searchParams.get('page') ?? '1') || 1);
  const historyQ = searchParams.get('q') ?? '';
  const historyKind = searchParams.get('kind') ?? '';
  const historyAction = searchParams.get('action') ?? '';
  const historyTimeframes = searchParams.get('timeframes') ?? '';
  const historyCategory = searchParams.get('category') ?? '';
  const historySort = searchParams.get('sort') ?? 'rank';
  const historyOrder = searchParams.get('order') ?? 'asc';
  const historyPatterns = useMemo(
    () => parseCsvParam(searchParams.get('pattern_types')).filter((p) => p !== 'triangle_top'),
    [searchParams],
  );
  const historyWatchLabelKinds = useMemo(
    () => parseCsvParam(searchParams.get('watch_label_kinds')),
    [searchParams],
  );
  const historyQuality = useMemo(
    () => readQualityFiltersFromSearch(searchParams),
    [searchParams],
  );
  const historyQualityKey = useMemo(() => JSON.stringify(historyQuality), [historyQuality]);
  const activeQualityCount = useMemo(
    () => countActiveQualityFilters(historyQuality),
    [historyQuality],
  );
  const hasHistoryQuality = activeQualityCount > 0;
  const historyAdvancedCount =
    activeQualityCount +
    historyPatterns.length +
    historyWatchLabelKinds.length +
    (historyCategory ? 1 : 0);

  // Debounced search & category inputs synced with URL
  const [draftQ, setDraftQ] = useState(historyQ);
  const [draftCategory, setDraftCategory] = useState(historyCategory);

  useEffect(() => {
    setDraftQ(historyQ);
  }, [historyQ]);

  useEffect(() => {
    setDraftCategory(historyCategory);
  }, [historyCategory]);

  const scansListQuery = useQuery({
    queryKey: ['scans', 1, includeSmallRuns],
    queryFn: () => listScans(1, includeSmallRuns),
    enabled: tab === 'history',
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
      historyWatchLabelKinds.join(','),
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
        watchLabelKinds: historyWatchLabelKinds,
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

  const deleteScanMutation = useMutation({
    mutationFn: (runId: string) => deleteScan(runId),
    onSuccess: (_res, deletedRunId) => {
      setDeleteScanError('');
      setDeleteSuccessNotice(`已删除扫描任务（${deletedRunId}）及其全部结果。`);
      const next = new URLSearchParams(searchParams);
      if (next.get('run_id') === deletedRunId) next.delete('run_id');
      next.set('page', '1');
      setSearchParams(next, { replace: true });
      void queryClient.invalidateQueries({ queryKey: ['scans'] });
    },
    onError: (err: Error) => {
      setDeleteSuccessNotice('');
      setDeleteScanError(`无法删除扫描任务：${err.message}`);
    },
  });

  // --- New Scan tab state (draft persisted in sessionStorage) ---
  const initialDraft = useMemo(() => readNewScanDraft(), []);
  const [scanTimeframes, setScanTimeframes] = useState<string[]>(
    initialDraft?.timeframes ?? ['1d', '1w'],
  );
  const [scanKinds, setScanKinds] = useState<string[]>(
    initialDraft?.kinds ?? ['stock', 'etf'],
  );
  const [scanLimit, setScanLimit] = useState(initialDraft?.limit ?? '');
  const [scanDateFrom, setScanDateFrom] = useState(initialDraft?.dateFrom ?? '');
  const [scanDateTo, setScanDateTo] = useState(initialDraft?.dateTo ?? '');
  const [scanPatterns, setScanPatterns] = useState<string[]>(initialDraft?.patterns ?? []);
  const [scanPatternsInitialized, setScanPatternsInitialized] = useState(
    Boolean(initialDraft?.patterns && initialDraft.patterns.length > 0),
  );
  const [scanError, setScanError] = useState('');

  useEffect(() => {
    if (!scanPatternsInitialized && availableScanPatterns.length > 0) {
      setScanPatterns(availableScanPatterns);
      setScanPatternsInitialized(true);
    }
  }, [availableScanPatterns, scanPatternsInitialized]);

  useEffect(() => {
    saveNewScanDraft({
      timeframes: scanTimeframes,
      kinds: scanKinds,
      limit: scanLimit,
      dateFrom: scanDateFrom,
      dateTo: scanDateTo,
      patterns: scanPatterns,
    });
  }, [scanTimeframes, scanKinds, scanLimit, scanDateFrom, scanDateTo, scanPatterns]);

  const urlJobId = searchParams.get('job_id');
  const urlRefreshJobId = searchParams.get('refresh_job_id');
  const [activeJobId, setActiveJobId] = useState<string | null>(urlJobId);
  const [refreshJobId, setRefreshJobId] = useState<string | null>(urlRefreshJobId);

  useEffect(() => {
    setActiveJobId(urlJobId);
  }, [urlJobId]);

  useEffect(() => {
    setRefreshJobId(urlRefreshJobId);
  }, [urlRefreshJobId]);

  const newScanActionFilter = searchParams.get('new_action') ?? '';
  const newScanQ = searchParams.get('new_q') ?? '';
  const newScanKind = searchParams.get('new_kind') ?? '';
  const newScanTimeframes = searchParams.get('new_timeframes') ?? '';
  const newScanSort = searchParams.get('new_sort') ?? 'rank';
  const newScanOrder = searchParams.get('new_order') ?? 'asc';
  const newScanShapeFilter = useMemo(
    () => parseCsvParam(searchParams.get('new_pattern_types')),
    [searchParams],
  );
  const newScanWatchLabelKinds = useMemo(
    () => parseCsvParam(searchParams.get('new_watch_label_kinds')),
    [searchParams],
  );
  const newScanQuality = useMemo(
    () => readQualityFiltersFromSearch(searchParams, 'new_'),
    [searchParams],
  );
  const newScanQualityKey = useMemo(() => JSON.stringify(newScanQuality), [newScanQuality]);
  const newScanQualityCount = useMemo(
    () => countActiveQualityFilters(newScanQuality),
    [newScanQuality],
  );
  const newScanAdvancedCount =
    newScanQualityCount + newScanShapeFilter.length + newScanWatchLabelKinds.length;
  const newScanPage = Math.max(1, Number(searchParams.get('new_page') ?? '1') || 1);
  const [draftNewQ, setDraftNewQ] = useState(newScanQ);

  useEffect(() => {
    setDraftNewQ(newScanQ);
  }, [newScanQ]);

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
      newScanQ,
      newScanKind,
      newScanTimeframes,
      newScanActionFilter,
      newScanShapeFilter.join(','),
      newScanWatchLabelKinds.join(','),
      newScanSort,
      newScanOrder,
      newScanQualityKey,
    ],
    queryFn: () =>
      getScanResults(activeJobId!, {
        page: newScanPage,
        q: newScanQ,
        kind: newScanKind,
        timeframes: newScanTimeframes,
        action: newScanActionFilter,
        patternTypes: newScanShapeFilter,
        watchLabelKinds: newScanWatchLabelKinds,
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
      next.delete('new_watch_label_kinds');
      next.delete('new_q');
      next.delete('new_kind');
      next.delete('new_timeframes');
      next.delete('new_sort');
      next.delete('new_order');
      next.delete('new_page');
      for (const key of Object.keys(qualityFiltersToParamUpdates(EMPTY_QUALITY_FILTERS, 'new_'))) {
        next.delete(key);
      }
      setSearchParams(next, { replace: true });
      saveActiveTask({
        kind: 'scan',
        jobId: res.job_id,
        label: '市场扫描',
        href: `/scan?tab=new&job_id=${encodeURIComponent(res.job_id)}`,
      });
    },
    onError: (err: Error) => {
      setScanError(`扫描无法启动：${err.message}`);
    },
  });

  const refreshAllMutation = useMutation({
    mutationFn: () => startDataRefresh({ scope: 'all' }),
    onSuccess: (res) => {
      setRefreshJobId(res.job_id);
      const next = new URLSearchParams(searchParams);
      next.set('refresh_job_id', res.job_id);
      setSearchParams(next, { replace: true });
      saveActiveTask({
        kind: 'refresh',
        jobId: res.job_id,
        label: '全量行情更新',
        href: `/scan?tab=new&refresh_job_id=${encodeURIComponent(res.job_id)}`,
      });
    },
    onError: (err: Error) => {
      setScanError(`行情更新无法启动：${err.message}`);
    },
  });

  const switchTab = (nextTab: 'history' | 'new') => {
    const next = new URLSearchParams(searchParams);
    next.set('tab', nextTab);
    setSearchParams(next);
  };

  const updateHistoryParams = (
    updates: Record<string, string | null>,
    resetPage = true,
    opts?: { replace?: boolean },
  ) => {
    const next = new URLSearchParams(searchParams);
    next.set('tab', 'history');
    if (activeRunId && !next.get('run_id')) next.set('run_id', activeRunId);
    if (resetPage) next.set('page', '1');
    for (const [k, v] of Object.entries(updates)) {
      if (v) next.set(k, v);
      else next.delete(k);
    }
    setSearchParams(next, opts?.replace ? { replace: true } : undefined);
  };

  const updateNewScanParams = (
    updates: Record<string, string | null>,
    resetPage = true,
    opts?: { replace?: boolean },
  ) => {
    const next = new URLSearchParams(searchParams);
    next.set('tab', 'new');
    if (resetPage) next.set('new_page', '1');
    for (const [k, v] of Object.entries(updates)) {
      if (v) next.set(k, v);
      else next.delete(k);
    }
    setSearchParams(next, opts?.replace ? { replace: true } : undefined);
  };

  // Debounce search query updates into URL
  useEffect(() => {
    if (draftQ === historyQ) return;
    const timer = window.setTimeout(() => {
      updateHistoryParams({ q: draftQ.trim() || null });
    }, 350);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [draftQ, historyQ]);

  const handleStartScan = () => {
    if (!scanTimeframes.length) {
      setScanError('请至少选择一个周期。');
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

  const toggleItem = (list: string[], value: string, setter: (next: string[]) => void) => {
    setter(list.includes(value) ? list.filter((x) => x !== value) : [...list, value]);
  };

  const toggleHistoryTag = (
    key: 'pattern_types' | 'watch_label_kinds',
    selected: string[],
    value: string,
  ) => {
    const next = selected.includes(value)
      ? selected.filter((item) => item !== value)
      : [...selected, value];
    updateHistoryParams({ [key]: next.length ? next.join(',') : null });
  };

  const toggleActionCard = (target: 'CONSIDER_BUY' | 'WATCH') => {
    updateHistoryParams({ action: historyAction === target ? null : target });
  };

  const resetHistoryFilters = () => {
    updateHistoryParams({
      q: null,
      kind: null,
      action: null,
      timeframes: null,
      category: null,
      sort: null,
      order: null,
      pattern_types: null,
      watch_label_kinds: null,
      ...qualityFiltersToParamUpdates(EMPTY_QUALITY_FILTERS),
    });
  };

  const resetNewScanFilters = () => {
    updateNewScanParams({
      new_q: null,
      new_kind: null,
      new_timeframes: null,
      new_action: null,
      new_pattern_types: null,
      new_watch_label_kinds: null,
      new_sort: null,
      new_order: null,
      ...qualityFiltersToParamUpdates(EMPTY_QUALITY_FILTERS, 'new_'),
    });
  };

  const historyFilterChips = useMemo(() => {
    const chips: FilterChipItem[] = [];
    if (historyQ) {
      chips.push({
        id: 'q',
        label: `搜索：${historyQ}`,
        onRemove: () => updateHistoryParams({ q: null }),
      });
    }
    if (historyKind) {
      chips.push({
        id: 'kind',
        label: `标的类型：${historyKind === 'etf' ? 'ETF' : '股票'}`,
        onRemove: () => updateHistoryParams({ kind: null }),
      });
    }
    if (historyAction) {
      chips.push({
        id: 'action',
        label: `行动：${ACTION_LABELS[historyAction] || historyAction}`,
        onRemove: () => updateHistoryParams({ action: null }),
      });
    }
    if (historyTimeframes) {
      chips.push({
        id: 'timeframes',
        label: `周期：${historyTimeframes === '1w' ? '周线' : '日线'}`,
        onRemove: () => updateHistoryParams({ timeframes: null }),
      });
    }
    if (historyCategory) {
      chips.push({
        id: 'category',
        label: `资产类别：${historyCategory}`,
        onRemove: () => updateHistoryParams({ category: null }),
      });
    }
    for (const pt of historyPatterns) {
      chips.push({
        id: `pt-${pt}`,
        label: `形态：${PATTERN_NAMES[pt] || pt}`,
        onRemove: () => {
          const next = historyPatterns.filter((x) => x !== pt);
          updateHistoryParams({ pattern_types: next.length ? next.join(',') : null });
        },
      });
    }
    for (const wl of historyWatchLabelKinds) {
      chips.push({
        id: `wl-${wl}`,
        label: `关注：${WATCH_LABEL_NAMES[wl] || wl}`,
        onRemove: () => {
          const next = historyWatchLabelKinds.filter((x) => x !== wl);
          updateHistoryParams({ watch_label_kinds: next.length ? next.join(',') : null });
        },
      });
    }
    if (historySort !== 'rank' || historyOrder !== 'asc') {
      chips.push({
        id: 'sort',
        label: `排序：${SORT_LABELS[historySort] || historySort}（${historyOrder === 'desc' ? '降序' : '升序'}）`,
        onRemove: () => updateHistoryParams({ sort: null, order: null }),
      });
    }
    if (hasHistoryQuality) {
      chips.push(
        ...buildQualityFilterChips(historyQuality, (next) =>
          updateHistoryParams(qualityFiltersToParamUpdates(next)),
        ),
      );
    }
    return chips;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    historyQ,
    historyKind,
    historyAction,
    historyTimeframes,
    historyCategory,
    historyPatterns,
    historyWatchLabelKinds,
    historySort,
    historyOrder,
    hasHistoryQuality,
    historyQualityKey,
  ]);

  const newScanFilterChips = useMemo(() => {
    const chips: FilterChipItem[] = [];
    if (newScanQ) {
      chips.push({
        id: 'new-q',
        label: `搜索：${newScanQ}`,
        onRemove: () => updateNewScanParams({ new_q: null }),
      });
    }
    if (newScanKind) {
      chips.push({
        id: 'new-kind',
        label: `标的类型：${newScanKind === 'etf' ? 'ETF' : '股票'}`,
        onRemove: () => updateNewScanParams({ new_kind: null }),
      });
    }
    if (newScanTimeframes) {
      chips.push({
        id: 'new-tf',
        label: `周期：${newScanTimeframes === '1w' ? '周线' : '日线'}`,
        onRemove: () => updateNewScanParams({ new_timeframes: null }),
      });
    }
    if (newScanActionFilter) {
      chips.push({
        id: 'new-action',
        label: `行动：${ACTION_LABELS[newScanActionFilter] || newScanActionFilter}`,
        onRemove: () => updateNewScanParams({ new_action: null }),
      });
    }
    for (const pt of newScanShapeFilter) {
      chips.push({
        id: `new-pt-${pt}`,
        label: `形态：${PATTERN_NAMES[pt] || pt}`,
        onRemove: () => {
          const next = newScanShapeFilter.filter((x) => x !== pt);
          updateNewScanParams({ new_pattern_types: next.length ? next.join(',') : null });
        },
      });
    }
    for (const wl of newScanWatchLabelKinds) {
      chips.push({
        id: `new-wl-${wl}`,
        label: `关注：${WATCH_LABEL_NAMES[wl] || wl}`,
        onRemove: () => {
          const next = newScanWatchLabelKinds.filter((x) => x !== wl);
          updateNewScanParams({ new_watch_label_kinds: next.length ? next.join(',') : null });
        },
      });
    }
    chips.push(
      ...buildQualityFilterChips(newScanQuality, (next) =>
        updateNewScanParams(qualityFiltersToParamUpdates(next, 'new_')),
      ),
    );
    return chips;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    newScanQ,
    newScanKind,
    newScanTimeframes,
    newScanActionFilter,
    newScanShapeFilter,
    newScanWatchLabelKinds,
    newScanQualityKey,
  ]);

  const hasAdvancedHistoryFilters =
    historyPatterns.length > 0 ||
    historyWatchLabelKinds.length > 0 ||
    hasHistoryQuality ||
    Boolean(historyCategory) ||
    historySort !== 'rank' ||
    historyOrder !== 'asc';

  const inv = (activeRun?.inventory ?? {}) as {
    stock_count?: number;
    etf_count?: number;
    failed_count?: number;
  };
  const splitKnown = Number.isInteger(inv.stock_count) && Number.isInteger(inv.etf_count);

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
    if (scrollRestoredRef.current || !activeListReady) return;
    const targetY =
      typeof stateScrollY === 'number'
        ? stateScrollY
        : consumeScanScrollY(location.search);
    if (typeof targetY !== 'number') return;
    scrollRestoredRef.current = true;
    window.scrollTo(0, targetY);
  }, [stateScrollY, activeListReady, location.search]);

  const handleSaveHistoryQueue = () => {
    const rows = historyResultsQuery.data?.items ?? [];
    saveReviewQueue(location.search, buildReviewQueueFromRows(rows, historyTimeframes));
  };

  const handleSaveNewScanQueue = () => {
    const rows = newScanResultsQuery.data?.items ?? [];
    saveReviewQueue(location.search, buildReviewQueueFromRows(rows, newScanTimeframes));
  };

  const goToBacktest = () => {
    navigate(
      withWorkbenchContext('/daily-backtest', searchParams, {
        shape: historyPatterns[0] || newScanShapeFilter[0] || null,
      }),
    );
  };

  return (
    <div className="space-y-4 pb-16">
      {/* Variant A: Single-row command header */}
      <header className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-2xs">
        <div className="flex flex-wrap items-center gap-3">
          <div>
            <h1 className="text-xl font-bold tracking-tight text-slate-900">市场扫描</h1>
            <p className="text-xs text-slate-600">
              从股票与 ETF 中筛选买入机会，按日线和周线复核形态。
            </p>
          </div>
          <div
            role="tablist"
            aria-label="扫描视图切换"
            className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-1"
          >
            <button
              type="button"
              role="tab"
              aria-selected={tab === 'history'}
              onClick={() => switchTab('history')}
              className={`rounded-md px-3.5 py-1 text-xs font-medium transition-colors ${
                tab === 'history'
                  ? 'bg-[#122e2d] text-white'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              历史结果
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === 'new'}
              onClick={() => switchTab('new')}
              className={`rounded-md px-3.5 py-1 text-xs font-medium transition-colors ${
                tab === 'new'
                  ? 'bg-[#122e2d] text-white'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              新建扫描
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            aria-expanded={alertPanelOpen}
            onClick={() => setAlertPanelOpen((prev) => !prev)}
            className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
              alertPanelOpen
                ? 'border-[#176b87] bg-[#176b87] text-white'
                : 'border-slate-300 bg-white text-slate-700 hover:border-[#176b87]'
            }`}
          >
            日线颈线提醒池
          </button>
          {tab === 'history' && (
            <>
              <button
                type="button"
                disabled={!activeRun}
                aria-pressed={historyAction === 'CONSIDER_BUY'}
                onClick={() => toggleActionCard('CONSIDER_BUY')}
                className={`rounded-lg border px-3 py-1.5 text-xs font-medium tabular-nums transition-colors disabled:opacity-50 ${
                  historyAction === 'CONSIDER_BUY'
                    ? 'border-emerald-700 bg-emerald-700 text-white'
                    : 'border-emerald-200 bg-emerald-50 text-emerald-900 hover:bg-emerald-100'
                }`}
              >
                可考虑买入{' '}
                {buyCountQuery.data ? buyCountQuery.data.total.toLocaleString('zh-CN') : '—'}
              </button>
              <button
                type="button"
                disabled={!activeRun}
                aria-pressed={historyAction === 'WATCH'}
                onClick={() => toggleActionCard('WATCH')}
                className={`rounded-lg border px-3 py-1.5 text-xs font-medium tabular-nums transition-colors disabled:opacity-50 ${
                  historyAction === 'WATCH'
                    ? 'border-amber-600 bg-amber-600 text-white'
                    : 'border-amber-200 bg-amber-50 text-amber-900 hover:bg-amber-100'
                }`}
              >
                重点关注{' '}
                {watchCountQuery.data ? watchCountQuery.data.total.toLocaleString('zh-CN') : '—'}
              </button>
              <span
                className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs text-slate-700 tabular-nums"
                title={
                  splitKnown
                    ? `股票 ${inv.stock_count?.toLocaleString('zh-CN')} · ETF ${inv.etf_count?.toLocaleString('zh-CN')}`
                    : undefined
                }
              >
                覆盖 {activeRun ? Number(activeRun.scanned ?? 0).toLocaleString('zh-CN') : '—'}
              </span>
            </>
          )}
          <button
            type="button"
            onClick={goToBacktest}
            className="rounded-lg border border-[#176b87]/40 bg-[#176b87]/10 px-3 py-1.5 text-xs font-medium text-[#176b87] hover:bg-[#176b87]/20"
          >
            去策略回测 →
          </button>
        </div>
      </header>

      {alertPanelOpen && (
        <NecklineAlertPanel
          runId={activeRun?.run_id ?? undefined}
          onClose={() => setAlertPanelOpen(false)}
        />
      )}

      {refreshJobQuery.data && (
        <TaskProgressCard
          label="行情更新"
          status={refreshJobQuery.data.status}
          progress={refreshJobQuery.data.progress}
          completed={refreshJobQuery.data.completed}
          total={refreshJobQuery.data.total}
          detailLabel={`成功 ${refreshJobQuery.data.success_count ?? 0} / 失败 ${refreshJobQuery.data.failure_count ?? 0}`}
        />
      )}

      {tab === 'history' ? (
        <section
          role="tabpanel"
          aria-label="历史结果"
          className="space-y-4 rounded-xl border border-slate-200 bg-white p-4 shadow-2xs"
        >
          {scansListQuery.isError && (
            <ErrorBanner
              title="无法读取历史扫描任务："
              message={
                scansListQuery.error instanceof Error
                  ? scansListQuery.error.message
                  : String(scansListQuery.error)
              }
              onRetry={() => void scansListQuery.refetch()}
            />
          )}

          {deleteScanError && <ErrorBanner message={deleteScanError} />}

          {deleteSuccessNotice && (
            <div
              role="status"
              aria-live="polite"
              className="flex items-center justify-between gap-2 rounded-lg border border-emerald-200 bg-emerald-50 px-3.5 py-2 text-xs text-emerald-900"
            >
              <span>{deleteSuccessNotice}</span>
              <button
                type="button"
                aria-label="关闭删除提示"
                onClick={() => setDeleteSuccessNotice('')}
                className="font-medium text-emerald-800 hover:text-emerald-950"
              >
                ×
              </button>
            </div>
          )}

          {/* Run picker + small-sample toggle + delete + refresh */}
          <div className="flex flex-wrap items-center gap-2.5">
            <select
              id="history-run-select"
              aria-label="历史扫描任务"
              value={activeRunId}
              onChange={(e) => {
                setDeleteSuccessNotice('');
                updateHistoryParams({ run_id: e.target.value });
              }}
              className="max-w-sm rounded-lg border border-slate-300 bg-slate-50 px-2.5 py-1.5 text-xs text-slate-900"
            >
              {historyRuns.length === 0 ? (
                <option value="">尚无历史扫描任务</option>
              ) : (
                historyRuns.map((run) => {
                  const params = (run.params ?? {}) as Record<string, unknown>;
                  const range = params._legacy_import
                    ? '旧任务参数未记录'
                    : `${String(params.date_from || '最早')} 至 ${String(params.date_to || '最新')}`;
                  const statusText = TASK_STATUS_LABELS[run.status] || run.status;
                  return (
                    <option key={run.run_id} value={run.run_id ?? ''}>
                      {formatTimestamp(run.created_at)} · {statusText} · {range} ·{' '}
                      {run.scanned ?? 0}/{run.total ?? 0}
                    </option>
                  );
                })
              )}
            </select>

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

            <div className="ml-auto flex items-center gap-2">
              <button
                type="button"
                onClick={() => queryClient.invalidateQueries({ queryKey: ['scans'] })}
                className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                刷新任务列表
              </button>
              <button
                type="button"
                disabled={
                  !activeRun ||
                  deleteScanMutation.isPending ||
                  activeRun.status === 'queued' ||
                  activeRun.status === 'running'
                }
                onClick={() => activeRun && setConfirmDeleteRun(activeRun)}
                className="rounded-lg border border-rose-200 bg-white px-3 py-1.5 text-xs font-medium text-rose-700 hover:bg-rose-50 disabled:opacity-40"
              >
                删除任务
              </button>
            </div>
          </div>

          {/* High-frequency instant filters */}
          <div className="flex flex-wrap items-center gap-2.5 border-t border-slate-100 pt-3">
            <input
              type="search"
              aria-label="代码或名称"
              value={draftQ}
              onChange={(e) => setDraftQ(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  e.preventDefault();
                  updateHistoryParams({ q: draftQ.trim() || null });
                }
              }}
              placeholder="搜代码或名称（即时生效）"
              className="w-48 rounded-lg border border-slate-300 px-3 py-1.5 text-xs text-slate-900"
            />

            <select
              aria-label="标的类型"
              value={historyKind}
              onChange={(e) => updateHistoryParams({ kind: e.target.value || null })}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900"
            >
              <option value="">股票 + ETF</option>
              <option value="stock">股票</option>
              <option value="etf">ETF</option>
            </select>

            <select
              aria-label="周期"
              value={historyTimeframes}
              onChange={(e) => updateHistoryParams({ timeframes: e.target.value || null })}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900"
            >
              <option value="">日线 + 周线</option>
              <option value="1d">日线</option>
              <option value="1w">周线</option>
            </select>

            <select
              aria-label="行动"
              value={historyAction}
              onChange={(e) => updateHistoryParams({ action: e.target.value || null })}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900"
            >
              <option value="">全部行动</option>
              {Object.entries(ACTION_LABELS).map(([k, label]) => (
                <option key={k} value={k}>
                  {label}
                </option>
              ))}
            </select>

            <ScanQualityToolbarControls
              filters={historyQuality}
              sort={historySort}
              order={historyOrder}
              onFiltersChange={(next, opts) => {
                updateHistoryParams(qualityFiltersToParamUpdates(next), true, opts);
              }}
              onSortChange={(nextSort, nextOrder) => {
                updateHistoryParams({
                  sort: nextSort !== 'rank' ? nextSort : null,
                  order: nextOrder !== 'asc' ? nextOrder : null,
                });
              }}
              onClearQualityFilters={() => {
                updateHistoryParams(qualityFiltersToParamUpdates(EMPTY_QUALITY_FILTERS));
              }}
            />
          </div>

          {/* Single unified progressive disclosure: tags, asset category, quality thresholds, rule notes */}
          <details
            open={hasAdvancedHistoryFilters}
            className="rounded-lg border border-slate-200 bg-slate-50/70 px-3 py-2.5 text-xs"
          >
            <summary className="cursor-pointer font-medium text-slate-700">
              高级筛选与质量阈值
              {historyAdvancedCount > 0 ? `（已启用 ${historyAdvancedCount} 项）` : ''}
            </summary>
            <div className="mt-3 space-y-3">
              <HistoryTagGroup
                label="关注标签"
                options={WATCH_LABEL_FILTER_OPTIONS.map((kind) => ({
                  value: kind,
                  label: WATCH_LABEL_NAMES[kind] || kind,
                }))}
                selected={historyWatchLabelKinds}
                onToggle={(value) =>
                  toggleHistoryTag('watch_label_kinds', historyWatchLabelKinds, value)
                }
              />
              <HistoryTagGroup
                label="形态标签"
                options={HISTORY_PATTERN_OPTIONS.map((type) => ({
                  value: type,
                  label: PATTERN_NAMES[type] || type,
                }))}
                selected={historyPatterns}
                onToggle={(value) => toggleHistoryTag('pattern_types', historyPatterns, value)}
              />
              <div className="flex flex-wrap items-center gap-3 border-t border-slate-200/80 pt-2.5 text-slate-700">
                <label className="flex items-center gap-1.5">
                  资产类别
                  <input
                    type="text"
                    value={draftCategory}
                    onChange={(e) => setDraftCategory(e.target.value)}
                    onBlur={() => {
                      const nextVal = draftCategory.trim();
                      if (nextVal !== historyCategory) {
                        updateHistoryParams({ category: nextVal || null });
                      }
                    }}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        e.preventDefault();
                        updateHistoryParams({ category: draftCategory.trim() || null });
                      }
                    }}
                    placeholder="如 equity、bond"
                    className="w-32 rounded border border-slate-300 bg-white px-2 py-1 text-xs"
                  />
                </label>
              </div>
              <div className="border-t border-slate-200/80 pt-2.5">
                <ScanQualityThresholdsGrid
                  filters={historyQuality}
                  onFiltersChange={(next, opts) => {
                    updateHistoryParams(qualityFiltersToParamUpdates(next), true, opts);
                  }}
                />
              </div>
              {activeRun && (
                <p className="text-[11px] text-slate-600">
                  {TASK_STATUS_LABELS[activeRun.status] || activeRun.status} · 已扫描{' '}
                  {activeRun.scanned ?? 0} / {activeRun.total ?? 0}
                  {typeof inv.failed_count === 'number' ? ` · 失败 ${inv.failed_count}` : ''} · 规则{' '}
                  {activeRun.rule_version || '未记录'}（列表显示任务当时保存的结果；打开详情会加载最新行情）
                </p>
              )}
            </div>
          </details>

          <ActiveFilterChips chips={historyFilterChips} onResetAll={resetHistoryFilters} />

          {/* Live result count summary */}
          <div className="flex items-center justify-between text-xs text-slate-600" aria-live="polite">
            <span>
              {historyResultsQuery.data
                ? `共 ${historyResultsQuery.data.total} 个标的`
                : historyResultsQuery.isLoading
                  ? '正在读取扫描结果…'
                  : ''}
            </span>
            {splitKnown && (
              <span>
                股票 {inv.stock_count?.toLocaleString('zh-CN')} · ETF{' '}
                {inv.etf_count?.toLocaleString('zh-CN')}
              </span>
            )}
          </div>

          {historyResultsQuery.isLoading ? (
            <p className="py-8 text-center text-sm text-slate-600">正在读取保存的扫描结果…</p>
          ) : historyResultsQuery.isError ? (
            <ErrorBanner
              title="无法读取保存结果："
              message={
                historyResultsQuery.error instanceof Error
                  ? historyResultsQuery.error.message
                  : String(historyResultsQuery.error)
              }
              onRetry={() => void historyResultsQuery.refetch()}
            />
          ) : (historyResultsQuery.data?.items.length ?? 0) === 0 ? (
            <EmptyState
              title="没有符合筛选条件的保存结果"
              description="可调整或重置筛选条件后重试。"
              actionLabel={historyFilterChips.length > 0 ? '重置筛选' : undefined}
              onAction={historyFilterChips.length > 0 ? resetHistoryFilters : undefined}
            />
          ) : (
            <div className="space-y-3">
              {historyResultsQuery.data!.items.map((row) => (
                <ScanResultRowCard
                  key={`${row.kind}-${row.code}`}
                  row={row}
                  selectedPatternTypes={historyPatterns}
                  selectedTimeframe={historyTimeframes}
                  onBeforeOpenDetail={handleSaveHistoryQueue}
                />
              ))}
            </div>
          )}

          <div className="flex items-center justify-between border-t border-slate-100 pt-3 text-xs text-slate-700">
            <button
              type="button"
              disabled={historyPage <= 1}
              onClick={() => updateHistoryParams({ page: String(historyPage - 1) }, false)}
              className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-medium disabled:opacity-40"
            >
              上一页
            </button>
            <span className="tabular-nums">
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
      ) : (
        <div role="tabpanel" aria-label="新建扫描" className="space-y-4">
          <section className="space-y-4 rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h2 className="text-base font-semibold text-slate-900">扫描范围</h2>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={refreshAllMutation.isPending}
                  onClick={() => setConfirmRefreshOpen(true)}
                  className="rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
                >
                  更新全部行情
                </button>
                <button
                  type="button"
                  disabled={
                    !availableScanPatterns.length ||
                    startScanMutation.isPending ||
                    isPollingScan
                  }
                  onClick={handleStartScan}
                  className="rounded-lg bg-[#122e2d] px-4 py-2 text-xs font-medium text-white hover:bg-[#19403e] disabled:opacity-50"
                >
                  {startScanMutation.isPending ? '正在提交…' : '开始扫描'}
                </button>
              </div>
            </div>

            <div className="flex flex-wrap items-end gap-4">
              <fieldset className="flex items-center gap-3 rounded-lg border border-slate-200 px-3 py-2 text-xs">
                <legend className="px-1 font-medium text-slate-600">周期</legend>
                {[
                  { value: '1d', label: '日线' },
                  { value: '1w', label: '周线' },
                ].map((tf) => (
                  <label key={tf.value} className="inline-flex items-center gap-1.5 text-slate-800">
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
                <legend className="px-1 font-medium text-slate-600">标的类型</legend>
                {[
                  { value: 'stock', label: '股票' },
                  { value: 'etf', label: 'ETF' },
                ].map((k) => (
                  <label key={k.value} className="inline-flex items-center gap-1.5 text-slate-800">
                    <input
                      type="checkbox"
                      checked={scanKinds.includes(k.value)}
                      onChange={() => toggleItem(scanKinds, k.value, setScanKinds)}
                    />
                    {k.label}
                  </label>
                ))}
              </fieldset>
            </div>

            <details className="rounded-lg border border-slate-200 bg-slate-50/70 p-3 text-xs">
              <summary className="cursor-pointer font-medium text-slate-700">
                高级参数与扫描形态（当前启用 {scanPatterns.length} 种）
              </summary>
              <div className="mt-3 space-y-3">
                <div className="flex flex-wrap items-end gap-4">
                  <label className="flex flex-col gap-1 font-medium text-slate-600">
                    最多扫描
                    <input
                      type="number"
                      min={1}
                      max={10000}
                      value={scanLimit}
                      onChange={(e) => setScanLimit(e.target.value)}
                      placeholder="不限"
                      className="w-24 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                    />
                  </label>
                  <label className="flex flex-col gap-1 font-medium text-slate-600">
                    起始日期
                    <input
                      type="date"
                      value={scanDateFrom}
                      onChange={(e) => setScanDateFrom(e.target.value)}
                      className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                    />
                  </label>
                  <label className="flex flex-col gap-1 font-medium text-slate-600">
                    截止日期
                    <input
                      type="date"
                      value={scanDateTo}
                      onChange={(e) => setScanDateTo(e.target.value)}
                      className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                    />
                  </label>
                </div>
                <div className="flex flex-wrap gap-3">
                  {availableScanPatterns.map((type) => (
                    <label key={type} className="inline-flex items-center gap-1.5 text-slate-800">
                      <input
                        type="checkbox"
                        checked={scanPatterns.includes(type)}
                        onChange={() => toggleItem(scanPatterns, type, setScanPatterns)}
                      />
                      {PATTERN_NAMES[type] || type}
                    </label>
                  ))}
                </div>
                <p className="text-[11px] text-slate-600">
                  日线识别最近 5 年，周线识别最近 10 年，交易日历核实完整的周线才参与正式判断。更早行情只用于低位参考；历史扫描以所选截止日为准。
                </p>
              </div>
            </details>
          </section>

          {scanError && <ErrorBanner message={scanError} />}

          {activeJobId && jobQuery.isError && (
            <ErrorBanner
              title="无法读取扫描任务状态："
              message={
                jobQuery.error instanceof Error
                  ? jobQuery.error.message
                  : String(jobQuery.error)
              }
              onRetry={() => void jobQuery.refetch()}
            />
          )}

          {activeJobId && jobData && (
            <TaskProgressCard
              label="市场扫描"
              status={jobData.status}
              progress={jobData.progress}
              completed={jobData.scanned}
              total={jobData.total}
              error={jobData.status === 'failed' ? jobData.error || '未知错误' : undefined}
            />
          )}

          {jobFinishedWithResults && (
            <section className="space-y-4 rounded-xl border border-slate-200 bg-white p-4 shadow-2xs">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-2.5">
                  <input
                    type="search"
                    aria-label="代码或名称"
                    value={draftNewQ}
                    onChange={(e) => setDraftNewQ(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        e.preventDefault();
                        updateNewScanParams({ new_q: draftNewQ.trim() || null });
                      }
                    }}
                    placeholder="搜代码或名称"
                    className="w-40 rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs text-slate-900"
                  />
                  <select
                    aria-label="标的类型"
                    value={newScanKind}
                    onChange={(e) => updateNewScanParams({ new_kind: e.target.value || null })}
                    className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                  >
                    <option value="">股票 + ETF</option>
                    <option value="stock">股票</option>
                    <option value="etf">ETF</option>
                  </select>
                  <select
                    aria-label="周期"
                    value={newScanTimeframes}
                    onChange={(e) =>
                      updateNewScanParams({ new_timeframes: e.target.value || null })
                    }
                    className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                  >
                    <option value="">日线 + 周线</option>
                    <option value="1d">日线</option>
                    <option value="1w">周线</option>
                  </select>
                  <label className="flex items-center gap-1.5 text-xs font-medium text-slate-700">
                    行动
                    <select
                      value={newScanActionFilter}
                      onChange={(e) =>
                        updateNewScanParams({ new_action: e.target.value || null })
                      }
                      className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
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
                        ? 'border-emerald-700 bg-emerald-700 text-white'
                        : 'border-slate-300 bg-white text-slate-700'
                    }`}
                  >
                    只看可考虑买入
                  </button>

                  <button
                    type="button"
                    onClick={resetNewScanFilters}
                    className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    重置筛选
                  </button>

                  <ScanQualityToolbarControls
                    filters={newScanQuality}
                    sort={newScanSort}
                    order={newScanOrder}
                    onFiltersChange={(next, opts) => {
                      updateNewScanParams(qualityFiltersToParamUpdates(next, 'new_'), true, opts);
                    }}
                    onSortChange={(nextSort, nextOrder) => {
                      updateNewScanParams({
                        new_sort: nextSort !== 'rank' ? nextSort : null,
                        new_order: nextOrder !== 'asc' ? nextOrder : null,
                      });
                    }}
                    onClearQualityFilters={() => {
                      updateNewScanParams(qualityFiltersToParamUpdates(EMPTY_QUALITY_FILTERS, 'new_'));
                    }}
                  />
                </div>

                <span className="text-xs text-slate-600" aria-live="polite">
                  {newScanResultsQuery.data
                    ? `筛选后 ${newScanResultsQuery.data.total} 个标的`
                    : '正在读取扫描结果…'}
                </span>
              </div>

              <details
                open={newScanAdvancedCount > 0}
                className="rounded-lg border border-slate-200 bg-slate-50/70 px-3 py-2 text-xs"
              >
                <summary className="cursor-pointer font-medium text-slate-700">
                  高级筛选与质量阈值
                  {newScanAdvancedCount > 0 ? `（已启用 ${newScanAdvancedCount} 项）` : ''}
                </summary>
                <div className="mt-2.5 space-y-3">
                  {(jobData?.pattern_types?.length || availableScanPatterns.length) > 0 && (
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="w-16 shrink-0 font-medium text-slate-600">形态标签</span>
                      {(jobData?.pattern_types ?? availableScanPatterns)
                        .filter((p) => p !== 'triangle_top')
                        .map((type) => {
                          const active = newScanShapeFilter.includes(type);
                          return (
                            <button
                              key={type}
                              type="button"
                              aria-pressed={active}
                              onClick={() => {
                                const nextShapes = active
                                  ? newScanShapeFilter.filter((item) => item !== type)
                                  : [...newScanShapeFilter, type];
                                updateNewScanParams({
                                  new_pattern_types: nextShapes.length ? nextShapes.join(',') : null,
                                });
                              }}
                              className={`rounded-full border px-2.5 py-0.5 font-medium ${
                                active
                                  ? 'border-[#176b87] bg-[#176b87] text-white'
                                  : 'border-slate-300 bg-white text-slate-700'
                              }`}
                            >
                              {PATTERN_NAMES[type] || type}
                            </button>
                          );
                        })}
                    </div>
                  )}

                  <div className="border-t border-slate-200/80 pt-2.5">
                    <ScanQualityThresholdsGrid
                      filters={newScanQuality}
                      onFiltersChange={(next, opts) => {
                        updateNewScanParams(qualityFiltersToParamUpdates(next, 'new_'), true, opts);
                      }}
                    />
                  </div>
                </div>
              </details>

              <ActiveFilterChips chips={newScanFilterChips} onResetAll={resetNewScanFilters} />

              {newScanResultsQuery.isLoading ? (
                <p className="py-6 text-center text-sm text-slate-600">正在加载扫描结果…</p>
              ) : newScanResultsQuery.isError ? (
                <ErrorBanner
                  title="无法读取扫描结果："
                  message={
                    newScanResultsQuery.error instanceof Error
                      ? newScanResultsQuery.error.message
                      : String(newScanResultsQuery.error)
                  }
                  onRetry={() => void newScanResultsQuery.refetch()}
                />
              ) : (newScanResultsQuery.data?.items.length ?? 0) === 0 ? (
                <EmptyState
                  title="没有标的符合当前筛选"
                  description="可重置筛选查看完整扫描结果。"
                  actionLabel="重置筛选"
                  onAction={resetNewScanFilters}
                />
              ) : (
                <div className="space-y-3">
                  {newScanResultsQuery.data!.items.map((row) => (
                    <ScanResultRowCard
                      key={`${row.kind}-${row.code}`}
                      row={row}
                      selectedPatternTypes={newScanShapeFilter}
                      defaultTimeframe={scanTimeframes[0] || '1d'}
                      onBeforeOpenDetail={handleSaveNewScanQueue}
                    />
                  ))}
                </div>
              )}

              {newScanResultsQuery.data && newScanResultsQuery.data.total > 0 && (
                <div className="flex items-center justify-between border-t border-slate-100 pt-3 text-xs text-slate-700">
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
                  <span className="tabular-nums">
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

      {compareKeys.length > 0 && (
        <div className="fixed bottom-5 right-6 z-30 flex items-center gap-2 rounded-full border border-[#176b87]/40 bg-white px-4 py-2 text-xs shadow-lg">
          <span className="font-semibold text-slate-900 tabular-nums">
            已选对比 {compareKeys.length}/{MAX_COMPARE_ITEMS}
          </span>
          <button
            type="button"
            onClick={() => setCompareOpen(true)}
            className="rounded-full bg-[#176b87] px-3 py-1 font-medium text-white hover:bg-[#135970]"
          >
            打开对比
          </button>
        </div>
      )}

      <CompareDrawer open={compareOpen} onClose={() => setCompareOpen(false)} />

      <ConfirmDialog
        open={confirmRefreshOpen}
        title="更新全部行情"
        description="将逐个更新本地全部股票和 ETF 行情。上游可能限流，失败标的会保留原有本地行情文件。确认启动？"
        confirmLabel="确认更新"
        cancelLabel="取消"
        onCancel={() => setConfirmRefreshOpen(false)}
        onConfirm={() => {
          setConfirmRefreshOpen(false);
          refreshAllMutation.mutate();
        }}
      />

      <ConfirmDialog
        open={Boolean(confirmDeleteRun)}
        title="删除历史扫描任务"
        description={
          confirmDeleteRun
            ? `确认删除任务 ${formatTimestamp(confirmDeleteRun.created_at) || confirmDeleteRun.run_id} 及其全部扫描结果？此操作无法撤销。`
            : ''
        }
        confirmLabel="确认删除"
        cancelLabel="取消"
        onCancel={() => setConfirmDeleteRun(null)}
        onConfirm={() => {
          const targetId = confirmDeleteRun?.run_id;
          setConfirmDeleteRun(null);
          if (targetId) deleteScanMutation.mutate(targetId);
        }}
      />
    </div>
  );
}
