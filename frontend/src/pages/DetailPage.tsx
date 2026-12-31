import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import * as echarts from 'echarts';
import { useEffect, useMemo, useRef, useState } from 'react';
import { useLocation, useNavigate, useSearchParams } from 'react-router-dom';
import {
  enrollAlertPoolSymbol,
  fetchAlertPool,
  getAnalysis,
  getJob,
  getScanResults,
  listScans,
  removeAlertPoolSymbol,
  startDataRefresh,
  type AnalysisPattern,
  type AnalysisResponse,
  type JobStatusResponse,
} from '../api/caisenApi';
import { ActionPill } from '../components/ActionPill';
import { CompareDrawer } from '../components/CompareDrawer';
import { DetailAlertBanner } from '../components/DetailAlertBanner';
import { TaskProgressCard } from '../components/StatusFeedback';
import { WatchLabelPills } from '../components/WatchLabelPills';
import {
  UNIFIED_FLAG_EXPERIMENTS,
  formatNumber,
  isMainBottom,
  patternName,
  reasonLabel,
  stateLabel,
} from '../lib/patternCatalog';
import {
  buildDetailChartOption,
  patternGeometry,
  type ChartBar,
  type PatternLike,
} from '../lib/patternChart';
import {
  chartRangePresetForCount,
  chartVisibleCount,
  dataZoomToViewport,
  panChartViewport,
  resolveChartWheelIntent,
  viewportToDataZoom,
  zoomChartViewport,
} from '../lib/chartViewport';
import { buildDetailAlerts } from '../lib/detailAlerts';
import {
  formatInvalidationReference,
  formatTradePlanLines,
  formatWatchLabelDetail,
  patternEndSummary,
  watchLabels,
  type TradePlanLike,
  type WatchLike,
} from '../lib/patternEvidence';
import { buildPatternEvidenceSections } from '../lib/patternEvidenceSections';
import { formatPatternStatusLine } from '../lib/patternFormation';
import { displaySymbolName } from '../lib/symbolName';
import { JOB_TERMINAL_STATUSES } from '../lib/jobs';
import { formatRefreshSummary, type RefreshJobLike } from '../lib/refreshReport';
import { isTerminalPattern } from '../lib/scanFilters';
import type { ScanRestoreLocationState, ScanReturnLocationState } from '../lib/scanReturn';
import {
  MAX_COMPARE_ITEMS,
  PATTERN_CLEARED_SENTINEL,
  applyCompareKeysToParams,
  buildReviewQueueFromRows,
  decodeReturnParam,
  makeCompareKey,
  parseCompareParam,
  readReviewQueue,
  saveCompareSnapshot,
  saveReviewQueue,
  toggleCompareParam,
  withWorkbenchContext,
  type ReviewQueueItem,
} from '../lib/workbenchState';

function isSelectedMain(pattern: PatternLike): boolean {
  return (
    isMainBottom(pattern) &&
    (pattern.evidence ?? []).some(
      (item) =>
        item.code === 'main_selection' &&
        item.value &&
        typeof item.value === 'object' &&
        (item.value as { selected?: boolean }).selected === true,
    )
  );
}

function toPatternLike(pattern: AnalysisPattern, overridePlan?: TradePlanLike | null): PatternLike & {
  trade_plan?: TradePlanLike | null;
  rule_version?: string;
  source_rule_version?: string;
  data_version?: string;
  flags?: string[];
} {
  return {
    ...(pattern as unknown as PatternLike),
    trade_plan: overridePlan ?? (pattern.trade_plan as unknown as TradePlanLike | null),
    rule_version: pattern.rule_version,
    source_rule_version: pattern.source_rule_version,
    data_version: pattern.data_version,
    flags: pattern.flags,
  };
}

export function DetailPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const searchParamsRef = useRef(searchParams);
  searchParamsRef.current = searchParams;
  const navigate = useNavigate();
  const location = useLocation();
  const [compareOpen, setCompareOpen] = useState(false);
  const queryClient = useQueryClient();
  const detailPoolQuery = useQuery({
    queryKey: ['alert-pool', 'active'],
    queryFn: () => fetchAlertPool('active'),
  });
  const scanReturn = (location.state as ScanReturnLocationState | null)?.fromScan;
  const returnRaw = searchParams.get('return');
  const returnSearch = decodeReturnParam(returnRaw);
  const handleBackToScan = () => {
    const mergeContext = (rawSearch: string) => {
      const qs = new URLSearchParams(rawSearch.startsWith('?') ? rawSearch.slice(1) : rawSearch);
      const curCompare = searchParams.get('compare');
      if (curCompare) qs.set('compare', curCompare);
      else qs.delete('compare');
      const curExperiment = searchParams.get('experiment');
      if (curExperiment) qs.set('experiment', curExperiment);
      const out = qs.toString();
      return out ? `?${out}` : '';
    };
    if (scanReturn) {
      const state: ScanRestoreLocationState = { scanScrollY: scanReturn.scrollY };
      navigate(`${scanReturn.pathname}${mergeContext(scanReturn.search)}`, {
        replace: true,
        state,
      });
      return;
    }
    if (returnSearch) {
      navigate(`/scan${mergeContext(returnSearch)}`, { replace: true });
      return;
    }
    navigate(withWorkbenchContext('/scan', searchParams));
  };

  const code = searchParams.get('code') || '000001';
  const isInAlertPool = Boolean(
    code && detailPoolQuery.data?.items?.some((item) => item.code === code),
  );
  const [poolFeedback, setPoolFeedback] = useState<string | null>(null);
  const poolEnrollMutation = useMutation({
    mutationFn: () =>
      enrollAlertPoolSymbol({
        code,
        enrolled_via: 'web',
      }),
    onSuccess: (entry) => {
      setPoolFeedback(
        entry.sync_status === 'conflict'
          ? `${entry.code} 与 stock-monitor 手动条目冲突，未覆盖`
          : null,
      );
      void queryClient.invalidateQueries({ queryKey: ['alert-pool'] });
    },
    onError: (err: Error) => {
      setPoolFeedback(`纳入失败：${err.message}`);
    },
  });
  const poolRemoveMutation = useMutation({
    mutationFn: () => removeAlertPoolSymbol(code, 'web'),
    onSuccess: () => {
      setPoolFeedback(null);
      void queryClient.invalidateQueries({ queryKey: ['alert-pool'] });
    },
    onError: (err: Error) => {
      setPoolFeedback(`移出失败：${err.message}`);
    },
  });
  const kind = searchParams.get('kind') === 'etf' ? 'etf' : 'stock';
  const timeframe = searchParams.get('timeframe') === '1w' ? '1w' : '1d';
  const urlPatternId = searchParams.get('pattern_id') || '';
  const isPatternExplicitlyCleared = urlPatternId === PATTERN_CLEARED_SENTINEL;
  const requestedExperiment = searchParams.get('experiment');
  const experiment = UNIFIED_FLAG_EXPERIMENTS.includes(
    requestedExperiment as (typeof UNIFIED_FLAG_EXPERIMENTS)[number],
  )
    ? requestedExperiment
    : null;
  const compareKeys = parseCompareParam(searchParams.get('compare'));
  const compareKey = makeCompareKey(kind, code);
  const isCompared = compareKeys.includes(compareKey);

  // Draft inputs for the symbol bar
  const [draftCode, setDraftCode] = useState(code);
  const [draftKind, setDraftKind] = useState<'stock' | 'etf'>(kind);
  const [draftTimeframe, setDraftTimeframe] = useState<'1d' | '1w'>(timeframe);

  useEffect(() => {
    setDraftCode(code);
    setDraftKind(kind);
    setDraftTimeframe(timeframe);
  }, [code, kind, timeframe]);

  // Chart viewport state (initialized from URL when present)
  const urlRange = searchParams.get('range');
  const urlCenterRaw = searchParams.get('center');
  const urlBarsRaw = searchParams.get('bars');
  const parsedUrlCenter =
    urlCenterRaw && Number.isFinite(Number(urlCenterRaw)) ? Number(urlCenterRaw) : null;
  const parsedUrlBars =
    urlBarsRaw && Number.isFinite(Number(urlBarsRaw)) && Number(urlBarsRaw) > 0
      ? Number(urlBarsRaw)
      : 120;
  const [rangePreset, setRangePreset] = useState<string>(
    urlRange || (timeframe === '1w' ? '60' : '120'),
  );
  const [customWindowBars, setCustomWindowBars] = useState<number>(parsedUrlBars);
  const [chartCenter, setChartCenter] = useState<number | null>(parsedUrlCenter);
  const [clearedSelection, setClearedSelection] = useState(isPatternExplicitlyCleared);
  const [geometryError, setGeometryError] = useState<string | null>(null);
  const hasHydratedUrlViewportRef = useRef(
    Boolean(urlRange || parsedUrlCenter !== null || urlBarsRaw),
  );

  useEffect(() => {
    setClearedSelection(isPatternExplicitlyCleared);
  }, [code, kind, isPatternExplicitlyCleared]);

  // Review queue recovery (sessionStorage first, API fallback from `return` param)
  const cachedQueue = useMemo(
    () => (returnSearch ? readReviewQueue(returnSearch) : []),
    [returnSearch],
  );
  const returnParams = useMemo(
    () => (returnSearch ? new URLSearchParams(returnSearch.slice(1)) : null),
    [returnSearch],
  );
  const returnRunId = returnParams?.get('run_id') || returnParams?.get('job_id') || '';
  const queueRecoveryQuery = useQuery({
    queryKey: ['detail-return-queue', returnRunId, returnSearch],
    queryFn: async () => {
      let targetRunId = returnRunId;
      if (!targetRunId) {
        const list = await listScans(1);
        targetRunId = list.items?.[0]?.run_id || '';
      }
      if (!targetRunId) return null;
      const parseCsv = (raw: string | null) =>
        raw ? raw.split(',').map((s) => s.trim()).filter(Boolean) : [];
      return getScanResults(targetRunId, {
        page: Math.max(
          1,
          Number(returnParams?.get('page') || returnParams?.get('new_page') || '1') || 1,
        ),
        q: returnParams?.get('q') || returnParams?.get('new_q') || '',
        kind: returnParams?.get('kind') || returnParams?.get('new_kind') || '',
        category: returnParams?.get('category') || returnParams?.get('new_category') || '',
        action: returnParams?.get('action') || returnParams?.get('new_action') || '',
        patternTypes: parseCsv(
          returnParams?.get('pattern_types') || returnParams?.get('new_pattern_types') || null,
        ),
        watchLabelKinds: parseCsv(
          returnParams?.get('watch_label_kinds') ||
            returnParams?.get('new_watch_label_kinds') ||
            null,
        ),
        timeframes: returnParams?.get('timeframes') || returnParams?.get('new_timeframes') || '',
        sort: returnParams?.get('sort') || returnParams?.get('new_sort') || 'rank',
        order: returnParams?.get('order') || returnParams?.get('new_order') || 'asc',
      });
    },
    enabled: Boolean(returnSearch && cachedQueue.length === 0),
  });
  const reviewQueue: ReviewQueueItem[] = useMemo(() => {
    if (cachedQueue.length > 0) return cachedQueue;
    const recoveredItems = queueRecoveryQuery.data?.items ?? [];
    if (!recoveredItems.length || !returnSearch) return [];
    const built = buildReviewQueueFromRows(
      recoveredItems,
      returnParams?.get('timeframes') || returnParams?.get('new_timeframes') || '',
    );
    saveReviewQueue(returnSearch, built);
    return built;
  }, [cachedQueue, queueRecoveryQuery.data, returnSearch, returnParams]);
  const currentQueueIdx = reviewQueue.findIndex((item) => item.code === code && item.kind === kind);
  const prevQueueItem = currentQueueIdx > 0 ? reviewQueue[currentQueueIdx - 1] : undefined;
  const nextQueueItem =
    currentQueueIdx >= 0 && currentQueueIdx < reviewQueue.length - 1
      ? reviewQueue[currentQueueIdx + 1]
      : undefined;

  // Refresh job state
  const [refreshJobId, setRefreshJobId] = useState<string | null>(null);
  const [refreshStatusText, setRefreshStatusText] = useState<string>('');
  const [completedRefreshJob, setCompletedRefreshJob] = useState<RefreshJobLike | null>(null);

  const chartContainerRef = useRef<HTMLDivElement | null>(null);
  const chartPatternRef = useRef<HTMLParagraphElement | null>(null);
  const chartInstanceRef = useRef<echarts.ECharts | null>(null);
  const latestChartModelRef = useRef<ReturnType<typeof buildDetailChartOption> | null>(null);
  const timeframeRef = useRef(timeframe);
  timeframeRef.current = timeframe;

  const analysisQuery = useQuery({
    queryKey: ['analysis', code, kind, timeframe, experiment],
    queryFn: () => getAnalysis({ code, kind, timeframe, experiment }),
    enabled: Boolean(code.trim()),
  });

  const data: AnalysisResponse | undefined = analysisQuery.data;
  const symbolName = displaySymbolName(data?.name, code);
  const symbolLabel = symbolName ? `${symbolName}（${code}）` : code;
  const allBars: ChartBar[] = useMemo(() => (data?._bars ?? []) as ChartBar[], [data]);

  const patterns = useMemo(() => {
    if (!data) return [];
    const details = data.decision?.patterns?.length ? data.decision.patterns : data.patterns ?? [];
    const plan = data.decision?.selected_plan as unknown as TradePlanLike | undefined;
    const planPatternId = (data.decision?.selected_plan as { pattern_id?: string } | undefined)
      ?.pattern_id;
    return details.map((pattern) => {
      const fallbackPlan = (data.patterns ?? []).find(
        (item) => item.pattern_id === pattern.pattern_id,
      )?.trade_plan as unknown as TradePlanLike | undefined;
      return toPatternLike(
        pattern,
        pattern.pattern_id === planPatternId ? plan : fallbackPlan,
      );
    });
  }, [data]);

  const visiblePatterns = useMemo(
    () =>
      data
        ? patterns.filter((pattern) => pattern.timeframe === data.timeframe)
        : [],
    [data, patterns],
  );
  const activePatterns = useMemo(
    () => visiblePatterns.filter((pattern) => !isTerminalPattern(pattern)),
    [visiblePatterns],
  );
  const completedPatterns = useMemo(
    () => visiblePatterns.filter((pattern) => isTerminalPattern(pattern)),
    [visiblePatterns],
  );
  const watchByPattern = useMemo(() => {
    const entries = new Map<string, WatchLike>();
    for (const rawWatch of data?.decision?.watch ?? []) {
      const watch: WatchLike = rawWatch;
      if (!watch.pattern_id) continue;
      const key = `${watch.pattern_id}|${watch.timeframe ?? ''}`;
      if (!entries.has(key)) entries.set(key, watch);
    }
    return entries;
  }, [data]);
  const watchForPattern = (pattern: { pattern_id?: string; timeframe?: string }) => {
    if (!pattern.pattern_id) return undefined;
    const timeframe = pattern.timeframe ?? data?.timeframe ?? '';
    return watchByPattern.get(`${pattern.pattern_id}|${timeframe}`);
  };

  // Determine the selected pattern
  const selectedPattern = useMemo(() => {
    if (clearedSelection || !data) return null;
    if (urlPatternId && urlPatternId !== PATTERN_CLEARED_SENTINEL) {
      const matched = patterns.find(
        (p) => p.pattern_id === urlPatternId && p.timeframe === data.timeframe,
      );
      if (matched) return matched;
    }
    const current = activePatterns.filter((p) => p.timeframe === data.timeframe);
    const planPatternId = (data.decision?.selected_plan as { pattern_id?: string } | undefined)
      ?.pattern_id;
    const watchIds = new Set(
      (data.decision?.watch ?? []).map((w) => (w as { pattern_id?: string }).pattern_id),
    );
    return (
      current.find((p) => p.pattern_id === planPatternId) ||
      current.find((p) => data.decision?.action === 'WATCH' && watchIds.has(p.pattern_id)) ||
      current.find(isSelectedMain) ||
      current.find(isMainBottom) ||
      current[0] ||
      null
    );
  }, [clearedSelection, data, urlPatternId, patterns, activePatterns]);

  const { primaryActivePatterns, secondaryFormingNecklines } = useMemo(() => {
    const formingPure = activePatterns.filter(
      (p) => p.pattern_type === 'pure_neckline_bottom' && p.state === 'forming',
    );
    if (formingPure.length <= 1) {
      return { primaryActivePatterns: activePatterns, secondaryFormingNecklines: [] as typeof activePatterns };
    }
    const watchIds = new Set(
      (data?.decision?.watch ?? []).map((w) => (w as { pattern_id?: string }).pattern_id),
    );
    const primary =
      formingPure.find((p) => watchIds.has(p.pattern_id)) ||
      formingPure[0];
    const secondary = formingPure.filter((p) => p.pattern_id !== primary.pattern_id);
    const secondaryIds = new Set(secondary.map((p) => p.pattern_id));
    return {
      primaryActivePatterns: activePatterns.filter((p) => !secondaryIds.has(p.pattern_id)),
      secondaryFormingNecklines: secondary,
    };
  }, [activePatterns, data]);
  const secondarySelected = secondaryFormingNecklines.some(
    (p) => p.pattern_id === selectedPattern?.pattern_id,
  );

  // Auto-zoom to selected pattern when data or selectedPattern changes
  useEffect(() => {
    if (!data || !selectedPattern) {
      setGeometryError(null);
      return;
    }
    if (hasHydratedUrlViewportRef.current) {
      hasHydratedUrlViewportRef.current = false;
      return;
    }
    try {
      const geom = patternGeometry(
        { _bars: allBars, _chart_offset: data._chart_offset },
        selectedPattern,
      );
      setChartCenter((geom.first + geom.last + 1) / 2);
      setCustomWindowBars(geom.last - geom.first + 1);
      setRangePreset('custom');
      setGeometryError(null);
    } catch (err) {
      setGeometryError(err instanceof Error ? err.message : '无法解析形态几何');
    }
  }, [data, selectedPattern, allBars]);

  // Debounced URL sync for chart viewport (replace: true so Back stack stays clean)
  useEffect(() => {
    const timer = window.setTimeout(() => {
      const latestParams = searchParamsRef.current;
      const curRange = latestParams.get('range') || '';
      const curCenter = latestParams.get('center') || '';
      const curBars = latestParams.get('bars') || '';
      const nextCenter =
        chartCenter !== null && Number.isFinite(chartCenter)
          ? String(Math.round(chartCenter))
          : '';
      const nextBars =
        rangePreset === 'custom' && customWindowBars > 0
          ? String(Math.round(customWindowBars))
          : '';
      if (curRange === rangePreset && curCenter === nextCenter && curBars === nextBars) return;
      const next = new URLSearchParams(latestParams);
      if (rangePreset) next.set('range', rangePreset);
      else next.delete('range');
      if (nextCenter) next.set('center', nextCenter);
      else next.delete('center');
      if (nextBars) next.set('bars', nextBars);
      else next.delete('bars');
      setSearchParams(next, { replace: true });
    }, 300);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rangePreset, chartCenter, customWindowBars]);

  // Build ECharts option
  const chartModel = useMemo(() => {
    if (!data || !allBars.length) return null;
    const visibleCount = chartVisibleCount(
      rangePreset,
      data.timeframe,
      allBars.length,
      customWindowBars,
    );
    try {
      return buildDetailChartOption({
        data: {
          _bars: allBars,
          _chart_offset: data._chart_offset,
          code: data.code,
          timeframe: data.timeframe,
          chart_is_preview: data.chart_is_preview,
        },
        visibleCount,
        chartCenter,
        selectedPattern: geometryError ? null : selectedPattern,
      });
    } catch {
      // The selected-pattern effect surfaces geometry parse errors in the top banner.
      return null;
    }
  }, [data, allBars, rangePreset, customWindowBars, chartCenter, selectedPattern, geometryError]);

  useEffect(() => {
    latestChartModelRef.current = chartModel;
  }, [chartModel]);

  // Render ECharts
  useEffect(() => {
    const container = chartContainerRef.current;
    if (!container || !chartModel) return;
    let instance = chartInstanceRef.current;
    try {
      if (!instance) {
        instance = echarts.init(container);
        chartInstanceRef.current = instance;
      }
      instance.setOption(chartModel.option, true);
      instance.resize();
    } catch {
      // Ignore canvas/ECharts errors in headless test environments without canvas
    }
  }, [chartModel]);

  // TradingView-like wheel interaction: vertical wheel / pinch zooms X around
  // the cursor; horizontal swipe / Shift+wheel pans across full history.
  useEffect(() => {
    const container = chartContainerRef.current;
    if (!container) return;
    const resolveAnchorRatio = (
      instance: echarts.ECharts,
      clientX: number,
      viewportStart: number,
      viewportEnd: number,
    ): number => {
      const rect = container.getBoundingClientRect();
      const localX = clientX - rect.left;
      try {
        const converter = (instance as unknown as {
          convertFromPixel?: (finder: { xAxisIndex: number }, value: number) => unknown;
        }).convertFromPixel;
        const converted = converter ? converter.call(instance, { xAxisIndex: 0 }, localX) : undefined;
        if (typeof converted === 'number' && Number.isFinite(converted)) {
          const span = Math.max(1, viewportEnd - viewportStart);
          return Math.max(0, Math.min(1, (converted - viewportStart) / span));
        }
      } catch {
        // Fall back to plot-area geometry below.
      }
      const plotWidth = rect.width > 0 ? Math.max(1, rect.width - 250) : 1;
      const left = rect.left + 120;
      if (clientX >= left && clientX <= left + plotWidth) {
        return Math.max(0, Math.min(1, (clientX - left) / plotWidth));
      }
      if (rect.width > 0) {
        return Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
      }
      return 0.5;
    };
    const handleWheel = (event: WheelEvent) => {
      const model = latestChartModelRef.current;
      const instance = chartInstanceRef.current;
      if (!model || !instance) return;
      const total = model.allBars.length;
      if (total < 2) return;
      const intent = resolveChartWheelIntent({
        deltaX: event.deltaX,
        deltaY: event.deltaY,
        deltaMode: event.deltaMode,
        ctrlKey: event.ctrlKey,
        shiftKey: event.shiftKey,
      });
      if (!intent) return;
      event.preventDefault();
      let viewport = { start: model.first, end: model.last };
      try {
        const rawOption = (instance as unknown as {
          getOption?: () => { dataZoom?: Array<{ start?: number; end?: number }> };
        }).getOption?.();
        const zoom = rawOption?.dataZoom?.[0];
        if (
          zoom &&
          typeof zoom.start === 'number' &&
          Number.isFinite(zoom.start) &&
          typeof zoom.end === 'number' &&
          Number.isFinite(zoom.end)
        ) {
          viewport = dataZoomToViewport(zoom.start, zoom.end, total);
        }
      } catch {
        // Keep the React-computed viewport when the chart instance is unavailable.
      }
      let next;
      if (intent.kind === 'zoom') {
        const anchorRatio = resolveAnchorRatio(instance, event.clientX, viewport.start, viewport.end);
        next = zoomChartViewport({
          start: viewport.start,
          end: viewport.end,
          total,
          delta: intent.delta,
          anchorRatio,
        });
      } else {
        const rect = container.getBoundingClientRect();
        const plotWidth = Math.max(1, (rect.width || 800) - 250);
        const span = viewport.end - viewport.start + 1;
        const deltaBars = (intent.delta / plotWidth) * span * 1.5;
        next = panChartViewport({
          start: viewport.start,
          end: viewport.end,
          total,
          deltaBars,
        });
      }
      const zoomRange = viewportToDataZoom(next, total);
      try {
        const dispatcher = (instance as unknown as {
          dispatchAction?: (action: Record<string, unknown>) => void;
        }).dispatchAction;
        dispatcher?.call(instance, { type: 'dataZoom', start: zoomRange.start, end: zoomRange.end });
      } catch {
        // The React state update below still applies the new viewport.
      }
      const count = next.end - next.start + 1;
      setCustomWindowBars(count);
      setChartCenter((next.start + next.end + 1) / 2);
      setRangePreset(chartRangePresetForCount(count, total, timeframeRef.current));
    };
    container.addEventListener('wheel', handleWheel, { passive: false });
    return () => container.removeEventListener('wheel', handleWheel);
  }, []);

  useEffect(() => {
    const handleResize = () => {
      try {
        chartInstanceRef.current?.resize();
      } catch {
        // Ignore
      }
    };
    window.addEventListener('resize', handleResize);
    return () => {
      window.removeEventListener('resize', handleResize);
      try {
        chartInstanceRef.current?.dispose();
      } catch {
        // Ignore
      }
      chartInstanceRef.current = null;
    };
  }, []);

  // Single-symbol refresh mutation & polling
  const refreshMutation = useMutation({
    mutationFn: () => startDataRefresh({ code: draftCode.trim(), kind: draftKind }),
    onMutate: () => {
      setCompletedRefreshJob(null);
      setRefreshStatusText('正在请求该标的完整历史行情…');
    },
    onSuccess: (res) => {
      setRefreshJobId(res.job_id);
    },
    onError: (err) => {
      setRefreshStatusText(`行情更新无法启动：${err instanceof Error ? err.message : String(err)}`);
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

  useEffect(() => {
    const job: JobStatusResponse | undefined = refreshJobQuery.data;
    if (!job || !refreshJobId) return;
    if (job.status === 'completed') {
      const finalize = async () => {
        if (job.success_count) {
          await analysisQuery.refetch();
        }
        const jobLike: RefreshJobLike = {
          job_id: refreshJobId,
          status: job.status,
          success_count: job.success_count ?? 0,
          failure_count: job.failure_count ?? 0,
          results: (job.results ?? []) as RefreshJobLike['results'],
          failures: (job.failures ?? []) as RefreshJobLike['failures'],
        };
        setRefreshStatusText(formatRefreshSummary(jobLike, true));
        setCompletedRefreshJob(jobLike);
        setRefreshJobId(null);
      };
      void finalize();
    } else if (job.status === 'interrupted' || job.status === 'failed') {
      const jobLike: RefreshJobLike = {
        job_id: refreshJobId,
        status: job.status,
        success_count: job.success_count ?? 0,
        failure_count: job.failure_count ?? 0,
        results: (job.results ?? []) as RefreshJobLike['results'],
        failures: (job.failures ?? []) as RefreshJobLike['failures'],
      };
      setRefreshStatusText(
        `行情更新任务${job.status === 'interrupted' ? '已中断' : '失败'}：${job.error || '请查看失败标的和原因'}`,
      );
      setCompletedRefreshJob(jobLike);
      setRefreshJobId(null);
    } else {
      const progress = Math.round((job.progress || 0) * 100);
      setRefreshStatusText(
        `行情更新中 ${progress}% · ${job.completed || 0}/${job.total || 0} · 成功 ${job.success_count || 0} · 失败 ${job.failure_count || 0}`,
      );
    }
  }, [refreshJobQuery.data, refreshJobId, analysisQuery]);

  const applySymbolParams = (
    nextCode: string,
    nextKind: 'stock' | 'etf',
    nextTf: '1d' | '1w',
    nextPatternId = '',
  ) => {
    const next = new URLSearchParams(searchParams);
    next.set('code', nextCode.trim() || '000001');
    next.set('kind', nextKind);
    next.set('timeframe', nextTf);
    if (nextPatternId) next.set('pattern_id', nextPatternId);
    else next.delete('pattern_id');
    setClearedSelection(false);
    setSearchParams(next);
  };

  const handleTimeframeSwitch = (nextTf: '1d' | '1w') => {
    setDraftTimeframe(nextTf);
    setRangePreset(nextTf === '1w' ? '60' : '120');
    setChartCenter(null);
    applySymbolParams(draftCode, draftKind, nextTf, '');
  };

  const handleShowPattern = (pattern: PatternLike) => {
    const patternId = pattern.pattern_id || '';
    if (!patternId) return;
    setClearedSelection(false);
    if (pattern.timeframe && pattern.timeframe !== timeframe) {
      applySymbolParams(code, kind, pattern.timeframe === '1w' ? '1w' : '1d', patternId);
      return;
    }
    setSearchParams((prev) => {
      const next = new URLSearchParams(prev);
      next.set('pattern_id', patternId);
      return next;
    });
    if (data && allBars.length) {
      try {
        const geom = patternGeometry(
          { _bars: allBars, _chart_offset: data._chart_offset },
          pattern,
        );
        setChartCenter((geom.first + geom.last + 1) / 2);
        setCustomWindowBars(geom.last - geom.first + 1);
        setRangePreset('custom');
        setGeometryError(null);
        chartPatternRef.current?.scrollIntoView({ behavior: 'instant', block: 'start' });
      } catch (err) {
        setGeometryError(err instanceof Error ? err.message : '无法解析形态几何');
      }
    }
  };

  const handleBackToLatest = () => {
    setClearedSelection(true);
    setChartCenter(null);
    setGeometryError(null);
    const defaultRange = timeframe === '1w' ? '60' : '120';
    setRangePreset(defaultRange);
    const next = new URLSearchParams(searchParams);
    next.set('pattern_id', PATTERN_CLEARED_SENTINEL);
    next.delete('center');
    next.delete('bars');
    next.set('range', defaultRange);
    setSearchParams(next, { replace: true });
  };

  const handleRestoreDefaultPattern = () => {
    setClearedSelection(false);
    const next = new URLSearchParams(searchParams);
    next.delete('pattern_id');
    setSearchParams(next, { replace: true });
  };

  const handlePan = (direction: 'left' | 'right') => {
    if (!allBars.length) return;
    const currentVisible = chartVisibleCount(
      rangePreset,
      timeframe,
      allBars.length,
      customWindowBars,
    );
    const half = currentVisible / 2;
    const currentCenter =
      chartCenter !== null ? chartCenter : allBars.length - half;
    const step = Math.max(5, Math.round(currentVisible * 0.25));
    const nextCenter = Math.max(
      half,
      Math.min(allBars.length - half, currentCenter + (direction === 'right' ? step : -step)),
    );
    setChartCenter(nextCenter);
  };

  const navigateQueueItem = (target: ReviewQueueItem | undefined) => {
    if (!target) return;
    navigate(
      withWorkbenchContext('/detail', searchParams, {
        code: target.code,
        kind: target.kind,
        timeframe: target.timeframe,
        pattern_id: target.pattern_id || null,
        return: returnRaw || null,
      }),
    );
  };

  const toggleCompare = () => {
    const plan = (data?.decision?.selected_plan ?? selectedPattern?.trade_plan) as unknown as
      | TradePlanLike
      | undefined;
    saveCompareSnapshot({
      key: compareKey,
      code,
      kind,
      name: (data as { name?: string } | undefined)?.name || code,
      action: data?.decision?.action,
      timeframe,
      patternType: selectedPattern?.pattern_type,
      patternName: selectedPattern ? patternName(selectedPattern) : undefined,
      latestClose: allBars.length ? allBars[allBars.length - 1].close : null,
      plannedRiskPct: plan?.planned_risk_pct ?? null,
      rewardRisk: plan?.reward_risk ?? null,
      targetText:
        plan?.measured_target_price != null
          ? `首目标 ${formatNumber(plan.measured_target_price)}`
          : undefined,
      invalidationText: selectedPattern ? formatInvalidationReference(selectedPattern) : undefined,
    });
    const nextKeys = toggleCompareParam(compareKeys, compareKey);
    setSearchParams(applyCompareKeysToParams(searchParams, nextKeys), { replace: true });
  };

  const goToBacktest = (shape?: string) => {
    navigate(
      withWorkbenchContext('/daily-backtest', searchParams, {
        shape: shape || selectedPattern?.pattern_type || null,
      }),
    );
  };

  const handleZoom = (direction: 'in' | 'out') => {
    if (!allBars.length) return;
    const currentVisible = chartVisibleCount(
      rangePreset,
      timeframe,
      allBars.length,
      customWindowBars,
    );
    const nextCount = Math.max(
      Math.min(10, allBars.length),
      Math.min(
        allBars.length,
        Math.round(currentVisible * (direction === 'in' ? 0.7 : 1 / 0.7)),
      ),
    );
    setCustomWindowBars(nextCount);
    setRangePreset(chartRangePresetForCount(nextCount, allBars.length, timeframe));
  };

  // Detail keyboard shortcuts: [ / ] prev/next candidate, + / - zoom chart
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (
        target &&
        (['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName) ||
          target.isContentEditable)
      ) {
        return;
      }
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      if (event.key === '[' && prevQueueItem) {
        event.preventDefault();
        navigateQueueItem(prevQueueItem);
      } else if (event.key === ']' && nextQueueItem) {
        event.preventDefault();
        navigateQueueItem(nextQueueItem);
      } else if (event.key === '+' || event.key === '=') {
        event.preventDefault();
        handleZoom('in');
      } else if (event.key === '-') {
        event.preventDefault();
        handleZoom('out');
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  });

  const completedSelected = completedPatterns.some(
    (p) => p.pattern_id === selectedPattern?.pattern_id,
  );

  const alerts = useMemo(
    () =>
      buildDetailAlerts({
        isError: analysisQuery.isError,
        errorMessage:
          analysisQuery.isError
            ? analysisQuery.error instanceof Error
              ? analysisQuery.error.message
              : String(analysisQuery.error)
            : undefined,
        geometryError,
        data,
        selectedPattern,
      }),
    [analysisQuery.isError, analysisQuery.error, geometryError, data, selectedPattern],
  );

  const isRefreshBusy = refreshMutation.isPending || Boolean(refreshJobId);

  return (
    <div className="space-y-4 pb-12">
      <DetailAlertBanner alerts={alerts} />

      {/* Variant A: Top task progress & action bar */}
      <div className="flex flex-wrap items-center justify-between gap-2.5 rounded-xl border border-slate-200 bg-white px-4 py-3 text-xs shadow-2xs">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleBackToScan}
            className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-medium text-slate-700 hover:bg-slate-50"
          >
            ← 返回市场扫描
          </button>

          {reviewQueue.length > 0 && currentQueueIdx >= 0 && (
            <div className="flex items-center gap-1 rounded-lg bg-slate-100 px-1.5 py-1">
              <button
                type="button"
                disabled={!prevQueueItem}
                onClick={() => navigateQueueItem(prevQueueItem)}
                title="快捷键 ["
                className="rounded px-2 py-0.5 font-medium text-slate-700 hover:bg-white disabled:opacity-40"
              >
                ← 上一条
              </button>
              <span className="px-1.5 font-semibold text-slate-900 tabular-nums">
                {currentQueueIdx + 1} / {reviewQueue.length}
              </span>
              <button
                type="button"
                disabled={!nextQueueItem}
                onClick={() => navigateQueueItem(nextQueueItem)}
                title="快捷键 ]"
                className="rounded px-2 py-0.5 font-medium text-slate-700 hover:bg-white disabled:opacity-40"
              >
                下一条 →
              </button>
            </div>
          )}

          <div className="flex flex-wrap items-baseline gap-2">
            <h1 className="inline text-base font-bold tracking-tight text-slate-900">
              形态详情
            </h1>
            <span
              className="text-sm font-semibold text-[#176b87]"
              data-testid="detail-symbol-label"
            >
              {symbolLabel}
            </span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {code && (
            <button
              type="button"
              disabled={poolEnrollMutation.isPending || poolRemoveMutation.isPending}
              onClick={() =>
                isInAlertPool ? poolRemoveMutation.mutate() : poolEnrollMutation.mutate()
              }
              className={`rounded-lg border px-2.5 py-1.5 font-medium transition-colors disabled:opacity-50 ${
                isInAlertPool
                  ? 'border-emerald-700 bg-emerald-700 text-white'
                  : 'border-slate-300 bg-white text-slate-700 hover:border-emerald-700'
              }`}
            >
              {isInAlertPool ? '已在提醒池（移出）' : '+ 纳入提醒池'}
            </button>
          )}
          {poolFeedback && (
            <span className="text-[11px] text-amber-700" role="alert">
              {poolFeedback}
            </span>
          )}
          <button
            type="button"
            aria-pressed={isCompared}
            onClick={toggleCompare}
            className={`rounded-lg border px-2.5 py-1.5 font-medium transition-colors ${
              isCompared
                ? 'border-[#176b87] bg-[#176b87] text-white'
                : 'border-slate-300 bg-white text-slate-700 hover:border-[#176b87]'
            }`}
          >
            {isCompared ? '已加入对比' : '+ 加入对比'}
          </button>
          <button
            type="button"
            onClick={() => setCompareOpen(true)}
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-medium text-slate-700 hover:bg-slate-50"
          >
            对比（{compareKeys.length}/{MAX_COMPARE_ITEMS}）
          </button>
          <button
            type="button"
            onClick={() => goToBacktest()}
            className="rounded-lg bg-[#122e2d] px-3 py-1.5 font-medium text-white hover:bg-[#19403e]"
          >
            回测此形态 →
          </button>
        </div>
      </div>

      {/* Above-the-fold Decision Conclusion Banner */}
      {data && (
        <DecisionCard
          decision={data.decision}
          timeframe={timeframe}
          onSwitchTimeframe={handleTimeframeSwitch}
        />
      )}

      {/* Query & Chart Section */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs space-y-4">
        <form
          className="flex flex-wrap items-end gap-3"
          onSubmit={(e) => {
            e.preventDefault();
            applySymbolParams(draftCode, draftKind, draftTimeframe, '');
          }}
        >
          <label className="flex flex-col gap-1 text-xs font-medium text-slate-600">
            代码
            <input
              aria-label="代码"
              value={draftCode}
              onChange={(e) => setDraftCode(e.target.value)}
              className="w-28 rounded-lg border border-slate-300 px-3 py-1.5 text-sm text-slate-900"
            />
          </label>
          <label className="flex flex-col gap-1 text-xs font-medium text-slate-600">
            标的类型
            <select
              aria-label="标的类型"
              value={draftKind}
              onChange={(e) => setDraftKind(e.target.value === 'etf' ? 'etf' : 'stock')}
              className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm text-slate-900"
            >
              <option value="stock">股票</option>
              <option value="etf">ETF</option>
            </select>
          </label>
          <div className="flex flex-col gap-1 text-xs font-medium text-slate-600">
            <span>周期</span>
            <div className="inline-flex rounded-lg border border-slate-300 bg-slate-50 p-0.5">
              <button
                type="button"
                aria-pressed={timeframe === '1d'}
                onClick={() => handleTimeframeSwitch('1d')}
                className={`rounded-md px-3 py-1 text-sm font-medium transition-colors ${
                  timeframe === '1d'
                    ? 'bg-[#176b87] text-white'
                    : 'text-slate-700 hover:bg-white'
                }`}
              >
                日线
              </button>
              <button
                type="button"
                aria-pressed={timeframe === '1w'}
                onClick={() => handleTimeframeSwitch('1w')}
                className={`rounded-md px-3 py-1 text-sm font-medium transition-colors ${
                  timeframe === '1w'
                    ? 'bg-[#176b87] text-white'
                    : 'text-slate-700 hover:bg-white'
                }`}
              >
                周线
              </button>
            </div>
          </div>
          <button
            type="submit"
            disabled={analysisQuery.isFetching}
            className="rounded-lg bg-[#176b87] px-4 py-1.5 text-sm font-medium text-white hover:bg-[#135970] disabled:opacity-50"
          >
            {analysisQuery.isFetching ? '分析中…' : '分析'}
          </button>
          <button
            type="button"
            disabled={isRefreshBusy}
            onClick={() => refreshMutation.mutate()}
            className="rounded-lg border border-slate-300 bg-white px-3.5 py-1.5 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
          >
            {isRefreshBusy ? '更新中…' : '更新当前行情'}
          </button>
        </form>

        {/* Chart Toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-3">
          <div className="flex flex-wrap items-center gap-2">
            <label className="flex items-center gap-2 text-xs font-medium text-slate-600">
              显示范围
              <select
                aria-label="显示范围"
                value={rangePreset}
                onChange={(e) => {
                  setRangePreset(e.target.value);
                  if (e.target.value !== 'custom') setChartCenter(null);
                }}
                className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs text-slate-800"
              >
                <option value="60">近3个月</option>
                <option value="120">近6个月</option>
                <option value="250">近1年</option>
                <option value="500">近2年</option>
                <option value="custom" disabled>
                  自定义缩放
                </option>
                <option value="all">全部历史</option>
              </select>
            </label>
            <button
              type="button"
              onClick={() => handlePan('left')}
              aria-label="向左平移图表"
              className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              ← 左移
            </button>
            <button
              type="button"
              onClick={() => handlePan('right')}
              aria-label="向右平移图表"
              className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              右移 →
            </button>
            <button
              type="button"
              onClick={() => handleZoom('in')}
              className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              放大 +
            </button>
            <button
              type="button"
              onClick={() => handleZoom('out')}
              className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              缩小 −
            </button>
            <button
              type="button"
              onClick={() => {
                setRangePreset('all');
                setChartCenter(null);
              }}
              className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              全部历史
            </button>
            <button
              type="button"
              onClick={handleBackToLatest}
              className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              回到最新
            </button>
            {clearedSelection && activePatterns.length > 0 && (
              <button
                type="button"
                onClick={handleRestoreDefaultPattern}
                className="rounded-md border border-[#176b87]/40 bg-[#176b87]/10 px-2.5 py-1 text-xs font-medium text-[#176b87] hover:bg-[#176b87]/20"
              >
                定位到默认形态
              </button>
            )}
          </div>
        </div>

        {/* Refresh status & provenance report */}
        {refreshJobId && refreshJobQuery.data && (
          <TaskProgressCard
            label="行情更新"
            status={refreshJobQuery.data.status}
            progress={refreshJobQuery.data.progress}
            completed={refreshJobQuery.data.completed}
            total={refreshJobQuery.data.total}
            detailLabel={`成功 ${refreshJobQuery.data.success_count ?? 0} / 失败 ${refreshJobQuery.data.failure_count ?? 0}`}
          />
        )}
        {refreshStatusText && (
          <div className="rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2 text-xs text-slate-700">
            <p role="status">{refreshStatusText}</p>
            {completedRefreshJob && (
              <details className="mt-2">
                <summary className="cursor-pointer font-medium text-slate-800">
                  更新明细：成功 {completedRefreshJob.success_count ?? 0} 个，失败{' '}
                  {completedRefreshJob.failure_count ?? 0} 个
                </summary>
                <div className="mt-2 space-y-1.5 text-slate-600">
                  <p>任务 {completedRefreshJob.job_id || '未提供'}。结果记录来源、日期和请求次数。</p>
                  {completedRefreshJob.results?.length ? (
                    <ul className="list-disc pl-5 space-y-0.5">
                      {completedRefreshJob.results.slice(0, 20).map((item, idx) => (
                        <li key={`${item.code}-${idx}`}>
                          <strong>
                            {item.kind === 'etf' ? 'ETF' : '股票'} {item.code || '未知代码'}
                          </strong>{' '}
                          <span>
                            {item.first_date && item.last_date
                              ? `${item.first_date} 至 ${item.last_date}`
                              : '日期范围未知'}{' '}
                            · {item.source || '来源未知'} · 请求 {item.provider_attempts || 0} 次 ·
                            已覆盖本地行情
                          </span>
                        </li>
                      ))}
                    </ul>
                  ) : null}
                  {completedRefreshJob.failures?.length ? (
                    <ul className="list-disc pl-5 space-y-0.5 text-rose-700">
                      {completedRefreshJob.failures.slice(0, 20).map((item, idx) => (
                        <li key={`${item.code}-${idx}`}>
                          <strong>
                            {item.kind === 'etf' ? 'ETF' : '股票'} {item.code || '未知代码'}
                          </strong>{' '}
                          <span>{item.error || '未知错误'}</span>
                        </li>
                      ))}
                    </ul>
                  ) : null}
                </div>
              </details>
            )}
          </div>
        )}

        {/* Chart Pattern Status */}
        <p ref={chartPatternRef} className="text-sm font-medium text-slate-800" aria-live="polite">
          {chartModel?.patternSummary ?? '当前图示：仅显示行情'}
        </p>

        {/* ECharts Container */}
        <div
          ref={chartContainerRef}
          role="img"
          aria-label={chartModel?.patternSummary ?? `${code} K线行情图`}
          className="h-[460px] w-full rounded-lg border border-slate-100 bg-slate-50/40"
        >
          {analysisQuery.isLoading && (
            <div className="flex h-full items-center justify-center text-sm text-slate-500">
              正在加载 K 线与形态分析…
            </div>
          )}
        </div>
      </section>

      {/* Pattern Cards */}
      {data && (
        <div className="space-y-3">
          {primaryActivePatterns.map((p) => (
            <PatternCard
              key={p.pattern_id || `${p.pattern_type}-${p.formed_at}`}
              pattern={p}
              watch={watchForPattern(p)}
              selected={p.pattern_id === selectedPattern?.pattern_id}
              onSelect={() => handleShowPattern(p)}
            />
          ))}

          {secondaryFormingNecklines.length > 0 && (
            <details
              className="rounded-xl border border-slate-200 bg-white p-4"
              open={secondarySelected}
            >
              <summary className="cursor-pointer text-sm font-semibold text-slate-800">
                其他候选颈线（{secondaryFormingNecklines.length}）
              </summary>
              <div className="mt-3 space-y-3">
                {secondaryFormingNecklines.map((p) => (
                  <PatternCard
                    key={p.pattern_id || `${p.pattern_type}-${p.formed_at}`}
                    pattern={p}
                    watch={watchForPattern(p)}
                    selected={p.pattern_id === selectedPattern?.pattern_id}
                    onSelect={() => handleShowPattern(p)}
                  />
                ))}
              </div>
            </details>
          )}

          {activePatterns.length === 0 && (
            <p className="rounded-xl border border-slate-200 bg-white p-4 text-sm text-slate-600">
              当前没有有效形态。
            </p>
          )}

          {completedPatterns.length > 0 && (
            <details
              className="rounded-xl border border-slate-200 bg-white p-4"
              open={completedSelected}
            >
              <summary className="cursor-pointer text-sm font-semibold text-slate-800">
                已结束的历史形态（{completedPatterns.length}）
              </summary>
              <div className="mt-3 space-y-3">
                {completedPatterns.map((p) => (
                  <PatternCard
                    key={p.pattern_id || `${p.pattern_type}-${p.formed_at}`}
                    pattern={p}
                    watch={watchForPattern(p)}
                    selected={p.pattern_id === selectedPattern?.pattern_id}
                    onSelect={() => handleShowPattern(p)}
                  />
                ))}
              </div>
            </details>
          )}
        </div>
      )}

      <CompareDrawer open={compareOpen} onClose={() => setCompareOpen(false)} />
    </div>
  );
}

function DecisionCard({
  decision,
  timeframe,
  onSwitchTimeframe,
}: {
  decision: AnalysisResponse['decision'];
  timeframe: '1d' | '1w';
  onSwitchTimeframe?: (tf: '1d' | '1w') => void;
}) {
  if (!decision) return null;
  const plan = decision.selected_plan as unknown as TradePlanLike | undefined;
  const planTimeframe = (decision.selected_plan as { timeframe?: string | null } | null | undefined)
    ?.timeframe;
  const signalTimeframes: Array<'1d' | '1w'> = [];
  if (decision.action === 'WATCH' || decision.action === 'CONSIDER_BUY') {
    for (const rawWatch of decision.watch ?? []) {
      const watchTimeframe = (rawWatch as { timeframe?: string | null }).timeframe;
      if (
        (watchTimeframe === '1d' || watchTimeframe === '1w') &&
        !signalTimeframes.includes(watchTimeframe)
      ) {
        signalTimeframes.push(watchTimeframe);
      }
    }
    if (
      decision.action === 'CONSIDER_BUY' &&
      (planTimeframe === '1d' || planTimeframe === '1w') &&
      !signalTimeframes.includes(planTimeframe)
    ) {
      signalTimeframes.push(planTimeframe);
    }
  }
  const timeframeLabel = (value: '1d' | '1w') => (value === '1w' ? '周线' : '日线');
  const signalSourceLabels = signalTimeframes.map(timeframeLabel);
  const isCrossTimeframe =
    signalTimeframes.length > 0 && !signalTimeframes.includes(timeframe);
  const signalPrefix = isCrossTimeframe ? `${signalSourceLabels.join('、')}信号：` : '';
  const crossTimeframeNotice = isCrossTimeframe
    ? `当前为${timeframeLabel(timeframe)}视图；该信号来自${signalSourceLabels.join('、')}，切换周期后可查看对应 K 线。`
    : '';
  const isFixed20 = plan?.measured_target_method === 'fixed_20pct_entry_target';
  const target = isFixed20
    ? plan?.measured_target_price == null
      ? '固定止盈 +20%'
      : `固定止盈 +20%（首目标 ${formatNumber(plan.measured_target_price)}）`
    : plan?.measured_target_status === 'pending_prior_high'
      ? '测幅目标待突破前高解锁'
      : plan?.measured_target_price == null
        ? '测幅目标 —'
        : `首目标 ${formatNumber(plan.measured_target_price)}`;
  const buyHeading = isFixed20
    ? '结构已确认突破。下一交易日开盘尝试介入，按实际成交价止损 8%，水平破底翻采用 +20% 固定止盈。'
    : '结构已确认突破。下一交易日开盘尝试介入，按实际成交价止损 8%，止盈参考本次形态的测幅目标。';
  const headingText =
    decision.action === 'CONSIDER_BUY' &&
    plan?.strategy_version === 'daily_four_patterns_measured_target_v2'
      ? buyHeading
      : decision.explanation || '';
  const reasons =
    (decision.reason_codes ?? []).map((code) => reasonLabel(code)).join('；') ||
    '首个有效等幅目标';
  const planLines = formatTradePlanLines(plan);

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs space-y-2 text-sm text-slate-700">
      <div className="flex flex-wrap items-center gap-2.5">
        <ActionPill action={decision.action} />
        <strong className="text-slate-900">
          {signalPrefix}
          {headingText}
        </strong>
      </div>
      {crossTimeframeNotice && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
          <span>{crossTimeframeNotice}</span>
          {onSwitchTimeframe && signalTimeframes[0] && (
            <button
              type="button"
              onClick={() => onSwitchTimeframe(signalTimeframes[0])}
              className="shrink-0 rounded-md bg-amber-700 px-2.5 py-1 font-medium text-white hover:bg-amber-800"
            >
              切换到{timeframeLabel(signalTimeframes[0])}查看
            </button>
          )}
        </div>
      )}
      <div>
        日线/周线确认数：{String((decision.rank as { confirmed_timeframes?: number } | undefined)?.confirmed_timeframes ?? 0)}{' '}
        · 方向冲突：{decision.timeframe_conflict ? '是' : '否'} · 排序依据：
        {plan
          ? `${target}，${plan.reward_risk == null ? '—' : `${formatNumber(plan.reward_risk)}R`}，风险 ${formatNumber((plan.planned_risk_pct || 0) * 100)}%`
          : '没有通过确认的计划'}
      </div>
      <div>原因：{reasons}</div>
      {planLines && (
        <div className="mt-2 rounded-lg bg-slate-50 p-3 text-xs text-slate-700 space-y-1">
          <div>
            <strong>{planLines.title}：</strong>
            {planLines.summary}
          </div>
          {planLines.reference && <div>{planLines.reference}</div>}
          <div className="text-slate-500">{planLines.reasons}</div>
        </div>
      )}
    </section>
  );
}

function PatternCard({
  pattern,
  watch,
  selected,
  onSelect,
}: {
  pattern: PatternLike & {
    trade_plan?: TradePlanLike | null;
    rule_version?: string;
    source_rule_version?: string;
    data_version?: string;
    flags?: string[];
  };
  watch?: WatchLike | null;
  selected: boolean;
  onSelect: () => void;
}) {
  const overlaps = ((pattern.evidence ?? []).find(
    (item) => item.code === 'competing_topology_labels',
  )?.value ?? []) as string[];
  const endSummary = patternEndSummary(pattern);
  const evidenceSections = buildPatternEvidenceSections(pattern);
  const planLines = formatTradePlanLines(pattern.trade_plan);
  const formationLine = formatPatternStatusLine(pattern);
  const invalidationReference =
    pattern.state === 'confirmed' ? formatInvalidationReference(pattern) : '';
  const watchLabelItems = watch ? watchLabels(watch) : [];

  return (
    <article
      className={`rounded-xl border p-4 transition-colors ${
        selected
          ? 'border-[#176b87] bg-sky-50/30 ring-1 ring-[#176b87]/30'
          : 'border-slate-200 bg-white'
      }`}
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-center gap-2">
            <strong className="text-sm text-slate-900">
              {pattern.code} · {patternName(pattern)}
            </strong>
            {isSelectedMain(pattern) && (
              <span className="rounded-full bg-[#176b87]/10 px-2.5 py-0.5 text-xs font-medium text-[#176b87]">
                已选主结构
              </span>
            )}
            <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-700">
              {pattern.timeframe === '1w' ? '周线' : '日线'} · {stateLabel(pattern)}
            </span>
          </div>
          <div className="text-xs text-slate-500">{formationLine}</div>
          {invalidationReference && (
            <div className="text-xs text-slate-600">{invalidationReference}</div>
          )}
          {watchLabelItems.length > 0 && (
            <div className="space-y-1.5 rounded-lg border border-amber-100 bg-amber-50/50 px-2.5 py-2">
              <WatchLabelPills labels={watchLabelItems} />
              {watchLabelItems.map((label, index) => {
                const detail = formatWatchLabelDetail(label, watch?.close);
                return (
                  <div
                    key={`${label.label_kind ?? 'watch-label'}-${index}`}
                    className="text-xs text-slate-700"
                  >
                    <strong className="font-medium text-slate-800">{label.label}</strong>
                    {detail ? `：${detail}` : ''}
                  </div>
                );
              })}
            </div>
          )}
          {pattern.flags?.includes('ambiguous_structure') && (
            <div className="rounded-md border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-xs text-amber-900">
              <strong>候选形态有重叠，暂不生成买卖计划</strong>
              {overlaps.length > 0 && (
                <span className="ml-2">
                  共享同一组结构点：
                  {overlaps.map((pt) => patternName({ pattern_type: pt })).join('、')}
                </span>
              )}
            </div>
          )}
          {endSummary && <div className="text-xs text-slate-500">{endSummary}</div>}
          {evidenceSections.length > 0 && (
            <details className="pt-1 text-xs text-slate-600">
              <summary className="cursor-pointer font-medium text-slate-700">查看识别依据</summary>
              <div className="mt-2 space-y-2 rounded-lg bg-slate-50 p-2.5">
                {evidenceSections.map((section) => (
                  <section key={section.title} className="space-y-1">
                    <h4 className="font-semibold text-slate-700">{section.title}</h4>
                    <dl className="grid grid-cols-2 gap-x-3 gap-y-1.5 sm:grid-cols-3">
                      {section.items.map((item) => (
                        <div key={item.label} className="min-w-0">
                          <dt className="text-[11px] text-slate-500">{item.label}</dt>
                          <dd className="font-medium text-slate-800">{item.value}</dd>
                        </div>
                      ))}
                    </dl>
                  </section>
                ))}
              </div>
            </details>
          )}
          {planLines && (
            <div className="mt-2 rounded-lg bg-slate-50 p-2.5 text-xs text-slate-700 space-y-0.5">
              <div>
                <strong>{planLines.title}：</strong>
                {planLines.summary}
              </div>
              {planLines.reference && <div>{planLines.reference}</div>}
              <div className="text-slate-500">{planLines.reasons}</div>
            </div>
          )}
        </div>

        <button
          type="button"
          aria-pressed={selected}
          onClick={onSelect}
          className={`shrink-0 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
            selected
              ? 'bg-[#176b87] text-white'
              : 'border border-slate-300 bg-white text-slate-700 hover:bg-slate-50'
          }`}
        >
          {selected ? '定位到该形态' : '查看该形态'}
        </button>
      </div>
    </article>
  );
}
