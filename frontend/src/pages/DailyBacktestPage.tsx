import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect, useMemo } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import {
  createDailyBacktest,
  getDailyBacktest,
  getHealth,
  listDailyBacktests,
  type DailyBacktestDetailResponse,
  type ShapePerformanceMetrics,
} from '../api/caisenApi';
import { EmptyState, ErrorBanner, TaskProgressCard } from '../components/StatusFeedback';
import { JOB_TERMINAL_STATUSES } from '../lib/jobs';
import {
  PATTERN_NAMES,
  UNIFIED_FLAG_EXPERIMENTS,
  formatNumber,
  formatTimestamp,
} from '../lib/patternCatalog';
import {
  TASK_PHASE_LABELS,
  saveActiveTask,
  taskStatusLabel,
  withWorkbenchContext,
} from '../lib/workbenchState';

type AnyRecord = Record<string, unknown>;

function asRecord(value: unknown): AnyRecord {
  return value && typeof value === 'object' ? (value as AnyRecord) : {};
}

function formatPct(val: unknown): string {
  if (val === null || val === undefined || !Number.isFinite(Number(val))) return '—';
  return `${(Number(val) * 100).toFixed(2)}%`;
}

function extractByShape(
  job: DailyBacktestDetailResponse | undefined,
): Record<string, ShapePerformanceMetrics> {
  if (!job) return {};
  const summary = asRecord(job.summary);
  if (summary.by_shape && typeof summary.by_shape === 'object') {
    return summary.by_shape as Record<string, ShapePerformanceMetrics>;
  }
  const jobRec = asRecord(job);
  const groups = asRecord(jobRec.groups);
  if (groups.shape && typeof groups.shape === 'object') {
    return groups.shape as Record<string, ShapePerformanceMetrics>;
  }
  return {};
}

function executionModeLabel(params: AnyRecord): string {
  const workers = params.workers ?? '—';
  if (params.execution_mode === 'spawn') return `多进程并发（${String(workers)} 进程）`;
  if (params.execution_mode === 'in_process' && Number(workers) > 1) {
    return `多线程并发（${String(workers)} 线程）`;
  }
  return `单进程执行（${String(workers)}）`;
}

export function DailyBacktestPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const navigate = useNavigate();
  const queryClient = useQueryClient();

  const selectedJobId = searchParams.get('job_id') || '';
  const focusShape = searchParams.get('shape') || '';
  const requestedExperiment = searchParams.get('experiment');
  const experiment = UNIFIED_FLAG_EXPERIMENTS.includes(
    requestedExperiment as (typeof UNIFIED_FLAG_EXPERIMENTS)[number],
  )
    ? requestedExperiment
    : null;

  const healthQuery = useQuery({
    queryKey: ['health'],
    queryFn: getHealth,
  });

  const historyQuery = useQuery({
    queryKey: ['daily-backtests', 1],
    queryFn: () => listDailyBacktests(1),
  });

  const historyItems = historyQuery.data?.items ?? [];
  const effectiveJobId = selectedJobId || historyItems[0]?.job_id || '';

  const jobQuery = useQuery({
    queryKey: ['daily-backtest-job', effectiveJobId],
    queryFn: () => getDailyBacktest(effectiveJobId),
    enabled: Boolean(effectiveJobId),
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      if (status && JOB_TERMINAL_STATUSES.has(status)) return false;
      return 2000;
    },
  });

  useEffect(() => {
    const status = jobQuery.data?.status;
    if (status && JOB_TERMINAL_STATUSES.has(status)) {
      void queryClient.invalidateQueries({ queryKey: ['daily-backtests', 1] });
    }
  }, [jobQuery.data?.status, queryClient]);

  const startMutation = useMutation({
    mutationFn: () => createDailyBacktest(experiment ? { experiment } : {}),
    onSuccess: (res) => {
      const next = new URLSearchParams(searchParams);
      next.set('job_id', res.job_id);
      setSearchParams(next);
      saveActiveTask({
        kind: 'backtest',
        jobId: res.job_id,
        label: '日线策略回测',
        href: `/daily-backtest?job_id=${encodeURIComponent(res.job_id)}`,
      });
      void queryClient.invalidateQueries({ queryKey: ['daily-backtests', 1] });
    },
  });

  const activeJob = jobQuery.data;
  const isRunning =
    startMutation.isPending ||
    Boolean(activeJob && !JOB_TERMINAL_STATUSES.has(activeJob.status || ''));

  const summary = asRecord(activeJob?.summary);
  const byShape = useMemo(() => extractByShape(activeJob), [activeJob]);
  const shapeEntries = Object.entries(byShape);
  const focusMetrics = focusShape ? byShape[focusShape] : undefined;

  const progressDetail = useMemo(() => {
    if (!activeJob) return '';
    const current = asRecord(activeJob.current);
    const phase = TASK_PHASE_LABELS[String(current.phase || '')];
    const bars = current.bars_total
      ? ` · K线 ${String(current.bars_completed || 0)}/${String(current.bars_total)}${current.current_date ? `（${String(current.current_date)}）` : ''}`
      : '';
    return current.symbol
      ? `${String(current.symbol)}${phase ? ` · ${phase}` : ''}${bars}`
      : phase || '';
  }, [activeJob]);

  const selectHistoryJob = (jobId: string) => {
    const next = new URLSearchParams(searchParams);
    next.set('job_id', jobId);
    setSearchParams(next);
  };

  const goToScan = (shape?: string) => {
    navigate(
      withWorkbenchContext('/scan', searchParams, {
        pattern_types: shape || null,
      }),
    );
  };

  const params = asRecord(activeJob?.effective_parameters ?? activeJob?.params);
  const recognition = asRecord(activeJob?.recognition_rules ?? params.recognition_rules);
  const trading = asRecord(activeJob?.trading_rules ?? params.trading_rules);
  const targetMethod = trading.target_method;
  const savedTargetFraction = trading.target_fraction ?? params.target_pct;
  const targetText =
    targetMethod === 'signal_pattern_first_measured_target'
      ? '信号形态首个有效等幅目标（旗形等收盘突破前高）'
      : savedTargetFraction !== null &&
          savedTargetFraction !== undefined &&
          savedTargetFraction !== '' &&
          Number.isFinite(Number(savedTargetFraction))
        ? `固定止盈 ${Number(savedTargetFraction) * 100}%`
        : '止盈规则 未记录';

  const savedStopFraction = trading.stop_fraction ?? params.stop_pct;
  const stopText =
    savedStopFraction !== null &&
    savedStopFraction !== undefined &&
    savedStopFraction !== '' &&
    Number.isFinite(Number(savedStopFraction))
      ? `止损 ${Number(savedStopFraction) * 100}%`
      : '止损规则 未记录';

  return (
    <div className="mx-auto max-w-5xl space-y-5 pb-12">
      {/* Header & primary actions */}
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">日线策略回测</h1>
          <p className="mt-0.5 text-xs text-slate-600">
            聚焦单一形态或总体表现，复核固定 1,000 标的样本下的历史期望。
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => goToScan(focusShape || undefined)}
            className="rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            ← 返回市场扫描
          </button>
          {activeJob?.report_url && (
            <a
              href={activeJob.report_url}
              target="_blank"
              rel="noopener noreferrer"
              className="rounded-lg border border-[#176b87]/40 bg-[#176b87]/10 px-3.5 py-2 text-xs font-medium text-[#176b87] hover:bg-[#176b87]/20"
            >
              打开完整回测报告
            </a>
          )}
          <button
            type="button"
            disabled={isRunning}
            onClick={() => startMutation.mutate()}
            className="rounded-lg bg-[#122e2d] px-4 py-2 text-xs font-medium text-white hover:bg-[#19403e] disabled:opacity-50"
          >
            {isRunning ? '回测运行中…' : '运行日线回测'}
          </button>
        </div>
      </header>

      {/* Errors */}
      {startMutation.isError && (
        <ErrorBanner
          title="回测无法启动："
          message={
            startMutation.error instanceof Error
              ? startMutation.error.message
              : String(startMutation.error)
          }
        />
      )}
      {jobQuery.isError && (
        <ErrorBanner
          title="无法读取回测任务详情："
          message={
            jobQuery.error instanceof Error
              ? jobQuery.error.message
              : String(jobQuery.error)
          }
          onRetry={() => void jobQuery.refetch()}
        />
      )}

      {/* Progress */}
      {activeJob && !JOB_TERMINAL_STATUSES.has(activeJob.status || '') && (
        <TaskProgressCard
          label="日线回测"
          status={activeJob.status}
          progress={activeJob.progress}
          completed={activeJob.completed}
          total={activeJob.total}
          detailLabel={progressDetail}
          error={activeJob.error}
        />
      )}

      {/* Variant C: Focus Shape Spotlight Card */}
      <section className="rounded-2xl border border-[#176b87]/30 bg-white p-6 shadow-2xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-xs font-semibold text-[#176b87]">
            {focusShape
              ? `聚焦形态：${PATTERN_NAMES[focusShape] || focusShape}`
              : '总体回测结论'}
          </div>
          {focusShape && (
            <button
              type="button"
              onClick={() => {
                const next = new URLSearchParams(searchParams);
                next.delete('shape');
                setSearchParams(next, { replace: true });
              }}
              className="text-xs font-medium text-slate-600 underline hover:text-slate-900"
            >
              查看总体结论
            </button>
          )}
        </div>

        <dl className="mt-3 grid grid-cols-2 gap-4 sm:grid-cols-4 tabular-nums">
          <div>
            <dt className="text-xs text-slate-600">胜率</dt>
            <dd className="mt-1 text-2xl font-bold text-slate-900">
              {formatPct(focusMetrics?.win_rate ?? summary.win_rate)}
            </dd>
          </div>
          <div>
            <dt className="text-xs text-slate-600">平均收益</dt>
            <dd className="mt-1 text-2xl font-bold text-slate-900">
              {formatPct(focusMetrics?.avg_return_pct ?? summary.avg_return_pct)}
            </dd>
          </div>
          <div>
            <dt className="text-xs text-slate-600">平均 R 倍数</dt>
            <dd className="mt-1 text-2xl font-bold text-[#176b87]">
              {formatNumber(focusMetrics?.avg_r_multiple ?? summary.avg_r_multiple, 2)}
            </dd>
          </div>
          <div>
            <dt className="text-xs text-slate-600">成交笔数</dt>
            <dd className="mt-1 text-2xl font-bold text-slate-900">
              {String(focusMetrics?.trade_count ?? summary.trade_count ?? '—')}
            </dd>
          </div>
        </dl>

        {activeJob && JOB_TERMINAL_STATUSES.has(activeJob.status || '') && (
          <div className="mt-4 flex flex-wrap items-center gap-3 border-t border-slate-100 pt-3 text-xs text-slate-600">
            <span>状态：{taskStatusLabel(activeJob.status)}</span>
            <span>完成账户：{String(summary.account_count ?? activeJob.completed ?? '—')}</span>
            <span>{stopText}</span>
            <span>止盈：{targetText}</span>
          </div>
        )}

        {activeJob?.error && (
          <div className="mt-3">
            <ErrorBanner message={activeJob.error} />
          </div>
        )}
      </section>

      {/* Per-shape Performance Table */}
      <section className="overflow-x-auto rounded-xl border border-slate-200 bg-white shadow-2xs">
        <table className="min-w-full divide-y divide-slate-200 text-xs tabular-nums">
          <thead className="bg-slate-50 text-left font-medium text-slate-700">
            <tr>
              <th className="px-4 py-2.5">形态</th>
              <th className="px-4 py-2.5">交易数</th>
              <th className="px-4 py-2.5">胜率</th>
              <th className="px-4 py-2.5">平均收益</th>
              <th className="px-4 py-2.5">平均 R</th>
              <th className="px-4 py-2.5">止盈率</th>
              <th className="px-4 py-2.5">止损率</th>
              <th className="px-4 py-2.5 text-right">操作</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 bg-white text-slate-800">
            {shapeEntries.length === 0 ? (
              <tr>
                <td colSpan={8} className="px-4 py-8 text-center text-slate-600">
                  {jobQuery.isLoading
                    ? '正在加载回测结果…'
                    : '尚未选中已完成的回测任务，可运行新回测或展开下方历史任务选择一条查看。'}
                </td>
              </tr>
            ) : (
              shapeEntries.map(([shape, m]) => {
                const highlighted = focusShape === shape;
                return (
                  <tr
                    key={shape}
                    className={highlighted ? 'bg-[#176b87]/10 font-medium' : 'hover:bg-slate-50'}
                  >
                    <td className="px-4 py-2.5 font-medium text-slate-900">
                      {PATTERN_NAMES[shape] || shape}
                      {highlighted && (
                        <span className="ml-2 rounded-full bg-[#176b87] px-2 py-0.5 text-[10px] font-medium text-white">
                          当前聚焦
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-2.5">{m.trade_count ?? 0}</td>
                    <td className="px-4 py-2.5">{formatPct(m.win_rate)}</td>
                    <td className="px-4 py-2.5">{formatPct(m.avg_return_pct)}</td>
                    <td className="px-4 py-2.5">{formatNumber(m.avg_r_multiple, 2)}</td>
                    <td className="px-4 py-2.5">{formatPct(m.take_profit_rate)}</td>
                    <td className="px-4 py-2.5">{formatPct(m.stop_loss_rate)}</td>
                    <td className="px-4 py-2.5 text-right">
                      <button
                        type="button"
                        onClick={() => goToScan(shape)}
                        className="font-medium text-[#176b87] hover:underline"
                      >
                        去扫描此形态 →
                      </button>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </section>

      {/* Collapsible History List */}
      <details className="rounded-xl border border-slate-200 bg-white p-4 text-xs shadow-2xs">
        <summary className="cursor-pointer font-semibold text-slate-900">
          历史回测任务（{historyItems.length}）
        </summary>
        <div className="mt-3 space-y-3">
          <div className="flex justify-end">
            <button
              type="button"
              onClick={() => void historyQuery.refetch()}
              className="rounded-lg border border-slate-300 bg-white px-3 py-1 font-medium text-slate-700 hover:bg-slate-50"
            >
              刷新历史任务
            </button>
          </div>

          {historyQuery.isError && (
            <ErrorBanner
              title="无法读取历史回测："
              message={
                historyQuery.error instanceof Error
                  ? historyQuery.error.message
                  : String(historyQuery.error)
              }
              onRetry={() => void historyQuery.refetch()}
            />
          )}

          {historyQuery.isLoading ? (
            <p className="text-slate-600">正在加载历史回测任务…</p>
          ) : historyItems.length === 0 ? (
            <EmptyState title="尚无日线回测任务" description="点击右上角「运行日线回测」创建首个任务。" />
          ) : (
            <div className="space-y-2">
              {historyItems.map((job) => {
                const status = taskStatusLabel(job.status);
                const isSelected = job.job_id === effectiveJobId;
                const itemSummary = asRecord(job.summary);
                return (
                  <article
                    key={job.job_id}
                    className={`flex flex-wrap items-center justify-between gap-3 rounded-lg border p-3 ${
                      isSelected
                        ? 'border-[#176b87] bg-[#176b87]/10'
                        : 'border-slate-200 bg-slate-50/50'
                    }`}
                  >
                    <div className="space-y-0.5">
                      <div className="flex flex-wrap items-center gap-2">
                        <strong className="text-slate-900">
                          {formatTimestamp(job.created_at) || job.job_id}
                        </strong>
                        <span className="rounded-full bg-white px-2 py-0.5 font-medium text-slate-700">
                          {status} · {Math.round((job.progress || 0) * 100)}% ·{' '}
                          {job.completed ?? 0}/{job.total ?? 0}
                        </span>
                      </div>
                      <div className="text-[11px] text-slate-600">
                        成交 {String(itemSummary.trade_count ?? '—')} 笔 ·{' '}
                        {executionModeLabel(asRecord(job.params))}
                      </div>
                    </div>
                    <div className="flex items-center gap-2">
                      {job.job_id && (
                        <button
                          type="button"
                          onClick={() => selectHistoryJob(job.job_id!)}
                          className="rounded-md border border-slate-300 bg-white px-2.5 py-1 font-medium text-slate-700 hover:bg-slate-50"
                        >
                          {isSelected ? '当前查看中' : '查看详情'}
                        </button>
                      )}
                      {job.report_url && (
                        <a
                          href={job.report_url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="rounded-md bg-[#176b87]/10 px-2.5 py-1 font-medium text-[#176b87] hover:bg-[#176b87]/20"
                        >
                          打开已保存报告
                        </a>
                      )}
                    </div>
                  </article>
                );
              })}
            </div>
          )}
        </div>
      </details>

      {/* Collapsible Sample & Engine Technical Details */}
      <details className="rounded-xl border border-slate-200 bg-slate-50/70 p-4 text-xs text-slate-700">
        <summary className="cursor-pointer font-semibold text-slate-800">
          样本口径、规则与引擎技术详情
        </summary>
        <div className="mt-2.5 space-y-1.5 leading-relaxed">
          <p>
            固定研究范围：800 只股票与 200 只 ETF（行情快照截至{' '}
            <strong>{healthQuery.data?.research_snapshot_date || '—'}</strong>
            ）。每个标的独立初始资金 100,000 元，每笔按 100 股/份取整，成交后按 8%
            止损；止盈采用信号形态测幅目标（水平破底翻使用固定 +20%
            目标，下飘旗形须收盘突破旗杆前高后解锁目标）。零费用，不设最长持仓，期末按最后交易日收盘价平仓。
          </p>
          {activeJob && (
            <p className="text-[11px] text-slate-600">
              执行方式：{executionModeLabel(params)} · 策略版本：
              {activeJob.strategy_version || String(params.strategy_version || '—')} · 引擎版本：
              {activeJob.engine_version || String(params.engine_version || '—')} · 选线规则：
              {String(recognition.neckline_selection_rule_version || '—')} · 颈线候选反转：
              {String(recognition.candidate_reversal_atr_multiple ?? '—')}×ATR
            </p>
          )}
          {params.output_dir ? (
            <p className="text-[11px] text-slate-500">输出目录：{String(params.output_dir)}</p>
          ) : null}
        </div>
      </details>
    </div>
  );
}
