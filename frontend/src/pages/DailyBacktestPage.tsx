import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect, useMemo } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import {
  createDailyBacktest,
  getDailyBacktest,
  getHealth,
  listDailyBacktests,
  type DailyBacktestDetailResponse,
  type DailyBacktestListItem,
  type ShapePerformanceMetrics,
} from '../api/caisenApi';
import {
  PATTERN_NAMES,
  UNIFIED_FLAG_EXPERIMENTS,
  formatNumber,
  formatTimestamp,
} from '../lib/patternCatalog';

const JOB_TERMINAL_STATUSES = new Set(['completed', 'partial_failed', 'interrupted', 'failed']);

const STATUS_LABELS: Record<string, string> = {
  queued: '排队中',
  running: '运行中',
  completed: '完成',
  partial_failed: '部分失败',
  failed: '失败',
  interrupted: '已中断',
};

const PHASE_LABELS: Record<string, string> = {
  loading: '读取行情',
  recognition: '形态识别',
  recognition_complete: '识别完成',
  backtrader: '模拟撮合',
  saving: '保存结果',
};

const SUMMARY_LABELS: Record<string, string> = {
  account_count: '完成账户',
  trade_count: '成交笔数',
  signal_count: '信号数',
  win_rate: '胜率',
  avg_return_pct: '平均收益',
  avg_r_multiple: '平均 R 倍数',
  take_profit_rate: '止盈率',
  stop_loss_rate: '止损率',
  total_return: '总收益率',
  profit_factor: '盈亏比',
  max_drawdown: '最大回撤',
  security_count: '标的数',
  completed: '完成账户',
};

type AnyRecord = Record<string, unknown>;

function asRecord(value: unknown): AnyRecord {
  return value && typeof value === 'object' ? (value as AnyRecord) : {};
}

function dailyBacktestConfigLabel(job: DailyBacktestListItem | DailyBacktestDetailResponse): string {
  const p = asRecord(job.params ?? job.effective_parameters);
  const rules = asRecord(job.recognition_rules ?? p.recognition_rules);
  const trading = asRecord(job.trading_rules ?? p.trading_rules);
  const cash = trading.initial_cash_per_symbol ?? p.initial_cash_per_symbol ?? '—';
  const strategy = job.strategy_version || (p.strategy_version as string) || (p.strategy as string) || '—';
  const selection = (rules.neckline_selection_rule_version as string) || '选线规则待记录';
  const phase = (rules.consumed_boundary_phase_rule as string) || '结构阶段规则待记录';
  const workers =
    p.execution_mode === 'spawn'
      ? `${String(p.workers ?? '—')} 个进程（spawn）`
      : p.execution_mode === 'in_process' && Number(p.workers) > 1
        ? `${String(p.workers)} 个线程（in_process）`
        : `${String(p.workers ?? '—')} 个单进程`;
  return `${workers} · ${String(p.recognizer || '—')} / ${job.engine_version || (p.engine_version as string) || '引擎待记录'} · 策略 ${strategy} · 颈线候选反转 ${String(rules.candidate_reversal_atr_multiple ?? '—')}×ATR / 突破收盘缓冲 ${String(rules.breakout_close_buffer_previous_atr_multiple ?? '—')}×前一完成ATR · ${selection} · ${phase} · 每标的 ${String(cash)}`;
}

function formatPct(val: unknown): string {
  if (val === null || val === undefined || !Number.isFinite(Number(val))) return '—';
  return `${(Number(val) * 100).toFixed(2)}%`;
}

export function DailyBacktestPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const navigate = useNavigate();
  const queryClient = useQueryClient();

  const selectedJobId = searchParams.get('job_id') || '';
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

  const jobQuery = useQuery({
    queryKey: ['daily-backtest-job', selectedJobId],
    queryFn: () => getDailyBacktest(selectedJobId),
    enabled: Boolean(selectedJobId),
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      if (status && JOB_TERMINAL_STATUSES.has(status)) return false;
      return 2000;
    },
  });

  // Refresh history list when active job finishes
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
      void queryClient.invalidateQueries({ queryKey: ['daily-backtests', 1] });
    },
  });

  const activeJob = jobQuery.data;
  const isRunning =
    startMutation.isPending ||
    Boolean(activeJob && !JOB_TERMINAL_STATUSES.has(activeJob.status || ''));

  const statusText = useMemo(() => {
    if (startMutation.isPending) return '正在提交固定股票与 ETF 范围的日线回测…';
    if (startMutation.isError) {
      return `回测无法启动：${
        startMutation.error instanceof Error
          ? startMutation.error.message
          : String(startMutation.error)
      }`;
    }
    if (!activeJob) return '';
    const label = STATUS_LABELS[activeJob.status || ''] || activeJob.status || '未知';
    const current = asRecord(activeJob.current);
    const phase = PHASE_LABELS[String(current.phase || '')];
    const bars = current.bars_total
      ? ` · K线 ${String(current.bars_completed || 0)}/${String(current.bars_total)}${current.current_date ? `（${String(current.current_date)}）` : ''}`
      : '';
    const detail = current.symbol
      ? ` · ${String(current.symbol)}${phase ? ` · ${phase}` : ''}${bars}`
      : '';
    return `${label} · ${Math.round((activeJob.progress || 0) * 100)}% · ${activeJob.completed || 0}/${activeJob.total || 0} · ${dailyBacktestConfigLabel(activeJob)}${detail}${activeJob.error ? ` · ${activeJob.error}` : ''}`;
  }, [startMutation.isPending, startMutation.isError, startMutation.error, activeJob]);

  const selectHistoryJob = (jobId: string) => {
    const next = new URLSearchParams(searchParams);
    next.set('job_id', jobId);
    setSearchParams(next);
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">日线策略回测</h1>
          <p className="mt-1 text-sm text-slate-500">
            运行固定样本，复核每笔交易和账户收益。
          </p>
        </div>
        <button
          type="button"
          onClick={() => navigate('/scan')}
          className="rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
        >
          ← 返回市场扫描
        </button>
      </div>

      {/* Strategy Config & Run */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs space-y-4">
        <h2 className="text-base font-semibold text-slate-900">策略配置</h2>
        <dl className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="rounded-lg border border-slate-100 bg-slate-50 p-3">
            <dt className="text-xs text-slate-500">样本范围</dt>
            <dd className="mt-1 text-lg font-bold text-slate-900">
              1,000 <small className="text-xs font-normal text-slate-500">个标的</small>
            </dd>
          </div>
          <div className="rounded-lg border border-slate-100 bg-slate-50 p-3">
            <dt className="text-xs text-slate-500">每户初始资金</dt>
            <dd className="mt-1 text-lg font-bold text-slate-900">
              100,000 <small className="text-xs font-normal text-slate-500">元</small>
            </dd>
          </div>
          <div className="rounded-lg border border-slate-100 bg-slate-50 p-3">
            <dt className="text-xs text-slate-500">成交止损</dt>
            <dd className="mt-1 text-lg font-bold text-slate-900">
              8<small className="text-xs font-normal text-slate-500">%</small>
            </dd>
          </div>
          <div className="rounded-lg border border-slate-100 bg-slate-50 p-3">
            <dt className="text-xs text-slate-500">止盈依据</dt>
            <dd className="mt-1 text-lg font-bold text-slate-900">形态测幅</dd>
          </div>
        </dl>

        <details className="rounded-lg border border-slate-100 bg-slate-50/70 p-3 text-xs text-slate-600">
          <summary className="cursor-pointer font-medium text-slate-800">识别与成交规则</summary>
          <p className="mt-2 leading-relaxed">
            固定研究范围：800 只股票与 200 只 ETF。行情快照截至{' '}
            <strong>{healthQuery.data?.research_snapshot_date || '—'}</strong>
            ，采用当前生产 V8 策略。每个标的独立初始资金 100,000，每笔按 100
            股/份取整，实际成交后按 8% 止损。止盈使用信号形态自己的目标，水平破底翻使用固定目标，下飘旗形须收盘突破旗杆前高后才解锁目标。零费用，不设最长持仓，期末按最后交易日收盘价平仓。
          </p>
        </details>

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            disabled={isRunning}
            onClick={() => startMutation.mutate()}
            className="rounded-lg bg-[#176b87] px-4 py-2 text-sm font-medium text-white hover:bg-[#135970] disabled:opacity-50"
          >
            {isRunning ? '回测运行中…' : '运行日线回测'}
          </button>
          {statusText && (
            <span role="status" aria-live="polite" className="text-xs text-slate-600">
              {statusText}
            </span>
          )}
        </div>

        {activeJob && JOB_TERMINAL_STATUSES.has(activeJob.status || '') && (
          <BacktestResultPanel job={activeJob} />
        )}
      </section>

      {/* History Section */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs space-y-4">
        <div className="flex items-center justify-between gap-3">
          <h2 className="text-base font-semibold text-slate-900">历史回测任务</h2>
          <button
            type="button"
            onClick={() => void historyQuery.refetch()}
            className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            刷新历史任务
          </button>
        </div>

        {historyQuery.isError && (
          <div className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
            无法读取历史回测：
            {historyQuery.error instanceof Error
              ? historyQuery.error.message
              : String(historyQuery.error)}
          </div>
        )}

        {historyQuery.isLoading ? (
          <p className="text-xs text-slate-500">正在加载历史回测任务…</p>
        ) : !(historyQuery.data?.items?.length) ? (
          <p className="text-xs text-slate-500">尚无日线回测任务。</p>
        ) : (
          <div className="space-y-2.5">
            {historyQuery.data.items.map((job) => {
              const status = STATUS_LABELS[job.status || ''] || job.status || '未知';
              const isSelected = job.job_id === selectedJobId;
              const summary = asRecord(job.summary);
              return (
                <article
                  key={job.job_id}
                  className={`flex flex-wrap items-center justify-between gap-3 rounded-lg border p-3.5 text-xs ${
                    isSelected
                      ? 'border-[#176b87] bg-sky-50/30'
                      : 'border-slate-200 bg-slate-50/40'
                  }`}
                >
                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <strong className="text-slate-900">
                        {formatTimestamp(job.created_at) || job.job_id}
                      </strong>
                      <span className="rounded-full bg-slate-100 px-2 py-0.5 font-medium text-slate-700">
                        {status} · {Math.round((job.progress || 0) * 100)}% · {job.completed ?? 0}/
                        {job.total ?? 0}
                      </span>
                    </div>
                    <div className="text-slate-500">
                      {String(
                        asRecord(job.universe).id ||
                          asRecord(job.params).universe_id ||
                          'daily_800_stock_200_etf_v1',
                      )}{' '}
                      · {String(asRecord(job.params).workers ?? '—')} worker ·{' '}
                      {String(asRecord(job.params).recognizer || '识别器待记录')} · 交易{' '}
                      {String(summary.trade_count ?? '—')} ·{' '}
                      {job.strategy_version || String(asRecord(job.params).strategy || '策略版本待记录')}{' '}
                      · {job.engine_version || '引擎版本待记录'}
                    </div>
                    {job.error && <div className="text-rose-700">{job.error}</div>}
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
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
      </section>
    </div>
  );
}

function BacktestResultPanel({ job }: { job: DailyBacktestDetailResponse }) {
  const summary = asRecord(job.summary);
  const byShape = asRecord(summary.by_shape) as Record<string, ShapePerformanceMetrics>;
  const scalarCards = Object.entries(summary)
    .filter(([, value]) => value === null || ['string', 'number', 'boolean'].includes(typeof value))
    .slice(0, 12);

  const params = asRecord(job.effective_parameters ?? job.params);
  const recognition = asRecord(job.recognition_rules ?? params.recognition_rules);
  const trading = asRecord(job.trading_rules ?? params.trading_rules);

  const versions = `策略 ${job.strategy_version || String(params.strategy_version || params.strategy || '—')} · 识别器 ${String(params.recognizer || '—')} · 执行引擎 ${job.engine_version || String(params.engine_version || '—')} · 规则 ${job.source_rule_version || String(params.source_rule_version || '—')}`;
  const execution =
    params.execution_mode === 'spawn'
      ? `${String(params.workers ?? '—')} 个进程（spawn，${String(params.worker_source || '—')}）`
      : params.execution_mode === 'in_process' && Number(params.workers) > 1
        ? `${String(params.workers)} 个线程（in_process，${String(params.worker_source || '—')}）`
        : `${String(params.workers ?? '—')} 个单进程（${String(params.worker_source || '—')}）`;

  const targetMethod = trading.target_method;
  const savedTargetFraction = trading.target_fraction ?? params.target_pct;
  const target =
    targetMethod === 'signal_pattern_first_measured_target'
      ? '信号形态首个有效等幅目标'
      : savedTargetFraction !== null &&
          savedTargetFraction !== undefined &&
          savedTargetFraction !== '' &&
          Number.isFinite(Number(savedTargetFraction))
        ? `固定止盈 ${Number(savedTargetFraction) * 100}%`
        : '止盈规则 未记录';
  const flagUnlock =
    targetMethod === 'signal_pattern_first_measured_target' ? '（旗形等收盘突破前高）' : '';
  const savedStopFraction = trading.stop_fraction ?? params.stop_pct;
  const stop =
    savedStopFraction !== null &&
    savedStopFraction !== undefined &&
    savedStopFraction !== '' &&
    Number.isFinite(Number(savedStopFraction))
      ? `止损 ${Number(savedStopFraction) * 100}%`
      : '止损规则 未记录';
  const rulesText = `颈线候选反转 ${String(recognition.candidate_reversal_atr_multiple ?? '—')}×ATR · 突破收盘缓冲 ${String(recognition.breakout_close_buffer_previous_atr_multiple ?? '—')}×前一完成 ATR · 选线 ${String(recognition.neckline_selection_rule_version || '—')} · 阶段 ${String(recognition.consumed_boundary_phase_rule || '—')} · ${stop} · ${target}${flagUnlock} · 每标的 ${String(trading.initial_cash_per_symbol ?? params.initial_cash_per_symbol ?? '—')} · 每手 ${String(trading.lot_size ?? 100)}`;
  const experimentText = recognition.recognition_experiment
    ? `实验 ${String(recognition.recognition_experiment)}`
    : '基线识别（未启用 min3 / 开盘价过滤实验）';

  const shapeEntries = Object.entries(byShape);

  return (
    <div className="space-y-4 border-t border-slate-100 pt-4">
      {scalarCards.length > 0 && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-6">
          {scalarCards.map(([key, value]) => {
            const label = SUMMARY_LABELS[key] || key.replaceAll('_', ' ');
            const display =
              key.includes('rate') || key.includes('return') || key.includes('drawdown')
                ? formatPct(value)
                : typeof value === 'number' && !Number.isInteger(value)
                  ? formatNumber(value, 2)
                  : String(value ?? '—');
            return (
              <div key={key} className="rounded-lg border border-slate-200 bg-slate-50/70 p-2.5">
                <div className="text-xs text-slate-500">{label}</div>
                <div className="mt-0.5 text-sm font-bold text-slate-900">{display}</div>
              </div>
            );
          })}
        </div>
      )}

      {shapeEntries.length > 0 && (
        <div className="overflow-x-auto rounded-lg border border-slate-200">
          <table className="min-w-full divide-y divide-slate-200 text-xs">
            <thead className="bg-slate-50 text-left font-medium text-slate-600">
              <tr>
                <th className="px-3 py-2">形态</th>
                <th className="px-3 py-2">交易数</th>
                <th className="px-3 py-2">胜率</th>
                <th className="px-3 py-2">平均收益</th>
                <th className="px-3 py-2">平均 R 倍数</th>
                <th className="px-3 py-2">止盈率</th>
                <th className="px-3 py-2">止损率</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white text-slate-700">
              {shapeEntries.map(([shape, m]) => (
                <tr key={shape}>
                  <td className="px-3 py-2 font-medium text-slate-900">
                    {PATTERN_NAMES[shape] || shape}
                  </td>
                  <td className="px-3 py-2">{m.trade_count ?? 0}</td>
                  <td className="px-3 py-2">{formatPct(m.win_rate)}</td>
                  <td className="px-3 py-2">{formatPct(m.avg_return_pct)}</td>
                  <td className="px-3 py-2">{formatNumber(m.avg_r_multiple, 2)}</td>
                  <td className="px-3 py-2">{formatPct(m.take_profit_rate)}</td>
                  <td className="px-3 py-2">{formatPct(m.stop_loss_rate)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div className="space-y-1 text-xs text-slate-500">
        {summary.note ? <p className="text-slate-700">{String(summary.note)}</p> : null}
        <p>{versions}</p>
        <p>
          实际配置：{execution} · {rulesText} · {experimentText}
        </p>
        {params.output_dir ? <p>输出目录 {String(params.output_dir)}</p> : null}
      </div>

      {job.report_url && (
        <div>
          <a
            href={job.report_url}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center rounded-lg bg-[#176b87] px-3.5 py-2 text-xs font-medium text-white hover:bg-[#135970]"
          >
            打开完整回测报告
          </a>
        </div>
      )}

      {job.error && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
          {job.error}
        </div>
      )}
    </div>
  );
}
