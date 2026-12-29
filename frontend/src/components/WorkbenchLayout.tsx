import { useQuery } from '@tanstack/react-query';
import { useEffect, useState } from 'react';
import { Link, NavLink, Outlet, useLocation, useSearchParams } from 'react-router-dom';
import { getDailyBacktest, getHealth, getJob } from '../api/caisenApi';
import { JOB_TERMINAL_STATUSES } from '../lib/jobs';
import {
  WORKBENCH_TASK_EVENT,
  clearActiveTask,
  readActiveTask,
  taskStatusLabel,
  withWorkbenchContext,
  type ActiveWorkbenchTask,
} from '../lib/workbenchState';

const NAV_ITEMS = [
  { to: '/scan', label: '市场扫描' },
  { to: '/detail', label: '形态详情' },
  { to: '/alert-pool', label: '颈线提醒池' },
  { to: '/daily-backtest', label: '日线策略回测' },
] as const;

export function WorkbenchLayout() {
  const location = useLocation();
  const [searchParams] = useSearchParams();
  const [activeTask, setActiveTask] = useState<ActiveWorkbenchTask | null>(() =>
    readActiveTask(),
  );

  useEffect(() => {
    const syncTask = () => setActiveTask(readActiveTask());
    window.addEventListener(WORKBENCH_TASK_EVENT, syncTask);
    return () => window.removeEventListener(WORKBENCH_TASK_EVENT, syncTask);
  }, []);

  const activeTaskQuery = useQuery({
    queryKey: ['workbench-active-task', activeTask?.kind, activeTask?.jobId],
    queryFn: async () => {
      if (!activeTask) return null;
      if (activeTask.kind === 'backtest') {
        const res = await getDailyBacktest(activeTask.jobId);
        return {
          status: res.status || 'running',
          progress: res.progress ?? 0,
        };
      }
      const res = await getJob(activeTask.jobId);
      return {
        status: res.status || 'running',
        progress: res.progress ?? 0,
      };
    },
    enabled: Boolean(activeTask),
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      if (status && JOB_TERMINAL_STATUSES.has(status)) return false;
      return 3000;
    },
  });

  const healthQuery = useQuery({
    queryKey: ['health'],
    queryFn: getHealth,
    refetchInterval: 30_000,
    retry: 1,
  });

  const currentNav =
    NAV_ITEMS.find((item) => location.pathname.startsWith(item.to)) ?? NAV_ITEMS[0];

  const todayLabel = new Intl.DateTimeFormat('zh-CN', {
    year: 'numeric',
    month: 'long',
    day: 'numeric',
    weekday: 'short',
    timeZone: 'Asia/Shanghai',
  }).format(new Date());

  const online = healthQuery.data?.status === 'ok';
  const healthLabel = healthQuery.isLoading
    ? '正在连接服务'
    : healthQuery.isError
      ? '服务未连接'
      : online
        ? '服务在线'
        : healthQuery.data?.status ?? '状态未知';

  return (
    <div className="flex min-h-screen bg-[#f4f7f8] text-[#172126]">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-lg focus:bg-[#122e2d] focus:px-4 focus:py-2 focus:text-xs focus:font-semibold focus:text-white focus:shadow-lg"
      >
        跳到主内容
      </a>
      <aside className="flex w-60 shrink-0 flex-col justify-between bg-[#122e2d] px-4 py-6 text-slate-100">
        <div>
          <div className="mb-8 flex items-center gap-3 px-2">
            <span
              className="flex h-8 w-8 items-end justify-center gap-1 rounded-lg bg-white/10 p-1.5"
              aria-hidden="true"
            >
              <i className="block h-2.5 w-1 rounded-xs bg-emerald-300" />
              <i className="block h-4 w-1 rounded-xs bg-amber-300" />
              <i className="block h-3 w-1 rounded-xs bg-sky-300" />
            </span>
            <div>
              <strong className="block text-sm font-semibold tracking-wide text-white">
                蔡森量价
              </strong>
              <small className="block text-[10px] tracking-widest text-emerald-200/70">
                CAISEN RESEARCH
              </small>
            </div>
          </div>

          <nav aria-label="工作台导航" className="flex flex-col gap-1.5">
            {NAV_ITEMS.map((item) => (
              <NavLink
                key={item.to}
                to={withWorkbenchContext(item.to, searchParams)}
                className={({ isActive }) =>
                  `flex items-center gap-2.5 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors ${
                    isActive
                      ? 'bg-white/15 text-white shadow-xs'
                      : 'text-emerald-100/75 hover:bg-white/10 hover:text-white'
                  }`
                }
              >
                {item.label}
              </NavLink>
            ))}
          </nav>
        </div>

        <div className="rounded-lg border border-white/10 bg-black/15 p-3 text-xs">
          <div className="flex items-center gap-2">
            <span
              className={`h-2 w-2 rounded-full ${
                online
                  ? 'bg-emerald-400'
                  : healthQuery.isError
                    ? 'bg-rose-400'
                    : 'bg-amber-300'
              }`}
            />
            <span
              role="status"
              title={healthQuery.data?.rule_version ?? ''}
              className="font-medium text-white"
            >
              {healthLabel}
            </span>
          </div>
          {healthQuery.data?.research_snapshot_date && (
            <div className="mt-1.5 text-[11px] text-emerald-100/70">
              快照：{healthQuery.data.research_snapshot_id} ·{' '}
              {healthQuery.data.research_snapshot_date}
            </div>
          )}
          <div className="mt-1 text-[11px] text-emerald-100/60">本地研究环境</div>
        </div>
      </aside>

      <main id="main-content" tabIndex={-1} className="flex min-w-0 flex-1 flex-col outline-none">
        <header className="flex items-center justify-between border-b border-slate-200 bg-white px-6 py-3.5 text-sm">
          <span className="text-slate-500">
            研究工作台 <span className="mx-1.5 text-slate-300">/</span>{' '}
            <strong className="font-semibold text-slate-800">{currentNav.label}</strong>
          </span>
          <time className="text-xs text-slate-500">{todayLabel}</time>
        </header>

        {activeTask && activeTaskQuery.data && (
          <div
            role="status"
            aria-live="polite"
            className="flex flex-wrap items-center justify-between gap-2 border-b border-sky-200 bg-sky-50 px-6 py-2 text-xs text-sky-950"
          >
            <span>
              <strong>{activeTask.label}</strong>：{taskStatusLabel(activeTaskQuery.data.status)} ·{' '}
              {Math.round((activeTaskQuery.data.progress ?? 0) * 100)}%
            </span>
            <div className="flex items-center gap-3">
              <Link to={activeTask.href} className="font-medium text-[#176b87] underline">
                查看任务
              </Link>
              <button
                type="button"
                onClick={() => clearActiveTask(activeTask.jobId)}
                className="text-slate-600 hover:text-slate-900"
                aria-label="收起任务提示"
              >
                ×
              </button>
            </div>
          </div>
        )}

        <div className="mx-auto w-full max-w-7xl flex-1 p-6">
          <Outlet />
        </div>
      </main>
    </div>
  );
}
