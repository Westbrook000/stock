import { useNavigate } from 'react-router-dom';

export function DailyBacktestPage() {
  const navigate = useNavigate();

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">日线策略回测</h1>
          <p className="mt-1 text-sm text-slate-500">
            独立形态交易（100,000 固定名义本金，8% 止损 / 目标位）全市场研究回测。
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

      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-2xs">
        <p className="text-sm leading-relaxed text-slate-600">
          React 日线策略回测面板与分组绩效报告视图将在 Ticket 05 中完整迁移。当前可通过下方兼容入口使用旧版回测面板。
        </p>
        <div className="mt-5">
          <a
            href="/static/index.html"
            className="inline-flex items-center rounded-lg bg-[#176b87] px-4 py-2 text-sm font-medium text-white hover:bg-[#135970]"
          >
            打开旧版工作台运行回测 →
          </a>
        </div>
      </section>
    </div>
  );
}
