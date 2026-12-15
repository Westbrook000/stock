import { useNavigate, useSearchParams } from 'react-router-dom';

export function DetailPage() {
  const [searchParams] = useSearchParams();
  const navigate = useNavigate();

  const code = searchParams.get('code') || '000001';
  const kind = searchParams.get('kind') || 'stock';
  const timeframe = searchParams.get('timeframe') || '1d';

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">形态详情</h1>
          <p className="mt-1 text-sm text-slate-500">
            选择标的，查看最新行情、结构点与冻结颈线。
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
        <div className="flex flex-wrap items-center gap-3 text-sm text-slate-700">
          <span className="rounded-md bg-slate-100 px-2.5 py-1 font-medium">
            代码：{code}
          </span>
          <span className="rounded-md bg-slate-100 px-2.5 py-1 font-medium">
            品类：{kind === 'etf' ? 'ETF' : '股票'}
          </span>
          <span className="rounded-md bg-slate-100 px-2.5 py-1 font-medium">
            周期：{timeframe === '1w' ? '周线' : '日线'}
          </span>
        </div>

        <p className="mt-4 text-sm leading-relaxed text-slate-600">
          React 形态详情与 ECharts 交互式 K 线/颈线叠加视图将在 Ticket 05 中完整迁移。当前可通过下方兼容入口打开旧版详情工作台。
        </p>

        <div className="mt-5 flex flex-wrap gap-3">
          <a
            href="/static/index.html"
            className="inline-flex items-center rounded-lg bg-[#176b87] px-4 py-2 text-sm font-medium text-white hover:bg-[#135970]"
          >
            打开旧版工作台查看 K 线图 →
          </a>
        </div>
      </section>
    </div>
  );
}
