import { useSearchParams } from 'react-router-dom';
import { NecklineAlertPanel } from '../components/NecklineAlertPanel';

export function AlertPoolPage() {
  const [searchParams] = useSearchParams();
  const runId = searchParams.get('run_id') || searchParams.get('scan_id') || undefined;

  return (
    <div className="space-y-4 pb-12">
      <header className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs">
        <h1 className="text-xl font-bold tracking-tight text-slate-900">颈线提醒池</h1>
        <p className="mt-1 text-xs text-slate-600">
          汇总日线纯颈线大底（1d pure_neckline_bottom）的已确认跟踪回调与待突破观察推荐，可调阈值与缓冲，确认后同步至 ScheduleTask stock-monitor。
        </p>
      </header>

      <NecklineAlertPanel runId={runId} />
    </div>
  );
}
