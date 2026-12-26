import { taskStatusLabel } from '../lib/workbenchState';

export function EmptyState({
  title,
  description,
  actionLabel,
  onAction,
}: {
  title: string;
  description?: string;
  actionLabel?: string;
  onAction?: () => void;
}) {
  return (
    <div className="rounded-xl border border-dashed border-slate-300 bg-white px-6 py-10 text-center">
      <p className="text-sm font-semibold text-slate-800">{title}</p>
      {description && <p className="mt-1 text-xs text-slate-600">{description}</p>}
      {actionLabel && onAction && (
        <button
          type="button"
          onClick={onAction}
          className="mt-3 rounded-lg border border-slate-300 bg-white px-3.5 py-1.5 text-xs font-medium text-[#176b87] hover:bg-slate-50"
        >
          {actionLabel}
        </button>
      )}
    </div>
  );
}

export function ErrorBanner({
  title,
  message,
  onRetry,
}: {
  title?: string;
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div
      role="alert"
      className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-900"
    >
      <div className="min-w-0">
        {title && <strong className="mr-1.5 font-semibold">{title}</strong>}
        <span>{message}</span>
      </div>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="shrink-0 rounded-lg border border-rose-300 bg-white px-3 py-1 font-medium text-rose-800 hover:bg-rose-100"
        >
          重试
        </button>
      )}
    </div>
  );
}

export function TaskProgressCard({
  label,
  status,
  progress,
  completed,
  total,
  detailLabel,
  error,
}: {
  label?: string;
  status?: string | null;
  progress?: number | null;
  completed?: number | null;
  total?: number | null;
  detailLabel?: string;
  error?: string | null;
}) {
  const pct = Math.min(100, Math.max(0, Math.round((progress ?? 0) * 100)));
  const isFailed = status === 'failed' || status === 'interrupted';
  const isCompleted = status === 'completed';
  const barColor = isFailed
    ? 'bg-rose-500'
    : isCompleted
      ? 'bg-emerald-600'
      : 'bg-[#176b87]';

  return (
    <div
      role="status"
      aria-live="polite"
      className={`rounded-xl border px-4 py-3 text-xs shadow-2xs ${
        isFailed
          ? 'border-rose-200 bg-rose-50/70 text-rose-900'
          : isCompleted
            ? 'border-emerald-200 bg-emerald-50/60 text-emerald-950'
            : 'border-sky-200 bg-sky-50/60 text-slate-800'
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="font-medium tabular-nums">
          {label ? `${label}：` : ''}
          {taskStatusLabel(status)} · {pct}%
          {typeof completed === 'number' && typeof total === 'number'
            ? ` · ${completed}/${total}`
            : ''}
        </span>
        {detailLabel && <span className="text-slate-600">{detailLabel}</span>}
      </div>
      <div
        className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-white/80"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={pct}
        aria-label={label ? `${label}进度` : '任务进度'}
      >
        <div
          className={`h-full transition-all ${barColor}`}
          style={{ width: `${pct}%` }}
        />
      </div>
      {error && <p className="mt-1.5 text-rose-700">{error}</p>}
    </div>
  );
}
