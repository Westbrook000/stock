import { actionLabel } from '../lib/patternCatalog';

const ACTION_CLASSES: Record<string, string> = {
  CONSIDER_BUY: 'bg-emerald-50 text-emerald-800 border-emerald-200',
  WATCH: 'bg-amber-50 text-amber-800 border-amber-200',
  SELL_IF_HELD: 'bg-rose-50 text-rose-800 border-rose-200',
  HOLD: 'bg-sky-50 text-sky-800 border-sky-200',
  WAIT: 'bg-slate-100 text-slate-700 border-slate-200',
  INSUFFICIENT_DATA: 'bg-zinc-100 text-zinc-500 border-zinc-200',
};

export function ActionPill({ action }: { action?: string | null }) {
  const key = action || 'WAIT';
  const style = ACTION_CLASSES[key] ?? ACTION_CLASSES.WAIT;
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium ${style}`}
    >
      {actionLabel(action)}
    </span>
  );
}
