import type { DetailAlert, DetailAlertSeverity } from '../lib/detailAlerts';

const SEVERITY_ORDER: DetailAlertSeverity[] = ['red', 'amber', 'blue'];

const SEVERITY_STYLES: Record<
  DetailAlertSeverity,
  { container: string; icon: string; iconText: string; label: string }
> = {
  red: {
    container: 'border-rose-300 bg-rose-50 text-rose-900',
    icon: 'bg-rose-600 text-white',
    iconText: '!',
    label: '阻断',
  },
  amber: {
    container: 'border-amber-300 bg-amber-50 text-amber-900',
    icon: 'bg-amber-500 text-white',
    iconText: '!',
    label: '提示',
  },
  blue: {
    container: 'border-sky-300 bg-sky-50 text-sky-900',
    icon: 'bg-sky-600 text-white',
    iconText: 'i',
    label: '进度',
  },
};

export function DetailAlertBanner({ alerts }: { alerts: DetailAlert[] }) {
  if (!alerts.length) return null;
  return (
    <section aria-label="详情提示" className="space-y-2">
      {SEVERITY_ORDER.map((severity) => {
        const items = alerts.filter((item) => item.severity === severity);
        if (!items.length) return null;
        const styles = SEVERITY_STYLES[severity];
        return (
          <div
            key={severity}
            role={severity === 'red' ? 'alert' : 'status'}
            data-alert-severity={severity}
            className={`flex items-start gap-2.5 rounded-xl border px-4 py-3 text-sm shadow-2xs ${styles.container}`}
          >
            <span
              aria-hidden="true"
              className={`mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-xs font-bold ${styles.icon}`}
            >
              {styles.iconText}
            </span>
            <div className="min-w-0 flex-1">
              <div className="sr-only">{styles.label}</div>
              <ul className="space-y-1 font-medium">
                {items.map((item) => (
                  <li key={item.message}>{item.message}</li>
                ))}
              </ul>
            </div>
          </div>
        );
      })}
    </section>
  );
}
