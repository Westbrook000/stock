import { watchLabelClass, type WatchLabelLike } from '../lib/patternEvidence';

export function WatchLabelPills({ labels }: { labels: WatchLabelLike[] }) {
  if (labels.length === 0) return null;
  return (
    <div className="flex flex-wrap gap-1">
      {labels.map((label, index) => (
        <span
          key={`${label.label_kind ?? 'watch-label'}-${index}`}
          data-label-kind={label.label_kind ?? ''}
          className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium ${watchLabelClass(label.label_kind)}`}
        >
          {label.label || label.label_kind}
        </span>
      ))}
    </div>
  );
}
