export interface FilterChipItem {
  id: string;
  label: string;
  onRemove: () => void;
}

export function ActiveFilterChips({
  chips,
  onResetAll,
}: {
  chips: FilterChipItem[];
  onResetAll: () => void;
}) {
  if (chips.length === 0) return null;
  return (
    <div className="flex flex-wrap items-center gap-2 rounded-lg bg-slate-50 px-3 py-2 text-xs">
      <span className="font-medium text-slate-600">已生效筛选：</span>
      {chips.map((chip) => (
        <button
          key={chip.id}
          type="button"
          onClick={chip.onRemove}
          className="inline-flex items-center gap-1 rounded-full border border-[#176b87]/35 bg-white px-2.5 py-0.5 font-medium text-[#176b87] hover:bg-[#176b87]/10"
        >
          {chip.label} <span aria-hidden="true">×</span>
        </button>
      ))}
      <button
        type="button"
        onClick={onResetAll}
        className="ml-auto font-medium text-slate-700 underline hover:text-slate-900"
      >
        重置筛选
      </button>
    </div>
  );
}
