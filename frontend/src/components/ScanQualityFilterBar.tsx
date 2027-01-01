import { useEffect, useId, useRef, useState } from 'react';
import {
  CURATED_QUALITY_PRESET,
  QUALITY_SORT_OPTIONS,
  hasAnyQualityFilter,
  isCuratedQualityPreset,
  type QualityFilterParams,
} from '../lib/scanResults';

interface ScanQualityToolbarProps {
  filters: QualityFilterParams;
  sort: string;
  order: string;
  onFiltersChange: (next: QualityFilterParams, opts?: { replace?: boolean }) => void;
  onSortChange: (sort: string, order: string) => void;
  onClearQualityFilters: () => void;
}

export function ScanQualityToolbarControls({
  filters,
  sort,
  order,
  onFiltersChange,
  onSortChange,
  onClearQualityFilters,
}: ScanQualityToolbarProps) {
  const isPresetActive = isCuratedQualityPreset(filters);
  const hasActiveFilters = hasAnyQualityFilter(filters);

  return (
    <div className="flex flex-wrap items-center gap-2 text-xs">
      <button
        type="button"
        aria-pressed={isPresetActive}
        onClick={() => {
          if (isPresetActive) onClearQualityFilters();
          else onFiltersChange({ ...CURATED_QUALITY_PRESET });
        }}
        className={`rounded-lg border px-2.5 py-1.5 font-medium transition-colors ${
          isPresetActive
            ? 'border-[#176b87] bg-[#176b87] text-white'
            : 'border-[#176b87] bg-[#176b87]/10 text-[#125268] hover:bg-[#176b87]/20'
        }`}
      >
        优质精选
      </button>

      {hasActiveFilters && (
        <button
          type="button"
          onClick={onClearQualityFilters}
          className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-medium text-slate-700 hover:bg-slate-50"
        >
          清空质量筛选
        </button>
      )}

      <label className="flex items-center gap-1.5 text-slate-700">
        排序
        <select
          aria-label="结果排序"
          value={sort}
          onChange={(e) => {
            const nextSort = e.target.value;
            const option = QUALITY_SORT_OPTIONS.find((item) => item.value === nextSort);
            onSortChange(nextSort, option?.defaultOrder ?? order);
          }}
          className="rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900"
        >
          {QUALITY_SORT_OPTIONS.map((option) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
      </label>

      <label className="flex items-center gap-1.5 text-slate-700">
        顺序
        <select
          aria-label="排序顺序"
          value={order}
          onChange={(e) => onSortChange(sort, e.target.value)}
          className="rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900"
        >
          <option value="asc">升序</option>
          <option value="desc">降序</option>
        </select>
      </label>
    </div>
  );
}

function NumericFilterField({
  label,
  value,
  placeholder,
  min,
  max,
  step,
  className = '',
  inputClassName = '',
  onChange,
  onKeyDown,
  onBlur,
}: {
  label: string;
  value: string;
  placeholder: string;
  min?: number;
  max?: number;
  step: number;
  className?: string;
  inputClassName?: string;
  onChange: (value: string) => void;
  onKeyDown: (e: React.KeyboardEvent<HTMLInputElement>) => void;
  onBlur: () => void;
}) {
  return (
    <label className={`flex flex-col gap-0.5 text-[11px] text-slate-600 ${className}`}>
      {label}
      <input
        type="number"
        min={min}
        max={max}
        step={step}
        placeholder={placeholder}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={onKeyDown}
        onBlur={onBlur}
        className={`rounded border border-slate-300 px-2 py-1 text-xs ${inputClassName}`}
      />
    </label>
  );
}

interface ScanQualityThresholdsGridProps {
  filters: QualityFilterParams;
  onFiltersChange: (next: QualityFilterParams, opts?: { replace?: boolean }) => void;
}

export function ScanQualityThresholdsGrid({
  filters,
  onFiltersChange,
}: ScanQualityThresholdsGridProps) {
  const corrInputId = useId();
  const corrExclId = useId();
  const [draft, setDraft] = useState<QualityFilterParams>(filters);
  const timerRef = useRef<number | null>(null);
  const onChangeRef = useRef(onFiltersChange);
  onChangeRef.current = onFiltersChange;

  const filtersKey = JSON.stringify(filters);
  useEffect(() => {
    // Cancel any pending debounce timer so external preset/clear/chip updates are never clobbered.
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    setDraft(filters);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [filtersKey]);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    };
  }, []);

  const commitNow = (next: QualityFilterParams) => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    onChangeRef.current(next, { replace: true });
  };

  const setDebouncedField = (key: keyof QualityFilterParams, value: string) => {
    const next: QualityFilterParams = { ...draft, [key]: value };
    if (key === 'max_correction_ratio' && !value.trim()) {
      delete next.max_correction_ratio_exclusive;
    }
    setDraft(next);
    if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    timerRef.current = window.setTimeout(() => {
      timerRef.current = null;
      onChangeRef.current(next, { replace: true });
    }, 300);
  };

  const setImmediateField = (key: keyof QualityFilterParams, value: string) => {
    const next: QualityFilterParams = { ...draft, [key]: value };
    setDraft(next);
    commitNow(next);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      commitNow(draft);
    }
  };

  const handleBlur = () => {
    if (JSON.stringify(draft) !== filtersKey) {
      commitNow(draft);
    }
  };

  const fieldHandlers = { onKeyDown: handleKeyDown, onBlur: handleBlur };
  const hasCorrectionRatio = Boolean(draft.max_correction_ratio?.trim());

  return (
    <div className="space-y-2.5 text-xs">
      <p className="text-[11px] text-slate-600">
        所有形成周期统一按日历天数计算；「优质精选」不强制要求量比与破底翻形成周期；比例输入框使用 0–1 小数（如 0.35 = 35%）。
      </p>

      <div className="flex flex-wrap items-end gap-3 rounded-md border border-slate-200 bg-white px-2.5 py-2">
        <NumericFilterField
          label="通用形成周期 ≥（天，全部形态）"
          value={draft.min_formation_days ?? ''}
          placeholder="不限"
          min={0}
          step={1}
          inputClassName="w-40"
          onChange={(v) => setDebouncedField('min_formation_days', v)}
          {...fieldHandlers}
        />
        <NumericFilterField
          label="通用突破量比 ≥（倍，全部形态）"
          value={draft.min_volume_ratio ?? ''}
          placeholder="1.5"
          min={0}
          step={0.1}
          inputClassName="w-40"
          onChange={(v) => setDebouncedField('min_volume_ratio', v)}
          {...fieldHandlers}
        />
      </div>

      <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
        <div className="space-y-2 rounded-md border border-slate-200 bg-white p-2.5">
          <div className="font-medium text-slate-800">纯颈线大底 / 收敛三角形底部</div>
          <div className="grid grid-cols-2 gap-2">
            <NumericFilterField
              label="形成周期 ≥（天）"
              value={draft.min_bottom_formation_days ?? ''}
              placeholder="365"
              min={0}
              step={1}
              onChange={(v) => setDebouncedField('min_bottom_formation_days', v)}
              {...fieldHandlers}
            />
            <NumericFilterField
              label="年化斜率 ≥（如 -0.10=-10%）"
              value={draft.min_annualized_slope ?? ''}
              placeholder="-0.10"
              step={0.01}
              onChange={(v) => setDebouncedField('min_annualized_slope', v)}
              {...fieldHandlers}
            />
            <NumericFilterField
              label="历史位置 ≤（0.35=35%）"
              value={draft.max_bottom_position_ratio ?? ''}
              placeholder="0.35"
              min={0}
              max={1}
              step={0.01}
              onChange={(v) => setDebouncedField('max_bottom_position_ratio', v)}
              {...fieldHandlers}
            />
            <NumericFilterField
              label="独立触点 ≥（次）"
              value={draft.min_bottom_touch_count ?? ''}
              placeholder="3"
              min={1}
              step={1}
              onChange={(v) => setDebouncedField('min_bottom_touch_count', v)}
              {...fieldHandlers}
            />
            <NumericFilterField
              label="最大触点间隔比 ≤（0.72）"
              value={draft.max_touch_gap_ratio ?? ''}
              placeholder="0.72"
              min={0}
              max={1}
              step={0.01}
              onChange={(v) => setDebouncedField('max_touch_gap_ratio', v)}
              {...fieldHandlers}
            />
            <NumericFilterField
              label="前置回撤 ≥（0.40=40%）"
              value={draft.min_prepattern_drawdown ?? ''}
              placeholder="0.40"
              min={0}
              max={1}
              step={0.01}
              onChange={(v) => setDebouncedField('min_prepattern_drawdown', v)}
              {...fieldHandlers}
            />
          </div>
        </div>

        <div className="space-y-2 rounded-md border border-slate-200 bg-white p-2.5">
          <div className="font-medium text-slate-800">水平破底翻</div>
          <div className="grid grid-cols-2 gap-2">
            <NumericFilterField
              label="历史位置 ≤（0.25=25%）"
              value={draft.max_spring_position_ratio ?? ''}
              placeholder="0.25"
              min={0}
              max={1}
              step={0.01}
              onChange={(v) => setDebouncedField('max_spring_position_ratio', v)}
              {...fieldHandlers}
            />
            <NumericFilterField
              label="支撑触点 ≥（次）"
              value={draft.min_spring_touch_count ?? ''}
              placeholder="2"
              min={1}
              step={1}
              onChange={(v) => setDebouncedField('min_spring_touch_count', v)}
              {...fieldHandlers}
            />
            <NumericFilterField
              label="形成周期 ≥（天，可选）"
              value={draft.min_spring_formation_days ?? ''}
              placeholder="不限"
              min={0}
              step={1}
              className="col-span-2"
              onChange={(v) => setDebouncedField('min_spring_formation_days', v)}
              {...fieldHandlers}
            />
          </div>
        </div>

        <div className="space-y-2 rounded-md border border-slate-200 bg-white p-2.5">
          <div className="font-medium text-slate-800">下飘旗形</div>
          <div className="grid grid-cols-2 gap-2">
            <div className="col-span-2 flex flex-col gap-0.5 text-[11px] text-slate-600">
              <label htmlFor={corrInputId}>
                旗面回撤{draft.max_correction_ratio_exclusive === 'true' ? ' <' : ' ≤'}（0.25=25%）
              </label>
              <div className="flex items-center gap-2">
                <input
                  id={corrInputId}
                  type="number"
                  min={0}
                  max={1}
                  step={0.01}
                  placeholder="0.25"
                  value={draft.max_correction_ratio ?? ''}
                  onChange={(e) => setDebouncedField('max_correction_ratio', e.target.value)}
                  onKeyDown={handleKeyDown}
                  onBlur={handleBlur}
                  className="w-full rounded border border-slate-300 px-2 py-1 text-xs"
                />
                <div className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap text-[11px] text-slate-600">
                  <input
                    id={corrExclId}
                    type="checkbox"
                    disabled={!hasCorrectionRatio}
                    checked={draft.max_correction_ratio_exclusive === 'true'}
                    onChange={(e) =>
                      setImmediateField(
                        'max_correction_ratio_exclusive',
                        e.target.checked ? 'true' : '',
                      )
                    }
                  />
                  <label htmlFor={corrExclId}>严格小于</label>
                </div>
              </div>
            </div>

            <NumericFilterField
              label="通道宽度比 ≤（0.25=25%）"
              value={draft.max_channel_width_ratio ?? ''}
              placeholder="0.25"
              min={0}
              max={1}
              step={0.01}
              onChange={(v) => setDebouncedField('max_channel_width_ratio', v)}
              {...fieldHandlers}
            />
            <NumericFilterField
              label="旗杆涨幅 ≥（0.15=15%）"
              value={draft.min_pole_gain_pct ?? ''}
              placeholder="0.15"
              min={0}
              step={0.01}
              onChange={(v) => setDebouncedField('min_pole_gain_pct', v)}
              {...fieldHandlers}
            />
            <NumericFilterField
              label="旗杆效率比 ≥（0.60=60%）"
              value={draft.min_pole_er ?? ''}
              placeholder="0.60"
              min={0}
              max={1}
              step={0.01}
              onChange={(v) => setDebouncedField('min_pole_er', v)}
              {...fieldHandlers}
            />
            <label className="col-span-2 inline-flex items-center gap-1.5 pt-1 text-[11px] text-slate-700">
              <input
                type="checkbox"
                checked={draft.prior_high_cleared === 'true'}
                onChange={(e) =>
                  setImmediateField('prior_high_cleared', e.target.checked ? 'true' : '')
                }
              />
              仅看已突破前高
            </label>
          </div>
        </div>
      </div>
    </div>
  );
}
