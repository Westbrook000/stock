import { useEffect, useId, useRef, useState } from 'react';
import {
  CURATED_QUALITY_PRESET,
  EMPTY_QUALITY_FILTERS,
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

  const hasCorrectionRatio = Boolean(draft.max_correction_ratio?.trim());

  return (
    <div className="space-y-2.5 text-xs">
      <p className="text-[11px] text-slate-600">
        所有形成周期统一按日历天数计算；「优质精选」不强制要求量比与破底翻形成周期；比例输入框使用 0–1 小数（如 0.35 = 35%）。
      </p>

      <div className="flex flex-wrap items-end gap-3 rounded-md border border-slate-200 bg-white px-2.5 py-2">
        <label className="flex flex-col gap-0.5 text-[11px] text-slate-600">
          通用形成周期 ≥（天，全部形态）
          <input
            type="number"
            min={0}
            step={1}
            placeholder="不限"
            value={draft.min_formation_days ?? ''}
            onChange={(e) => setDebouncedField('min_formation_days', e.target.value)}
            onKeyDown={handleKeyDown}
            onBlur={handleBlur}
            className="w-40 rounded border border-slate-300 px-2 py-1 text-xs"
          />
        </label>
        <label className="flex flex-col gap-0.5 text-[11px] text-slate-600">
          通用突破量比 ≥（倍，全部形态）
          <input
            type="number"
            min={0}
            step={0.1}
            placeholder="1.5"
            value={draft.min_volume_ratio ?? ''}
            onChange={(e) => setDebouncedField('min_volume_ratio', e.target.value)}
            onKeyDown={handleKeyDown}
            onBlur={handleBlur}
            className="w-40 rounded border border-slate-300 px-2 py-1 text-xs"
          />
        </label>
      </div>

      <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
        <div className="space-y-2 rounded-md border border-slate-200 bg-white p-2.5">
          <div className="font-medium text-slate-800">纯颈线大底 / 收敛三角形底部</div>
          <div className="grid grid-cols-2 gap-2">
            <label className="flex flex-col gap-0.5 text-[11px] text-slate-600">
              形成周期 ≥（天）
              <input
                type="number"
                min={0}
                step={1}
                placeholder="365"
                value={draft.min_bottom_formation_days ?? ''}
                onChange={(e) => setDebouncedField('min_bottom_formation_days', e.target.value)}
                onKeyDown={handleKeyDown}
                onBlur={handleBlur}
                className="rounded border border-slate-300 px-2 py-1 text-xs"
              />
            </label>
            <label className="flex flex-col gap-0.5 text-[11px] text-slate-600">
              年化斜率 ≥（如 -0.10=-10%）
              <input
                type="number"
                step={0.01}
                placeholder="-0.10"
                value={draft.min_annualized_slope ?? ''}
                onChange={(e) => setDebouncedField('min_annualized_slope', e.target.value)}
                onKeyDown={handleKeyDown}
                onBlur={handleBlur}
                className="rounded border border-slate-300 px-2 py-1 text-xs"
              />
            </label>
            <label className="flex flex-col gap-0.5 text-[11px] text-slate-600">
              历史位置 ≤（0.35=35%）
              <input
                type="number"
                min={0}
                max={1}
                step={0.01}
                placeholder="0.35"
                value={draft.max_bottom_position_ratio ?? ''}
                onChange={(e) => setDebouncedField('max_bottom_position_ratio', e.target.value)}
                onKeyDown={handleKeyDown}
                onBlur={handleBlur}
                className="rounded border border-slate-300 px-2 py-1 text-xs"
              />
            </label>
            <label className="flex flex-col gap-0.5 text-[11px] text-slate-600">
              独立触点 ≥（次）
              <input
                type="number"
                min={1}
                step={1}
                placeholder="3"
                value={draft.min_bottom_touch_count ?? ''}
                onChange={(e) => setDebouncedField('min_bottom_touch_count', e.target.value)}
                onKeyDown={handleKeyDown}
                onBlur={handleBlur}
                className="rounded border border-slate-300 px-2 py-1 text-xs"
              />
            </label>
            <label className="col-span-2 flex flex-col gap-0.5 text-[11px] text-slate-600">
              前置回撤 ≥（0.40=40%）
              <input
                type="number"
                min={0}
                max={1}
                step={0.01}
                placeholder="0.40"
                value={draft.min_prepattern_drawdown ?? ''}
                onChange={(e) => setDebouncedField('min_prepattern_drawdown', e.target.value)}
                onKeyDown={handleKeyDown}
                onBlur={handleBlur}
                className="rounded border border-slate-300 px-2 py-1 text-xs"
              />
            </label>
          </div>
        </div>

        <div className="space-y-2 rounded-md border border-slate-200 bg-white p-2.5">
          <div className="font-medium text-slate-800">水平破底翻</div>
          <div className="grid grid-cols-2 gap-2">
            <label className="flex flex-col gap-0.5 text-[11px] text-slate-600">
              历史位置 ≤（0.25=25%）
              <input
                type="number"
                min={0}
                max={1}
                step={0.01}
                placeholder="0.25"
                value={draft.max_spring_position_ratio ?? ''}
                onChange={(e) => setDebouncedField('max_spring_position_ratio', e.target.value)}
                onKeyDown={handleKeyDown}
                onBlur={handleBlur}
                className="rounded border border-slate-300 px-2 py-1 text-xs"
              />
            </label>
            <label className="flex flex-col gap-0.5 text-[11px] text-slate-600">
              支撑触点 ≥（次）
              <input
                type="number"
                min={1}
                step={1}
                placeholder="2"
                value={draft.min_spring_touch_count ?? ''}
                onChange={(e) => setDebouncedField('min_spring_touch_count', e.target.value)}
                onKeyDown={handleKeyDown}
                onBlur={handleBlur}
                className="rounded border border-slate-300 px-2 py-1 text-xs"
              />
            </label>
            <label className="col-span-2 flex flex-col gap-0.5 text-[11px] text-slate-600">
              形成周期 ≥（天，可选）
              <input
                type="number"
                min={0}
                step={1}
                placeholder="不限"
                value={draft.min_spring_formation_days ?? ''}
                onChange={(e) => setDebouncedField('min_spring_formation_days', e.target.value)}
                onKeyDown={handleKeyDown}
                onBlur={handleBlur}
                className="rounded border border-slate-300 px-2 py-1 text-xs"
              />
            </label>
          </div>
        </div>

        <div className="space-y-2 rounded-md border border-slate-200 bg-white p-2.5">
          <div className="font-medium text-slate-800">下飘旗形</div>
          <div className="grid grid-cols-2 gap-2">
            {/* Fixed WCAG: sibling label + explicit htmlFor/id instead of nested <label> */}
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

            <label className="flex flex-col gap-0.5 text-[11px] text-slate-600">
              通道宽度比 ≤（0.25=25%）
              <input
                type="number"
                min={0}
                max={1}
                step={0.01}
                placeholder="0.25"
                value={draft.max_channel_width_ratio ?? ''}
                onChange={(e) => setDebouncedField('max_channel_width_ratio', e.target.value)}
                onKeyDown={handleKeyDown}
                onBlur={handleBlur}
                className="rounded border border-slate-300 px-2 py-1 text-xs"
              />
            </label>
            <label className="flex flex-col gap-0.5 text-[11px] text-slate-600">
              旗杆涨幅 ≥（0.15=15%）
              <input
                type="number"
                min={0}
                step={0.01}
                placeholder="0.15"
                value={draft.min_pole_gain_pct ?? ''}
                onChange={(e) => setDebouncedField('min_pole_gain_pct', e.target.value)}
                onKeyDown={handleKeyDown}
                onBlur={handleBlur}
                className="rounded border border-slate-300 px-2 py-1 text-xs"
              />
            </label>
            <label className="flex flex-col gap-0.5 text-[11px] text-slate-600">
              旗杆效率比 ≥（0.60=60%）
              <input
                type="number"
                min={0}
                max={1}
                step={0.01}
                placeholder="0.60"
                value={draft.min_pole_er ?? ''}
                onChange={(e) => setDebouncedField('min_pole_er', e.target.value)}
                onKeyDown={handleKeyDown}
                onBlur={handleBlur}
                className="rounded border border-slate-300 px-2 py-1 text-xs"
              />
            </label>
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

interface ScanQualityFilterBarProps {
  filters: QualityFilterParams;
  sort: string;
  order: string;
  onFiltersChange: (next: QualityFilterParams, opts?: { replace?: boolean }) => void;
  onSortChange: (sort: string, order: string) => void;
  onResetFilters: () => void;
  compact?: boolean;
}

export function ScanQualityFilterBar({
  filters,
  sort,
  order,
  onFiltersChange,
  onSortChange,
  onResetFilters,
  compact = false,
}: ScanQualityFilterBarProps) {
  const hasActiveFilters = hasAnyQualityFilter(filters);
  return (
    <div className="space-y-3 rounded-lg border border-slate-200 bg-slate-50/70 p-3 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <ScanQualityToolbarControls
          filters={filters}
          sort={sort}
          order={order}
          onFiltersChange={onFiltersChange}
          onSortChange={onSortChange}
          onClearQualityFilters={() => {
            onFiltersChange({ ...EMPTY_QUALITY_FILTERS });
            onResetFilters();
          }}
        />
      </div>
      <details open={!compact && hasActiveFilters} className="space-y-2">
        <summary className="cursor-pointer font-medium text-slate-700">
          展开各形态质量阈值{hasActiveFilters ? '（已启用）' : ''}
        </summary>
        <div className="mt-2">
          <ScanQualityThresholdsGrid filters={filters} onFiltersChange={onFiltersChange} />
        </div>
      </details>
    </div>
  );
}
