import {
  CURATED_QUALITY_PRESET,
  QUALITY_SORT_OPTIONS,
  hasAnyQualityFilter,
  type QualityFilterParams,
} from '../lib/scanResults';

interface ScanQualityFilterBarProps {
  filters: QualityFilterParams;
  sort: string;
  order: string;
  onFiltersChange: (next: QualityFilterParams) => void;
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

  const setField = (key: keyof QualityFilterParams, value: string) => {
    const next: QualityFilterParams = { ...filters, [key]: value };
    if (key === 'max_correction_ratio' && !value.trim()) {
      delete next.max_correction_ratio_exclusive;
    }
    onFiltersChange(next);
  };

  return (
    <div className="space-y-3 rounded-lg border border-slate-200 bg-slate-50/70 p-3 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => onFiltersChange({ ...CURATED_QUALITY_PRESET })}
            className="rounded-md border border-[#176b87] bg-[#176b87]/10 px-2.5 py-1 font-medium text-[#125268] hover:bg-[#176b87]/20"
          >
            优质精选
          </button>
          {hasActiveFilters && (
            <button
              type="button"
              onClick={onResetFilters}
              className="rounded-md border border-slate-300 bg-white px-2.5 py-1 font-medium text-slate-600 hover:bg-slate-50"
            >
              清空质量筛选
            </button>
          )}
          <span className="text-[11px] text-slate-500">
            所有形成周期统一按日历天数计算；「优质精选」不强制要求量比与破底翻形成周期
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <label className="flex items-center gap-1.5 text-slate-600">
            排序
            <select
              aria-label="结果排序"
              value={sort}
              onChange={(e) => {
                const nextSort = e.target.value;
                const option = QUALITY_SORT_OPTIONS.find((item) => item.value === nextSort);
                onSortChange(nextSort, option?.defaultOrder ?? order);
              }}
              className="rounded border border-slate-300 bg-white px-2 py-1 text-xs"
            >
              {QUALITY_SORT_OPTIONS.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </label>
          <label className="flex items-center gap-1.5 text-slate-600">
            顺序
            <select
              aria-label="排序顺序"
              value={order}
              onChange={(e) => onSortChange(sort, e.target.value)}
              className="rounded border border-slate-300 bg-white px-2 py-1 text-xs"
            >
              <option value="asc">升序</option>
              <option value="desc">降序</option>
            </select>
          </label>
        </div>
      </div>

      <details open={!compact && hasActiveFilters} className="space-y-2">
        <summary className="cursor-pointer font-medium text-slate-700">
          展开各形态质量阈值{hasActiveFilters ? '（已启用）' : ''}
        </summary>
        <div className="mt-2 flex flex-wrap items-end gap-3 rounded-md border border-slate-200 bg-white px-2.5 py-2">
          <label className="flex flex-col gap-0.5 text-[11px] text-slate-600">
            通用形成周期 ≥（天，全部形态）
            <input
              type="number"
              min={0}
              step={1}
              placeholder="不限"
              value={filters.min_formation_days ?? ''}
              onChange={(e) => setField('min_formation_days', e.target.value)}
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
              value={filters.min_volume_ratio ?? ''}
              onChange={(e) => setField('min_volume_ratio', e.target.value)}
              className="w-40 rounded border border-slate-300 px-2 py-1 text-xs"
            />
          </label>
        </div>
        <div className="mt-2 grid grid-cols-1 gap-3 md:grid-cols-3">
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
                  value={filters.min_bottom_formation_days ?? ''}
                  onChange={(e) => setField('min_bottom_formation_days', e.target.value)}
                  className="rounded border border-slate-300 px-2 py-1 text-xs"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[11px] text-slate-600">
                年化斜率 ≥（小数）
                <input
                  type="number"
                  step={0.01}
                  placeholder="-0.10"
                  value={filters.min_annualized_slope ?? ''}
                  onChange={(e) => setField('min_annualized_slope', e.target.value)}
                  className="rounded border border-slate-300 px-2 py-1 text-xs"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[11px] text-slate-600">
                历史位置 ≤（0-1）
                <input
                  type="number"
                  min={0}
                  max={1}
                  step={0.01}
                  placeholder="0.35"
                  value={filters.max_bottom_position_ratio ?? ''}
                  onChange={(e) => setField('max_bottom_position_ratio', e.target.value)}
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
                  value={filters.min_bottom_touch_count ?? ''}
                  onChange={(e) => setField('min_bottom_touch_count', e.target.value)}
                  className="rounded border border-slate-300 px-2 py-1 text-xs"
                />
              </label>
              <label className="col-span-2 flex flex-col gap-0.5 text-[11px] text-slate-600">
                前置回撤 ≥（0-1）
                <input
                  type="number"
                  min={0}
                  max={1}
                  step={0.01}
                  placeholder="0.40"
                  value={filters.min_prepattern_drawdown ?? ''}
                  onChange={(e) => setField('min_prepattern_drawdown', e.target.value)}
                  className="rounded border border-slate-300 px-2 py-1 text-xs"
                />
              </label>
            </div>
          </div>

          <div className="space-y-2 rounded-md border border-slate-200 bg-white p-2.5">
            <div className="font-medium text-slate-800">水平破底翻</div>
            <div className="grid grid-cols-2 gap-2">
              <label className="flex flex-col gap-0.5 text-[11px] text-slate-600">
                历史位置 ≤（0-1）
                <input
                  type="number"
                  min={0}
                  max={1}
                  step={0.01}
                  placeholder="0.25"
                  value={filters.max_spring_position_ratio ?? ''}
                  onChange={(e) => setField('max_spring_position_ratio', e.target.value)}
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
                  value={filters.min_spring_touch_count ?? ''}
                  onChange={(e) => setField('min_spring_touch_count', e.target.value)}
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
                  value={filters.min_spring_formation_days ?? ''}
                  onChange={(e) => setField('min_spring_formation_days', e.target.value)}
                  className="rounded border border-slate-300 px-2 py-1 text-xs"
                />
              </label>
            </div>
          </div>

          <div className="space-y-2 rounded-md border border-slate-200 bg-white p-2.5">
            <div className="font-medium text-slate-800">下飘旗形</div>
            <div className="grid grid-cols-2 gap-2">
              <label className="col-span-2 flex flex-col gap-0.5 text-[11px] text-slate-600">
                旗面回撤{filters.max_correction_ratio_exclusive === 'true' ? ' <' : ' ≤'}（0-1）
                <div className="flex items-center gap-2">
                  <input
                    type="number"
                    min={0}
                    max={1}
                    step={0.01}
                    placeholder="0.25"
                    value={filters.max_correction_ratio ?? ''}
                    onChange={(e) => {
                      const next: QualityFilterParams = {
                        ...filters,
                        max_correction_ratio: e.target.value,
                      };
                      if (!e.target.value.trim()) {
                        delete next.max_correction_ratio_exclusive;
                      }
                      onFiltersChange(next);
                    }}
                    className="w-full rounded border border-slate-300 px-2 py-1 text-xs"
                  />
                  <label className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap text-[11px] text-slate-600">
                    <input
                      type="checkbox"
                      checked={filters.max_correction_ratio_exclusive === 'true'}
                      onChange={(e) =>
                        setField('max_correction_ratio_exclusive', e.target.checked ? 'true' : '')
                      }
                    />
                    严格小于
                  </label>
                </div>
              </label>
              <label className="flex flex-col gap-0.5 text-[11px] text-slate-600">
                通道宽度比 ≤（0-1）
                <input
                  type="number"
                  min={0}
                  max={1}
                  step={0.01}
                  placeholder="0.25"
                  value={filters.max_channel_width_ratio ?? ''}
                  onChange={(e) => setField('max_channel_width_ratio', e.target.value)}
                  className="rounded border border-slate-300 px-2 py-1 text-xs"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[11px] text-slate-600">
                旗杆涨幅 ≥（0-1）
                <input
                  type="number"
                  min={0}
                  step={0.01}
                  placeholder="0.15"
                  value={filters.min_pole_gain_pct ?? ''}
                  onChange={(e) => setField('min_pole_gain_pct', e.target.value)}
                  className="rounded border border-slate-300 px-2 py-1 text-xs"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[11px] text-slate-600">
                旗杆效率比 ≥（0-1）
                <input
                  type="number"
                  min={0}
                  max={1}
                  step={0.01}
                  placeholder="0.60"
                  value={filters.min_pole_er ?? ''}
                  onChange={(e) => setField('min_pole_er', e.target.value)}
                  className="rounded border border-slate-300 px-2 py-1 text-xs"
                />
              </label>
              <label className="col-span-2 inline-flex items-center gap-1.5 pt-1 text-[11px] text-slate-700">
                <input
                  type="checkbox"
                  checked={filters.prior_high_cleared === 'true'}
                  onChange={(e) =>
                    setField('prior_high_cleared', e.target.checked ? 'true' : '')
                  }
                />
                仅看已突破前高
              </label>
            </div>
          </div>
        </div>
      </details>
    </div>
  );
}
