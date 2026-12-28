import { useEffect, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Link } from 'react-router-dom';
import {
  enrollAlertPoolBatch,
  enrollAlertPoolSymbol,
  fetchAlertPool,
  fetchNecklineRecommendations,
  removeAlertPoolSymbol,
  updateAlertPoolConfig,
  type AlertPoolConfig,
  type NecklineSnapshotItem,
} from '../api/caisenApi';

function fmtPrice(value?: number | null): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  return value < 10 ? value.toFixed(3) : value.toFixed(2);
}

export interface NecklineAlertPanelProps {
  runId?: string;
  onClose?: () => void;
}

export function NecklineAlertPanel({ runId, onClose }: NecklineAlertPanelProps) {
  const queryClient = useQueryClient();
  const [feedback, setFeedback] = useState<string | null>(null);
  const [draftConfig, setDraftConfig] = useState<AlertPoolConfig | null>(null);

  const recQuery = useQuery({
    queryKey: ['neckline-recommendations', runId ?? 'latest'],
    queryFn: () => fetchNecklineRecommendations(runId),
  });

  const poolQuery = useQuery({
    queryKey: ['alert-pool', 'active'],
    queryFn: () => fetchAlertPool('active'),
  });

  useEffect(() => {
    if (recQuery.data?.config && !draftConfig) {
      setDraftConfig({ ...recQuery.data.config });
    }
  }, [recQuery.data?.config, draftConfig]);

  const invalidateAll = () => {
    void queryClient.invalidateQueries({ queryKey: ['neckline-recommendations'] });
    void queryClient.invalidateQueries({ queryKey: ['alert-pool'] });
  };

  const enrollMutation = useMutation({
    mutationFn: (code: string) =>
      enrollAlertPoolSymbol({
        code,
        run_id: recQuery.data?.run_id ?? runId,
        enrolled_via: 'web',
      }),
    onSuccess: (entry) => {
      if (entry.sync_status === 'conflict') {
        setFeedback(`${entry.code} 与 stock-monitor 现有手动条目冲突，未覆盖。`);
      } else {
        setFeedback(`已纳入 ${entry.code} 到提醒池。`);
      }
      invalidateAll();
    },
    onError: (err: Error) => setFeedback(`纳入失败：${err.message}`),
  });

  const batchMutation = useMutation({
    mutationFn: () =>
      enrollAlertPoolBatch({
        run_id: recQuery.data?.run_id ?? runId,
        enrolled_via: 'web',
      }),
    onSuccess: (res) => {
      setFeedback(`已批量纳入 ${res.enrolled.length} 只` + (res.conflicts.length ? `，冲突跳过 ${res.conflicts.length} 只。` : '。'));
      invalidateAll();
    },
    onError: (err: Error) => setFeedback(`批量纳入失败：${err.message}`),
  });

  const removeMutation = useMutation({
    mutationFn: (code: string) => removeAlertPoolSymbol(code, 'web'),
    onSuccess: () => {
      setFeedback('已从提醒池移出。');
      invalidateAll();
    },
    onError: (err: Error) => setFeedback(`移出失败：${err.message}`),
  });

  const configMutation = useMutation({
    mutationFn: (updates: Partial<AlertPoolConfig>) => updateAlertPoolConfig(updates),
    onSuccess: (saved) => {
      setDraftConfig({ ...saved });
      setFeedback('已保存筛选与缓冲配置。');
      invalidateAll();
    },
    onError: (err: Error) => setFeedback(`保存配置失败：${err.message}`),
  });

  const confirmed = recQuery.data?.confirmed_pullback ?? [];
  const watch = recQuery.data?.pre_breakout_watch ?? [];
  const totalRecs = confirmed.length + watch.length;
  const activePool = poolQuery.data?.items ?? [];
  const activeCodes = new Set(activePool.map((e) => e.code));
  const latestDate = recQuery.data?.latest_date ?? '—';

  const renderItem = (item: NecklineSnapshotItem) => {
    const enrolled = activeCodes.has(item.code);
    const isConfirmed = item.mode === 'confirmed_pullback';
    return (
      <div
        key={item.code}
        className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs"
      >
        <div className="space-y-0.5">
          <div className="flex flex-wrap items-center gap-2">
            <Link
              to={`/detail?code=${encodeURIComponent(item.code)}&kind=${encodeURIComponent(item.kind)}`}
              className="font-semibold text-[#176b87] hover:underline"
            >
              {item.name}（{item.code}）
            </Link>
            <span className="text-slate-500">参考（截至 {item.latest_date ?? latestDate} 收盘）</span>
          </div>
          {isConfirmed ? (
            <div className="text-slate-700 tabular-nums">
              回踩下限：{fmtPrice(item.pullback_upper_edge)} | 入场参考：{fmtPrice(item.entry_price)} | 止损(-8%)：{fmtPrice(item.stop_price)} | 结构退出：{fmtPrice(item.structure_exit_price)} | 首目标：{fmtPrice(item.measured_target_price)}
            </div>
          ) : (
            <div className="text-slate-700 tabular-nums">
              盘中触价 · 非收盘确认 | 触发上限参考：{fmtPrice(item.trigger_upper_price)} | 距边界：{fmtPrice(item.distance_atr)} ATR
            </div>
          )}
        </div>
        <div className="flex items-center gap-1.5">
          {enrolled ? (
            <button
              type="button"
              onClick={() => removeMutation.mutate(item.code)}
              className="rounded-md border border-slate-300 bg-white px-2.5 py-1 font-medium text-slate-700 hover:bg-slate-50"
            >
              移出
            </button>
          ) : (
            <button
              type="button"
              onClick={() => enrollMutation.mutate(item.code)}
              className="rounded-md bg-[#122e2d] px-2.5 py-1 font-medium text-white hover:bg-[#1a4341]"
            >
              纳入提醒池
            </button>
          )}
        </div>
      </div>
    );
  };

  return (
    <section
      aria-label="日线纯颈线大底提醒池"
      className="space-y-4 rounded-xl border border-slate-200 bg-slate-50 p-4 text-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-bold text-slate-900">日线纯颈线大底精选 & 提醒池</h2>
          <p className="text-slate-600">
            同步至 ScheduleTask `stock-monitor`，点击标的链接可查看 ECharts 形态图。
            {recQuery.data && !recQuery.data.has_frozen_snapshots && (
              <span className="ml-1 text-amber-700">（当前批次无冻结快照）</span>
            )}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={totalRecs === 0 || batchMutation.isPending}
            onClick={() => batchMutation.mutate()}
            className="rounded-lg bg-[#176b87] px-3 py-1.5 font-medium text-white hover:bg-[#145a71] disabled:opacity-50"
          >
            一键批量纳入今日推荐（{totalRecs} 只）
          </button>
          {onClose && (
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-slate-700 hover:bg-slate-100"
            >
              收起
            </button>
          )}
        </div>
      </div>

      {feedback && (
        <div className="rounded-md border border-sky-200 bg-sky-50 px-3 py-1.5 text-sky-900">
          {feedback}
        </div>
      )}

      <div className="space-y-2">
        <h3 className="font-semibold text-slate-900">已确认跟踪回调（{confirmed.length} 只）</h3>
        {confirmed.length === 0 ? (
          <p className="text-slate-500">当前无符合条件的已确认候选。</p>
        ) : (
          <div className="space-y-1.5">{confirmed.map(renderItem)}</div>
        )}
      </div>

      <div className="space-y-2">
        <h3 className="font-semibold text-slate-900">待突破观察（{watch.length} 只 · 盘中触价 · 非收盘确认）</h3>
        {watch.length === 0 ? (
          <p className="text-slate-500">当前无符合条件的待突破候选。</p>
        ) : (
          <div className="space-y-1.5">{watch.map(renderItem)}</div>
        )}
      </div>

      <div className="space-y-2">
        <h3 className="font-semibold text-slate-900">当前托管提醒池（{activePool.length} 只）</h3>
        {activePool.length === 0 ? (
          <p className="text-slate-500">暂无 Caisen 托管标的。</p>
        ) : (
          <div className="space-y-1.5">
            {activePool.map((entry) => (
              <div
                key={entry.code}
                className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2"
              >
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-semibold text-slate-900">
                    {entry.name}（{entry.code}）
                  </span>
                  <span
                    className={`rounded px-1.5 py-0.5 text-[11px] font-medium ${
                      entry.sync_status === 'conflict'
                        ? 'bg-amber-100 text-amber-800'
                        : 'bg-emerald-100 text-emerald-800'
                    }`}
                  >
                    {entry.sync_status === 'conflict' ? '冲突未覆盖' : entry.sync_status}
                  </span>
                  {entry.conflict_detail && (
                    <span className="text-amber-700">{entry.conflict_detail}</span>
                  )}
                </div>
                <button
                  type="button"
                  onClick={() => removeMutation.mutate(entry.code)}
                  className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-slate-700 hover:bg-slate-50"
                >
                  移出
                </button>
              </div>
            ))}
          </div>
        )}
      </div>

      {draftConfig && (
        <div className="space-y-2 rounded-lg border border-slate-200 bg-white p-3">
          <div className="flex items-center justify-between">
            <h3 className="font-semibold text-slate-900">阈值与缓冲配置</h3>
            <button
              type="button"
              onClick={() => configMutation.mutate(draftConfig)}
              className="rounded-md bg-[#122e2d] px-2.5 py-1 font-medium text-white hover:bg-[#1a4341]"
            >
              保存配置
            </button>
          </div>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <label className="space-y-0.5">
              <span className="text-slate-600">触发缓冲 buffer_pct</span>
              <input
                type="number"
                step="0.001"
                value={draftConfig.buffer_pct}
                onChange={(e) => setDraftConfig({ ...draftConfig, buffer_pct: Number(e.target.value) })}
                className="w-full rounded border border-slate-300 px-2 py-1"
              />
            </label>
            <label className="space-y-0.5">
              <span className="text-slate-600">自动移出交易日 N</span>
              <input
                type="number"
                step="1"
                value={draftConfig.expire_trading_days}
                onChange={(e) =>
                  setDraftConfig({ ...draftConfig, expire_trading_days: Number(e.target.value) })
                }
                className="w-full rounded border border-slate-300 px-2 py-1"
              />
            </label>
            <label className="space-y-0.5">
              <span className="text-slate-600">最少形成天数</span>
              <input
                type="number"
                step="1"
                value={draftConfig.min_bottom_formation_days}
                onChange={(e) =>
                  setDraftConfig({ ...draftConfig, min_bottom_formation_days: Number(e.target.value) })
                }
                className="w-full rounded border border-slate-300 px-2 py-1"
              />
            </label>
            <label className="space-y-0.5">
              <span className="text-slate-600">最小年化斜率</span>
              <input
                type="number"
                step="0.01"
                value={draftConfig.min_annualized_slope}
                onChange={(e) =>
                  setDraftConfig({ ...draftConfig, min_annualized_slope: Number(e.target.value) })
                }
                className="w-full rounded border border-slate-300 px-2 py-1"
              />
            </label>
            <label className="space-y-0.5">
              <span className="text-slate-600">最大历史位阶</span>
              <input
                type="number"
                step="0.05"
                value={draftConfig.max_bottom_position_ratio}
                onChange={(e) =>
                  setDraftConfig({ ...draftConfig, max_bottom_position_ratio: Number(e.target.value) })
                }
                className="w-full rounded border border-slate-300 px-2 py-1"
              />
            </label>
            <label className="space-y-0.5">
              <span className="text-slate-600">最少独立触点</span>
              <input
                type="number"
                step="1"
                value={draftConfig.min_bottom_touch_count}
                onChange={(e) =>
                  setDraftConfig({ ...draftConfig, min_bottom_touch_count: Number(e.target.value) })
                }
                className="w-full rounded border border-slate-300 px-2 py-1"
              />
            </label>
            <label className="space-y-0.5">
              <span className="text-slate-600">待突破最大 ATR</span>
              <input
                type="number"
                step="0.1"
                value={draftConfig.watch_max_distance_atr}
                onChange={(e) =>
                  setDraftConfig({ ...draftConfig, watch_max_distance_atr: Number(e.target.value) })
                }
                className="w-full rounded border border-slate-300 px-2 py-1"
              />
            </label>
          </div>
          <div className="flex flex-wrap gap-4 pt-1">
            <label className="inline-flex items-center gap-1.5 text-slate-700">
              <input
                type="checkbox"
                checked={draftConfig.confirmed_use_curated_filter}
                onChange={(e) =>
                  setDraftConfig({ ...draftConfig, confirmed_use_curated_filter: e.target.checked })
                }
              />
              已确认启用严选
            </label>
            <label className="inline-flex items-center gap-1.5 text-slate-700">
              <input
                type="checkbox"
                checked={draftConfig.watch_use_curated_filter}
                onChange={(e) =>
                  setDraftConfig({ ...draftConfig, watch_use_curated_filter: e.target.checked })
                }
              />
              待突破启用严选
            </label>
          </div>
        </div>
      )}
    </section>
  );
}
