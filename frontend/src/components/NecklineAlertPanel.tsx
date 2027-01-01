import { useEffect, useState } from 'react';
import { CURATED_QUALITY_PRESET } from '../lib/scanResults';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Link } from 'react-router-dom';
import {
  deleteMonitorSymbol,
  enrollAlertPoolBatch,
  enrollAlertPoolSymbol,
  fetchAlertPool,
  fetchNecklineRecommendations,
  fetchUnifiedMonitorPool,
  removeAlertPoolSymbol,
  saveMonitorSymbol,
  setMonitorEnabled,
  updateAlertPoolConfig,
  type AlertPoolConfig,
  type NecklineSnapshotItem,
  type ScanPatternSummary,
  type ScanResultRow,
  type UnifiedMonitorSymbol,
} from '../api/caisenApi';
import { ShapeThumbnail } from './ShapeThumbnail';

function fmtPrice(value?: number | null): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  return value < 10 ? value.toFixed(3) : value.toFixed(2);
}

function fmtShortDate(raw?: string | null): string {
  const s = (raw || '').slice(0, 10);
  if (s.length === 10 && s[4] === '-' && s[7] === '-') return s.slice(2);
  return s;
}

function formatDrawingSummary(geometry?: NecklineSnapshotItem['geometry']): string | null {
  if (!geometry) return null;
  const parts: string[] = [];
  const anchors = (geometry.neckline_anchors || []).filter((a) => a && a.date && Number.isFinite(a.price));
  if (anchors.length >= 2) {
    const first = anchors[0];
    const last = anchors[anchors.length - 1];
    parts.push(`颈线：${fmtShortDate(first.date)}(${fmtPrice(first.price)}) → ${fmtShortDate(last.date)}(${fmtPrice(last.price)})`);
  } else if (anchors.length === 1) {
    parts.push(`颈线锚点：${fmtShortDate(anchors[0].date)}(${fmtPrice(anchors[0].price)})`);
  }
  if (geometry.structure_bottom_price !== null && geometry.structure_bottom_price !== undefined) {
    parts.push(`底 ${fmtPrice(geometry.structure_bottom_price)}`);
  }
  return parts.length > 0 ? parts.join(' · ') : null;
}

function renderGeometryThumbnail(
  code: string,
  name: string,
  geometry?: NecklineSnapshotItem['geometry'],
) {
  if (!geometry?.thumbnail) return null;
  const fakeRow = {
    code,
    name,
    kind: 'stock',
    category: 'main',
    action: 'WATCH',
    summary_version: 2,
    patterns: [],
  } as unknown as ScanResultRow;
  const fakePattern = {
    pattern_type: 'pure_neckline_bottom',
    timeframe: '1d',
    state: 'confirmed',
    thumbnail: geometry.thumbnail,
  } as unknown as ScanPatternSummary;
  return <ShapeThumbnail row={fakeRow} pattern={fakePattern} />;
}

function sourceBadge(source: string): { label: string; cls: string } {
  if (source === 'caisen_confirmed') {
    return { label: 'Caisen · 已确认回踩', cls: 'bg-emerald-100 text-emerald-800' };
  }
  if (source === 'caisen_watch') {
    return { label: 'Caisen · 待突破', cls: 'bg-amber-100 text-amber-800' };
  }
  if (source.startsWith('caisen_')) {
    return { label: 'Caisen 托管', cls: 'bg-sky-100 text-sky-800' };
  }
  return { label: '手动添加', cls: 'bg-slate-200 text-slate-700' };
}

export interface NecklineAlertPanelProps {
  runId?: string;
}

interface SymbolDraft {
  code: string;
  name: string;
  upper: string;
  lower: string;
  note: string;
  enabled: boolean;
}

const EMPTY_DRAFT: SymbolDraft = { code: '', name: '', upper: '', lower: '', note: '', enabled: true };

function parseOptionalPrice(raw: string): number | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  const num = Number(trimmed);
  return Number.isFinite(num) && num > 0 ? num : null;
}

export function NecklineAlertPanel({ runId }: NecklineAlertPanelProps) {
  const queryClient = useQueryClient();
  const [feedback, setFeedback] = useState<string | null>(null);
  const [draftConfig, setDraftConfig] = useState<AlertPoolConfig | null>(null);
  const [addOpen, setAddOpen] = useState(false);
  const [newDraft, setNewDraft] = useState<SymbolDraft>(EMPTY_DRAFT);
  const [editingCode, setEditingCode] = useState<string | null>(null);
  const [editDraft, setEditDraft] = useState<SymbolDraft>(EMPTY_DRAFT);

  const recQuery = useQuery({
    queryKey: ['neckline-recommendations', runId ?? 'latest'],
    queryFn: () => fetchNecklineRecommendations(runId),
  });

  const poolQuery = useQuery({
    queryKey: ['alert-pool', 'active'],
    queryFn: () => fetchAlertPool('active'),
  });

  const monitorQuery = useQuery({
    queryKey: ['unified-monitor-pool'],
    queryFn: fetchUnifiedMonitorPool,
  });

  useEffect(() => {
    if (recQuery.data?.config && !draftConfig) {
      setDraftConfig({ ...recQuery.data.config });
    }
  }, [recQuery.data?.config, draftConfig]);

  const invalidateAll = () => {
    void queryClient.invalidateQueries({ queryKey: ['neckline-recommendations'] });
    void queryClient.invalidateQueries({ queryKey: ['alert-pool'] });
    void queryClient.invalidateQueries({ queryKey: ['unified-monitor-pool'] });
  };

  const enrollMutation = useMutation({
    mutationFn: (code: string) =>
      enrollAlertPoolSymbol({
        code,
        run_id: recQuery.data?.run_id ?? runId,
        enrolled_via: 'web',
      }),
    onSuccess: (entry) => {
      setFeedback(
        entry.sync_status === 'conflict'
          ? `${entry.code} 与 stock-monitor 现有手动条目冲突，未覆盖。`
          : `已纳入 ${entry.code} 到提醒池。`,
      );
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
      setFeedback(
        `已批量纳入 ${res.enrolled.length} 只` + (res.conflicts.length ? `，冲突跳过 ${res.conflicts.length} 只。` : '。'),
      );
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

  const toggleMonitorMutation = useMutation({
    mutationFn: (enabled: boolean) => setMonitorEnabled(enabled),
    onSuccess: (res) => {
      setFeedback(res.enabled ? '已启用 stock-monitor 盘中监控。' : '已暂停 stock-monitor 盘中监控。');
      invalidateAll();
    },
    onError: (err: Error) => setFeedback(`切换监控状态失败：${err.message}`),
  });

  const saveSymbolMutation = useMutation({
    mutationFn: (draft: SymbolDraft) =>
      saveMonitorSymbol(draft.code.trim(), {
        name: draft.name.trim() || draft.code.trim(),
        upper: parseOptionalPrice(draft.upper),
        lower: parseOptionalPrice(draft.lower),
        enabled: draft.enabled,
        note: draft.note.trim(),
      }),
    onSuccess: (_res, draft) => {
      setFeedback(`已保存 ${draft.code.trim()} 的监控设置。`);
      setAddOpen(false);
      setNewDraft(EMPTY_DRAFT);
      setEditingCode(null);
      invalidateAll();
    },
    onError: (err: Error) => setFeedback(`保存标的失败：${err.message}`),
  });

  const deleteSymbolMutation = useMutation({
    mutationFn: (code: string) => deleteMonitorSymbol(code),
    onSuccess: (_res, code) => {
      setFeedback(`已删除 ${code}。`);
      invalidateAll();
    },
    onError: (err: Error) => setFeedback(`删除标的失败：${err.message}`),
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
  const monitorData = monitorQuery.data;
  const unifiedItems = monitorData?.items ?? [];

  const renderRecommendation = (item: NecklineSnapshotItem) => {
    const enrolled = activeCodes.has(item.code);
    const isConfirmed = item.mode === 'confirmed_pullback';
    const drawingLine = formatDrawingSummary(item.geometry);
    return (
      <div
        key={item.code}
        className="flex flex-wrap items-start justify-between gap-3 rounded-lg border border-slate-200 bg-white px-3 py-2.5 text-xs"
      >
        <div className="flex flex-wrap items-start gap-3">
          {renderGeometryThumbnail(item.code, item.name, item.geometry)}
          <div className="space-y-1">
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
                纳入后盯：跌回 {fmtPrice(item.pullback_upper_edge)} | 收盘：{fmtPrice(item.entry_price)} | 止损(-8%)：{fmtPrice(item.stop_price)} | 目标：{fmtPrice(item.measured_target_price)}
              </div>
            ) : (
              <div className="text-slate-700 tabular-nums">
                盘中触价 · 非收盘确认 | 纳入后盯：涨破 {fmtPrice(item.trigger_upper_price)} | 距边界：{fmtPrice(item.distance_atr)} ATR
              </div>
            )}
            {drawingLine && <div className="text-slate-500 tabular-nums">{drawingLine}</div>}
          </div>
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

  const startEdit = (entry: UnifiedMonitorSymbol) => {
    setEditingCode(entry.code);
    setEditDraft({
      code: entry.code,
      name: entry.name || '',
      upper: entry.upper !== null && entry.upper !== undefined ? String(entry.upper) : '',
      lower: entry.lower !== null && entry.lower !== undefined ? String(entry.lower) : '',
      note: entry.note || '',
      enabled: entry.enabled,
    });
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
            同步至 ScheduleTask stock-monitor，点击标的链接可查看完整 ECharts 形态图。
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
        </div>
      </div>

      {feedback && (
        <div className="rounded-md border border-sky-200 bg-sky-50 px-3 py-1.5 text-sky-900">
          {feedback}
        </div>
      )}

      {/* Unified stock-monitor pool management */}
      <div className="space-y-2 rounded-lg border border-slate-200 bg-white p-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-sm font-semibold text-slate-900">
              统一提醒池管理（{unifiedItems.length} 只）
            </h3>
            {monitorData && (
              <span
                className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                  !monitorData.reachable
                    ? 'bg-rose-100 text-rose-800'
                    : monitorData.enabled
                      ? 'bg-emerald-100 text-emerald-800'
                      : 'bg-slate-200 text-slate-700'
                }`}
              >
                {!monitorData.reachable
                  ? 'stock-monitor 未连接'
                  : monitorData.enabled
                    ? '监控运行中'
                    : '监控已暂停'}
              </span>
            )}
            {monitorData?.schedule_summary && (
              <span className="text-slate-500">{monitorData.schedule_summary}</span>
            )}
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setAddOpen((prev) => !prev)}
              className="rounded-md border border-slate-300 bg-white px-2.5 py-1 font-medium text-slate-700 hover:bg-slate-50"
            >
              {addOpen ? '取消添加' : '+ 手动添加标的'}
            </button>
            {monitorData?.reachable && (
              <button
                type="button"
                disabled={toggleMonitorMutation.isPending}
                onClick={() => toggleMonitorMutation.mutate(!monitorData.enabled)}
                className={`rounded-md px-2.5 py-1 font-medium text-white disabled:opacity-50 ${
                  monitorData.enabled
                    ? 'bg-amber-600 hover:bg-amber-700'
                    : 'bg-emerald-700 hover:bg-emerald-800'
                }`}
              >
                {monitorData.enabled ? '暂停监控' : '启用监控'}
              </button>
            )}
          </div>
        </div>

        {addOpen && (
          <div className="grid grid-cols-2 gap-2 rounded-lg border border-slate-200 bg-slate-50 p-2.5 sm:grid-cols-6">
            <input
              placeholder="6位代码"
              value={newDraft.code}
              onChange={(e) => setNewDraft({ ...newDraft, code: e.target.value })}
              className="rounded border border-slate-300 bg-white px-2 py-1"
            />
            <input
              placeholder="名称（选填）"
              value={newDraft.name}
              onChange={(e) => setNewDraft({ ...newDraft, name: e.target.value })}
              className="rounded border border-slate-300 bg-white px-2 py-1"
            />
            <input
              placeholder="上限"
              type="number"
              step="0.001"
              value={newDraft.upper}
              onChange={(e) => setNewDraft({ ...newDraft, upper: e.target.value })}
              className="rounded border border-slate-300 bg-white px-2 py-1"
            />
            <input
              placeholder="下限"
              type="number"
              step="0.001"
              value={newDraft.lower}
              onChange={(e) => setNewDraft({ ...newDraft, lower: e.target.value })}
              className="rounded border border-slate-300 bg-white px-2 py-1"
            />
            <input
              placeholder="备注"
              value={newDraft.note}
              onChange={(e) => setNewDraft({ ...newDraft, note: e.target.value })}
              className="rounded border border-slate-300 bg-white px-2 py-1"
            />
            <button
              type="button"
              disabled={!newDraft.code.trim() || saveSymbolMutation.isPending}
              onClick={() => saveSymbolMutation.mutate(newDraft)}
              className="rounded bg-[#122e2d] px-2.5 py-1 font-medium text-white hover:bg-[#1a4341] disabled:opacity-50"
            >
              保存添加
            </button>
          </div>
        )}

        {unifiedItems.length === 0 ? (
          <p className="text-slate-500">当前提醒池为空。</p>
        ) : (
          <div className="space-y-1.5">
            {unifiedItems.map((entry) => {
              const badge = sourceBadge(entry.source);
              const isEditing = editingCode === entry.code;
              const quote = entry.latest_quote;
              return (
                <div
                  key={entry.code}
                  className="rounded-lg border border-slate-200 bg-slate-50/70 px-3 py-2"
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="flex flex-wrap items-start gap-3">
                      {renderGeometryThumbnail(entry.code, entry.name, entry.geometry)}
                      <div className="space-y-0.5">
                        <div className="flex flex-wrap items-center gap-2">
                          <Link
                            to={`/detail?code=${encodeURIComponent(entry.code)}`}
                            className="font-semibold text-[#176b87] hover:underline"
                          >
                            {entry.name}（{entry.code}）
                          </Link>
                          <span className={`rounded px-1.5 py-0.5 text-[11px] font-medium ${badge.cls}`}>
                            {badge.label}
                          </span>
                          {!entry.enabled && (
                            <span className="rounded bg-slate-200 px-1.5 py-0.5 text-[11px] text-slate-600">
                              已暂停
                            </span>
                          )}
                          {entry.sync_status === 'conflict' && (
                            <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[11px] font-medium text-amber-800">
                              冲突未覆盖
                            </span>
                          )}
                        </div>
                        <div className="text-slate-700 tabular-nums">
                          {quote?.price !== undefined && quote?.price !== null && (
                            <span className="mr-2 font-medium">¥{fmtPrice(quote.price)}</span>
                          )}
                          上限：{fmtPrice(entry.upper)} | 下限：{fmtPrice(entry.lower)}
                          {entry.note && <span className="ml-2 text-slate-500">{entry.note}</span>}
                        </div>
                      </div>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() =>
                          saveSymbolMutation.mutate({
                            code: entry.code,
                            name: entry.name,
                            upper: entry.upper !== null && entry.upper !== undefined ? String(entry.upper) : '',
                            lower: entry.lower !== null && entry.lower !== undefined ? String(entry.lower) : '',
                            note: entry.note,
                            enabled: !entry.enabled,
                          })
                        }
                        className="rounded border border-slate-300 bg-white px-2 py-1 text-slate-700 hover:bg-slate-100"
                      >
                        {entry.enabled ? '停用' : '启用'}
                      </button>
                      <button
                        type="button"
                        onClick={() => (isEditing ? setEditingCode(null) : startEdit(entry))}
                        className="rounded border border-slate-300 bg-white px-2 py-1 text-slate-700 hover:bg-slate-100"
                      >
                        {isEditing ? '取消' : '编辑'}
                      </button>
                      <button
                        type="button"
                        onClick={() => deleteSymbolMutation.mutate(entry.code)}
                        className="rounded border border-rose-200 bg-white px-2 py-1 text-rose-700 hover:bg-rose-50"
                      >
                        删除
                      </button>
                    </div>
                  </div>
                  {isEditing && (
                    <div className="mt-2 grid grid-cols-2 gap-2 border-t border-slate-200 pt-2 sm:grid-cols-5">
                      <input
                        placeholder="名称"
                        value={editDraft.name}
                        onChange={(e) => setEditDraft({ ...editDraft, name: e.target.value })}
                        className="rounded border border-slate-300 bg-white px-2 py-1"
                      />
                      <input
                        placeholder="上限"
                        type="number"
                        step="0.001"
                        value={editDraft.upper}
                        onChange={(e) => setEditDraft({ ...editDraft, upper: e.target.value })}
                        className="rounded border border-slate-300 bg-white px-2 py-1"
                      />
                      <input
                        placeholder="下限"
                        type="number"
                        step="0.001"
                        value={editDraft.lower}
                        onChange={(e) => setEditDraft({ ...editDraft, lower: e.target.value })}
                        className="rounded border border-slate-300 bg-white px-2 py-1"
                      />
                      <input
                        placeholder="备注"
                        value={editDraft.note}
                        onChange={(e) => setEditDraft({ ...editDraft, note: e.target.value })}
                        className="rounded border border-slate-300 bg-white px-2 py-1"
                      />
                      <button
                        type="button"
                        onClick={() => saveSymbolMutation.mutate(editDraft)}
                        className="rounded bg-[#122e2d] px-2.5 py-1 font-medium text-white hover:bg-[#1a4341]"
                      >
                        保存修改
                      </button>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Recommendations */}
      <div className="space-y-2">
        <h3 className="font-semibold text-slate-900">已确认跟踪回调（{confirmed.length} 只）</h3>
        {confirmed.length === 0 ? (
          <p className="text-slate-500">当前无符合条件的已确认候选。</p>
        ) : (
          <div className="space-y-1.5">{confirmed.map(renderRecommendation)}</div>
        )}
      </div>

      <div className="space-y-2">
        <h3 className="font-semibold text-slate-900">待突破观察（{watch.length} 只 · 盘中触价 · 非收盘确认）</h3>
        {watch.length === 0 ? (
          <p className="text-slate-500">当前无符合条件的待突破候选。</p>
        ) : (
          <div className="space-y-1.5">{watch.map(renderRecommendation)}</div>
        )}
      </div>

      {/* Editable Config */}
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
              <span className="text-slate-600">最大触点间隔比</span>
              <input
                type="number"
                step="0.01"
                min="0"
                max="1"
                value={draftConfig.max_touch_gap_ratio ?? Number(CURATED_QUALITY_PRESET.max_touch_gap_ratio ?? '0.72')}
                onChange={(e) =>
                  setDraftConfig({ ...draftConfig, max_touch_gap_ratio: Number(e.target.value) })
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
