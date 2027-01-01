---
title: 颈线提醒池与飞书推送（Intraday Alert Pool）
type: domain
updated: 2026-12-31
sources:
  - caisen/services/neckline_alerts.py
  - caisen/services/thumbnail_renderer.py
  - caisen/services/close_pipeline.py
  - caisen/api/routers/neckline_alerts.py
  - caisen/cli.py
  - caisen/storage/models.py
  - caisen/storage/migrations/versions/0002_neckline_alert_pool.py
  - frontend/src/components/NecklineAlertPanel.tsx
  - docs/adr/0013-intraday-alert-pool-and-stock-monitor-integration.md
  - GLOSSARY.md
  - tests/test_neckline_alert_service.py
  - tests/test_neckline_alerts_api_and_cli.py
  - tests/test_neckline_thumbnails.py
---

# 颈线提醒池与飞书推送（Intraday Alert Pool）

## 一句话摘要

`caisen/services/neckline_alerts.py:NecklineAlertService` 基于扫描批次生成只读推荐、管理 Caisen 托管的盘中提醒池、向飞书发送 Card 2.0 主卡并处理按钮回调；与 ScheduleTask 的 `stock-monitor` 统一展示。当前只针对 **1d `pure_neckline_bottom`** 形态。核心概念：**Intraday Alert Pool**、**Pre-Breakout Watch Mode**、**Confirmed Pullback Follow-Up Mode**、**Curated Recommendation Batch**（见 `GLOSSARY.md`）。

## 两种模式

| 模式 | 标识 | 来源扫描行 | 触发/边界 | 备注前缀 |
|---|---|---|---|---|
| 已确认回踩跟踪 | `confirmed_pullback` | `CONSIDER_BUY` 且 `selected_plan.timeframe == "1d"`，1d `pure_neckline_bottom` 为 `decision_pattern` | `lower = pullback_upper_edge = frozen_neckline + max(2 tick, 0.5×ATR14)`；`upper` 为空 | `[Caisen 已确认回踩]` |
| 待突破观察（盘中触价，非收盘确认） | `pre_breakout_watch` | `WATCH` 行中 1d `pure_neckline_bottom` 的 `watch` 项（取 `distance_atr` 最小） | `upper = trigger_upper_price = round(required_close × (1 + buffer_pct), 4)`（默认 `buffer_pct=0.005`）；`lower` 为空 | `[Caisen 待突破·非收盘确认]` |

- 托管判定：note 以 `[Caisen ` 开头即 Caisen 托管；其它 note（手动 `stock-monitor` 条目）视为冲突，`sync_status="conflict"` 不覆盖、不删除。
- `build_snapshot_from_scan_row(run_id, row)` 从扫描行提取不可变快照：价格（entry/stop/structure_exit/measured_target/reward_risk/frozen_neckline/required_close/pullback_upper_edge/distance_atr）、`geometry`（含 thumbnail/neckline_anchors/structure_bottom_price/quality 指标）、`watch_labels`。
- 扫描时 `caisen/api/services/scan.py:_analyze_scan_instrument` 构建 `_neckline_snapshot`，`_scan_worker` 在持久化扫描结果后 `save_neckline_snapshots(job_id, [snap])`（`ON CONFLICT DO NOTHING` 不可变；写入失败仅 warning 不影响扫描）。

## 推荐生成（`get_recommendations(run_id=None, strict=None)`）

- `run_id=None/"latest"` 时通过 `resolve_latest_completed_run_id()` 从 `list_scan_runs(limit=20, include_small=False)` 取第一个 `completed` 批次。
- 有冻结快照（`neckline_snapshots` 非空）时读快照；无快照时回退 `query_neckline_1d_candidates(run_id)` + `build_snapshot_from_scan_row`，返回 `has_frozen_snapshots=false`；缺失 `geometry.thumbnail` 时从 `scan_results.patterns_json` 回填。
- 过滤配置（`DEFAULT_ALERT_CONFIG`，持久化在 `alert_pool_config` key `default`）：
  - `confirmed_use_curated_filter=false`、`watch_use_curated_filter=true`、`watch_max_distance_atr=2.0`、`buffer_pct=0.005`、`expire_trading_days=10`；
  - Curated Bottom Preset：`min_bottom_formation_days=365`、`min_annualized_slope=-0.10`、`max_bottom_position_ratio=0.35`、`min_bottom_touch_count=3`。
- 返回 `{run_id, latest_date, has_frozen_snapshots, config, confirmed_pullback, pre_breakout_watch, raw_confirmed_pullback, raw_pre_breakout_watch}`。
- `PUT /api/v1/neckline-alerts/config` 只接受上述配置键（其余 400），`update_config` 不校验数值范围。

## 托管池生命周期

- 存储：`alert_pool_entries` 以 `code` 为主键；`status` = `active` / `removed`，`sync_status` = `synced` / `conflict` / `pending` / `removed` / `not_found`，`removal_reason` 形如 `manual`、`feishu_button`、`web`、`web_delete`、`breakout_confirmed`、`invalidated`、`expired_{N}d`。
- `enroll_symbol(code, run_id, enrolled_via, dry_run)`：要求批次有该代码快照；按模式写入 `HttpStockMonitorSyncAdapter.upsert_symbol`（`PUT /api/tasks/stock-monitor`，默认 `http://127.0.0.1:8765`）并更新本地条目；`enroll_batch` 对全部推荐执行，返回 `{run_id, enrolled, conflicts}`。
- `remove_symbol(code, reason, dry_run)`：同步移除并 `mark_alert_pool_removed`。
- `run_post_close_cleanup(run_id, current_trading_date, dry_run)`：只处理 Caisen 托管条目：
  1. watch 条目在新批次变为 `confirmed_pullback` → 移除 `breakout_confirmed` 并生成 `breakout_confirmed_prompts`；
  2. 新批次无快照：confirmed 条目若扫描行仍有未终止 1d `pure_neckline_bottom` 则保留，否则移除 `invalidated`；watch 条目直接移除 `invalidated`；
  3. `_trading_days_between(enrolled_trading_date, current_trading_date) > expire_trading_days` → 移除 `expired_{N}d`（按工作日计数）。
- 统一监控池 `get_unified_monitor_pool()`：合并 `stock-monitor` GET 返回的 `symbols`、`state.symbols[code].latest_quote`、本地 active 条目与最新快照几何；`source` 为 `caisen_confirmed` / `caisen_watch` / `caisen_{mode}` / `manual`；支持 `set_monitor_enabled`、`save_monitor_symbol`（校验 `upper > lower`）、`delete_monitor_symbol`。

## 飞书卡片推送与回调

- 客户端：`LarkCliFeishuClient` 调用外部 `lark-cli`（`im +messages-send --as bot --msg-type interactive/--text`、`im messages patch`、`im images create`）；环境变量 `CAISEN_FEISHU_CHAT_ID`、`CAISEN_FEISHU_OWNER_OPEN_ID`、`CAISEN_FEISHU_WEBHOOK_SECRET`。
- `build_main_card(...)`：Card 2.0 蓝色主卡，标题「Caisen 纯颈线大底精选」，副标题「截至 <latest_date> · 池 N只」；每组最多展示 5 只，含质量摘要（天数/年化/触点数/低位中位高位）、价格行、颈线锚点摘要、可选缩略图 `img_key`、操作按钮（`caisen.enroll`/`caisen.remove`/`caisen.ignore`）；`total_recs=0` 时提示“今日严选 0 只”。
- `build_recommendation_alert_card(...)`：Card 2.0 橙色「新增 N 只纯颈线大底推荐」，当前仅 `caisen.cli card-preview` 使用。
- `publish_close_cards(run_id, trading_date, cleanup_summary, dry_run)`：
  - `total_recs > 0` 且无 `(batch:{run_id}, trading_date, "recommendation")` 去重记录 → 直接 `send_card(main_card, idempotency_key=caisen_rec_{run_id}_{trading_date})` 并写 `alert_dedup_ledger`；
  - 否则若有 `main_message_id` → `patch_card`（失败回退用 `caisen_main_...` 重发），无则首次发送 `caisen_main_...`；
  - 保存 `feishu_delivery_state` key `main`；返回 `{main_message_id, alert_message_id, pushed, total_recommendations, main_card}`。
- `send_failure_warning(detail, trading_date)`：文本失败告警，去重键 `failure:{detail[:40]}`，幂等键 `caisen_fail_{trading_date}`。
- 缩略图：`thumbnail_renderer.render_thumbnail_png(thumbnail) -> bytes` 用 Pillow 生成确定性 640×220 PNG（2x 超采样）；`format_neckline_drawing_summary` 生成 `颈线：DD(price) → DD(price) · 底 price`；`_resolve_thumbnail_img_keys` 对前 5+5 只上传图片，按 PNG sha256 缓存在 `feishu_delivery_state` key `img_cache`（上限 200）。
- 回调 `POST /api/v1/mobile-hooks/feishu`：头部 `X-Caisen-Timestamp` + `X-Caisen-Signature`，签名 `HMAC-SHA256(secret, "{timestamp}." + body)`、时间偏差 ≤300s；校验 `operator_id == CAISEN_FEISHU_OWNER_OPEN_ID`、`chat_id == CAISEN_FEISHU_CHAT_ID`（变量为空时 fail-closed：401/403）；`event_id` 写入 `feishu_callback_events` 去重；支持 `caisen.enroll`、`caisen.enroll_batch`、`caisen.remove`、`caisen.ignore`；忽略回调里的价格字段，价格只取数据库快照；成功后原地 patch 主卡。

## 存储与 API

- 新表（`0002_neckline_alert_pool`，共 6 张，见 [存储层](../architecture/backend/storage.md)）：`neckline_snapshots`、`alert_pool_entries`、`alert_pool_config`、`feishu_delivery_state`、`alert_dedup_ledger`、`feishu_callback_events`。
- 路由（`caisen/api/routers/neckline_alerts.py`）：
  - `GET /api/v1/neckline-alerts/recommendations?run_id=&strict=`
  - `GET /api/v1/neckline-alerts/snapshots/{run_id}/{code}`
  - `GET|POST|DELETE /api/v1/neckline-alerts/pool...`（`pool`、`pool/enroll`、`pool/enroll-batch`、`pool/{code}`）
  - `GET|PUT /api/v1/neckline-alerts/config`
  - `GET /api/v1/neckline-alerts/monitor`、`PUT /api/v1/neckline-alerts/monitor/enabled`、`PUT|DELETE /api/v1/neckline-alerts/monitor/symbols/{code}`
  - `POST /api/v1/mobile-hooks/feishu`
- CLI（`caisen/cli.py`）：`candidates`、`snapshot`、`card-preview`、`pool list|enroll|enroll-batch|remove`、`config get|set`、`pipeline close`。

## 前端

- 路由 `/alert-pool`（`frontend/src/pages/AlertPoolPage.tsx`）+ 侧边栏「颈线提醒池」。
- `frontend/src/components/NecklineAlertPanel.tsx`：展示当前批次推荐（无冻结快照提示）、批量纳入、统一提醒池管理（状态徽章、schedule_summary、手动添加/编辑/启停/删除、latest_quote、source 徽章、冲突标记）、已确认跟踪/待突破观察列表（缩略图、锚点摘要、纳入/移出）、配置表单。
- 详情页 `DetailPage.tsx` 提供「+ 纳入提醒池 / 已在提醒池（移出）」按钮。

## 测试与出处

- `tests/test_neckline_alert_service.py`、`tests/test_neckline_alerts_api_and_cli.py`、`tests/test_neckline_storage.py`、`tests/test_neckline_thumbnails.py`、`tests/test_close_pipeline_and_refresh.py`、`frontend/src/components/__tests__/NecklineAlertPanel.test.tsx`。
- ADR：`docs/adr/0013-intraday-alert-pool-and-stock-monitor-integration.md`。
