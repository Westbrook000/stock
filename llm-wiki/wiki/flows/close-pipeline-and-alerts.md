---
title: 收盘流水线与提醒发布流程
type: flow
updated: 2026-12-31
sources:
  - caisen/services/close_pipeline.py
  - caisen/services/neckline_alerts.py
  - caisen/cli.py
  - caisen/api/routers/neckline_alerts.py
  - caisen/api/services/market_data.py
  - caisen/api/services/scan.py
  - tests/test_close_pipeline_and_refresh.py
  - tests/test_neckline_alert_service.py
  - tests/test_neckline_alerts_api_and_cli.py
---

# 收盘流水线与提醒发布流程

## 触发入口

- 外部调度在收盘后调用：`python -m caisen.cli pipeline close [--run-id latest] [--date YYYY-MM-DD] [--api-base-url http://127.0.0.1:8301] [--refresh-workers 4] [--poll-interval 5.0] [--dry-run] [--skip-refresh] [--json]`；`--date` 默认北京今日。
- 也可分别调用提醒池 API（`/api/v1/neckline-alerts/*`）或 CLI 子命令 `pipeline` 以外命令。

## 端到端步骤（`close_pipeline.run_close_pipeline`）

1. **交易日与单飞锁**：`run_id=="latest"` 且目标日非交易日（`is_cn_trading_day`，缺 `chinese_calendar` 时按周一至周五）→ 返回 `skipped`；获取本机文件锁 `state/locks/full_market_scan.lock`（`fcntl.flock` 非阻塞），占用则 `skipped`。
2. **批次选择**：
   - `run_id != "latest"` → 直接使用该 run（`reused_scan=True`）；
   - 否则 `_find_reusable_today_scan`：最近 10 个非小样本扫描中找 `completed`、无 error、覆盖率 `scanned >= 90% total`、快照/结果 `latest_date >= target_date`（无快照时检查结果 latest_date 或 created_at）的批次复用；
   - 否则若存在运行中扫描（`service.has_active_full_scan`）：`dry-run` 返回 `planned_actions=["wait_active_scan"]`，非 dry-run 轮询该 job 完成后复用；
   - 否则（dry-run 返回 `planned_actions` 为 `["scan"]` 或 `["refresh","scan"]`）执行刷新/扫描。
3. **刷新**（未 `--skip-refresh`）：`HttpCaisenApiClient.start_refresh(workers)` → `POST /api/v1/data/refresh {"scope":"all","workers":<N>}` 并轮询 `GET /api/v1/jobs/{id}`；要求 `completed` 且失败率 `failure_count/total <= 10%`，否则 `send_failure_warning` 并中止（不扫描、不发布）。
4. **扫描**：`POST /api/v1/scans {}`（保留生产默认）；轮询至终态；非 `completed` 告警失败。
5. **健康检查**：`_run_is_healthy(run_id)` 要求 `completed`、无 error、覆盖率 ≥90%。
6. **收盘清理**：`service.run_post_close_cleanup(run_id, current_trading_date=target_date, dry_run)`（见 [颈线提醒池与飞书推送](../domain/neckline-alerts.md)）。
7. **卡片发布**：`service.publish_close_cards(run_id, trading_date=target_date, cleanup_summary, dry_run)`：有推荐时以 `caisen_rec_{run_id}_{date}` 幂等键发送完整主卡并记录去重；无新推荐时 patch 已有主卡或发送主卡；失败发文本告警。
8. 返回 `{ok, skipped, reused_scan, run_id, dry_run, cleanup, published}`（`published` 去掉 `main_card` 大字段）。

## 提醒池推荐与发布阅读链路

- 批次扫描：`caisen/api/services/scan.py:_analyze_scan_instrument` 为 1d `pure_neckline_bottom` 构建 `neckline_snapshot`（`CONSIDER_BUY` → `confirmed_pullback`，`WATCH` → `pre_breakout_watch`）；`_scan_worker` 落库 `save_neckline_snapshots`（不可变）。
- 推荐读取：`GET /api/v1/neckline-alerts/recommendations?run_id=&strict=` → `NecklineAlertService.get_recommendations`：优先冻结快照；旧批次无快照时回退实时查询并标 `has_frozen_snapshots=false`；按 `DEFAULT_ALERT_CONFIG` 过滤与补齐 `trigger_upper_price`。
- 前端 `/alert-pool`（`NecklineAlertPanel`）展示推荐、统一提醒池（`GET /api/v1/neckline-alerts/monitor`）、纳入/移出、配置编辑；详情页提供单标的纳入/移出。
- 飞书按钮回调：`POST /api/v1/mobile-hooks/feishu`（HMAC 校验、owner/chat 白名单、`event_id` 去重、动作 `caisen.enroll`/`caisen.enroll_batch`/`caisen.remove`/`caisen.ignore`），成功后原地 patch 主卡。

## 不变式与边界

- 单飞锁基于本机文件系统；交易日判断在缺 `chinese_calendar` 时只排除周末。
- 飞书回调 fail-closed：缺少 `CAISEN_FEISHU_WEBHOOK_SECRET` / `CAISEN_FEISHU_OWNER_OPEN_ID` / `CAISEN_FEISHU_CHAT_ID` 时拒绝；忽略回调携带的价格字段。
- 手动 `stock-monitor` 条目（note 不以 `[Caisen ` 开头）不被覆盖或删除；提醒池只清理 Caisen 托管条目。
- 主卡消息状态在 `feishu_delivery_state["main"]`；缩略图 img_key 缓存键 `img_cache`（上限 200）；每组卡片最多展示 5 只，缩略图上传前 5+5 只。
- 流水线状态依赖外部 ScheduleTask `stock-monitor`（`http://127.0.0.1:8765/api/tasks/stock-monitor`）与 `lark-cli`。

## 测试与出处

- `tests/test_close_pipeline_and_refresh.py`、`tests/test_neckline_alert_service.py`、`tests/test_neckline_alerts_api_and_cli.py`、`tests/test_neckline_storage.py`、`tests/test_neckline_thumbnails.py`、`frontend/src/components/__tests__/NecklineAlertPanel.test.tsx`。
