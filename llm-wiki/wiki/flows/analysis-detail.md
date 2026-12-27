---
title: 标的详情分析流程
type: flow
updated: 2026-12-24
sources:
  - caisen/api/routers/analysis.py
  - caisen/api/services/analysis.py
  - caisen/api/services/recognition.py
  - caisen/decision.py
  - caisen/plans.py
  - frontend/src/pages/DetailPage.tsx
  - frontend/src/lib/patternChart.ts
  - tests/test_main_bottom_api.py
  - tests/test_workbench.py
  - tests/test_formation_span.py
---

# 标的详情分析流程

## 触发入口

- 前端：`frontend/src/pages/DetailPage.tsx` 以 URL 参数 `code`、`kind`（stock/etf）、`timeframe`（1d/1w）、`pattern_id`、`experiment` 调用 `GET /api/v1/analysis`；切换日/周线或形态时重新请求/定位；单标的刷新后用 `getJob` 轮询并重新拉取分析。

## 端到端步骤

1. `routers/analysis.py:analysis` 校验 `kind`、`timeframe`，拒绝 `asof/as_of`（422；不支持历史截止日期），委托 `services/analysis.py:analyze_instrument_service`。
2. Service：
   - 解析实验配置（默认 `unified_bull_flag_market` 或指定 profile）；
   - 加载本地日线（`_market_data` → `load_daily_bars`），用 `default_china_calendar()` 聚合周线；
   - 对 1d/1w 分别构造 `_recognition_window`（5 年日线 / 10 年周线，附 `chart_offset` 与 2 年高点上下文）并运行 `recognize_daily_history` / `recognize_weekly_history`；
   - `current_pattern_snapshot` 生成当前形态集合；`_decision_patterns_by_timeframe` 过滤终态；`_same_day_signal_ids` 限定当日信号；为确认的看多候选调用 `build_trade_plan`，经 `_gate_detail_plan_to_primary_signal` 把非主信号日的计划降级为 `WAIT`（`not_backtest_primary_event`）；
   - `synthesize_decision` 输出统一决策（action、selected_plan、candidate_plans、watch、rank）；
   - 为每个形态计算 `_formation_span_fields`（`formation_start/end/bars`）、`display_label`、`trade_plan`、失效参考；组装 `AnalysisResponse`（含 `_bars`、`_chart_offset`、`chart_is_preview`、`data_quality`、`patterns`、`decision`、`timeframe_comparison`、`strategy_events`、`book_pattern_catalog`、`pattern_migration` 等）。
3. 前端渲染：
   - `patternGeometry`/`buildDetailChartOption` 根据形态锚点、颈线/边界、事件标记绘制 ECharts K 线、成交量、结构线；自动缩放到所选形态形成区间；
   - `visiblePatterns` 按当前 timeframe 过滤，区分活跃与已结束形态；`DecisionCard` 展示行动/理由/计划；`PatternCard` 展示状态、失效参考、交易计划与结构化证据；
   - `buildDetailAlerts` 展示数据质量阻断（红）、周线预览/数据警告（琥珀）与形态进度（蓝）。

## 不变式与边界

- 只分析最新本地行情；`GET /api/v1/patterns/{pattern_id}` 固定 410，已结束形态通过当前详情图表查看。
- 形态展示遵循因果：只使用当时已确认的锚点/边界；周线未完成周只作预览（`chart_is_preview`）。
- 主结构范围仅 `pure_neckline_bottom` 与 `triangle_bottom`；同一标的同日多形态不互相抑制，按排序选出代表/主结构。
- 计划只在确认日等于最新 bar 时生成；历史确认形态仍可在详情中展示但不产生 `CONSIDER_BUY`。

## 现状与差异

- 详情页 `patterns` 可能同时包含 `decision.patterns` 与 `patterns` 字段，前端做合并回退。
- `GLOSSARY.md` 中提到的部分质量筛选字段在当前细节 API 未体现。
- README 对详情页“当前形态及已结束形态”的描述与实现一致；但不支持历史截止日回放。

## 测试与出处

- `tests/test_main_bottom_api.py`、`tests/test_workbench.py`、`tests/test_formation_span.py`、`tests/test_api_contracts.py`；前端 `frontend/src/pages/__tests__/DetailPage.test.tsx`、`DetailPageWheelZoom.test.tsx`、`frontend/src/lib/__tests__/patternChart*.test.ts`。
