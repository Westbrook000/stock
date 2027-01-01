---
title: 前端组件与图表约束（components / lib）
type: module
updated: 2026-12-31
sources:
  - frontend/src/components/WorkbenchLayout.tsx
  - frontend/src/components/ActionPill.tsx
  - frontend/src/components/DetailAlertBanner.tsx
  - frontend/src/components/WatchLabelPills.tsx
  - frontend/src/components/ShapeThumbnail.tsx
  - frontend/src/components/ScanResultRowCard.tsx
  - frontend/src/components/ScanQualityFilterBar.tsx
  - frontend/src/components/NecklineAlertPanel.tsx
  - frontend/src/components/CompareDrawer.tsx
  - frontend/src/components/ConfirmDialog.tsx
  - frontend/src/components/StatusFeedback.tsx
  - frontend/src/lib/patternChart.ts
  - frontend/src/lib/chartViewport.ts
  - scripts/check_frontend_chart_lint.mjs
  - frontend/src/lib/__tests__/patternChartRender.test.ts
---

# 前端组件与图表约束

## 组件（`frontend/src/components/`）

| 组件 | 职责 |
|---|---|
| `WorkbenchLayout.tsx` | 侧边栏四导航（市场扫描/形态详情/颈线提醒池/日线策略回测）、日期、health 查询与在线状态、任务横幅 |
| `ActionPill.tsx` | 决策行动标签与配色（`CONSIDER_BUY`、`WATCH`、`SELL_IF_HELD`、`HOLD`、`WAIT`、`INSUFFICIENT_DATA`） |
| `DetailAlertBanner.tsx` | 详情页告警分级（红=阻断、琥珀=提示、蓝=进度） |
| `WatchLabelPills.tsx` | WATCH 标签胶囊（`pending_breakout_confirmation`、`pullback_to_neckline` 等） |
| `ShapeThumbnail.tsx` | 形态缩略图：优先 SVG 几何（160×60，归一化 0–255 坐标），否则解码 `mini_candles_u8` 绘制迷你 K 线 |
| `ScanResultRowCard.tsx` | 扫描结果卡片：行动、质量指标、观察标签、提示、形态列表、缩略图、收盘/风险/R、跳转详情并携带返回状态 |
| `ScanQualityFilterBar.tsx` | 质量阈值筛选栏与排序控件 |
| `NecklineAlertPanel.tsx` | 颈线提醒池控制台：当前批次推荐、统一提醒池 CRUD、配置表单、缩略图/锚点摘要、纳入/移出 |
| `CompareDrawer.tsx`、`ConfirmDialog.tsx`、`StatusFeedback.tsx`、`ActiveFilterChips.tsx`、`useModalDialog` | 详情页对比抽屉、确认对话框、空态/反馈、筛选标签、弹窗 hook |

## 图表渲染（`lib/patternChart.ts`）

- `patternGeometry(data, pattern)` 把 `key_points`、颈线/边界、支撑底、生命周期事件、突破/弱穿越、旗形/三角形轨道、主结构动态退出线映射到图表坐标；数据缺失抛中文错误。
- `buildDetailChartOption` 生成 ECharts option：K 线、结构线/散点/事件标记、成交量柱、双 grid、`dataZoom`（inside + slider）。
- 常量：`ATR14_PERIOD=14`、`PURE_NECKLINE_DYNAMIC_EXIT_ATR_MULTIPLE=2.5`、`TRIANGLE_BOTTOM_INVALIDATION_ATR_MULTIPLE=0.5`、`CONFIRMED_STRUCTURE_EXIT_FLOOR_FRACTION=0.85`。
- 图表约束：
  1. `dataZoom` 保持默认过滤（不设置 `filterMode: 'none'`），保证可见区间重算 K 线/成交量/Y 轴；
  2. 跨出视口的边界线按 bar 索引加密（`denseBoundaryPoints`）后再加入 line series，确保默认过滤下仍至少有两个可绘制点。
- 可执行检查：`npm --prefix frontend run lint`（`scripts/check_frontend_chart_lint.mjs` 用 TypeScript AST 禁止 `dataZoom` 下 `filterMode: 'none'`）；`frontend/src/lib/__tests__/patternChartRender.test.ts`（SSR SVG 渲染验证 Y 轴缩放、冻结颈线、主结构动态退出线）；`frontend/src/pages/__tests__/DetailPageWheelZoom.test.tsx`（周线滚轮缩放）。

## 视口工具（`lib/chartViewport.ts`）

- 预设 `CHART_RANGE_PRESETS = [60, 120, 250, 500]`；周线可见根数 `max(13, round(value / 5))`。
- `resolveChartWheelIntent`（Ctrl 缩放/Shift 平移/竖向滚轮缩放/横向平移）、`zoomChartViewport`（最小跨度 `min(total, 10)`）、`panChartViewport`、`dataZoom` 与视口互换、`chartRangePresetForCount`。

## 测试与出处

- `frontend/src/components/__tests__/ScanResultRowCard.test.tsx`、`NecklineAlertPanel.test.tsx`、`frontend/src/lib/__tests__/patternChart.test.ts`、`patternChartRender.test.ts`、`chartViewport.test.ts`、`detailAlerts.test.ts`。
