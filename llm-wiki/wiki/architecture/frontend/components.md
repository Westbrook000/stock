---
title: 前端组件与图表约束（components / lib）
type: module
updated: 2026-12-24
sources:
  - frontend/src/components/WorkbenchLayout.tsx
  - frontend/src/components/ActionPill.tsx
  - frontend/src/components/DetailAlertBanner.tsx
  - frontend/src/components/WatchLabelPills.tsx
  - frontend/src/components/ShapeThumbnail.tsx
  - frontend/src/components/ScanResultRowCard.tsx
  - frontend/src/lib/patternChart.ts
  - frontend/src/lib/chartViewport.ts
  - scripts/check_frontend_chart_lint.mjs
  - frontend/src/lib/__tests__/patternChartRender.test.ts
---

# 前端组件与图表约束

## 组件（`frontend/src/components/`）

| 组件 | 职责 |
|---|---|
| `WorkbenchLayout.tsx` | 侧边栏导航、面包屑、上海日期、health 查询与在线状态页脚（`refetchInterval: 30_000`） |
| `ActionPill.tsx` | 决策行动标签与配色（`CONSIDER_BUY`、`WATCH`、`SELL_IF_HELD`、`HOLD`、`WAIT`、`INSUFFICIENT_DATA`） |
| `DetailAlertBanner.tsx` | 详情页告警分级展示（红=阻断、琥珀=提示、蓝=进度） |
| `WatchLabelPills.tsx` | WATCH 标签胶囊（`pending_breakout_confirmation`、`pullback_to_neckline` 等） |
| `ShapeThumbnail.tsx` | 形态缩略图：优先 SVG 几何（160×60，归一化 0–255 坐标），否则解码 `mini_candles_u8` 绘制迷你 K 线 |
| `ScanResultRowCard.tsx` | 扫描结果卡片：行动、观察标签、提示/错误、形态列表、缩略图、收盘/风险/R、跳转详情并携带返回滚动状态 |

## 图表渲染（`lib/patternChart.ts`）

- `patternGeometry(data, pattern)` 把形态 `key_points`、颈线/边界、支撑底、生命周期事件、突破/弱穿越、旗形/三角形轨道、主结构动态退出线映射到图表坐标；数据缺失时抛出中文错误。
- `buildDetailChartOption` 生成 ECharts option：K 线、结构线/散点/事件标记、成交量柱、双 grid、`dataZoom`（inside + slider）。
- 常量与规则：`ATR14_PERIOD = 14`、`PURE_NECKLINE_DYNAMIC_EXIT_ATR_MULTIPLE = 2.5`、`TRIANGLE_BOTTOM_INVALIDATION_ATR_MULTIPLE = 0.5`、`CONFIRMED_STRUCTURE_EXIT_FLOOR_FRACTION = 0.85`。

## 缩放与边界渲染约束（必须保持）

1. `dataZoom` 不得设置 `filterMode: 'none'`，否则 K 线/成交量/Y 轴不会按可见区间重算。
2. 跨出视口的边界线（如冻结颈线延长线）必须按 bar 索引**加密**为足够多的点（`denseBoundaryPoints`）再加入 line series，确保默认过滤下仍至少有两个可绘制点。

可执行检查：

- `npm --prefix frontend run lint` → `scripts/check_frontend_chart_lint.mjs`（TypeScript AST 扫描 `frontend/src`，禁止 `dataZoom` 下 `filterMode: 'none'`）。
- `frontend/src/lib/__tests__/patternChartRender.test.ts`：SSR SVG 断言可见窗口 Y 轴缩放、冻结颈线可见段与主结构动态退出线渲染。
- `frontend/src/pages/__tests__/DetailPageWheelZoom.test.tsx`：周线滚轮缩放不塌缩。

## 视口工具（`lib/chartViewport.ts`）

- 预设 `CHART_RANGE_PRESETS = [60, 120, 250, 500]`；周线可见根数 `max(13, round(value / 5))`。
- `resolveChartWheelIntent`（Ctrl 缩放/Shift 平移/竖向滚轮缩放/横向平移）、`zoomChartViewport`（最小跨度 `min(total, 10)`）、`panChartViewport`、`dataZoom` 与视口互换。

## 现状与差异

- 原 `docs/agents/frontend-chart.md` 在当前 main 已删除，约束由 `AGENTS.md` 的检查入口、lint 脚本与测试继承。
- 很多格式化/证据展示逻辑在 `lib/` 而非组件中（如 `patternEvidence.ts`、`detailAlerts.ts`），见 [前端 lib 与 API 客户端](lib-and-api.md)。

## 测试与出处

- `frontend/src/components/__tests__/ScanResultRowCard.test.tsx`、`frontend/src/lib/__tests__/patternChart.test.ts`、`patternChartRender.test.ts`、`detailAlerts.test.ts`。
