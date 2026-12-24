---
title: 前端总览（frontend/）
type: module
updated: 2026-12-24
sources:
  - frontend/package.json
  - frontend/vite.config.ts
  - frontend/tsconfig.json
  - frontend/src/App.tsx
  - frontend/src/main.tsx
  - frontend/src/pages/ScanPage.tsx
  - frontend/src/pages/DetailPage.tsx
  - frontend/src/pages/DailyBacktestPage.tsx
  - docs/adr/0008-react-typescript-frontend-and-openapi-contract.md
---

# 前端总览（`frontend/`）

## 一句话摘要

React 18 + TypeScript + Vite + Tailwind CSS v4 + TanStack Query + React Router + ECharts 工作台；通过 FastAPI 导出的 OpenAPI 生成强类型客户端，生产构建输出到 `frontend/dist/`，由 FastAPI 同进程托管（ADR 0008）。

## 工具链与构建

- `frontend/package.json` 脚本：
  - `dev`（Vite，端口 5173，代理 `/api` 与 `/openapi.json` 到 `http://127.0.0.1:8301`）
  - `build`（`tsc --noEmit && vite build` → `frontend/dist`）
  - `typecheck`（`tsc --noEmit`）、`test`（`vitest run`）、`lint`（`node ../scripts/check_frontend_chart_lint.mjs`）、`generate:api`（`openapi-typescript openapi.json -o src/api/schema.d.ts`）
- `frontend/tsconfig.json` 开启 `strict`、`noUnusedLocals`、`noUnusedParameters` 等严格检查；`vite.config.ts` 的 Vitest 环境为 jsdom（除 SSR 渲染测试用 node 环境）。

## 路由与布局

- `frontend/src/App.tsx`：`QueryClient`（`staleTime: 10_000`，`refetchOnWindowFocus: false`）包裹 `BrowserRouter`；`WorkbenchLayout` 为父路由：
  - `/` → 重定向 `/scan`
  - `/scan` → `ScanPage`（市场扫描）
  - `/detail` → `DetailPage`（形态详情）
  - `/daily-backtest` → `DailyBacktestPage`（日线策略回测）
- 侧边栏导航与健康状态（`getHealth` 每 30 秒轮询）由 `WorkbenchLayout` 提供。

## 页面职责

### `ScanPage`（`pages/ScanPage.tsx`）

- 两个由 URL `tab` 控制的标签：`history`（默认，历史扫描结果）与 `new`（新建扫描）。
- 历史标签：URL 同步筛选条件（`run_id`、`page`、`q`、`kind`、`action`、`timeframes`、`category`、`sort`、`order`、`pattern_types`、`watch_label_kinds`），调用 `listScans` / `getScanResults` / 概览计数查询；展示运行选择、覆盖数、买卖/观察计数、分页与结果卡片。
- 新建标签：默认时间框架 `1d+1w`、范围 stock+etf、形态来自 `/api/v1/health` 的 `scan_pattern_types`（前端再排除 `triangle_top`）；校验后调用 `createScan`，轮询 `getJob`（2 秒），终态后加载结果。
- 全量行情刷新：`startDataRefresh({scope: 'all'})`，确认弹窗并轮询刷新任务；支持从详情页返回时恢复滚动位置。

### `DetailPage`（`pages/DetailPage.tsx`）

- URL 参数：`code`（默认 `000001`）、`kind`、`timeframe`（`1d`/`1w`）、`pattern_id`、`experiment`。
- 调用 `getAnalysis`；单标的刷新 `startDataRefresh({code, kind})` 并轮询 `getJob`，完成后重新拉取分析。
- 形态列表：区分活跃形态与已结束形态（`isTerminalPattern`）；选择优先级为 URL `pattern_id` → `selected_plan.pattern_id` → WATCH 形态 → 已选主结构 → 主结构 → 第一个。
- ECharts K 线图：`buildDetailChartOption` 绘制行情、结构线、边界/颈线、事件标记、成交量；支持 60/120/250/500/全部/自定义区间、滚轮缩放与平移、周线窗口换算（`chartViewport.ts`）。
- 决策卡片与形态卡片：展示行动、理由码、交易计划、失效参考、WATCH 标签、结构证据分组；`DetailAlertBanner` 分严重级别展示数据质量/周线预览/进度提示。

### `DailyBacktestPage`（`pages/DailyBacktestPage.tsx`）

- URL：`job_id`、可选 `experiment`；查询 health、历史列表与任务详情（进行中每 2 秒轮询）。
- 提交固定样本回测 `createDailyBacktest`；展示固定配置（1000 标的=800 股票+200 ETF、每账户 10 万、8% 止损、形态目标）、各形态/总体指标、版本与规则参数、输出目录与报告链接。
- 状态标签覆盖 `queued`、`running`、`completed`、`partial_failed`、`failed`、`interrupted`。

## 现状与差异

- `frontend/src/lib/fixedBacktestReport.ts` 仍保留并有测试，但当前页面/组件不再引用（历史 fixed 报告渲染遗留）。
- `docs/agents/frontend-chart.md` 在当前 main 已不存在；图表约束改由 `scripts/check_frontend_chart_lint.mjs` 与测试强制，见 [前端组件与图表约束](components.md) 与 [前端 lib 与 API 客户端](lib-and-api.md)。
- 页面只调用 `caisenApi.ts` 中列出的接口；`/api/v1/patterns/{id}`、账户 JSON、报告 HTML 与历史 fixed 端点由后端直接提供或新窗口打开。
- `DailyBacktestPage` 读取 `summary.by_shape`，当前 runner 报告把形态分组放在顶层 `groups.shape`，两者字段未完全对齐（前端测试 fixture 提供 `by_shape`）。

## 测试与出处

- 页面测试：`frontend/src/pages/__tests__/ScanPage.test.tsx`、`DetailPage.test.tsx`、`DetailPageWheelZoom.test.tsx`、`DailyBacktestPage.test.tsx`。
- 构建与门禁见 [检查与测试](../../operations/checks-and-tests.md)。
