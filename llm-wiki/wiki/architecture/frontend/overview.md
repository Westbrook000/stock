---
title: 前端总览（frontend/）
type: module
updated: 2026-12-31
sources:
  - frontend/package.json
  - frontend/vite.config.ts
  - frontend/tsconfig.json
  - frontend/src/App.tsx
  - frontend/src/main.tsx
  - frontend/src/pages/ScanPage.tsx
  - frontend/src/pages/DetailPage.tsx
  - frontend/src/pages/AlertPoolPage.tsx
  - frontend/src/pages/DailyBacktestPage.tsx
  - frontend/src/components/WorkbenchLayout.tsx
  - docs/adr/0008-react-typescript-frontend-and-openapi-contract.md
---

# 前端总览（`frontend/`）

## 一句话摘要

React 18 + TypeScript + Vite + Tailwind CSS v4 + TanStack Query + React Router + ECharts 工作台；通过 FastAPI 导出的 OpenAPI 生成强类型客户端，生产构建输出到 `frontend/dist/`，由 FastAPI 同进程托管（ADR 0008）。

## 工具链与构建

- `frontend/package.json` 脚本：`dev`（Vite 5173，代理 `/api` 与 `/openapi.json` 到 `http://127.0.0.1:8301`）、`build`（`tsc --noEmit && vite build`）、`typecheck`、`test`（`vitest run`）、`lint`（`node ../scripts/check_frontend_chart_lint.mjs`）、`generate:api`（`openapi-typescript openapi.json -o src/api/schema.d.ts`）。
- `frontend/tsconfig.json` 开启 `strict`、`noUnusedLocals`、`noUnusedParameters` 等；Vitest 环境 jsdom（SSR 渲染测试用 node 环境）。

## 路由与布局

- `frontend/src/App.tsx`：`QueryClient`（`staleTime: 10_000`，`refetchOnWindowFocus: false`）包裹 `BrowserRouter`；`WorkbenchLayout` 为父路由：
  - `/` → 重定向 `/scan`
  - `/scan` → `ScanPage`（市场扫描）
  - `/detail` → `DetailPage`（形态详情）
  - `/alert-pool` → `AlertPoolPage`（颈线提醒池）
  - `/daily-backtest` → `DailyBacktestPage`（日线策略回测）
  - `*` → 重定向 `/scan`
- `WorkbenchLayout` 侧边栏导航：市场扫描、形态详情、颈线提醒池、日线策略回测；header 显示上海日期与 health 状态（`getHealth` 每 30 秒轮询），底部显示服务在线状态、`rule_version`、`research_snapshot_date`；带 `workbenchState` 本地任务横幅。

## 页面职责

### `ScanPage`（`pages/ScanPage.tsx`）

- `tab=history`（默认）：URL 同步筛选（`run_id`、`page`、`q`、`kind`、`action`、`timeframes`、`category`、`sort`、`order`、`pattern_types`、`watch_label_kinds`、质量阈值参数、`include_small`）；调用 `listScans` / `getScanResults`；展示运行选择、覆盖率/买入/观察计数、Curated Quality Preset 开关、质量筛选栏 `ScanQualityFilterBar`、ActiveFilterChips、删除扫描（确认弹窗，`DELETE /api/v1/scans/{id}`）、分页与 `ScanResultRowCard`。
- `tab=new`：默认 `timeframes=['1d','1w']`、`kinds=['stock','etf']`、形态来自 health 的 `scan_pattern_types`；`createScan` 后每 2 秒轮询 `getJob`，终态后加载结果；支持 URL `experiment`（`UNIFIED_FLAG_EXPERIMENTS`）。
- 全量行情刷新：`startDataRefresh({scope:'all'})`（可带 workers）后轮询刷新任务；支持从详情页返回恢复滚动位置。

### `DetailPage`（`pages/DetailPage.tsx`）

- URL 参数：`code`（默认 `000001`）、`kind`、`timeframe`（`1d`/`1w`）、`pattern_id`、`experiment`、`compare`、`return`。
- 调用 `getAnalysis`；单标的刷新 `startDataRefresh({code, kind})` 并轮询 `getJob`，完成后重新拉取分析。
- 形态列表区分活跃/已结束（`isTerminalPattern`）；选择优先级：URL `pattern_id` → `selected_plan.pattern_id` → WATCH 形态 → 已选主结构 → 主结构 → 第一个。
- ECharts K 线图：`buildDetailChartOption` 绘制行情、结构线、颈线/边界、事件标记、成交量；支持 60/120/250/500/全部/自定义区间、滚轮缩放/平移、周线窗口换算。
- 决策卡片与形态卡片：行动、理由码、交易计划、失效参考、WATCH 标签、结构证据分组；`DetailAlertBanner` 分级告警。
- 提醒池集成：查询 `fetchAlertPool('active')`，标题区「+ 纳入提醒池 / 已在提醒池（移出）」按钮，调用 `enrollAlertPoolSymbol` / `removeAlertPoolSymbol`；含对比抽屉 `CompareDrawer`、复核队列相关组件。

### `AlertPoolPage`（`pages/AlertPoolPage.tsx`）

- 路由 `/alert-pool`；读取 query `run_id` 或 `scan_id` 传给 `NecklineAlertPanel`，标题「颈线提醒池」+ 说明。

### `DailyBacktestPage`（`pages/DailyBacktestPage.tsx`）

- URL：`job_id`、可选 `experiment`；查询 health、历史列表与任务详情（进行中每 2 秒轮询）。
- 提交固定样本回测 `createDailyBacktest`；展示固定配置（1000 标的=800 股票+200 ETF、每账户 10 万、8% 止损、形态目标）、各形态/总体指标、版本与规则参数、输出目录与报告链接。
- 状态：`queued`、`running`、`completed`、`partial_failed`、`failed`、`interrupted`；阶段：`loading`、`recognition`、`recognition_complete`、`backtrader`、`saving`。

## 测试与出处

- `frontend/src/pages/__tests__/`（ScanPage、DetailPage、DetailPageWheelZoom、DailyBacktestPage）、`frontend/src/components/__tests__/`（ScanResultRowCard、NecklineAlertPanel）、`frontend/src/api/__tests__/httpClient.test.ts`、`frontend/src/lib/__tests__/`。
