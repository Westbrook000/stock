---
title: 前端 lib 模块与 API 客户端
type: module
updated: 2026-12-24
sources:
  - frontend/src/api/caisenApi.ts
  - frontend/src/api/httpClient.ts
  - frontend/src/api/schema.d.ts
  - frontend/src/lib/patternCatalog.ts
  - frontend/src/lib/patternEvidence.ts
  - frontend/src/lib/patternEvidenceSections.ts
  - frontend/src/lib/patternFormation.ts
  - frontend/src/lib/detailAlerts.ts
  - frontend/src/lib/scanFilters.ts
  - frontend/src/lib/scanResults.ts
  - frontend/src/lib/scanReturn.ts
  - frontend/src/lib/jobs.ts
  - frontend/src/lib/refreshReport.ts
---

# 前端 lib 模块与 API 客户端

## API 客户端（`frontend/src/api/`）

- `httpClient.ts:fetchJson<T>`：统一 fetch + JSON 解析；错误响应优先取 `detail`/`error`；纯文本/HTML 错误截断并转中文提示；拒绝 `NaN` 等非标准 JSON。
- `caisenApi.ts` 封装：
  - `getHealth` → `GET /api/v1/health`
  - `createScan` / `listScans` / `getScanResults`（`buildScanResultsQuery` 组装过滤与分页）→ `/api/v1/scans*`
  - `getJob` → `GET /api/v1/jobs/{id}`
  - `startDataRefresh` → `POST /api/v1/data/refresh`
  - `getAnalysis` → `GET /api/v1/analysis`
  - `createDailyBacktest` / `listDailyBacktests` / `getDailyBacktest` → `/api/v1/backtests*`
- `schema.d.ts` 由 `frontend/openapi.json`（`scripts/export_openapi.py` 从 FastAPI 导出）经 `npm --prefix frontend run generate:api` 生成；后端契约变化需同步导出/生成并通过 `tsc --noEmit`。

## 业务 lib 模块（`frontend/src/lib/`）

| 模块 | 职责 |
|---|---|
| `jobs.ts` | 终态集合 `JOB_TERMINAL_STATUSES`（`completed`、`partial_failed`、`interrupted`、`failed`） |
| `scanReturn.ts` | 详情页返回扫描页时恢复 pathname/search/scrollY 的状态类型 |
| `refreshReport.ts` | `formatRefreshSummary(job, single)` 生成中文刷新结果摘要 |
| `scanFilters.ts` | `TERMINAL_PATTERN_STATES`、`isTerminalPattern`、`filterScanRows`（按 action 与非终态形态类型过滤） |
| `scanResults.ts` | 查询参数构造；`historyPatterns` 选代表形态（触发形态优先、去重、排除终态）；`breakoutStatus`、`thumbnailPattern`、`decodeMiniCandles` |
| `patternCatalog.ts` | 实验列表 `UNIFIED_FLAG_EXPERIMENTS`、形态中文名、行动/理由/状态标签、`getScanPatternOptions`（排除 `triangle_top`）、`isMainBottom`、`dataWarningLabel` |
| `patternEvidence.ts` | 证据项过滤与中文标签、生命周期结束原因、WATCH 标签映射、失效参考/交易计划格式化 |
| `patternEvidenceSections.ts` | 将 `bull_flag`、`support_spring`、`pure_neckline_bottom`/`triangle_bottom` 证据组织成结构化分组 |
| `patternFormation.ts` | 形成区间与首次确认/终态格式化 |
| `detailAlerts.ts` | `buildDetailAlerts`：红/琥珀/蓝告警分级与去噪（数据质量、周线预览、旗形/破底翻进度） |
| `chartViewport.ts` / `patternChart.ts` | 图表视口与形态几何/option 构建（见 [组件与图表约束](components.md)） |
| `fixedBacktestReport.ts` | 历史 fixed 回测 HTML 报告渲染遗留，当前页面未使用 |

## 数据流约定

- 页面通过 TanStack Query 查询 key（如 `['scan-results', ...]`、`['analysis', code, kind, timeframe, experiment]`、`['daily-backtests', 1]`）缓存数据，后台任务用 2 秒轮询直至终态。
- 所有筛选与选择状态尽量放在 URL 查询参数中，便于刷新/返回恢复。

## 现状与差异

- `frontend/fixedBacktestReport.ts` 与旧 fixed 报告能力保留但未接入当前页面。
- 前端文档原 `docs/agents/frontend-chart.md` 已删除，约束由测试与 lint 固化。

## 测试与出处

- `frontend/src/api/__tests__/httpClient.test.ts`；`frontend/src/lib/__tests__/` 下 `chartViewport`、`detailAlerts`、`fixedBacktestReport`、`patternChart`、`patternChartRender`、`patternEvidence`、`patternEvidenceSections`、`patternFormation`、`refreshReport`、`scanFilters`、`scanPatternOptions`、`scanResults` 测试。
