---
title: 前端 lib 模块与 API 客户端
type: module
updated: 2026-12-31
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
  - frontend/src/lib/symbolName.ts
  - frontend/src/lib/workbenchState.ts
---

# 前端 lib 模块与 API 客户端

## API 客户端（`frontend/src/api/`）

- `httpClient.ts:fetchJson<T>`：fetch + JSON 解析；错误响应优先取 `detail`/`error`；纯文本/HTML 错误截断并转中文提示；拒绝 `NaN` 等非标准 JSON。
- `caisenApi.ts` 封装：
  - `getHealth`；`createScan` / `listScans(page, includeSmall)` / `getScanResults` / `deleteScan`；`getJob`；`startDataRefresh`；`getAnalysis`；
  - `createDailyBacktest` / `listDailyBacktests` / `getDailyBacktest`；
  - 提醒池手写类型与函数：`fetchNecklineRecommendations`、`fetchAlertPool`、`enrollAlertPoolSymbol`、`enrollAlertPoolBatch`、`removeAlertPoolSymbol`、`fetchAlertPoolConfig`、`updateAlertPoolConfig`、`fetchUnifiedMonitorPool`、`setMonitorEnabled`、`saveMonitorSymbol`、`deleteMonitorSymbol`。
- `schema.d.ts` 由 `frontend/openapi.json`（`scripts/export_openapi.py` 从 FastAPI 导出）经 `npm --prefix frontend run generate:api` 生成；`tests/test_api_contracts.py` 校验其与 app OpenAPI 一致。

## 业务 lib 模块（`frontend/src/lib/`）

| 模块 | 职责 |
|---|---|
| `jobs.ts` | `JOB_TERMINAL_STATUSES`（`completed`、`partial_failed`、`interrupted`、`failed`） |
| `scanReturn.ts` | 详情页返回扫描页时恢复 pathname/search/scrollY |
| `refreshReport.ts` | `formatRefreshSummary(job, single)` 中文刷新结果摘要 |
| `scanFilters.ts` | `TERMINAL_PATTERN_STATES`、`isTerminalPattern`、`filterScanRows` |
| `scanResults.ts` | `CURATED_QUALITY_PRESET`、`QUALITY_FILTER_KEYS`、`QUALITY_SORT_OPTIONS`、查询参数构造、`historyPatterns` 代表形态选择、`isDecisionPattern`、`breakoutStatus`、`thumbnailPattern`、`decodeMiniCandles`、质量格式化 |
| `patternCatalog.ts` | `UNIFIED_FLAG_EXPERIMENTS`（6 个）、形态中文名、行动/理由/状态标签、`getScanPatternOptions`（过滤 `triangle_top`）、`isMainBottom`、`dataWarningLabel` |
| `patternEvidence.ts` | 证据项过滤与中文标签、生命周期结束原因、WATCH 标签映射、失效参考/交易计划格式化 |
| `patternEvidenceSections.ts` | `bull_flag`、`support_spring`、`pure_neckline_bottom`/`triangle_bottom` 结构化证据分组 |
| `patternFormation.ts` | 形成区间与首次确认/终态格式化 |
| `detailAlerts.ts` | `buildDetailAlerts`：红/琥珀/蓝告警分级与去噪 |
| `chartViewport.ts` / `patternChart.ts` | 图表视口与形态几何/option 构建 |
| `symbolName.ts` | 标的名称显示与代码回退 |
| `workbenchState.ts` | 本地任务状态持久化与横幅 |
| `fixedBacktestReport.ts` | 历史 fixed 回测 HTML 报告渲染器 |

## 数据流约定

- 页面通过 TanStack Query 查询 key（`['scan-results', ...]`、`['analysis', code, kind, timeframe, experiment]`、`['neckline-recommendations', runId]`、`['alert-pool','active']`、`['unified-monitor-pool']`、`['daily-backtests', 1]` 等）缓存；进行中的扫描/刷新/回测以 2 秒轮询至终态。
- 筛选与选择状态尽量放在 URL 查询参数，返回详情页时恢复滚动位置。

## 测试与出处

- `frontend/src/api/__tests__/httpClient.test.ts`；`frontend/src/lib/__tests__/` 下 `chartViewport`、`detailAlerts`、`fixedBacktestReport`、`patternChart`、`patternChartRender`、`patternEvidence`、`patternEvidenceSections`、`patternFormation`、`refreshReport`、`scanFilters`、`scanPatternOptions`、`scanResults` 测试。
