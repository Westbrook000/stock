# 前端图表测试与约束

详情页 ECharts 图表必须保持 `dataZoom` 默认过滤（`filterMode` 不设为 `'none'`），否则 K 线、成交量与 Y 轴不会随可见区间重算，蜡烛会被压缩成小竖线。

需要跨越视口裁剪的边界线（如冻结颈线延伸）在加入 line series 前按 K 线索引逐根加密，使默认过滤下视口内仍保留至少两个可绘制点。

可执行检查入口：

- `npm --prefix frontend run lint`：扫描 `frontend/src` 禁止 `dataZoom` 使用 `filterMode: 'none'`。
- `frontend/src/lib/__tests__/patternChartRender.test.ts`：Node 环境真实 ECharts SSR/SVG 渲染，验证 Y 轴缩放与视口外端点边界线仍可绘制。
- `frontend/src/pages/__tests__/DetailPageWheelZoom.test.tsx`：周线滚轮缩放不塌缩。

统一通过 `scripts/check_tests.sh` 运行。
