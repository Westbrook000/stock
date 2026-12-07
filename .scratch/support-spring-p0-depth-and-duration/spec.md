Status: ready-for-agent

# Support Spring P0 识别提纯：最小破底深度与筑底周期约束

## Problem Statement

在已上线的 `0.50×ATR` 严格触线走廊基线（1,000 标的 `support_spring` 单形态全历史回测，共 8,225 笔成交）上，对照蔡森《多空转折一手抓》原著对“两三个月~半年筑底规模”与“刻意甩轿清洗浮额”的要求，识别层仍存在两个明确拉低整体胜率与盈亏比的噪声源：

1. **浅跌破毛刺（`< 2%` / `< 3%`）拖累质量**：目前最小破底深度仅要求 `max(2 ticks, 0.5 × ATR_at_low)`。在 `0.50×ATR` 严格走廊下，`< 2%` 浅跌破（678 笔）胜率仅 `32.60%`、盈亏比仅 `1.280`、笔均仅 `¥1,808`；其中 **ETF 池 `< 2%` 共 91 笔更是直接亏损（胜率 `27.47%`、PF `0.804`、净亏损 `-¥94,450`）**；而 `2%–3%` 桶（1,275 笔）PF 也仅 `1.269`。相比之下，`>= 4%` 真洗盘桶 PF 高达 `1.702`。
2. **过短或过老支撑底缺乏周期约束**：目前仅约束任意两独立触点间隔至少 10 个日线交易日（或 2 根周线），最长可拉至 5 年（日线）/ 10 年（周线）。按**筑底周期（`Base Duration`）**分段实测：`< 30` 天的短平台（96 笔，PF `1.070`）与 `>= 365` 天的跨周期老底（1,545 笔，PF `1.304`）均明显偏弱，而 `30–364` 天黄金区间（6,584 笔）三段 PF 均稳定在 `1.627–1.675`。

同时，市场扫描中的 `WATCH` 预警与历史回测必须共用同一套识别口径，避免扫描端放行浅跌破或超窗老底、导致实盘关注与回测表现脱节。

## Solution

在保持 **Support Spring** 固定 `-8%` 止损 / `+20%` 止盈及双轨回测架构不变的前提下，在识别层引入两项与《多空转折一手抓》一致的 P0 门控，并确保历史回测与市场扫描（含 `1d` 与 `1w`、已确认信号与 `WATCH`）严格同源：

1. **最小破底深度门槛（`Minimum Breakdown Depth`）**：
   - 将有效破底深度下限升级为 `max(min_breakdown_depth * floor, 0.5 * ATR_at_low, 2 * tick_size)`。
   - 未达到最小破底深度的浅跌破：在确认阶段自动回退回 `forming` 状态而不消耗 **Consumed Boundary Phase**（保留后续真正深踩后收回的机会）；在 `WATCH` 评估阶段同步拦截，不触发 `WATCH`。
   - 先在 1,000 标的 `support_spring` 单形态回测上并列消融 **`2%`** 与 **`3%`** 两档，选定最优档位后再合入生产默认配置。
2. **筑底周期上下限（`Base Duration`）**：
   - 定义 **Base Duration** 为首个 **Support Touch**（`first_pivot`）到首次收盘跌破 **Support Floor**（`breakdown_start`）之间的自然日数。
   - **日线（`1d`）**约束为 `[30, 365]` 天；**周线（`1w`）**按大周期折算为 `[60, 730]` 天。
   - 若收盘跌破发生在最小筑底周期之前（`< min_base_duration_days`），不进入 `breakdown` 状态且不消耗该 **Support Floor**（允许后续继续横盘补足周期后再跌破）；若跌破发生时已超过最大筑底周期（`> max_base_duration_days`），则以 `base_duration_exceeded` 消耗退出；`WATCH` 候选同步校验 `Base Duration`。

## User Stories

1. As a trader, I want shallow breakdown dips below a **Support Floor** (`< min_breakdown_depth`) to be rejected, so that minor intraday noise does not trigger low-expectancy **Support Spring** entries.
2. As an ETF trader, I want `< 2%` shallow breakdown noise filtered out under unified rules, so that negative-expectancy ETF false signals (`PF 0.804`) are eliminated without needing ETF-specific exceptions.
3. As a trader, I want a shallow dip that fails the minimum depth check to reset back to `forming` rather than consuming the **Support Floor**, so that a genuine deeper shakeout on the same floor later can still be recognized.
4. As a trader, I want the market scanner's `WATCH` queue to enforce the exact same minimum breakdown depth as confirmed **Support Spring** signals, so that shallow dips never appear in `WATCH` before they qualify.
5. As a trader, I want **Base Duration** measured from the first **Support Touch** to the breakdown start date rather than first-to-last touch span, so that valid multi-week consolidations with closely spaced touches (especially on ETFs) are not prematurely disqualified.
6. As a daily-chart trader, I want **Support Spring** breakdowns constrained to a **Base Duration** of `30–365` calendar days, so that sub-month jitter (`PF 1.070`) and year-plus stale floors (`PF 1.304`) are excluded.
7. As a weekly-chart trader, I want weekly **Support Spring** breakdowns scaled to a **Base Duration** of `60–730` calendar days, so that weekly market scans preserve multi-month-to-two-year bottoming structures.
8. As a trader, I want a breakdown that occurs before `min_base_duration_days` to neither enter `breakdown` nor consume the **Support Floor**, so that the base can continue maturing until it reaches the minimum duration.
9. As a trader, I want a **Support Floor** whose **Base Duration** already exceeds `max_base_duration_days` at breakdown time to be retired as a **Consumed Boundary Phase**, so that stale floors do not linger in active tracking.
10. As a trader, I want `WATCH` candidates in the market scanner to enforce the same `Base Duration` bounds, so that out-of-window bases do not surface as actionable `WATCH` alerts.
11. As a system operator, I want historical backtests and market scans (both `1d` and `1w`) to share the exact same **Support Spring** recognizer rules, so that live scan behavior and historical backtest expectations never diverge.
12. As a trader, I want high-expectancy repeat **Support Spring** setups on the same symbol (`<= 30` days or `31–90` days apart, `PF 1.84–1.87`) to remain eligible without an artificial cooldown gate, so that genuine double-shakeout opportunities are preserved.
13. As a quantitative researcher, I want `2%` and `3%` minimum breakdown depth profiles evaluated side by side on the 1,000-symbol `support_spring`-only backtest before updating production defaults, so that the final threshold is chosen strictly from evidence.
14. As a quantitative researcher, I want each experiment profile to generate a distinct recognition cache key and provenance snapshot, so that cached signals from baseline runs never contaminate ablation comparisons.
15. As a developer, I want causal prefix invariance preserved under both new gates, so that appending future bars never retroactively adds, removes, or alters earlier **Support Spring** events.
16. As a maintainer, I want `GLOSSARY.md` updated with **Base Duration** and the tightened **Support Touch** / **Support Spring** definitions, so that domain vocabulary stays aligned with the codebase.

## Implementation Decisions

- **配置与实验档案隔离**：在识别实验配置模块中新增可选的 P0 参数字段，包括最小破底深度比例（`support_spring_min_breakdown_depth`）、日线与周线最小筑底周期（`support_spring_min_base_duration_days` / `support_spring_min_base_duration_weekly_days`）以及日线与周线最大筑底周期（`support_spring_max_base_duration_days` / `support_spring_max_base_duration_weekly_days`）。所有新增字段均纳入参数合法性校验、缓存键生成与识别上下文快照。先定义两套隔离的 `support_spring` 单形态消融配置（`2%` 档与 `3%` 档，均配日线 `[30, 365]` / 周线 `[60, 730]`），在消融报告评审前**不修改**生产默认配置。
- **单源识别与 `WATCH` 同口径校验**：在水平 **Support Spring** 跟踪器中统一注入最小破底深度与 **Base Duration** 校验逻辑：
  - 最小破底深度同时取比例门槛（`min_breakdown_depth * floor`）、波动率门槛（`0.5 * ATR_at_low`）与最小跳动门槛（`2 * tick_size`）的最大值；在收回确认分支与 `WATCH` 候选项筛选中调用同一判定逻辑，未达标时保留 `forming` 状态而不消耗边界。
  - **Base Duration** 固定计算为 `first_pivot` 日期至 `breakdown_start_date` 的自然日差；根据当前周期（`1d` 或 `1w`）自动选用对应上下限。未满最小周期的跌破跳过而不消耗该 **Support Floor**；超出最大周期的跌破标记 `base_duration_exceeded` 消耗退出；`WATCH` 候选项同样受此周期上下限约束。
  - 证据载荷中同步记录实际生效的 `min_breakdown_depth_ratio` 与 `base_duration_days`，便于前端详情与回测诊断审计。
- **品种与冷却策略**：股票与 ETF 完全共用上述识别参数，不做分品种差异化门槛；识别层不添加同标的 30 天硬冷却，完整保留二次洗盘机会。
- **架构决策记录（ADR）评估**：上述参数均属于可配置识别门槛，完全延续现有“独立水平 **Support Floor** + 固定 `-8% / +20%` 目标”架构（与既有 ADR 0001 一致），无需新建 ADR。

## Testing Decisions

好的测试只验证外部可观测行为（输入 K 线序列与配置，断言发射的信号、状态、证据与 `WATCH` 决策），不绑定内部数据结构或私有方法实现。本特性的测试直接复用现有最高层测试接缝（Seam）：

1. **因果历史识别接缝（主接缝 — 日线与周线）**：
   - 通过具名实验配置包裹日线与周线全历史因果识别入口，构造边界合成 K 线覆盖：
     - 最小破底深度临界值（恰好低于 `2%` / `3%` 被回退回 `forming` 且不消耗地板，随后同地板出现更深跌破并收回时仍可正常触发）；
     - 日线 **Base Duration** 下限（`< 30` 天跌破跳过且不消耗、补足 `>= 30` 天后再跌破可触发）与上限（`> 365` 天跌破被消耗拒绝）；
     - 周线 **Base Duration** 下限（`< 60` 天）与上限（`> 730` 天）；
     - 前缀因果一致性（截断到信号日与全量历史跑出的信号日期、位置与证据完全一致）；
     - 缓存键隔离（基线、`2%` 档、`3%` 档缓存键互不冲突）与真实标的不变量校验（验证信号均满足严格触线走廊与新门槛）。
2. **市场扫描 `WATCH` 决策接缝**：
   - 通过扫描决策入口校验正在收回通道中的候选形态：当 `close > floor` 但破底深度低于 `min_breakdown_depth` 或 **Base Duration** 超出 `[min, max]` 区间时，决策不得返回 `WATCH`。
3. **1,000 标的对照回测接缝（消融验收）**：
   - 通过全市场日线研究回测入口运行 `support_spring` 单形态对照实验，以现行生产 `0.50×ATR` 严格走廊基线为对照，输出 `2%` 档与 `3%` 档在全样本、股票池（800 只）与 ETF 池（200 只）上的胜率、盈亏比、净收益、最大回撤与收益/回撤比中文对比报告。
4. **既有参考（Prior Art）**：
   - 沿用代码库中现有的合成几何边界测试、回抽缓冲因果测试以及市场扫描 `WATCH` 门控测试模式。

## Out of Scope

- **整理区上缘（`Consolidation Ceiling`）**：经实证 `< 6%` 窄箱体仅占 `1.2%` 且表现良好，且用户明确不需要仅用于前端展示的上缘标注，本轮不引入整理区上缘计算或箱高过滤。
- **同标的短期信号冷却（30 天去重）**：实证显示 `<= 30` 天重复信号 PF 高达 `1.872`，本轮不在识别层做冷却或去重。
- **P2 止损/止盈与执行层改动**：不调整固定 `-8%` 止损、`+20%` 止盈及双轨持仓逻辑，不引入结构低点动态止损或上缘跟踪停利。
- **ETF 独立门控或关闭**：本轮不对 ETF 单独设高门槛或关闭 ETF 破底翻。
- **P3 成交量确认**：受限于本地历史库量能与复权口径尚未完成全市场核验，本轮不接入成交量门控。
- **提前切换生产默认配置**：在 1,000 标的 `2%` vs `3%` 消融报告产出并由用户拍板前，不修改生产默认配置。

## Further Notes

- **实证依据（基于已上线的 `0.50×ATR` 严格走廊 8,225 笔基线）**：
  - 破底深度分桶：`< 1.5%`（228 笔，PF `1.005`）、`1.5%–2%`（450 笔，PF `1.413`，其中 ETF `< 2%` 共 91 笔 PF `0.804`、净亏 `-¥94,450`）、`2%–3%`（1,275 笔，PF `1.269`）、`3%–4%`（1,217 笔，PF `1.563`）、`>= 4%`（5,055 笔，PF `1.702`）。
  - 筑底周期分桶（`first_touch -> breakdown_start`）：`< 30d`（96 笔，PF `1.070`）、`30–89d`（2,481 笔，PF `1.627`）、`90–179d`（2,439 笔，PF `1.675`）、`180–364d`（1,664 笔，PF `1.637`）、`>= 365d`（1,545 笔，PF `1.304`）。
  - 同标的复发分桶：`<= 30d` 重复（312 笔，PF `1.872`）、`31–90d` 重复（1,109 笔，PF `1.842`）、`> 90d` 或首次（6,804 笔，PF `1.520`）。
  - 整理箱体高度抽样（n=2,008）：`< 6%` 仅 25 笔（`1.2%`），PF `1.864`。
- **后续上线路径**：用户审阅 `2%` vs `3%` 中文消融报告并选定档位后，再将其合入生产默认配置、补充全形态联合验证并重启本地在线服务。
