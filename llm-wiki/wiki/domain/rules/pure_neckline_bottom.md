---
title: 生产形态 pure_neckline_bottom（纯颈线大底）
type: rule
updated: 2026-12-31
sources:
  - caisen/pattern_engine/pure_neckline.py
  - caisen/_accel.c
  - caisen/_accel.py
  - caisen/pattern_engine/compute_adapter.py
  - caisen/pattern_engine/main_bottoms.py
  - caisen/pattern_engine/primitives.py
  - caisen/pattern_engine/session.py
  - caisen/research_config.py
  - caisen/plans.py
  - caisen/backtest/adapter.py
  - docs/adr/0001-max-touch-corridor-neckline-search.md
  - docs/adr/0011-main-structure-scope-and-remove-nested-suppression.md
  - docs/adr/0012-confirmed-structure-exit-floor-and-main-bottom-one-atr.md
  - tests/test_pure_neckline.py
  - tests/test_main_bottom_structure_exit.py
---

# pure_neckline_bottom（纯颈线大底）

## 定义与定位

- 引擎形态标签，**不属于**书本 10 条规则目录；生产 **Main Structure** 之一（ADR 0011）。
- 核心思想：在 5 年日线 / 10 年周线窗口内寻找被至少 3 个独立压力触点验证的颈线；压力触点来自 **Pressure Pivot**（2 ATR 反转确认）与其 **Supply Corridor**（实体顶到最高价区间）；颈线采用 **Max-Touch High-Tip Fit** 全局拟合（ADR 0001）。

## 当前系统实现（生产默认启用）

- 代码：`caisen/pattern_engine/pure_neckline.py:PureNecklineTracker`（`on_bar`、`refresh_candidates`、`_refresh_candidates_max_touch`、`check_breakout`、`_advance_confirmed`、`export_forming_patterns`），由 `DailyRecognitionSession` 驱动。
- 关键参数（当前 market profile 继承 v6/v7/v8）：
  - 最小独立测试数 3；结构时长 ≥6 个月（周线 12 个月）；右半段内部触点要求（位置 0.50–1.0）；最后触点年龄 ≤180 天；
  - 独立触点：基础最小间隔为 daily `10` 交易日 / weekly `2` 周；生产 `unified_bull_flag_market` 通过 `pure_neckline_min_gap_span_ratio=0.10` 将有效最小间隔设为 `eff_gap = max(base_min_gap, int(0.10 × span_bars))`（`span_bars = last_match_index - first_match_index` 为首末匹配触点的 K 线索引跨度，日/周线均生效；旧预设保持 `0.0`），期间价格离颈线 ≥`1.5 ATR`（生产 `unified_bull_flag_market` 通过 `pure_neckline_min_departure_atr=1.5` 启用；旧预设及 `patterns.v2.json` 保持 `1.0 ATR`）；
  - C99 加速一致性：`caisen/_accel.c` 的 `discover_max_touch_sets` 与 `discover_and_solve_cached` 两处分组循环均接收 `min_departure_atr` 与 `min_gap_span_ratio`，与 `pure_neckline.py` 的纯 Python fallback 保持一致；
  - **Body-Strict Coverage**：形成期每根实体顶 ≤ 颈线 + 容差（`max(2 tick, 0.5 ATR)`）；
  - **Wick Piercing Cap**：影线穿透不限根数，但单根上影超出颈线 ≤ `max(2 tick, 1.0×当根 ATR)`；
  - 年化斜率：`[-25%/年, +5%/年]`，累计 `[-35%, +8%]`，不强制折平；
  - 低位：全历史位置 ≤0.35 **或** 2 年回撤 ≥0.40；相对颈线高度 0.15–0.60；
  - 拟合：凸多边形/切割平面 QP 最小化加权到各触点最高价的距离，保持所有触点；C 核不可用时回退纯 Python。
- 确认：冻结颈线（最后一个支持触点的确认 bar）后，首次收盘 > 投影颈线 + `max(2 tick, 1.0×前 ATR14)` 即 `Buffered Breakout`；确认价冻结，等待期间跌回取消并重试；同结构等价冻结颈线被 **Consumed Boundary Phase** 消耗，不再重复发信号。

## 决策 / 目标 / 退出

- **目标**：确认时 `height = max(0, 冻结颈线(首低点) − base_low)`；`targets = [确认收盘 + height, 确认收盘 + 2×height]`，计划/回测取第一目标。
- **固定止损**：实际成交价 −8%。
- **确认后结构退出**（ADR 0012）：
  - 识别/扫描/计划 floor = 确认日收盘 ×0.85；固定回测 floor = 实际入场成交价 ×0.92（8% 止损位）；
  - 动态退出 = 冻结颈线投影 − `2.5×前 ATR14`；有效阈值 = `max(动态, floor)`；
  - 收盘低于阈值触发失效；固定回测次日开盘执行（盘中止损/止盈优先；跳空低于止损价时由 `stop_loss` 替代）。
- 代码常量：`PURE_NECKLINE_INVALIDATION_ATR_MULTIPLE=2.5`、`CONFIRMED_STRUCTURE_EXIT_FLOOR_FRACTION=0.85`（`primitives.py`）、`primitives.build_main_bottom_dynamic_exit`、`plans.build_trade_plan`、`backtrader_adapter._advance_position_at_close`。

## 现状与差异

- `forming` 形态的 `export_forming_patterns` 会写入 tentative targets 到证据中（`available=bool(targets)`），但交易计划只对 confirmed 形态生成，未确认形态不参与决策。
- 同结构不同颈线/新锚点仍可独立确认；不再有嵌套子形态抑制（ADR 0011）。
- 一些文档（`docs/neckline-selection-v2.md`、`docs/neckline-envelope-v7.md`）的版本号已落后，实际规则版本来自 `patterns.v2.json:main_structure_extension`（`caisen-main-bottoms-v17-relative-neckline-height-100` 等）。

## 测试与出处

- `tests/test_pure_neckline.py`（全部阈值、QP 最优、前缀因果、scan/watch/backtest、2.5 ATR 失效）、`tests/test_main_bottom_structure_exit.py`、`tests/test_confirmed_structure_exit_regressions.py`、`tests/test_pure_neckline` 相关接口测试、`tests/critical/test_daily_incremental_guards.py`、`tests/critical/test_accel_parity.py`。
