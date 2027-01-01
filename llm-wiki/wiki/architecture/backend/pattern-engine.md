---
title: 形态识别引擎（caisen/pattern_engine）
type: module
updated: 2026-12-31
sources:
  - caisen/pattern_engine/__init__.py
  - caisen/pattern_engine/session.py
  - caisen/pattern_engine/pure_neckline.py
  - caisen/pattern_engine/main_bottoms.py
  - caisen/pattern_engine/pole_patterns.py
  - caisen/pattern_engine/support_spring.py
  - caisen/pattern_engine/structure_boundary.py
  - caisen/pattern_engine/primitives.py
  - caisen/pattern_engine/compute_adapter.py
  - caisen/pattern_engine/patterns.py
  - caisen/_accel.py
  - caisen/_accel.c
---

# 形态识别引擎（`caisen/pattern_engine/`）

## 一句话摘要

因果、逐 bar 增量的形态识别核心：共享几何/ATR/覆盖原语，冻结边界与确认尝试生命周期，`DailyRecognitionSession` 驱动纯颈线大底、Support Spring、统一 Bull Flag 与收敛三角形底部识别；C99 加速层隔离在 `ComputeKernelAdapter` 之后。

## 核心入口（`session.py`）

- `DailyRecognitionSession`：按当前 `RecognitionExperimentConfig` 启用 `PureNecklineTracker`、`SupportSpringTracker`、`PolePatternTracker` 与主结构识别；维护逐 bar pivots、ATR、活跃/退役形态、consumed boundary phase 与信号去重。
- 公开方法：`append_bar(bar)` 返回当日 signal 列表；`events()`；replay 函数 `recognize_daily_history` / `recognize_weekly_history`、`_daily_history_replay`、`generate_daily_signals*`。
- signal 字段：`code/kind/signal_date/primary_pattern_id/primary_instance_id/entry_date/pattern_ids/pattern_types/pattern_labels/pattern_tags/labels/tags/pattern/patterns/engine_version/source_rule_version`；`entry_date` 由 replay 填为下一 bar 日期。
- 常量：`ENGINE_VERSION = BOUNDARY_FIRST_ENGINE_VERSION = "caisen-joint-pattern-session-v14-triangle-first-upper-touch"`、`SOURCE_RULE_VERSION = MAIN_RULES["source_rule_version"]`。
- 因果性：未来 K 线不改写过去已知拐点/冻结边界/确认事件；周线只把已核验完整周计入正式 bars。

## 识别器与共享模块

| 模块 | 职责 |
|---|---|
| `pure_neckline.py` | `PureNecklineTracker`：纯颈线大底（Main Structure）；Max-Touch / High-Tip Fit、Body-Strict 覆盖、Wick Piercing Cap、年化斜率与低位过滤；读取 `pure_neckline_min_departure_atr`（生产 market profile 1.5）与 `pure_neckline_min_gap_span_ratio`（0.10，有效最小间隔 `max(base_min_gap, int(ratio × span_bars))`）；确认后失效阈值见 ADR 0012 |
| `support_spring.py` | `SupportSpringTracker`：水平支撑底破底翻；`support_floor` 触点拟合、破底深度/基底时长/回收窗口、`fixed_20pct_entry_target` 固定 +20% 目标 |
| `pole_patterns.py` | `PolePatternTracker`：旗杆/Parallel Flag Channel（`fit_parallel_flag_channel*`）、统一 `bull_flag`（`_step_unified_flag`）与实验 `triangle_top`（`_step_triangle_top`）；前高确认后解锁等幅目标；`flag_stop_reentry` 记录 `flag_reentry` |
| `main_bottoms.py` | `detect_main_bottoms` 等：多尺度主结构检测（当前 `_make_main_pattern` 只实现 `triangle_bottom`）、颈线测试/斜率/覆盖检查、`link_main_bottom_children` 兼容 seam |
| `structure_boundary.py` | `FrozenBoundary`、`FrozenConfirmationAttempt`、确认尝试、`first_buffered_crossing`、`attach_joint_lifecycle`、`confirmation_snapshot`；生命周期 schema `joint-pattern-instance-v4` |
| `primitives.py` | ATR 缓冲、无效化参考、结构退出 floor、日期工具、凸多边形/切割平面 QP、区间极值与覆盖前缀等纯函数 |
| `compute_adapter.py` | `ComputeKernel` Protocol、`ComputeKernelAdapter`、`default_compute_kernel`；max-touch 参数（含 `min_departure_atr`、`min_gap_span_ratio`）透传到 C 核或纯 Python 核 |
| `patterns.py` | `BOOK_PATTERNS`、`LEGACY_PATTERN_LABELS`、`EXPERIMENTAL_PATTERN_LABELS`、`PATTERN_LABELS`；旧批量 `detect_patterns`；`current_pattern_snapshot` |
| `contracts.py` | 识别会话/批量识别器 Protocol 定义 |

## C99 加速接缝

- `caisen/_accel.c` 与 `caisen/_accel.py`（ctypes）：提供 max-touch 候选发现/求解、高位尖点 cutting-plane、三角形候选等；`.so` 缺失或过期时懒编译（`clang`/`gcc -O3 -march=native -fno-fast-math -std=c99`），`CAISEN_DISABLE_ACCEL=1` 可禁用。
- 新参数同步：`discover_max_touch_sets` 与 `discover_and_solve_max_touch_candidates` 的签名在 `min_departure_atr` 后包含 `min_gap_span_ratio`；C99 的 `discover_max_touch_sets` / `discover_and_solve_cached` 两处分组循环与 Python fallback 一致。
- 数值一致性由 `tests/critical/test_accel_parity.py`（含 market profile 用例）守卫。

## 测试与出处

- `tests/test_pure_neckline.py`、`tests/test_support_spring.py`、`tests/test_unified_bull_flag.py`、`tests/test_triangle_top.py`、`tests/test_main_bottoms.py`、`tests/test_structure_boundary.py`、`tests/test_pole_touch_ranked_rails.py`、`tests/test_pattern_engine_compute_adapter.py`、`tests/test_bull_flag_*`、`tests/test_confirmed_structure_exit_regressions.py`、`tests/critical/`。
