---
title: 形态识别引擎（caisen/pattern_engine）
type: module
updated: 2026-12-24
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
---

# 形态识别引擎（`caisen/pattern_engine/`）

## 一句话摘要

因果、逐 bar 增量的形态识别核心：共享几何/ATR/覆盖原语，冻结边界与确认尝试生命周期，`DailyRecognitionSession` 驱动纯颈线大底、Support Spring、下飘旗形与收敛三角形等识别器；C99 加速层隔离在 `ComputeKernelAdapter` 之后。

## 核心入口（`session.py`）

- `DailyRecognitionSession`：按当前 `RecognitionExperimentConfig` 的开关启用 `PureNecklineTracker`、`SupportSpringTracker`、`PolePatternTracker` 和主结构识别；维护逐 bar 的 pivots、ATR、活跃/退役形态、consumed boundary phase、信号去重。
- 关键方法 `append_bar(bar)` 返回当日 signal 列表；signal 包含 `primary_pattern_id`、`pattern_ids`、`patterns`、标签与版本信息，`entry_date` 在 replay 中填为下一 bar 日期。
- 公共 replay：`recognize_daily_history` / `recognize_weekly_history`（返回 `patterns`、`signals`、`performance`、`latest_bar`），`generate_daily_signals*` 兼容入口。
- 常量：`ENGINE_VERSION = "caisen-joint-pattern-session-v14-triangle-first-upper-touch"`、`SOURCE_RULE_VERSION = MAIN_RULES["source_rule_version"]`。
- 因果性：未来 K 线不能改写过去已知的拐点与确认事件；周线只把已核验完整周计入正式 bars。

## 识别器与共享模块

| 模块 | 职责 |
|---|---|
| `pure_neckline.py` | `PureNecklineTracker`：纯颈线大底（Main Structure）；Max-Touch / 高位尖点拟合、body-strict 覆盖、wick cap、斜率与低位过滤；确认后动态结构退出（2.5×prev ATR 与确认日 close×0.85 floor 取 max，ADR 0012） |
| `support_spring.py` | `SupportSpringTracker`：水平支撑底破底翻；`support_floor` 触点拟合、破底深度与回收窗口、`fixed_20pct_entry_target` 固定 +20% 目标（ADR 0001） |
| `pole_patterns.py` | `PolePatternTracker`：旗杆/Parallel Flag Channel（`fit_parallel_flag_channel*`）、收敛三角形（`fit_converging_triangle`）、统一 `bull_flag`（ADR 0005）；前高确认后解锁等幅目标 |
| `main_bottoms.py` | `detect_main_bottoms` 等：多尺度主结构检测、颈线测试/斜率/覆盖检查、`link_main_bottom_children` 兼容 seam（已无嵌套抑制，ADR 0011） |
| `structure_boundary.py` | `FrozenBoundary`、`FrozenConfirmationAttempt`、`start_confirmation_attempt` / `advance_confirmation_attempt`、`first_buffered_crossing`、`attach_joint_lifecycle`、`confirmation_snapshot`；生命周期 schema `joint-pattern-instance-v4` |
| `primitives.py` | ATR 缓冲、无效化参考、结构退出 floor、日期工具、凸多边形/切割平面 QP、区间极值与覆盖前缀等纯函数 |
| `compute_adapter.py` | `ComputeKernel` Protocol、`ComputeKernelAdapter`（优先 C 核，回退 `PurePythonComputeKernel`）、`default_compute_kernel` |
| `patterns.py` | `BOOK_PATTERNS` / `PATTERN_LABELS`、`detect_patterns`（旧批量/书内 12 家族兼容路径）、`current_pattern_snapshot` |
| `contracts.py` | 识别会话/批量识别器的 Protocol 定义 |

## C99 加速接缝

- `caisen/_accel.c` 与 `caisen/_accel.py`（ctypes）：提供 Max-Touch 候选发现/求解、高位尖点 cutting-plane、三角形候选等；`.so` 缺失或过期时懒编译（`clang`/`gcc -O3 -march=native -fno-fast-math -std=c99`），`CAISEN_DISABLE_ACCEL=1` 可禁用。
- ADR 0010：识别器只通过 `default_compute_kernel` 访问加速，数值需与纯 Python 参考实现严格一致（parity 测试）。

## 现状与差异

- `contracts.py:RecognitionSession` 声明 `step`/`run_to_end`，而 `DailyRecognitionSession` 实际提供 `append_bar` 与 replay 生成器，接口名未完全对齐。
- `detect_patterns` 旧路径仍保留 W/M/头肩/三角等批量检测，但当前生产扫描与分析走 `DailyRecognitionSession` 的因果增量路径（`caisen/migration.py` 中 `SUPPORTED_NEW_PATH_TYPES`）。
- 生产默认启用形态与规则目录 10 条规则并不一一对应：见 [规则总览](../../domain/rules-overview.md)。

## 测试与出处

- `tests/test_pure_neckline.py`、`tests/test_support_spring.py`、`tests/test_unified_bull_flag.py`、`tests/test_triangle_top.py`、`tests/test_main_bottoms.py`、`tests/test_structure_boundary.py`、`tests/test_pole_touch_ranked_rails.py`、`tests/test_pattern_engine_compute_adapter.py`、`tests/critical/`（因果与 parity 套件）、`tests/test_neckline_*`、`tests/test_confirmed_structure_exit_regressions.py`。
