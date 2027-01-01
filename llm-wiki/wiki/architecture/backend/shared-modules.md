---
title: 后端共享模块与规则目录
type: module
updated: 2026-12-31
sources:
  - caisen/__init__.py
  - caisen/indicators.py
  - caisen/pivots.py
  - caisen/schemas.py
  - caisen/rules/catalog.py
  - caisen/rules/patterns.v2.json
  - caisen/research_config.py
  - caisen/migration.py
  - caisen/runtime_identity.py
  - caisen/paired_replay.py
  - caisen/cli.py
---

# 后端共享模块与规则目录

## 一句话摘要

除后端深模块外，`caisen/` 顶层还包含指标/拐点/数据模型、机器可读规则目录、实验配置、迁移状态、源身份、配对回放审计与命令行入口 `caisen/cli.py`。

## 规则目录（`caisen/rules/`）

- `catalog.py:load_rule_catalog()` 默认读取 `caisen/rules/patterns.v2.json` 并调用 `validate_rule_catalog`：
  - 顶层 `rule_set_version`（当前 `caisen-rules-v7`）、`patterns` 非空、`rule_id` 唯一；
  - 每条规则校验 `name`、`direction`、`audit_status="included"`、`topology`、`lifecycle`、`volume`、`targets`（`formula_id` 白名单与 `available_after`）、`source_refs`（页码、figure、verified）；
  - 校验失败抛 `RuleCatalogError` 带字段路径。
- `patterns.v2.json` 除 10 条规则外包含 `main_structure_extension`（主结构参数，由 `main_bottoms.py` 读取为 `MAIN_RULES`）。
- `patterns.v1.json` 为旧版本文件，当前默认读取 `patterns.v2.json`。

## 指标、拐点与数据模型

- `indicators.py`：`atr(bars, period=14)`（Wilder 因果 ewm）、`volume_ratio(bars, index, lookback=20)`。
- `pivots.py`：`detect_pivots(bars, radius=2, atr_multiple=1.0)`，右侧确认的局部摆动高低点。
- `schemas.py`：`Pivot` 与 `Pattern` dataclass；`Pattern` 默认 `rule_version="caisen-v17"`、`source_rule_version="caisen-rules-v7"`。
- `caisen/__init__.py`：`__version__ = "0.9.0"`、`RULE_VERSION = "caisen-v17"`。

## 实验与版本元数据

- `research_config.py:RecognitionExperimentConfig`：识别实验参数集合；`PRODUCTION_SCAN_PATTERN_TYPES = ("pure_neckline_bottom", "support_spring", "bull_flag", "triangle_bottom", "triangle_top")`；`MARKET_RECOGNITION_EXPERIMENT = "unified_bull_flag_market"`；`UNIFIED_BULL_FLAG_EXPERIMENTS` 含 6 个 profile；`pure_neckline_min_departure_atr`、`pure_neckline_min_gap_span_ratio` 字段与合法性校验（finite >0；ratio ∈ [0,1)）；`cache_key()` 生成确定性配置键。
- `resolve_named_experiment(name)` 解析命名配置（`"baseline"` → 默认配置）；`recognition_experiment(config)` contextmanager 安装当前配置。
- `migration.py`：`SUPPORTED_NEW_PATH_TYPES = ("triangle_bottom", "pure_neckline_bottom", "bull_flag", "support_spring", "triangle_top")`；`migration_status()` 列出规则目录各条目迁移状态（`engine="causal_main_structure_v1"`）。
- `runtime_identity.py:capture_source_identity()`：通过 git 获取工作树 HEAD 与 dirty 状态；模块加载时生成 `LOADED_SOURCE_IDENTITY`。
- `paired_replay.py`：`production_v8` 与 `frozen_confirmation` 配对回放审计/汇总（只汇总不运行识别）。
- `caisen/cli.py`：`python -m caisen.cli` 入口（见 [颈线提醒池与飞书推送](../../domain/neckline-alerts.md) 与 [收盘流水线与提醒发布](../../flows/close-pipeline-and-alerts.md)）。

## 测试与出处

- `tests/test_decision.py`、`tests/test_patterns.py`、`tests/test_migration.py`、`tests/test_paired_replay.py`、`tests/test_market.py`、`tests/test_pure_neckline.py`、`tests/critical/test_rule_catalog.py`。
