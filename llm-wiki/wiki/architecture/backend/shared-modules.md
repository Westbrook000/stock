---
title: 后端共享模块与规则目录
type: module
updated: 2026-12-24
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
---

# 后端共享模块与规则目录

## 一句话摘要

除六大深模块外，`caisen/` 顶层还包含指标/拐点/数据模型、机器可读规则目录、实验配置、迁移状态、源身份与配对回放审计。 

## 规则目录（`caisen/rules/`）

- `catalog.py:load_rule_catalog()` 默认读取 `caisen/rules/patterns.v2.json` 并严格校验：
  - 顶层 `rule_set_version`（当前 `caisen-rules-v7`）、`patterns` 非空、`rule_id` 唯一；
  - 每条规则必填 `name`、`direction`（bullish/bearish）、`audit_status="included"`、`topology`、`lifecycle`、`volume`、`targets`（`formula_id` 白名单与 `available_after`）、`source_refs`（页码、figure、verified）；
  - 校验失败抛 `RuleCatalogError`，带字段路径。
- `patterns.v2.json` 除 10 条规则外还包含 `main_structure_extension`：主结构识别参数（时间窗口、多尺度 pivot、颈线测试、斜率、突破缓冲、低位置、volume support ratio 等），由 `main_bottoms.py` 读取为 `MAIN_RULES`。
- 另存在 `patterns.v1.json`，不是默认读取路径。

## 指标、拐点与数据模型

- `indicators.py`：`atr(bars, period=14)`（Wilder，因果 ewm）、`volume_ratio(bars, index, lookback=20)`。
- `pivots.py`：`detect_pivots(bars, radius=2, atr_multiple=1.0)`，需要右侧确认的局部摆动高低点（`Pivot` 带 `confirmed_at/confirmed_date`）。
- `schemas.py`：`Pivot` 与 `Pattern` dataclass；`Pattern` 默认 `rule_version="caisen-v17"`、`source_rule_version="caisen-rules-v7"`，`to_dict()` 序列化。
- `caisen/__init__.py`：`__version__ = "0.9.0"`、`RULE_VERSION = "caisen-v17"`。

## 实验与版本元数据

- `research_config.py:RecognitionExperimentConfig`：识别实验参数集合，`cache_key()` 生成确定性配置键；`PRODUCTION_SCAN_PATTERN_TYPES = ("pure_neckline_bottom", "support_spring", "bull_flag", "triangle_bottom", "triangle_top")`，`MARKET_RECOGNITION_EXPERIMENT = "unified_bull_flag_market"`，`UNIFIED_BULL_FLAG_EXPERIMENTS` 列出可选实验。
- `resolve_named_experiment(name)` 解析实验名/别名（`"baseline"` → 默认）；`recognition_experiment(config)` contextmanager 安装当前配置。
- `migration.py`：`SUPPORTED_NEW_PATH_TYPES = ("triangle_bottom", "pure_neckline_bottom", "bull_flag", "support_spring", "triangle_top")`；`migration_status()` 列出规则目录各家族的迁移状态。
- `runtime_identity.py:capture_source_identity()`：通过 git 获取当前工作树 HEAD 与 dirty 状态，模块加载时生成 `LOADED_SOURCE_IDENTITY`；健康检查与扫描/回测版本元数据使用。
- `paired_replay.py`：`production_v8` 与 `frozen_confirmation` 两个变体的配对回放审计/汇总；只做汇总不运行识别。

## 现状与差异

- `pyproject.toml` 的 ruff/pyright 忽略列表仍引用已不存在的 `caisen/daily_incremental.py` 等历史 shim；等价增量识别已收敛到 `caisen/pattern_engine/session.py`。
- 规则目录的 `rule_set_version` 是 `caisen-rules-v7`，但 `docs/rule-cards.md` 正文写「以 `patterns.v2.json` 的 `caisen-rules-v6` 为准」，属于文档标签过时（见 [规则总览](../../domain/rules-overview.md)）。

## 测试与出处

- `tests/test_decision.py`、`tests/test_patterns.py`、`tests/test_migration.py`、`tests/test_paired_replay.py`、`tests/test_market.py`、`tests/test_pure_neckline.py` 等。
