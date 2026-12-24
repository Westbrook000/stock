---
title: 运维总览
type: overview
updated: 2026-12-24
sources:
  - README.md
  - AGENTS.md
  - scripts/check_tests.sh
  - scripts/release_market_scan.py
  - scripts/serve.py
  - scripts/daily_refresh.py
---

# 运维总览

## 一句话摘要

本目录覆盖本地工作台的环境启动、测试门禁、发布流程、数据口径与排障；所有命令与规则以脚本和 `AGENTS.md` 为准。

## 页面

- [环境准备与启动](setup-and-startup.md)：uv/npm/PostgreSQL 初始化、服务启动、环境变量、worktree bootstrap。
- [检查与测试门禁](checks-and-tests.md)：`scripts/check_tests.sh` 步骤、CI、pre-push、PostgreSQL 测试库与 wiki 独立检查。
- [本机发布与 live 服务](release-and-live-service.md)：`scripts/release_market_scan.py` 的 1000 账户验收、切换服务与 `active-service.json` 核对。
- [数据口径与验证边界](data-and-validation.md)：行情刷新限制、周线日历、因果性与冻结快照。
- [常见排障与文档漂移](troubleshooting.md)：常见错误与已知过时文档/代码点。

## 现状与差异

- `AGENTS.md` 要求页面/API 改动后通过发布入口重启服务，并核对本地 live 服务 commit；开发工作树不会自动反映到 8301。
- 旧文档 `docs/agents/market-release.md`、`docs/agents/frontend-chart.md` 在当前 main 已删除，相关规则由脚本、测试与 `AGENTS.md` 继承。
