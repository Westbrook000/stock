---
title: 运维总览
type: overview
updated: 2026-12-31
sources:
  - README.md
  - AGENTS.md
  - scripts/check_tests.sh
  - scripts/release_market_scan.py
  - scripts/serve.py
  - scripts/daily_refresh.py
  - caisen/cli.py
---

# 运维总览

## 一句话摘要

本目录覆盖本地工作台的环境启动、测试门禁、发布流程、数据口径与排障；命令与规则以脚本和 `AGENTS.md` 为准。

## 页面

- [环境准备与启动](setup-and-startup.md)：uv/npm/PostgreSQL 初始化、服务启动、环境变量、worktree bootstrap、CLI 入口。
- [检查与测试门禁](checks-and-tests.md)：`scripts/check_tests.sh` 步骤、CI、pre-push、PostgreSQL 测试库与 wiki 独立检查。
- [本机发布与 live 服务](release-and-live-service.md)：`scripts/release_market_scan.py` 的 1000 账户验收、复用已有回测、切换服务与 `active-service.json` 核对。
- [数据口径与验证边界](data-and-validation.md)：行情刷新限制、周线日历、因果性与冻结快照。
- [常见排障](troubleshooting.md)：常见问题与处理方式。

## 相关文档

- 提醒池/飞书与收盘流水线：见 [颈线提醒池与飞书推送](../domain/neckline-alerts.md)、[收盘流水线与提醒发布](../flows/close-pipeline-and-alerts.md)。
- `AGENTS.md` 要求页面/API 改动后通过发布入口重启服务，并核对本地 live 服务 commit；开发工作树不会自动反映到 8301。
