## Agent skills
### Issue tracker

Issues are tracked as local Markdown files under `.scratch/`. See `docs/agents/issue-tracker.md`.

### Domain docs

Single-context layout. See `docs/agents/domain.md`.

## Problem Solving

- 请用第一性原理分析和解决问题。

## Performance Gate

- 1000 标的全历史回测耗时阈值（60 分钟）：当 1000 只标的的全历史回测预计或实测总耗时超过 60 分钟时，必须暂停功能开发或参数调优，优先排查并优化性能瓶颈（如数据 I/O、多进程/并发策略、重复计算、热点循环等），在耗时压回 60 分钟以内（或明确记录瓶颈与优化方案）后再继续后续任务。

## Local Server

- 市场扫描/识别改动后必须重启 `serve.py`：凡是涉及市场扫描、形态识别、决策/WATCH 规则或 API 的后端代码改动完成后，必须重启本地 `scripts/serve.py`（`127.0.0.1:8301`），确保在线服务加载最新代码。
