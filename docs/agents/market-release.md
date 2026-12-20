# 市场扫描发布验收

本机 `127.0.0.1:8301` 由 `state/market-releases/active-service.json` 指向的独立发布工作树提供服务，不读取开发工作树。

市场扫描、识别、决策、API 或页面改动要让本地可见，必须在提交完成后串行走发布入口，完成千标回测验收并重启服务：

```sh
.venv/bin/python scripts/release_market_scan.py --ref HEAD --snapshot-root /path/to/frozen/snapshot --workers 8
```

结束前核对 `active-service.json` 的 `commit` 与目标提交一致；若尚未发布，必须明确告知用户本地服务仍是旧版本。

本地与 CI 测试统一入口为 `scripts/check_tests.sh`；远程 `main` 应把 `Caisen tests` 设为必需状态检查。
