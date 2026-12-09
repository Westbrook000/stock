#!/usr/bin/env python3
"""Validate and summarize the three frozen-data breakout replay variants."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from caisen.paired_replay import (VARIANT_NAMES, compact_pattern_history,
                                  summarize_paired_replay)  # noqa: E402


def _canonical_sha256(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_input_snapshot(snapshot_root):
    root = Path(snapshot_root).resolve()
    manifest_path = root / "snapshot-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    universe_path = root / "universe.json"
    universe = json.loads(universe_path.read_text(encoding="utf-8"))
    if len(universe.get("stocks", ())) != 800 or len(universe.get("etfs", ())) != 200:
        raise ValueError("frozen universe must contain 800 stocks and 200 ETFs")
    expected = {"universe.json", "caisen-system/config/instruments.json"}
    expected.update("data/stocks/%s.csv" % code for code in universe["stocks"])
    expected.update("data/etfs/%s.csv" % code for code in universe["etfs"])
    if set(manifest.get("files", {})) != expected or len(expected) != 1002:
        raise ValueError("snapshot manifest is incomplete or has unexpected files")
    for relative, digest in manifest["files"].items():
        path = PurePosixPath(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("snapshot contains an unsafe path")
        file_path = root.joinpath(*path.parts)
        if not file_path.is_file() or _sha256_file(file_path) != digest:
            raise ValueError("snapshot hash mismatch: %s" % relative)
    return root, manifest, universe, _sha256_file(manifest_path)


def _load_variant(name, report_dir, snapshot_root, snapshot_manifest, snapshot_hash,
                  universe, cutoff):
    report_dir = Path(report_dir).resolve()
    summary = json.loads((report_dir / "daily-research.json").read_text(encoding="utf-8"))
    manifest_path = report_dir / "run-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if summary.get("status") != "complete" or manifest.get("status") != "complete":
        raise ValueError("%s run is not complete" % name)
    if summary.get("date_to") != cutoff:
        raise ValueError("%s cutoff does not match frozen snapshot" % name)
    if name == "production_v8" and manifest.get("run_id") != snapshot_manifest.get("reference_run_id"):
        raise ValueError("production_v8 is not the run referenced by the snapshot")
    embedded_snapshot = manifest.get("input_snapshot")
    if embedded_snapshot and embedded_snapshot.get("manifest_sha256") != snapshot_hash:
        raise ValueError("%s was run with a different input snapshot" % name)

    accounts = []
    rows = summary.get("account_summaries", [])
    if len(rows) != 1000:
        raise ValueError("%s account count is not 1000" % name)
    for row in rows:
        account_path = Path(row.get("account_json") or "")
        if not account_path.is_absolute():
            account_path = report_dir / account_path
        if not account_path.is_file():
            account_path = report_dir / "accounts" / ("%s-%s.json" % (row["kind"], row["code"]))
        account = json.loads(account_path.read_text(encoding="utf-8"))
        if account.get("status") != "complete":
            raise ValueError("%s has incomplete account %s:%s" % (name, row["kind"], row["code"]))
        relative = "data/%s/%s.csv" % ("stocks" if row["kind"] == "stock" else "etfs", row["code"])
        stat = (snapshot_root / relative).stat()
        expected_revision = "mtime_ns:%d,size:%d" % (stat.st_mtime_ns, stat.st_size)
        provenance = account.get("provenance", {})
        last_date = provenance.get("used_last_date")
        if (provenance.get("data_revision") != expected_revision
                or not last_date or str(last_date)[:10] > cutoff
                or int(provenance.get("normalized_rows", 0)) <= 0):
            raise ValueError("%s data version or cutoff mismatch for %s:%s" %
                             (name, row["kind"], row["code"]))
        compact_signals = []
        for signal in account.get("signals", ()) or ():
            patterns = []
            for pattern in signal.get("patterns", ()) or ():
                compact = compact_pattern_history(pattern)
                if compact is not None:
                    patterns.append(compact)
            single = signal.get("pattern")
            if isinstance(single, dict) and single.get("pattern_id") and not any(
                    pattern["pattern_id"] == str(single["pattern_id"]) for pattern in patterns):
                compact = compact_pattern_history(single)
                if compact is not None:
                    patterns.append(compact)
            compact_signals.append({"code": str(account["code"]),
                                    "signal_date": signal.get("signal_date"),
                                    "primary_pattern_id": signal.get("primary_pattern_id"),
                                    "pattern_ids": list(signal.get("pattern_ids", ()) or ()),
                                    "patterns": patterns})
        accounts.append({"code": str(account["code"]),
                         "starting_cash": float(account.get("starting_cash", 100000.0)),
                         "signals": compact_signals,
                         "patterns": [compact for pattern in account.get("patterns", ()) or ()
                                      if (compact := compact_pattern_history(pattern)) is not None],
                         "trades": [{key: trade.get(key) for key in
                                     ("pnl", "pattern_ids", "pattern_types")}
                                    for trade in account.get("trades", ()) or ()],
                         "daily_equity": [{key: point[key] for key in ("date", "equity")
                                           if key in point}
                                          for point in account.get("daily_equity", ()) or ()]})

    trading = manifest.get("trading_rules") or {}
    execution_fields = ("initial_cash_per_symbol", "lot_size", "stop_fraction", "commission",
                        "slippage", "end_of_period_close", "t_plus_one")
    # Target activation is a deliberate variant under study, so it is excluded
    # from the common fill/execution identity.
    execution_identity = {key: trading.get(key) for key in execution_fields}
    return {"metadata": {"data_fingerprint": snapshot_hash,
                         "universe_fingerprint": _canonical_sha256(universe),
                         "data_cutoff": cutoff,
                         "execution_fingerprint": _canonical_sha256(execution_identity)},
            "accounts": accounts,
            "event_history_available": bool((manifest.get("parameters") or {}).get(
                "include_pattern_history", False)),
            "timings": summary.get("timings") or {},
            "run_id": manifest.get("run_id"),
            "engine_version": manifest.get("engine_version"),
            "source_rule_version": manifest.get("source_rule_version"),
            "recognition_rules": manifest.get("recognition_rules"),
            "trading_rules": trading}


def _render_markdown(report, runs):
    lines = ["# 配对突破确认回放", "",
             "固定输入、截止日及撮合成本/止损规则一致；目标启用规则属于被比较的策略差异。",
             "仅用于研究，不代表参数已获准进入生产。", "",
             "## 数据与完成性", "",
             "- 冻结行情：`%s`" % report["paired_identity"]["data_fingerprint"],
             "- 冻结 Universe：`%s`" % report["paired_identity"]["universe_fingerprint"],
             "- 截止日：`%s`" % report["paired_identity"]["data_cutoff"],
             "- 每套账户数：%d（要求 1000 个账户均完成）" % report["paired_account_count"],
             "", "## 组合结果", "",
             "| 口径 | 成交 | 胜率 | 净收益 | PF | 最大回撤 | 同日冲突 | 总耗时（秒） |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in VARIANT_NAMES:
        summary = report["variants"][name]
        metrics = summary["trade_metrics"]
        runtime = runs[name].get("timings", {}).get("total_seconds")
        fmt = lambda value: "—" if value is None else ("%.4f" % value if isinstance(value, float) else str(value))
        lines.append("| %s | %d | %s | %s | %s | %s | %d | %s |" %
                     (name, metrics["trade_count"], fmt(metrics["win_rate"]),
                      fmt(metrics["net_pnl"]), fmt(metrics["profit_factor"]),
                      fmt(metrics["maximum_drawdown"]), summary["same_day_conflict_count"],
                      fmt(runtime)))
    lines.extend(["", "## 按形态的确认事件", ""])
    if any(not report["variants"][name]["event_history_available"] for name in VARIANT_NAMES):
        lines.extend(["V8 原始账户未保存待确认尝试历史；该口径的确认数由已发出的确认信号计数，尝试、取消、失效和到期记为未记录。", ""])
    lines.extend([
                  "| 口径 | 形态 | 发出信号 | 启动尝试 | 确认 | 取消 | 结构失效 | 到期 | 平均等待 K 线 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for name in VARIANT_NAMES:
        for pattern_type, counts in sorted(report["variants"][name]["pattern_events"].items()):
            count = lambda value: "—" if value is None else str(value)
            lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" %
                         (name, pattern_type, count(counts["signal_count"]),
                          count(counts["attempt_started"]), count(counts["confirmed"]),
                          count(counts["cancelled"]), count(counts["invalidated"]),
                          count(counts["expired"]), fmt(counts["mean_wait_bars"])))
    lines.extend(["", "## 同日冲突", "",
                  "保留冲突的每个形态快照与被选主形态 ID；完整 JSON 中含各项明细。", "",
                  "## 因果检查", "",
                  "确认日期和形态事件日期必须不晚于各自信号日期。", ""])
    for name in VARIANT_NAMES:
        lines.append("- %s：%d 个未来事件/确认日期" %
                     (name, report["variants"][name]["causality_violation_count"]))
    lines.extend(["",
                  "## 可复查性", "",
                  "报告生成器逐文件校验快照 SHA256，逐账户核对数据 mtime/size 修订、截止日、Universe 和完成状态。",
                  "每套口径的引擎、规则、撮合身份、运行时间和账户统计保存在相邻 JSON。", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--production-v8", type=Path, required=True)
    parser.add_argument("--frozen-confirmation", type=Path, required=True)
    parser.add_argument("--frozen-confirmation-flag", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    snapshot_root, snapshot_manifest, universe, snapshot_hash = verify_input_snapshot(args.snapshot)
    cutoff = snapshot_manifest["date_to"]
    report_dirs = dict(zip(VARIANT_NAMES, (args.production_v8, args.frozen_confirmation,
                                          args.frozen_confirmation_flag)))
    runs = {name: _load_variant(name, path, snapshot_root, snapshot_manifest,
                                snapshot_hash, universe, cutoff)
            for name, path in report_dirs.items()}
    result = summarize_paired_replay(runs)
    result.update({"input_snapshot_id": snapshot_manifest["id"],
                   "input_snapshot_manifest_sha256": snapshot_hash,
                   "variant_metadata": {name: {key: run[key] for key in (
                       "run_id", "engine_version", "source_rule_version", "recognition_rules",
                       "trading_rules", "timings")} for name, run in runs.items()}})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "paired-replay.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "paired-replay.md").write_text(_render_markdown(result, runs), encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(args.output),
                      "account_count": result["paired_account_count"],
                      "snapshot_manifest_sha256": snapshot_hash}, ensure_ascii=False))


if __name__ == "__main__":
    main()
