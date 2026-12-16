"""Group metrics, HTML/JSON rendering, and run-manifest.json writing for daily research."""
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timedelta
import html
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo

from .metrics import STARTING_CASH, calculate_metrics, group_trade_metrics
from .research_benchmark import atomic_write, json_default, trade_sort_key


def account_summary_row(
    account: Mapping[str, Any],
    account_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Build compact summary row for an account persisted on disk."""
    row: dict[str, Any] = {
        key: account.get(key)
        for key in (
            "code",
            "kind",
            "status",
            "provenance",
            "metrics",
            "timings",
            "accounting_checks",
            "error",
            "strategy_version",
            "recognizer_version",
            "engine_version",
            "source_rule_version",
            "recognition_stats",
            "recognizer",
        )
    }
    row.update(
        {
            "signal_count": len(account["signals"]),
            "trade_count": len(account["trades"]),
            "starting_cash": float(account["starting_cash"]),
            "ending_equity": float(account["ending_equity"]),
            "account_json": str(Path(account_path).resolve()),
            "account_json_relative": Path(account_path).resolve().relative_to(Path(output_dir).resolve()).as_posix(),
        }
    )
    experiment = account.get("recognition_experiment")
    if experiment:
        row["recognition_experiment_id"] = experiment["experiment_id"]
        row["recognition_config"] = experiment
    return row


class AggregateEquityCurve:
    """Combine account curves with date change events in linear time."""

    @staticmethod
    def add_account(
        events: dict[str, list[float]],
        initial_cash: float,
        points: Sequence[Mapping[str, Any]],
    ) -> None:
        previous_equity = float(initial_cash)
        previous_invested = 0.0
        for point in points:
            day = str(point["date"])
            event = events.setdefault(day, [0.0, 0.0])
            equity = float(point["equity"])
            invested = float(point.get("invested_value", 0.0))
            event[0] += equity - previous_equity
            event[1] += invested - previous_invested
            previous_equity, previous_invested = equity, invested

    @staticmethod
    def build(events: Mapping[str, Sequence[float]], starting_capital: float) -> list[dict[str, Any]]:
        equity, invested = float(starting_capital), 0.0
        curve: list[dict[str, Any]] = []
        if not events:
            return curve
        day, final_day = date.fromisoformat(min(events)), date.fromisoformat(max(events))
        while day <= final_day:
            day_key = day.isoformat()
            if day_key in events:
                equity_delta, invested_delta = events[day_key]
                equity += equity_delta
                invested += invested_delta
                curve.append({"date": day_key, "equity": equity, "invested_value": invested})
            day += timedelta(days=1)
        return curve


def group_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute grouped trade metrics for a subset of trades."""
    return group_trade_metrics(rows)


def summarize_research(
    accounts: Sequence[Mapping[str, Any]],
    trades: Sequence[Mapping[str, Any]],
    capital: float,
    ending: float,
    curve: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate research summary, kind/shape groups, trades, and equity curve."""
    metrics = calculate_metrics(trades, capital, ending, curve)
    groups: dict[str, dict[str, Any]] = {"kind": {}, "shape": {}}
    for kind in ("stock", "etf"):
        rows = [trade for trade in trades if trade["kind"] == kind]
        groups["kind"][kind] = group_metrics(rows)
    shapes: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    distinct_patterns: set[tuple[Any, str]] = set()
    for trade in trades:
        tags = trade.get("pattern_tags") or [
            {"pattern_id": pid, "pattern_type": ptype}
            for pid, ptype in zip(trade.get("pattern_ids", []), trade.get("pattern_types", []))
        ]
        types = sorted({str(tag.get("pattern_type", "unknown")) for tag in tags}) or ["unknown"]
        for shape in types:
            shapes[shape].append(trade)
        for tag in tags:
            distinct_patterns.add((trade["code"], str(tag.get("pattern_id", ""))))
    for shape, rows in sorted(shapes.items()):
        groups["shape"][shape] = group_metrics(rows)
    summary = {
        **metrics,
        "account_count": len(accounts),
        "successful_account_count": sum(account.get("status") == "complete" for account in accounts),
        "failed_account_count": sum(
            account.get("status") not in ("complete", "no_data", "no_bars_before_cutoff") for account in accounts
        ),
        "no_data_account_count": sum(
            account.get("status") in ("no_data", "no_bars_before_cutoff") for account in accounts
        ),
        "signal_count": sum(int(account.get("signal_count", 0)) for account in accounts),
        "distinct_traded_patterns": len(distinct_patterns),
        "starting_capital": capital,
        "ending_equity": ending,
        "net_pnl": ending - capital,
        "note": "Overall trade totals count each executed trade once under independent per-pattern execution.",
    }
    return {"summary": summary, "groups": groups, "trades": list(trades), "daily_equity": list(curve)}


def report_html(payload: Mapping[str, Any]) -> str:
    """Render standalone HTML summary report for a completed daily research run."""
    embedded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    summary = payload["summary"]
    cards = "".join(
        "<article><b>%s</b><span>%s</span></article>" % (html.escape(str(summary[key])), html.escape(label))
        for key, label in (
            ("account_count", "账户数"),
            ("trade_count", "成交数"),
            ("cumulative_return", "累计收益率"),
            ("maximum_drawdown", "最大回撤"),
        )
    )
    return (
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>固定日线研究报告</title><style>body{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:30px auto;padding:0 16px;color:#182230;background:#f5f7fa}h1{font-size:24px}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}article,section{padding:14px;background:white;border:1px solid #dde3e9;border-radius:8px}article b{display:block;font-size:22px}section{margin-top:14px}pre{white-space:pre-wrap;overflow-wrap:anywhere}table{border-collapse:collapse;width:100%%}td,th{text-align:left;padding:7px;border-bottom:1px solid #e7eaee}</style><main><h1>固定日线研究报告</h1><p>本地固定股票与 ETF 样本；每个标的独立账户，统一报告按已完成交易汇总。</p><div class="cards">%s</div><section><h2>分组结果</h2><pre id="groups"></pre></section><section><h2>账户和数据版本</h2><div id="accounts"></div></section></main><script type="application/json" id="data">%s</script><script>const d=JSON.parse(document.getElementById('data').textContent);document.getElementById('groups').textContent=JSON.stringify(d.groups,null,2);document.getElementById('accounts').innerHTML='<table><thead><tr><th>标的</th><th>类型</th><th>状态</th><th>信号</th><th>交易</th><th>数据修订</th><th>账户文件</th></tr></thead><tbody>'+d.account_summaries.map(a=>'<tr><td>'+a.code+'</td><td>'+a.kind+'</td><td>'+a.status+'</td><td>'+a.signal_count+'</td><td>'+a.trade_count+'</td><td>'+((a.provenance||{}).data_revision||'')+'</td><td><a href="'+a.account_json_relative+'">JSON</a></td></tr>').join('')+'</tbody></table>'</script></html>"""
        % (cards, embedded)
    )


def write_research_reports(
    *,
    account_summaries: list[dict[str, Any]],
    metadata: Mapping[str, Any],
    manifest: dict[str, Any],
    progress_state: dict[str, Any],
    resolved_date_to: str,
    starting_capital: float,
    timings: dict[str, Any],
    errors: list[dict[str, Any]],
    completed: int,
    total: int,
    started: float,
    release_started: float,
    rss_start: int,
    rss_peak_bytes_fn: Callable[[], int],
    loaded_identity: Mapping[str, Any],
    capture_identity_fn: Callable[[], dict[str, Any]],
    json_path: Path,
    html_path: Path,
    manifest_path: Path,
    progress_path: Path,
    account_dir: Path,
    time_mod: Any,
    atomic_write_fn: Callable[[str | Path, str], None] = atomic_write,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Aggregate persisted accounts and atomically write report HTML/JSON, manifest, and progress."""
    equity_events: dict[str, list[float]] = {}
    trades: list[dict[str, Any]] = []
    account_summaries.sort(key=lambda item: (0 if item["kind"] == "stock" else 1, item["code"]))
    for summary in account_summaries:
        with open(summary["account_json"], encoding="utf-8") as handle:
            account_data = json.load(handle)
        AggregateEquityCurve.add_account(equity_events, STARTING_CASH, account_data["daily_equity"])
        trades.extend(dict(trade, code=account_data["code"], kind=account_data["kind"]) for trade in account_data["trades"])
    trades.sort(key=trade_sort_key)
    ending_equity = math.fsum(float(account_item["ending_equity"]) for account_item in account_summaries)
    equity_curve = AggregateEquityCurve.build(equity_events, starting_capital)
    report = summarize_research(account_summaries, trades, starting_capital, ending_equity, equity_curve)
    report.update(metadata)
    report.update(
        {
            "date_to": resolved_date_to,
            "status": "partial_failed" if errors else "complete",
            "account_summaries": account_summaries,
            "account_files": [item["account_json"] for item in account_summaries],
            "timings": {**timings, "total_seconds": time_mod.perf_counter() - started},
            "memory": {"rss_peak_bytes": rss_peak_bytes_fn(), "rss_peak_at_start_bytes": rss_start},
            "errors": errors,
        }
    )
    report["artifacts"] = {
        "json_path": str(json_path.resolve()),
        "html_path": str(html_path.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "progress_path": str(progress_path.resolve()),
        "account_directory": str(account_dir.resolve()),
    }
    write_started = time_mod.perf_counter()
    atomic_write_fn(html_path, report_html(report))
    report["timings"]["write_seconds"] = time_mod.perf_counter() - write_started
    atomic_write_fn(json_path, json.dumps(report, ensure_ascii=False, indent=2, default=json_default))
    release_wall_seconds = time_mod.perf_counter() - release_started
    successful_accounts = report["summary"]["successful_account_count"]
    release_evidence = {
        "schema_version": 1,
        "account_count": len(account_summaries),
        "successful_account_count": successful_accounts,
        "failed_account_count": len(account_summaries) - successful_accounts,
        "error_count": len(errors),
        "accounting_checks": {
            key: bool(account_summaries)
            and all(item.get("accounting_checks", {}).get(key) is True for item in account_summaries)
            for key in ("cash_plus_position_equals_equity", "realized_pnl_matches_ending_equity")
        },
        "wall_seconds": release_wall_seconds,
        "source_unchanged": (
            loaded_identity["commit"] is not None and capture_identity_fn() == loaded_identity
        ),
    }
    manifest.update(
        status=report["status"],
        completed=completed,
        total=total,
        finished_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        artifacts=report["artifacts"],
        summary=report["summary"],
        release_evidence=release_evidence,
    )
    atomic_write_fn(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2, default=json_default))
    progress_state.update(
        status=report["status"],
        stage="report_written",
        completed=completed,
        total=total,
        elapsed_seconds=time_mod.perf_counter() - started,
        report_path=str(json_path.resolve()),
        active_symbols=[],
    )
    atomic_write_fn(progress_path, json.dumps(progress_state, ensure_ascii=False, indent=2))
    if progress_callback:
        progress_callback(dict(progress_state))
    return report
