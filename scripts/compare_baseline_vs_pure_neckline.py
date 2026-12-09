#!/usr/bin/env python3
"""Compare clean baseline v17 vs pure_neckline_bottom v1 across 1,000-symbol reports."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def _bucket_stats(rows):
    n = len(rows)
    if not n:
        return {
            "trade_count": 0,
            "win_count": 0,
            "loss_count": 0,
            "win_rate": None,
            "net_pnl": 0.0,
            "avg_return_pct": None,
            "avg_win_pct": None,
            "avg_loss_pct": None,
            "profit_factor": None,
            "median_holding_sessions": None,
        }
    pnls = [float(r["pnl"]) for r in rows]
    rets = [float(r["return_pct"]) * 100.0 for r in rows]
    wins = [r for r in rows if r["pnl"] > 0]
    losses = [r for r in rows if r["pnl"] < 0]
    gross_win = sum(float(r["pnl"]) for r in wins)
    gross_loss = -sum(float(r["pnl"]) for r in losses)
    holds = [int(r.get("holding_sessions") or 0) for r in rows]
    return {
        "trade_count": n,
        "win_count": len(wins),
        "loss_count": len(losses),
        "win_rate": round(len(wins) / n, 4),
        "net_pnl": round(sum(pnls), 2),
        "avg_return_pct": round(sum(rets) / n, 2),
        "avg_win_pct": round(sum(float(r["return_pct"]) * 100.0 for r in wins) / len(wins), 2) if wins else None,
        "avg_loss_pct": round(sum(float(r["return_pct"]) * 100.0 for r in losses) / len(losses), 2) if losses else None,
        "profit_factor": round(gross_win / gross_loss, 3) if gross_loss > 0 else None,
        "median_holding_sessions": round(statistics.median(holds), 1) if holds else None,
    }


def _collect_trades(research_dir: Path):
    rows = []
    for path in sorted((research_dir / "accounts").glob("*.json")):
        acc = json.loads(path.read_text(encoding="utf-8"))
        kind = acc.get("kind")
        code = acc.get("code")
        for trade in acc.get("trades", []):
            ptype = (trade.get("pattern_types") or ["unknown"])[0]
            rows.append({
                "kind": kind,
                "code": code,
                "pattern_type": ptype,
                "entry_date": str(trade.get("entry_date", ""))[:10],
                "entry_year": str(trade.get("entry_date", ""))[:4],
                "pnl": float(trade["pnl"]),
                "return_pct": float(trade["return_pct"]),
                "holding_sessions": int(trade.get("holding_sessions") or 0),
                "exit_reason": trade.get("exit_reason"),
            })
    return rows


def _load_summary(research_dir: Path):
    payload = json.loads((research_dir / "daily-research.json").read_text(encoding="utf-8"))
    return {
        "status": payload.get("status"),
        "summary": payload.get("summary", {}),
        "groups": payload.get("groups", {}),
        "timings": payload.get("timings", {}),
        "errors": payload.get("errors", []),
    }


def _fmt_pct(v):
    return f"{v*100:.2f}%" if v is not None else "—"


def _fmt_num(v, suffix=""):
    return f"{v}{suffix}" if v is not None else "—"


def compare_directories(baseline_dir: Path, pure_dir: Path):
    base_meta = _load_summary(baseline_dir)
    pure_meta = _load_summary(pure_dir)
    base_diag_path = baseline_dir / "diagnosis.json"
    pure_diag_path = pure_dir / "diagnosis.json"
    base_diag = json.loads(base_diag_path.read_text(encoding="utf-8")) if base_diag_path.exists() else {}
    pure_diag = json.loads(pure_diag_path.read_text(encoding="utf-8")) if pure_diag_path.exists() else {}

    base_trades = _collect_trades(baseline_dir)
    pure_trades = _collect_trades(pure_dir)

    base_main = [r for r in base_trades if r["pattern_type"] in {"w_bottom", "inverse_head_shoulders"}]
    pure_main = [r for r in pure_trades if r["pattern_type"] == "pure_neckline_bottom"]

    by_year_base = defaultdict(list)
    by_year_pure = defaultdict(list)
    for r in base_trades:
        by_year_base[r["entry_year"]].append(r)
    for r in pure_trades:
        by_year_pure[r["entry_year"]].append(r)

    all_years = sorted(set(by_year_base) | set(by_year_pure))

    report = {
        "baseline_dir": str(baseline_dir),
        "pure_neckline_dir": str(pure_dir),
        "baseline_meta": base_meta,
        "pure_meta": pure_meta,
        "full_portfolio": {
            "baseline": _bucket_stats(base_trades),
            "pure_neckline": _bucket_stats(pure_trades),
        },
        "main_bottom_subset_only": {
            "baseline_w_plus_ihs": _bucket_stats(base_main),
            "pure_neckline_bottom": _bucket_stats(pure_main),
        },
        "by_shape": {
            "baseline": {
                k: _bucket_stats([r for r in base_trades if r["pattern_type"] == k])
                for k in ("w_bottom", "inverse_head_shoulders", "triangle_bottom", "bull_flag")
            },
            "pure_neckline": {
                k: _bucket_stats([r for r in pure_trades if r["pattern_type"] == k])
                for k in ("pure_neckline_bottom", "triangle_bottom", "bull_flag")
            },
        },
        "by_kind": {
            "baseline": {k: _bucket_stats([r for r in base_trades if r["kind"] == k]) for k in ("stock", "etf")},
            "pure_neckline": {k: _bucket_stats([r for r in pure_trades if r["kind"] == k]) for k in ("stock", "etf")},
        },
        "by_year": {
            yr: {
                "baseline": _bucket_stats(by_year_base[yr]),
                "pure_neckline": _bucket_stats(by_year_pure[yr]),
            }
            for yr in all_years
        },
        "baseline_diag_highlights": {
            "stop_loss_autopsy": base_diag.get("stop_loss_autopsy"),
            "capital_utilization_breakdown": base_diag.get("capital_utilization_breakdown"),
        },
        "pure_diag_highlights": {
            "stop_loss_autopsy": pure_diag.get("stop_loss_autopsy"),
            "capital_utilization_breakdown": pure_diag.get("capital_utilization_breakdown"),
            "by_test_count": pure_diag.get("by_test_count"),
            "by_relative_height": pure_diag.get("by_relative_height"),
            "pure_neckline_by_touch_span": pure_diag.get("pure_neckline_by_touch_span"),
            "pure_neckline_by_last_touch_age": pure_diag.get("pure_neckline_by_last_touch_age"),
            "pure_neckline_by_low_source": pure_diag.get("pure_neckline_by_low_source"),
            "pure_neckline_by_half_split": pure_diag.get("pure_neckline_by_half_split"),
        },
    }
    return report


def _render_markdown(rep):
    bm = rep["baseline_meta"]["summary"]
    pm = rep["pure_meta"]["summary"]
    bt = rep["baseline_meta"].get("timings", {})
    pt = rep["pure_meta"].get("timings", {})
    bf = rep["full_portfolio"]["baseline"]
    pf_all = rep["full_portfolio"]["pure_neckline"]
    b_sub = rep["main_bottom_subset_only"]["baseline_w_plus_ihs"]
    p_sub = rep["main_bottom_subset_only"]["pure_neckline_bottom"]

    lines = [
        "# 1,000 标的全历史对照报告：基线 (v17) vs 纯颈线大底 (pure_neckline_v1)",
        "",
        "## 一、全组合口径对比（基线 4 形态 vs 纯颈线+三角底+下飘旗形）",
        "",
        "| 指标 | 基线 v17（洁净版） | 纯颈线大底 v1 | 差异 (新 - 旧) |",
        "|---|---:|---:|---:|",
        f"| 运行状态 / 失败账户 | {rep['baseline_meta']['status']} ({bm.get('failed_account_count')}) | {rep['pure_meta']['status']} ({pm.get('failed_account_count')}) | — |",
        f"| 信号总数 | {bm.get('signal_count', '—')} | {pm.get('signal_count', '—')} | {(pm.get('signal_count',0)-bm.get('signal_count',0)):+d} |",
        f"| 成交总笔数 | {bf['trade_count']} | {pf_all['trade_count']} | {pf_all['trade_count']-bf['trade_count']:+d} |",
        f"| **胜率** | **{_fmt_pct(bf['win_rate'])}** | **{_fmt_pct(pf_all['win_rate'])}** | **{(pf_all['win_rate']-bf['win_rate'])*100:+.2f}%** |",
        f"| **净盈亏 (¥)** | **¥{bm.get('net_pnl', bf['net_pnl']):,.0f}** | **¥{pm.get('net_pnl', pf_all['net_pnl']):,.0f}** | **¥{pm.get('net_pnl', pf_all['net_pnl'])-bm.get('net_pnl', bf['net_pnl']):+,.0f}** |",
        f"| 累计收益率 | {_fmt_pct(bm.get('cumulative_return'))} | {_fmt_pct(pm.get('cumulative_return'))} | — |",
        f"| 最大回撤 | {_fmt_pct(bm.get('maximum_drawdown'))} | {_fmt_pct(pm.get('maximum_drawdown'))} | — |",
        f"| **盈亏比 (PF)** | **{bf['profit_factor']}** | **{pf_all['profit_factor']}** | **{pf_all['profit_factor']-bf['profit_factor']:+.3f}** |",
        f"| 单笔均收益% | {_fmt_num(bf['avg_return_pct'], '%')} | {_fmt_num(pf_all['avg_return_pct'], '%')} | {pf_all['avg_return_pct']-bf['avg_return_pct']:+.2f}% |",
        f"| 均盈利% / 均亏损% | {bf['avg_win_pct']}% / {bf['avg_loss_pct']}% | {pf_all['avg_win_pct']}% / {pf_all['avg_loss_pct']}% | — |",
        f"| 资金利用率 | {_fmt_pct(bm.get('capital_utilization'))} | {_fmt_pct(pm.get('capital_utilization'))} | — |",
        f"| 中位持有交易日 | {bf['median_holding_sessions']} | {pf_all['median_holding_sessions']} | — |",
        f"| 全量耗时 (秒) | {bt.get('total_seconds', 0):.1f}s | {pt.get('total_seconds', 0):.1f}s | — |",
        "",
        "## 二、仅主底子集剥离对比（基线 W底+头肩底 vs 纯颈线大底）",
        "",
        "| 主底口径 | 交易数 | 胜率 | 净盈亏 (¥) | 均收益% | 均盈利% | 均亏损% | 盈亏比 PF | 中位持有日 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| 基线主底 (W底 + 头肩底) | {b_sub['trade_count']} | {_fmt_pct(b_sub['win_rate'])} | {b_sub['net_pnl']:,.0f} | {_fmt_num(b_sub['avg_return_pct'], '%')} | {_fmt_num(b_sub['avg_win_pct'], '%')} | {_fmt_num(b_sub['avg_loss_pct'], '%')} | {b_sub['profit_factor']} | {b_sub['median_holding_sessions']} |",
        f"| **新方案主底 (pure_neckline_bottom)** | **{p_sub['trade_count']}** | **{_fmt_pct(p_sub['win_rate'])}** | **{p_sub['net_pnl']:,.0f}** | **{_fmt_num(p_sub['avg_return_pct'], '%')}** | **{_fmt_num(p_sub['avg_win_pct'], '%')}** | **{_fmt_num(p_sub['avg_loss_pct'], '%')}** | **{p_sub['profit_factor']}** | **{p_sub['median_holding_sessions']}** |",
        "",
        "## 三、分形态明细对比",
        "",
        "| 方案 | 形态 | 交易数 | 胜率 | 净盈亏 (¥) | 均收益% | 盈亏比 PF |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for scheme, mapping in (("基线 v17", rep["by_shape"]["baseline"]), ("纯颈线 v1", rep["by_shape"]["pure_neckline"])):
        for shape, st in mapping.items():
            lines.append(
                f"| {scheme} | {shape} | {st['trade_count']} | {_fmt_pct(st['win_rate'])} | {st['net_pnl']:,.0f} | {_fmt_num(st['avg_return_pct'], '%')} | {st['profit_factor'] or '—'} |"
            )
    lines.extend([
        "",
        "## 四、标的类型对比（股票 vs ETF）",
        "",
        "| 方案 | 类型 | 交易数 | 胜率 | 净盈亏 (¥) | 均收益% | 盈亏比 PF |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for scheme, mapping in (("基线 v17", rep["by_kind"]["baseline"]), ("纯颈线 v1", rep["by_kind"]["pure_neckline"])):
        for kind, st in mapping.items():
            lines.append(
                f"| {scheme} | {kind} | {st['trade_count']} | {_fmt_pct(st['win_rate'])} | {st['net_pnl']:,.0f} | {_fmt_num(st['avg_return_pct'], '%')} | {st['profit_factor'] or '—'} |"
            )

    b_sa = rep["baseline_diag_highlights"].get("stop_loss_autopsy") or {}
    p_sa = rep["pure_diag_highlights"].get("stop_loss_autopsy") or {}
    if b_sa or p_sa:
        lines.extend([
            "",
            "## 五、止损解剖对比（-8% 未破颈线洗盘率）",
            "",
            f"- **基线 v17**：止损 {b_sa.get('total_stop_losses')} 次，其中未收盘跌破颈线即被 -8% 洗出 **{b_sa.get('whipsawed_above_neckline')}** 次（入场高出颈线中位数 {b_sa.get('whipsaw_median_entry_above_neckline_pct')}%）",
            f"- **纯颈线 v1**：止损 {p_sa.get('total_stop_losses')} 次，其中未收盘跌破颈线即被 -8% 洗出 **{p_sa.get('whipsawed_above_neckline')}** 次（入场高出颈线中位数 {p_sa.get('whipsaw_median_entry_above_neckline_pct')}%）",
        ])

    for title, key in (
        ("纯颈线测试次数分布", "by_test_count"),
        ("纯颈线首尾触点跨度分布", "pure_neckline_by_touch_span"),
        ("纯颈线末次触点新鲜度分布", "pure_neckline_by_last_touch_age"),
        ("纯颈线低位/大跌触发来源", "pure_neckline_by_low_source"),
        ("纯颈线前半段/后半段均匀覆盖", "pure_neckline_by_half_split"),
        ("纯颈线相对高度分布", "by_relative_height"),
    ):
        mapping = rep["pure_diag_highlights"].get(key) or {}
        if mapping:
            lines.extend(["", f"### {title}", "", "| 分组 | 交易数 | 胜率 | 净盈亏 (¥) | 均收益% | 盈亏比 PF |", "|---|---:|---:|---:|---:|---:|"])
            for gk, st in mapping.items():
                lines.append(
                    f"| {gk} | {st['trade_count']} | {_fmt_pct(st['win_rate'])} | {st['net_pnl']:,.0f} | {_fmt_num(st['avg_return_pct'], '%')} | {st['profit_factor'] or '—'} |"
                )

    lines.extend([
        "",
        "## 六、按年份牛熊对比",
        "",
        "| 年份 | 基线笔数 | 基线胜率 | 基线净盈亏 | 基线 PF | 纯颈线笔数 | 纯颈线胜率 | 纯颈线净盈亏 | 纯颈线 PF |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for yr, pair in rep["by_year"].items():
        bs = pair["baseline"]
        ps = pair["pure_neckline"]
        lines.append(
            f"| {yr} | {bs['trade_count']} | {_fmt_pct(bs['win_rate'])} | {bs['net_pnl']:,.0f} | {bs['profit_factor'] or '—'} | "
            f"{ps['trade_count']} | {_fmt_pct(ps['win_rate'])} | {ps['net_pnl']:,.0f} | {ps['profit_factor'] or '—'} |"
        )
    lines.append("")
    return "\n".join(lines)


def _collect_run_payload(research_dir: Path, is_baseline: bool):
    meta = _load_summary(research_dir)
    diag_path = research_dir / "diagnosis.json"
    diag = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.exists() else {}
    trades = _collect_trades(research_dir)
    main_types = {"w_bottom", "inverse_head_shoulders"} if is_baseline else {"pure_neckline_bottom"}
    shapes = (
        ("w_bottom", "inverse_head_shoulders", "triangle_bottom", "bull_flag")
        if is_baseline
        else ("pure_neckline_bottom", "triangle_bottom", "bull_flag")
    )
    by_year = defaultdict(list)
    for r in trades:
        by_year[r["entry_year"]].append(r)
    return {
        "dir": str(research_dir),
        "meta": meta,
        "diag": diag,
        "trades": trades,
        "main_trades": [r for r in trades if r["pattern_type"] in main_types],
        "full_stats": _bucket_stats(trades),
        "main_stats": _bucket_stats([r for r in trades if r["pattern_type"] in main_types]),
        "by_shape": {k: _bucket_stats([r for r in trades if r["pattern_type"] == k]) for k in shapes},
        "by_kind": {k: _bucket_stats([r for r in trades if r["kind"] == k]) for k in ("stock", "etf")},
        "by_year": {yr: _bucket_stats(rows) for yr, rows in by_year.items()},
    }


def _pure_diag_slice(diag: dict) -> dict:
    return {
        "stop_loss_autopsy": diag.get("stop_loss_autopsy"),
        "capital_utilization_breakdown": diag.get("capital_utilization_breakdown"),
        "by_test_count": diag.get("by_test_count"),
        "by_relative_height": diag.get("by_relative_height"),
        "pure_neckline_by_touch_span": diag.get("pure_neckline_by_touch_span"),
        "pure_neckline_by_last_touch_age": diag.get("pure_neckline_by_last_touch_age"),
        "pure_neckline_by_low_source": diag.get("pure_neckline_by_low_source"),
        "pure_neckline_by_half_split": diag.get("pure_neckline_by_half_split"),
        "pure_neckline_by_interior_zone": diag.get("pure_neckline_by_interior_zone"),
        "pure_neckline_by_right_half_cnt": diag.get("pure_neckline_by_right_half_cnt"),
        "pure_neckline_by_anchor_mode": diag.get("pure_neckline_by_anchor_mode"),
        "pure_neckline_by_wick_pierce": diag.get("pure_neckline_by_wick_pierce"),
        "pure_neckline_by_fit_source": diag.get("pure_neckline_by_fit_source"),
    }


def compare_three_directories(baseline_dir: Path, v1_dir: Path, v2_dir: Path):
    base = _collect_run_payload(baseline_dir, is_baseline=True)
    v1 = _collect_run_payload(v1_dir, is_baseline=False)
    v2 = _collect_run_payload(v2_dir, is_baseline=False)
    all_years = sorted(set(base["by_year"]) | set(v1["by_year"]) | set(v2["by_year"]))
    empty = _bucket_stats([])
    return {
        "mode": "three_way",
        "baseline_dir": base["dir"],
        "pure_v1_dir": v1["dir"],
        "pure_v2_dir": v2["dir"],
        "baseline_meta": base["meta"],
        "pure_v1_meta": v1["meta"],
        "pure_v2_meta": v2["meta"],
        "full_portfolio": {
            "baseline": base["full_stats"],
            "pure_v1": v1["full_stats"],
            "pure_v2": v2["full_stats"],
        },
        "main_bottom_subset_only": {
            "baseline_w_plus_ihs": base["main_stats"],
            "pure_v1": v1["main_stats"],
            "pure_v2": v2["main_stats"],
        },
        "by_shape": {
            "baseline": base["by_shape"],
            "pure_v1": v1["by_shape"],
            "pure_v2": v2["by_shape"],
        },
        "by_kind": {
            "baseline": base["by_kind"],
            "pure_v1": v1["by_kind"],
            "pure_v2": v2["by_kind"],
        },
        "by_year": {
            yr: {
                "baseline": base["by_year"].get(yr, empty),
                "pure_v1": v1["by_year"].get(yr, empty),
                "pure_v2": v2["by_year"].get(yr, empty),
            }
            for yr in all_years
        },
        "baseline_diag_highlights": {
            "stop_loss_autopsy": base["diag"].get("stop_loss_autopsy"),
            "capital_utilization_breakdown": base["diag"].get("capital_utilization_breakdown"),
        },
        "pure_v1_diag_highlights": _pure_diag_slice(v1["diag"]),
        "pure_v2_diag_highlights": _pure_diag_slice(v2["diag"]),
    }


def _render_three_way_markdown(rep, mid_label="纯颈线 v1", new_label="纯颈线 v2"):
    bm = rep["baseline_meta"]["summary"]
    m1 = rep["pure_v1_meta"]["summary"]
    m2 = rep["pure_v2_meta"]["summary"]
    bt = rep["baseline_meta"].get("timings", {})
    t1 = rep["pure_v1_meta"].get("timings", {})
    t2 = rep["pure_v2_meta"].get("timings", {})
    fb = rep["full_portfolio"]["baseline"]
    f1 = rep["full_portfolio"]["pure_v1"]
    f2 = rep["full_portfolio"]["pure_v2"]
    mb = rep["main_bottom_subset_only"]["baseline_w_plus_ihs"]
    m1_sub = rep["main_bottom_subset_only"]["pure_v1"]
    m2_sub = rep["main_bottom_subset_only"]["pure_v2"]

    lines = [
        f"# 1,000 标的全历史三方对照报告：基线 (v17) vs {mid_label} vs {new_label}",
        "",
        "## 一、全组合口径三方对比",
        "",
        f"| 指标 | 基线 v17 | {mid_label} | {new_label} | {new_label} - 基线 | {new_label} - {mid_label} |",
        "|---|---:|---:|---:|---:|---:|",
        f"| 运行状态 / 失败账户 | {rep['baseline_meta']['status']} ({bm.get('failed_account_count')}) | {rep['pure_v1_meta']['status']} ({m1.get('failed_account_count')}) | {rep['pure_v2_meta']['status']} ({m2.get('failed_account_count')}) | — | — |",
        f"| 信号总数 | {bm.get('signal_count', '—')} | {m1.get('signal_count', '—')} | {m2.get('signal_count', '—')} | {(m2.get('signal_count',0)-bm.get('signal_count',0)):+d} | {(m2.get('signal_count',0)-m1.get('signal_count',0)):+d} |",
        f"| 成交总笔数 | {fb['trade_count']} | {f1['trade_count']} | {f2['trade_count']} | {f2['trade_count']-fb['trade_count']:+d} | {f2['trade_count']-f1['trade_count']:+d} |",
        f"| **胜率** | **{_fmt_pct(fb['win_rate'])}** | **{_fmt_pct(f1['win_rate'])}** | **{_fmt_pct(f2['win_rate'])}** | **{(f2['win_rate']-fb['win_rate'])*100:+.2f}%** | **{(f2['win_rate']-f1['win_rate'])*100:+.2f}%** |",
        f"| **净盈亏 (¥)** | **¥{bm.get('net_pnl', fb['net_pnl']):,.0f}** | **¥{m1.get('net_pnl', f1['net_pnl']):,.0f}** | **¥{m2.get('net_pnl', f2['net_pnl']):,.0f}** | **¥{m2.get('net_pnl', f2['net_pnl'])-bm.get('net_pnl', fb['net_pnl']):+,.0f}** | **¥{m2.get('net_pnl', f2['net_pnl'])-m1.get('net_pnl', f1['net_pnl']):+,.0f}** |",
        f"| 累计收益率 | {_fmt_pct(bm.get('cumulative_return'))} | {_fmt_pct(m1.get('cumulative_return'))} | {_fmt_pct(m2.get('cumulative_return'))} | — | — |",
        f"| 最大回撤 | {_fmt_pct(bm.get('maximum_drawdown'))} | {_fmt_pct(m1.get('maximum_drawdown'))} | {_fmt_pct(m2.get('maximum_drawdown'))} | — | — |",
        f"| **盈亏比 (PF)** | **{fb['profit_factor']}** | **{f1['profit_factor']}** | **{f2['profit_factor']}** | **{f2['profit_factor']-fb['profit_factor']:+.3f}** | **{f2['profit_factor']-f1['profit_factor']:+.3f}** |",
        f"| 单笔均收益% | {_fmt_num(fb['avg_return_pct'], '%')} | {_fmt_num(f1['avg_return_pct'], '%')} | {_fmt_num(f2['avg_return_pct'], '%')} | {f2['avg_return_pct']-fb['avg_return_pct']:+.2f}% | {f2['avg_return_pct']-f1['avg_return_pct']:+.2f}% |",
        f"| 均盈利% / 均亏损% | {fb['avg_win_pct']}% / {fb['avg_loss_pct']}% | {f1['avg_win_pct']}% / {f1['avg_loss_pct']}% | {f2['avg_win_pct']}% / {f2['avg_loss_pct']}% | — | — |",
        f"| 资金利用率 | {_fmt_pct(bm.get('capital_utilization'))} | {_fmt_pct(m1.get('capital_utilization'))} | {_fmt_pct(m2.get('capital_utilization'))} | — | — |",
        f"| 中位持有交易日 | {fb['median_holding_sessions']} | {f1['median_holding_sessions']} | {f2['median_holding_sessions']} | — | — |",
        f"| 全量耗时 (秒) | {bt.get('total_seconds', 0):.1f}s | {t1.get('total_seconds', 0):.1f}s | {t2.get('total_seconds', 0):.1f}s | — | — |",
        "",
        f"## 二、仅主底子集剥离对比（W+IHS vs {mid_label} vs {new_label}）",
        "",
        "| 主底口径 | 交易数 | 胜率 | 净盈亏 (¥) | 均收益% | 均盈利% | 均亏损% | 盈亏比 PF | 中位持有日 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| 基线主底 (W + IHS) | {mb['trade_count']} | {_fmt_pct(mb['win_rate'])} | {mb['net_pnl']:,.0f} | {_fmt_num(mb['avg_return_pct'], '%')} | {_fmt_num(mb['avg_win_pct'], '%')} | {_fmt_num(mb['avg_loss_pct'], '%')} | {mb['profit_factor']} | {mb['median_holding_sessions']} |",
        f"| {mid_label} | {m1_sub['trade_count']} | {_fmt_pct(m1_sub['win_rate'])} | {m1_sub['net_pnl']:,.0f} | {_fmt_num(m1_sub['avg_return_pct'], '%')} | {_fmt_num(m1_sub['avg_win_pct'], '%')} | {_fmt_num(m1_sub['avg_loss_pct'], '%')} | {m1_sub['profit_factor']} | {m1_sub['median_holding_sessions']} |",
        f"| **{new_label}** | **{m2_sub['trade_count']}** | **{_fmt_pct(m2_sub['win_rate'])}** | **{m2_sub['net_pnl']:,.0f}** | **{_fmt_num(m2_sub['avg_return_pct'], '%')}** | **{_fmt_num(m2_sub['avg_win_pct'], '%')}** | **{_fmt_num(m2_sub['avg_loss_pct'], '%')}** | **{m2_sub['profit_factor']}** | **{m2_sub['median_holding_sessions']}** |",
        "",
        "## 三、分形态明细对比",
        "",
        "| 方案 | 形态 | 交易数 | 胜率 | 净盈亏 (¥) | 均收益% | 盈亏比 PF |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for scheme, mapping in (("基线 v17", rep["by_shape"]["baseline"]), (mid_label, rep["by_shape"]["pure_v1"]), (new_label, rep["by_shape"]["pure_v2"])):
        for shape, st in mapping.items():
            lines.append(
                f"| {scheme} | {shape} | {st['trade_count']} | {_fmt_pct(st['win_rate'])} | {st['net_pnl']:,.0f} | {_fmt_num(st['avg_return_pct'], '%')} | {st['profit_factor'] or '—'} |"
            )

    lines.extend([
        "",
        "## 四、标的类型对比（股票 vs ETF）",
        "",
        "| 方案 | 类型 | 交易数 | 胜率 | 净盈亏 (¥) | 均收益% | 盈亏比 PF |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for scheme, mapping in (("基线 v17", rep["by_kind"]["baseline"]), (mid_label, rep["by_kind"]["pure_v1"]), (new_label, rep["by_kind"]["pure_v2"])):
        for kind, st in mapping.items():
            lines.append(
                f"| {scheme} | {kind} | {st['trade_count']} | {_fmt_pct(st['win_rate'])} | {st['net_pnl']:,.0f} | {_fmt_num(st['avg_return_pct'], '%')} | {st['profit_factor'] or '—'} |"
            )

    sa_b = rep["baseline_diag_highlights"].get("stop_loss_autopsy") or {}
    sa_1 = rep["pure_v1_diag_highlights"].get("stop_loss_autopsy") or {}
    sa_2 = rep["pure_v2_diag_highlights"].get("stop_loss_autopsy") or {}
    if sa_b or sa_1 or sa_2:
        lines.extend([
            "",
            "## 五、止损解剖对比",
            "",
            f"- **基线 v17**：止损 {sa_b.get('total_stop_losses')} 次，未跌破颈线洗出 **{sa_b.get('whipsawed_above_neckline')}** 次（追高中位 {sa_b.get('whipsaw_median_entry_above_neckline_pct')}%）",
            f"- **{mid_label}**：止损 {sa_1.get('total_stop_losses')} 次，未跌破颈线洗出 **{sa_1.get('whipsawed_above_neckline')}** 次（追高中位 {sa_1.get('whipsaw_median_entry_above_neckline_pct')}%）",
            f"- **{new_label}**：止损 {sa_2.get('total_stop_losses')} 次，未跌破颈线洗出 **{sa_2.get('whipsawed_above_neckline')}** 次（追高中位 {sa_2.get('whipsaw_median_entry_above_neckline_pct')}%）",
        ])

    for title, key in (
        (f"{new_label} 测试次数分布", "by_test_count"),
        (f"{new_label} 首尾触点跨度分布", "pure_neckline_by_touch_span"),
        (f"{new_label} 末次触点新鲜度分布", "pure_neckline_by_last_touch_age"),
        (f"{new_label} 低位/大跌触发来源", "pure_neckline_by_low_source"),
        (f"{new_label} 中间独立触点位置区段", "pure_neckline_by_interior_zone"),
        (f"{new_label} 后半段 (>=50%) 独立触点数", "pure_neckline_by_right_half_cnt"),
        (f"{new_label} 锚定轨道 (high vs body)", "pure_neckline_by_anchor_mode"),
        (f"{new_label} 形成期上影毛刺根数", "pure_neckline_by_wick_pierce"),
        (f"{new_label} 拟合来源 (pair_direct vs inlier_refit vs horizontal_kde)", "pure_neckline_by_fit_source"),
        (f"{new_label} 相对高度分布", "by_relative_height"),
    ):
        mapping = rep["pure_v2_diag_highlights"].get(key) or {}
        if mapping:
            lines.extend(["", f"### {title}", "", "| 分组 | 交易数 | 胜率 | 净盈亏 (¥) | 均收益% | 盈亏比 PF |", "|---|---:|---:|---:|---:|---:|"])
            for gk, st in mapping.items():
                lines.append(
                    f"| {gk} | {st['trade_count']} | {_fmt_pct(st['win_rate'])} | {st['net_pnl']:,.0f} | {_fmt_num(st['avg_return_pct'], '%')} | {st['profit_factor'] or '—'} |"
                )

    lines.extend([
        "",
        "## 六、按年份牛熊对比",
        "",
        f"| 年份 | 基线笔数/胜率/PF | {mid_label} 笔数/胜率/PF | {new_label} 笔数/胜率/PF |",
        "|---|---|---|---|",
    ])
    for yr, trio in rep["by_year"].items():
        b, p1, p2 = trio["baseline"], trio["pure_v1"], trio["pure_v2"]
        lines.append(
            f"| {yr} | {b['trade_count']} / {_fmt_pct(b['win_rate'])} / {b['profit_factor'] or '—'} | "
            f"{p1['trade_count']} / {_fmt_pct(p1['win_rate'])} / {p1['profit_factor'] or '—'} | "
            f"{p2['trade_count']} / {_fmt_pct(p2['win_rate'])} / {p2['profit_factor'] or '—'} |"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_dir", type=Path)
    parser.add_argument("pure_neckline_dir", type=Path)
    parser.add_argument("--v1-dir", type=Path, default=None, help="Optional v1 dir for 3-way comparison")
    parser.add_argument("--mid-label", default="纯颈线 v1", help="Column label for --v1-dir")
    parser.add_argument("--new-label", default="纯颈线 v2", help="Column label for pure_neckline_dir")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.v1_dir is not None:
        rep = compare_three_directories(args.baseline_dir, args.v1_dir, args.pure_neckline_dir)
        md = _render_three_way_markdown(rep, mid_label=args.mid_label, new_label=args.new_label)
    else:
        rep = compare_directories(args.baseline_dir, args.pure_neckline_dir)
        md = _render_markdown(rep)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(md, encoding="utf-8")
    json_path = args.output.with_suffix(".json")
    json_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {args.output} and {json_path}")
    print(json.dumps({
        "full_portfolio": rep["full_portfolio"],
        "main_bottom_subset_only": rep["main_bottom_subset_only"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
