#!/usr/bin/env python3
"""Build a self-contained 13-slide HTML report showcasing 10 real pure_neckline_bottom_v2 trades."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parent
sys.path.insert(0, str(REPO))

from caisen.daily_research import load_research_bars  # noqa: E402
from caisen.market import discover_instruments  # noqa: E402

RESEARCH_DIR = REPO / "reports" / "daily-research" / "full1000-pure-neckline-v2-20261128"
OUTPUT_HTML = RESEARCH_DIR / "pure-neckline-v2-10-trades-slides.html"

TRADE_SPECS = [
    {
        "id": "W1",
        "outcome": "win",
        "kind": "stock",
        "code": "688189",
        "signal_date": "2025-07-14",
        "archetype": "双端蓄势大底 (both_ends)",
        "headline": "左右双端 4 次精准试探，放量 4.52x 仅 11 个交易日暴涨 +36.4%",
        "takeaway": [
            "属于 v2 刻意保留的 both_ends 黄金结构（历史 157 笔胜率 41.4%、PF 2.011）：左端 13% 确立初期套牢压制，深底充分换手后在 92%–100% 右端连续两次试探颈线。",
            "历史分位 8.7% + 两年回撤 40.5% 双重确认低位，突破日成交量飙升至 20 日均量的 4.52 倍，资金共振极为强烈。",
            "虽然次日开盘追高 +8.7%，但在极端强势的量能与双端充分筹码消化下，股价不回头直冲第一测幅目标 12.52 元。",
        ],
    },
    {
        "id": "W2",
        "outcome": "win",
        "kind": "stock",
        "code": "002096",
        "signal_date": "2025-06-13",
        "archetype": "6 触点教科书大底 + 低追高",
        "headline": "381 天 6 次独立测试、贴线仅追高 +3.8%，稳健达标 +29.7%",
        "takeaway": [
            "全市场最典型的多触点强共识颈线：12.5 个月内 6 次独立触碰颈线（分布 37% / 46% / 56% / 81%），属于 >=4 触点高胜率组（PF 1.479）。",
            "突破日量比 2.66x，且次日实际入场仅高出冻结颈线 +3.8%（处于最优的 <6% 追高舒适区），有效避开 -8% 洗盘陷阱。",
            "颈线相对高度 29.4% 紧凑扎实，突破后沿上升通道稳步推进 27 个交易日，顺利兑现 +¥34,408 净利。",
        ],
    },
    {
        "id": "W3",
        "outcome": "win",
        "kind": "stock",
        "code": "600691",
        "signal_date": "2025-09-08",
        "archetype": "杯柄式右端贴线蓄势 (right_only_>80%)",
        "headline": "左锚定压制、右端 84% 贴线蓄势，贴线 +3.3% 入场收获 +33.1%",
        "takeaway": [
            "直接验证 v2 选择 [50%, 100%) 右侧蓄势而非对称 [20%, 80%] 的正确性：若采用对称区间，该类经典杯柄大底会被误杀。",
            "首触点确立长达 228 天的大底上沿，随后深幅回撤筑底，直到 84% 处重返颈线并短周期二次回踩消化套牢盘，构成标准右沿蓄势。",
            "突破日量比 2.19x、入场追高仅 +3.3%，即使中途震荡持有 38 个交易日也牢牢守在止损之上，最终精准触及 3.59 元测幅目标。",
        ],
    },
    {
        "id": "W4",
        "outcome": "win",
        "kind": "stock",
        "code": "688238",
        "signal_date": "2025-07-09",
        "archetype": "经典 3 触点右半段蓄势",
        "headline": "两年深跌 67% 后筑 7 个月平缓大底，3 触点精准突破 +32.9%",
        "takeaway": [
            "在 3 触点样本中，中间触点落在 68% 的右半段蓄势区间，彻底避开了左偏 [0%, 40%) 的负期望陷阱。",
            "低位条件极硬：全历史分位仅 11.4%、前期两年最大回撤高达 67.1%，筹码出清充分，颈线高度 52.5% 提供充足测幅空间。",
            "突破量比 1.59x 温和放大、入场追高 +4.5%，28 个交易日稳步兑现 +32.95% 盈利。",
        ],
    },
    {
        "id": "W5",
        "outcome": "win",
        "kind": "etf",
        "code": "516060",
        "signal_date": "2025-05-29",
        "archetype": "ETF 16 个月慢牛大底（与 L5 同标的对照）",
        "headline": "4 月黑天鹅砸坑后重新蓄势，5 月底贴线 +2.3% 突破稳赚 +23.5%",
        "takeaway": [
            "与失败案例 L5 为同一只 ETF！4 月初关税冲击砸穿前一次突破后，筹码并未溃散，反而在颈线下方重新收敛并在 64% / 71% 位置完成 482 天大底。",
            "体现 ETF 标的在纯颈线 v2 下的显著优势（整体胜率 45.33%、PF 1.511）：波动更平稳，突破仅追高 +2.3%，不易触发 -8% 洗盘。",
            "量比 1.56x 温和启动，持有 60 个交易日顺畅慢牛攀升，精准达成第一测幅目标 0.666 元。",
        ],
    },
    {
        "id": "L1",
        "outcome": "loss",
        "kind": "stock",
        "code": "603396",
        "signal_date": "2025-11-10",
        "archetype": "高追高未破颈线洗盘止损（头号痛点）",
        "headline": "入场高出颈线 +15.8% 导致硬止损洗出，止损价仍高于冻结颈线！",
        "takeaway": [
            "精准代表全样本中 1,190 笔（占止损 40.6%）的「未破颈线洗盘单」：4 触点、449 天大底、历史分位 8.4%、量比 2.84x，形态本身近乎完美。",
            "真正致命的是入场成本过高：突破大阳叠加次日高开，入场价 35.32 元高出冻结颈线（30.51 元）达 +15.8%！",
            "正常回踩至 32.49 元时仍牢牢站在颈线上方 +6.5%，却已触及 -8% 固定止损被迫出局——后续验证追高过滤或颈线收盘止损的首要样本。",
        ],
    },
    {
        "id": "L2",
        "outcome": "loss",
        "kind": "stock",
        "code": "603385",
        "signal_date": "2025-11-10",
        "archetype": "缩量假突破（量能不足）",
        "headline": "突破日量比仅 0.79x 缺乏买盘承接，温和追高仍阴跌破位 -8.0%",
        "takeaway": [
            "与 L1 相反，此单入场仅追高 +2.8%，颈线跨度 226 天、中间触点 78%、历史分位 13.4%，价格位置并不激进。",
            "核心缺陷在于量价背离：突破日成交量不足 20 日均量的 80%（量比 0.79x），缺少增量资金推动，无力消化颈线解套盘。",
            "突破后无量滞涨并持续回落，持有 23 个交易日最终收盘有效跌破冻结颈线并触发 -8% 止损。",
        ],
    },
    {
        "id": "L3",
        "outcome": "loss",
        "kind": "stock",
        "code": "600256",
        "signal_date": "2024-03-04",
        "archetype": "仅靠 drawdown_only 触发（半山腰反弹）",
        "headline": "颈线处于历史 55.7% 中高位，仅靠 2 年回撤放行导致假突破 -8.0%",
        "takeaway": [
            "在 v2 诊断中，drawdown_only 组（387 笔）胜率仅 28.42%、PF 仅 1.081，显著弱于 position_only（PF 1.386）与 both（PF 1.384）。",
            "该股虽较两年前高点回撤 43.2%，但拉长全历史看颈线仍处在 55.7% 的半山腰位置，并非真正的长期底部筹码真空区。",
            "突破后在 10 个交易日内迅速跌回冻结颈线下方触发止损，提示后续可对 drawdown_only 分支叠加更严的历史分位上限（如 <= 50%）。",
        ],
    },
    {
        "id": "L4",
        "outcome": "loss",
        "kind": "stock",
        "code": "000762",
        "signal_date": "2025-09-30",
        "archetype": "右端密集扎堆 4 触点假突破",
        "headline": "首触点后长期空白、末端 80%+ 密集拉锯 3 次，突破即见顶 -8.0%",
        "takeaway": [
            "展示 right_only_>80% 分支的边界风险：与 3 触点杯柄（W3）不同，当 4 个及以上触点全部挤在最右端 20% 区间时，前段长达 8 个月无任何中段验证。",
            "右侧短时间高频触碰往往演变为高位震荡派发箱体而非有序吸筹，9 月底放量冲线后买盘迅速枯竭。",
            "次日追高 +6.2% 入场，仅持有 9 个交易日便跌破冻结颈线 23.42 元触发 -8% 止损。",
        ],
    },
    {
        "id": "L5",
        "outcome": "loss",
        "kind": "etf",
        "code": "516060",
        "signal_date": "2025-04-01",
        "archetype": "系统性黑天鹅跳空破位（与 W5 同标的对照）",
        "headline": "4 月初关税大跌跳空砸穿颈线，2 个交易日 -8% 严守风控止损",
        "takeaway": [
            "与成功案例 W5 为同一只 ETF：4 月 1 日技术面完全合规（398 天跨度、4 触点、量比 2.04x、入场追高仅 +2.7%）。",
            "入场仅 2 个交易日便遭遇 2025-04-07 全市场系统性黑天鹅暴跌，价格直接跳空击穿冻结颈线与 -8% 止损线。",
            "此案例说明：单笔失败不可避免，但固定 -8% 止损在黑天鹅日干净切断尾部风险，保护本金以便 2 个月后在 W5 完整赢回 +23.5%！",
        ],
    },
]


def _extract_csv_name(csv_path: Path, code: str) -> str:
    try:
        head = pd.read_csv(csv_path, nrows=3, encoding="utf-8-sig", dtype=str)
        for col in ("name", "名称", "证券简称"):
            if col in head.columns:
                vals = head[col].dropna().astype(str).str.strip()
                if len(vals) and vals.iloc[0] and vals.iloc[0].lstrip("0") != code.lstrip("0"):
                    return vals.iloc[0]
    except Exception:
        pass
    return ""


def _board_label(kind: str, code: str) -> str:
    if kind == "etf":
        return "场内 ETF"
    if code.startswith("688"):
        return "科创板"
    if code.startswith("60"):
        return "沪市主板"
    if code.startswith("300"):
        return "创业板"
    if code.startswith(("000", "001", "002", "003")):
        return "深市主板"
    return "A股"


def _build_trade_payload(spec: dict[str, Any], instruments: dict[tuple[str, str], Any]) -> dict[str, Any]:
    kind = spec["kind"]
    code = spec["code"]
    sdate = spec["signal_date"]
    acc_path = RESEARCH_DIR / "accounts" / f"{kind}-{code}.json"
    acc = json.loads(acc_path.read_text(encoding="utf-8"))

    trade = next(
        tr for tr in acc["trades"]
        if str(tr["signal_date"])[:10] == sdate
        and (tr.get("pattern_types") or [""])[0] == "pure_neckline_bottom"
    )
    sig = next(s for s in acc["signals"] if str(s["signal_date"])[:10] == sdate)
    pid = trade["pattern_ids"][0]
    pat = next(p for p in sig["patterns"] if p["pattern_id"] == pid)
    ev = {e["code"]: e["value"] for e in pat["evidence"] if isinstance(e, dict)}

    td = ev["touch_distribution"]
    lp = ev["low_position"]
    nb = ev["neckline_breakout"]
    ns = ev["neckline_selection"]
    rh = ns["neckline_relative_height"]
    dc = ns["decline_check"]
    vc = ev.get("volume_confirmation") or {}
    tests = ev.get("neckline_tests") or ns.get("independent_tests") or []
    line = ns.get("selected_line") or pat["neckline"]
    kp = pat.get("key_points") or {}

    inst = instruments[(kind, code)]
    bars_res = load_research_bars(inst, root=ROOT)
    df = bars_res["bars"].copy().reset_index(drop=True)
    dates = df["date"].dt.strftime("%Y-%m-%d").tolist()
    date_to_idx = {d: i for i, d in enumerate(dates)}

    board = _board_label(kind, code)
    csv_name = _extract_csv_name(Path(inst.path), code)
    inst_name = csv_name or board
    display_title = f"{code} · {inst_name}" if csv_name else f"{board} · {code}"

    sig_local_idx = date_to_idx[sdate]
    entry_date = str(trade["entry_date"])[:10]
    exit_date = str(trade["exit_date"])[:10]
    entry_local_idx = date_to_idx[entry_date]
    exit_local_idx = date_to_idx[exit_date]

    nb_global_idx = int(nb["index"])
    index_offset = nb_global_idx - sig_local_idx
    slope = float(line["slope"])
    intercept = float(line["intercept"])

    touch_points = []
    for pos, t_item in enumerate(tests, start=1):
        t_date = str(t_item["pivot_date"])[:10]
        t_local = date_to_idx[t_date]
        t_level = float(t_item["level"])
        line_val = slope * (t_local + index_offset) + intercept
        rel_err = abs(line_val - t_level) / max(t_level, 1e-9)
        if rel_err >= 0.08:
            raise AssertionError(
                f"Neckline alignment mismatch on {spec['id']} {kind}:{code} touch {pos} ({t_date}): "
                f"line={line_val:.4f}, touch={t_level:.4f}, rel_err={rel_err:.4f}"
            )
        touch_points.append({
            "label": f"T{pos}",
            "date": t_date,
            "local_idx": t_local,
            "level": round(t_level, 4),
            "line_val": round(line_val, 4),
        })

    first_touch_local = touch_points[0]["local_idx"]
    last_touch_local = touch_points[-1]["local_idx"]
    frozen_date = str(ns.get("freeze_date") or ns.get("line_frozen_at") or touch_points[-1]["date"])[:10]
    frozen_local = date_to_idx.get(frozen_date, last_touch_local)
    base_low_date = str(kp.get("base_low_date") or "")[:10]
    base_low_local = date_to_idx.get(base_low_date)
    base_low_price = float(rh["base_price"])

    win_start = max(0, first_touch_local - 25)
    win_end = min(len(df) - 1, exit_local_idx + 25)

    vols = df["volume"].to_numpy(dtype=float)
    ma20_vol = pd.Series(vols).rolling(20, min_periods=5).mean().to_numpy()

    candles = []
    for i in range(win_start, win_end + 1):
        row = df.iloc[i]
        lv = slope * (i + index_offset) + intercept
        candles.append([
            dates[i],
            round(float(row["open"]), 4),
            round(float(row["high"]), 4),
            round(float(row["low"]), 4),
            round(float(row["close"]), 4),
            round(float(row["volume"]), 2),
            round(float(ma20_vol[i]), 2) if np.isfinite(ma20_vol[i]) else None,
            round(float(lv), 4),
        ])

    fn = float(nb["frozen_neckline"])
    entry_price = float(trade["entry_price"])
    exit_price = float(trade["exit_price"])
    target_price = float(trade["target_price"])
    stop_price = float(trade["stop_price"])

    closed_below_neck_in_hold = False
    for j in range(entry_local_idx, exit_local_idx + 1):
        lv_j = slope * (j + index_offset) + intercept
        if float(df.iloc[j]["close"]) < lv_j:
            closed_below_neck_in_hold = True
            break

    post_end = min(len(df) - 1, exit_local_idx + 30)
    post_highs = [float(df.iloc[j]["high"]) for j in range(exit_local_idx + 1, post_end + 1)]
    post_max_high = max(post_highs) if post_highs else None
    post_max_vs_entry = ((post_max_high / entry_price - 1.0) * 100.0) if post_max_high is not None else None
    post_hit_target = bool(post_max_high is not None and post_max_high >= target_price)

    chase_pct = (entry_price / fn - 1.0) * 100.0
    bo_close = float(nb["close"])
    bo_dist_pct = (bo_close / fn - 1.0) * 100.0
    span_days = int(td["touch_span_days"])
    inter_positions = [float(x) for x in (td.get("interior_touch_positions") or [])]
    all_positions = [0.0] + inter_positions + [1.0]

    first_dt = pd.Timestamp(touch_points[0]["date"])
    mid_dt = first_dt + pd.Timedelta(days=span_days / 2.0)
    mid_local = first_touch_local
    for idx_scan in range(first_touch_local, last_touch_local + 1):
        if pd.Timestamp(dates[idx_scan]) >= mid_dt:
            mid_local = idx_scan
            break

    return {
        **spec,
        "name": inst_name,
        "display_title": display_title,
        "entry_date": entry_date,
        "exit_date": exit_date,
        "entry_price": round(entry_price, 4),
        "exit_price": round(exit_price, 4),
        "target_price": round(target_price, 4),
        "stop_price": round(stop_price, 4),
        "frozen_neckline": round(fn, 4),
        "breakout_close": round(bo_close, 4),
        "return_pct": round(float(trade["return_pct"]) * 100.0, 2),
        "pnl": round(float(trade["pnl"]), 0),
        "holding_sessions": int(trade.get("holding_sessions") or 0),
        "exit_reason": str(trade.get("exit_reason")),
        "n_tests": int(td["independent_test_count"]),
        "span_days": span_days,
        "span_months": round(span_days / 30.44, 1),
        "last_touch_age_days": int(td["last_touch_age_days"]),
        "interior_positions": [round(x * 100.0, 1) for x in inter_positions],
        "all_positions": [round(x * 100.0, 1) for x in all_positions],
        "right_half_touch_count": int(td.get("right_half_touch_count") or 0),
        "low_source": str(lp["trigger_source"]),
        "position_ratio_pct": round(float(lp["position_ratio"]) * 100.0, 1) if lp.get("position_ratio") is not None else None,
        "pre_drawdown_pct": round(float(lp["prepattern_drawdown"]) * 100.0, 1) if lp.get("prepattern_drawdown") is not None else None,
        "rel_height_pct": round(float(rh["relative_height"]) * 100.0, 1),
        "neckline_decline_pct": round(-float(dc["relative_decline"]) * 100.0, 1),
        "volume_ratio": round(float(vc["volume_ratio"]), 2) if vc.get("volume_ratio") is not None else None,
        "chase_pct": round(chase_pct, 1),
        "bo_dist_pct": round(bo_dist_pct, 1),
        "closed_below_neck_in_hold": closed_below_neck_in_hold,
        "exit_above_neckline": bool(exit_price > fn),
        "post_max_high": round(post_max_high, 4) if post_max_high is not None else None,
        "post_max_vs_entry_pct": round(post_max_vs_entry, 1) if post_max_vs_entry is not None else None,
        "post_hit_target": post_hit_target,
        "post_bars_checked": max(0, post_end - exit_local_idx),
        "chart": {
            "candles": candles,
            "touches": [
                {
                    "label": tp["label"],
                    "i": tp["local_idx"] - win_start,
                    "date": tp["date"],
                    "level": tp["level"],
                    "line_val": tp["line_val"],
                    "u_pct": round(all_positions[idx] * 100.0, 1),
                }
                for idx, tp in enumerate(touch_points)
            ],
            "first_touch_i": first_touch_local - win_start,
            "last_touch_i": last_touch_local - win_start,
            "mid_50_i": mid_local - win_start,
            "frozen_i": frozen_local - win_start,
            "base_low_i": (base_low_local - win_start) if (base_low_local is not None and win_start <= base_low_local <= win_end) else None,
            "base_low_price": round(base_low_price, 4),
            "base_low_date": base_low_date,
            "signal_i": sig_local_idx - win_start,
            "entry_i": entry_local_idx - win_start,
            "exit_i": exit_local_idx - win_start,
            "decimals": 3 if kind == "etf" else 2,
        },
    }


def _fmt_low_source(src: str) -> str:
    return {
        "both": "历史低位 + 大跌双确认",
        "position_only": "仅历史低位 (<=35%)",
        "drawdown_only": "仅两年大跌 (>=40%)",
    }.get(src, src)


def _render_html(trades: list[dict[str, Any]]) -> str:
    wins = [t for t in trades if t["outcome"] == "win"]
    losses = [t for t in trades if t["outcome"] == "loss"]

    def _row_html(t: dict[str, Any], slide_idx: int) -> str:
        is_win = t["outcome"] == "win"
        cls = "win-text" if is_win else "loss-text"
        pill_cls = "pill-win" if is_win else "pill-loss"
        return (
            f'<tr class="jump-row" onclick="goSlide({slide_idx})">'
            f'<td><span class="id-pill {pill_cls}">{t["id"]}</span></td>'
            f'<td><div class="sym-code">{t["code"]}</div><div class="sym-name">{t["name"]}</div></td>'
            f'<td><div class="arch-tag">{t["archetype"]}</div><div class="arch-sub">{t["n_tests"]} 触点 · {t["span_days"]}天 · 持 {t["holding_sessions"]}日</div></td>'
            f'<td class="mono">{t["chase_pct"]:+.1f}%</td>'
            f'<td class="mono">{t["volume_ratio"]:.2f}x</td>'
            f'<td class="mono {cls}" style="font-weight:700">{t["return_pct"]:+.1f}%</td>'
            f'<td class="mono {cls}">¥{t["pnl"]:+,.0f}</td>'
            f'</tr>'
        )

    win_rows = "\n".join(_row_html(t, 3 + i) for i, t in enumerate(wins))
    loss_rows = "\n".join(_row_html(t, 8 + i) for i, t in enumerate(losses))

    trade_slides_html = []
    for idx, t in enumerate(trades):
        slide_num = 3 + idx
        is_win = t["outcome"] == "win"
        badge_cls = "badge-win" if is_win else "badge-loss"
        badge_txt = "✓ 止盈达标" if is_win else "✕ 止损出局"
        ret_cls = "win-text" if is_win else "loss-text"
        dec = t["chart"]["decimals"]
        pfmt = f".{dec}f"

        dots = []
        for pos_idx, u in enumerate(t["all_positions"]):
            lbl = f"T{pos_idx + 1}"
            is_right = u >= 50.0
            dot_cls = "tl-dot right-dot" if is_right else "tl-dot"
            dots.append(
                f'<div class="{dot_cls}" style="left:{u:.1f}%" title="{lbl}: {u:.1f}%">'
                f'<span>{lbl}</span></div>'
            )
        timeline_html = "".join(dots)

        post_note_html = ""
        if not is_win:
            if not t["closed_below_neck_in_hold"] and t["exit_above_neckline"]:
                extra = (
                    f"止损后 {t['post_bars_checked']} 日内最高反弹至 {t['post_max_high']:{pfmt}}（相对入场 {t['post_max_vs_entry_pct']:+.1f}%）"
                    + ("，后续甚至触及第一目标！" if t["post_hit_target"] else "。")
                ) if t["post_max_high"] is not None else ""
                post_note_html = (
                    f'<div class="audit-banner audit-whipsaw">'
                    f'<strong>洗盘审计：</strong>持仓全程未收盘跌破冻结颈线（{t["frozen_neckline"]:{pfmt}}），止损价 {t["exit_price"]:{pfmt}} 仍在颈线上方。{extra}'
                    f'</div>'
                )
            else:
                extra = (
                    f"止损后 {t['post_bars_checked']} 日最高 {t['post_max_high']:{pfmt}}（{t['post_max_vs_entry_pct']:+.1f}%）。"
                ) if t["post_max_high"] is not None else ""
                post_note_html = (
                    f'<div class="audit-banner audit-realbreak">'
                    f'<strong>破位审计：</strong>持仓期间收盘跌破冻结颈线（{t["frozen_neckline"]:{pfmt}}），属于有效失败突破，-8% 止损有效控制下行风险。{extra}'
                    f'</div>'
                )

        takeaways_li = "".join(f"<li>{line}</li>" for line in t["takeaway"])
        inter_str = " / ".join(f"{x:.0f}%" for x in t["interior_positions"])
        pos_str = f"{t['position_ratio_pct']:.1f}%" if t["position_ratio_pct"] is not None else "—"
        dd_str = f"{t['pre_drawdown_pct']:.1f}%" if t["pre_drawdown_pct"] is not None else "—"

        trade_slides_html.append(f'''
        <section class="slide trade-slide" data-slide="{slide_num}" data-trade-idx="{idx}">
          <div class="slide-header">
            <div class="header-left">
              <span class="id-pill {"pill-win" if is_win else "pill-loss"}">{t["id"]}</span>
              <h2 class="trade-title">{t["display_title"]}</h2>
              <span class="arch-chip">{t["archetype"]}</span>
            </div>
            <div class="header-right">
              <span class="outcome-badge {badge_cls}">{badge_txt}</span>
              <span class="hero-ret mono {ret_cls}">{t["return_pct"]:+.2f}%</span>
              <span class="hero-pnl mono {ret_cls}">¥{t["pnl"]:+,.0f}</span>
            </div>
          </div>
          <div class="trade-headline">{t["headline"]}</div>
          <div class="trade-body">
            <div class="chart-panel">
              <div class="chart-legend">
                <span><i class="lg-line" style="background:#F59E0B"></i>冻结颈线</span>
                <span><i class="lg-dot" style="background:#38BDF8"></i>独立触点 T1..T{t["n_tests"]}</span>
                <span><i class="lg-box" style="background:rgba(245,158,11,0.22);border:1px solid rgba(245,158,11,0.5)"></i>右半段蓄势 [50%,100%]</span>
                <span><i class="lg-dash" style="border-color:#34D399"></i>目标 {t["target_price"]:{pfmt}}</span>
                <span><i class="lg-dash" style="border-color:#FB7185"></i>止损 {t["stop_price"]:{pfmt}}</span>
                <span class="legend-hint">悬停 K 线查看明细</span>
              </div>
              <div class="canvas-wrap">
                <canvas id="chart-{idx}"></canvas>
                <div class="chart-tooltip" id="tooltip-{idx}"></div>
              </div>
            </div>
            <div class="info-panel">
              <div class="exec-strip">
                <div><span>信号 / 入场</span><strong class="mono">{t["signal_date"]} → {t["entry_date"]}</strong></div>
                <div><span>入场 → 退出</span><strong class="mono">{t["entry_price"]:{pfmt}} → {t["exit_price"]:{pfmt}}</strong></div>
                <div><span>持有 / 颈线</span><strong class="mono">{t["holding_sessions"]} 交易日 · {t["frozen_neckline"]:{pfmt}}</strong></div>
              </div>

              <div class="timeline-card">
                <div class="tl-head">
                  <span>触点时间轴分布（中间点：{inter_str}）</span>
                  <span class="mono">{t["span_days"]}天 ({t["span_months"]}月)</span>
                </div>
                <div class="tl-track">
                  <div class="tl-right-zone"></div>
                  <div class="tl-mid-mark">50%</div>
                  {timeline_html}
                </div>
              </div>

              <div class="kpi-grid">
                <div class="kpi-box"><span>独立触点</span><strong class="mono">{t["n_tests"]} 次 (右半 {t["right_half_touch_count"]})</strong></div>
                <div class="kpi-box"><span>入场追高</span><strong class="mono {"warn-text" if t["chase_pct"] >= 8.0 else "ok-text"}">{t["chase_pct"]:+.1f}%</strong></div>
                <div class="kpi-box"><span>突破量比</span><strong class="mono {"warn-text" if (t["volume_ratio"] or 0) < 1.0 else "ok-text"}">{t["volume_ratio"]:.2f}x</strong></div>
                <div class="kpi-box"><span>相对高度</span><strong class="mono">{t["rel_height_pct"]:.1f}%</strong></div>
                <div class="kpi-box"><span>历史分位 / 回撤</span><strong class="mono">{pos_str} / {dd_str}</strong></div>
                <div class="kpi-box"><span>低位触发来源</span><strong>{_fmt_low_source(t["low_source"])}</strong></div>
              </div>

              {post_note_html}

              <div class="takeaway-card">
                <div class="tk-title">复盘洞察</div>
                <ul>{takeaways_li}</ul>
              </div>
            </div>
          </div>
        </section>
        ''')

    nav_pills = [
        '<button class="nav-pill" data-target="1" onclick="goSlide(1)">封面</button>',
        '<button class="nav-pill" data-target="2" onclick="goSlide(2)">10笔总览</button>',
    ]
    for i, t in enumerate(trades):
        cls = "pill-nav-win" if t["outcome"] == "win" else "pill-nav-loss"
        nav_pills.append(
            f'<button class="nav-pill {cls}" data-target="{3 + i}" onclick="goSlide({3 + i})">{t["id"]}</button>'
        )
    nav_pills.append('<button class="nav-pill" data-target="13" onclick="goSlide(13)">规律总结</button>')
    nav_pills_html = "".join(nav_pills)

    avg_win_chase = sum(t["chase_pct"] for t in wins) / len(wins)
    avg_loss_chase = sum(t["chase_pct"] for t in losses) / len(losses)
    avg_win_vr = sum(t["volume_ratio"] or 0 for t in wins) / len(wins)
    avg_loss_vr = sum(t["volume_ratio"] or 0 for t in losses) / len(losses)
    avg_win_pos = sum(t["position_ratio_pct"] or 0 for t in wins) / len(wins)
    avg_loss_pos = sum(t["position_ratio_pct"] or 0 for t in losses) / len(losses)
    avg_win_ret = sum(t["return_pct"] for t in wins) / len(wins)
    avg_loss_ret = sum(t["return_pct"] for t in losses) / len(losses)

    trades_json = json.dumps(trades, ensure_ascii=False)

    return f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>纯颈线大底 v2 · 10 笔典型交易实战复盘 Slide 报告</title>
<style>
  :root {{
    --bg: #0B1120;
    --bg-card: #111A2E;
    --bg-card-2: #162238;
    --border: rgba(148, 163, 184, 0.16);
    --text: #F1F5F9;
    --text-muted: #94A3B8;
    --gold: #F59E0B;
    --sky: #38BDF8;
    --win: #10B981;
    --loss: #F43F5E;
    --candle-up: #EF4444;
    --candle-down: #10B981;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%; height: 100%;
    background: var(--bg);
    color: var(--text);
    font-family: "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    overflow: hidden;
    -webkit-font-smoothing: antialiased;
  }}
  .mono {{
    font-family: "JetBrains Mono", "SF Mono", Menlo, Consolas, monospace;
    font-variant-numeric: tabular-nums;
  }}
  .win-text {{ color: #34D399; }}
  .loss-text {{ color: #FB7185; }}
  .warn-text {{ color: #FBBF24; }}
  .ok-text {{ color: #34D399; }}

  .progress-bar {{
    position: fixed; top: 0; left: 0; height: 3px; width: 0%;
    background: linear-gradient(90deg, var(--sky), var(--gold));
    transition: width 0.25s ease; z-index: 200;
  }}
  .top-nav {{
    position: fixed; top: 10px; left: 20px; right: 20px; height: 36px;
    display: flex; align-items: center; justify-content: space-between;
    z-index: 150; pointer-events: none;
  }}
  .brand-mark {{
    display: flex; align-items: center; gap: 8px;
    font-size: 12px; font-weight: 600; color: var(--text-muted);
    letter-spacing: 0.04em; pointer-events: auto;
  }}
  .brand-dot {{
    width: 8px; height: 8px; border-radius: 50%;
    background: linear-gradient(135deg, var(--sky), var(--gold));
  }}
  .pill-bar {{
    display: flex; align-items: center; gap: 4px;
    background: rgba(17, 26, 46, 0.86);
    border: 1px solid var(--border);
    padding: 3px 6px; border-radius: 999px;
    backdrop-filter: blur(8px);
    pointer-events: auto;
  }}
  .nav-pill {{
    background: transparent; border: none; color: var(--text-muted);
    font-size: 11px; font-weight: 600; padding: 4px 8px; border-radius: 999px;
    cursor: pointer; transition: all 0.15s;
  }}
  .nav-pill:hover {{ color: #fff; background: rgba(255,255,255,0.08); }}
  .nav-pill.active {{ color: #0B1120; background: var(--sky); }}
  .nav-pill.pill-nav-win.active {{ background: #34D399; color: #06281E; }}
  .nav-pill.pill-nav-loss.active {{ background: #FB7185; color: #2D0712; }}

  .deck {{
    position: relative; width: 100vw; height: 100vh;
    background:
      radial-gradient(circle at 12% 10%, rgba(56,189,248,0.08), transparent 45%),
      radial-gradient(circle at 88% 92%, rgba(245,158,11,0.07), transparent 45%),
      var(--bg);
  }}
  .slide {{
    position: absolute; inset: 0;
    padding: 54px 28px 54px;
    display: flex; flex-direction: column;
    opacity: 0; visibility: hidden; pointer-events: none;
    transform: translateY(8px);
    transition: opacity 0.28s ease, transform 0.28s ease;
    overflow: hidden;
  }}
  .slide.active {{
    opacity: 1; visibility: visible; pointer-events: auto; transform: translateY(0);
  }}

  .cover-wrap {{
    flex: 1; display: flex; flex-direction: column; justify-content: center;
    max-width: 1180px; width: 100%; margin: 0 auto; gap: 22px;
  }}
  .cover-eyebrow {{
    display: inline-flex; align-items: center; gap: 8px; align-self: flex-start;
    padding: 5px 12px; border-radius: 999px;
    background: rgba(56,189,248,0.12); border: 1px solid rgba(56,189,248,0.3);
    color: var(--sky); font-size: 12px; font-weight: 600; letter-spacing: 0.04em;
  }}
  .cover-title {{
    font-size: clamp(32px, 4.2vw, 54px); font-weight: 800; line-height: 1.12;
    letter-spacing: -0.02em;
    background: linear-gradient(135deg, #FFFFFF 20%, #93C5FD 65%, #FBBF24 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }}
  .cover-sub {{
    font-size: 15px; color: var(--text-muted); max-width: 820px; line-height: 1.65;
  }}
  .cover-kpis {{
    display: grid; grid-template-columns: repeat(5, 1fr); gap: 14px;
  }}
  .cover-kpi {{
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 14px; padding: 16px 18px;
  }}
  .cover-kpi .lbl {{ font-size: 12px; color: var(--text-muted); margin-bottom: 6px; }}
  .cover-kpi .val {{ font-size: 26px; font-weight: 800; color: #fff; }}
  .cover-kpi .sub {{ font-size: 11px; color: #34D399; margin-top: 4px; }}
  .evo-strip {{
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px;
  }}
  .evo-card {{
    background: rgba(22, 34, 56, 0.72); border: 1px solid var(--border);
    border-radius: 12px; padding: 14px 16px;
  }}
  .evo-card.highlight {{ border-color: rgba(245,158,11,0.45); background: rgba(245,158,11,0.07); }}
  .evo-card h4 {{ font-size: 13px; margin-bottom: 6px; color: #E2E8F0; }}
  .evo-card p {{ font-size: 12px; color: var(--text-muted); line-height: 1.5; }}
  .cover-actions {{ display: flex; gap: 12px; margin-top: 4px; }}
  .cta-btn {{
    padding: 10px 20px; border-radius: 10px; font-size: 13px; font-weight: 700;
    cursor: pointer; border: 1px solid transparent; transition: all 0.15s;
  }}
  .cta-primary {{ background: linear-gradient(135deg, #38BDF8, #0284C7); color: #04131E; }}
  .cta-primary:hover {{ filter: brightness(1.1); }}
  .cta-ghost {{ background: var(--bg-card); color: var(--text); border-color: var(--border); }}
  .cta-ghost:hover {{ border-color: var(--sky); }}

  .section-head {{
    display: flex; justify-content: space-between; align-items: flex-end;
    margin-bottom: 14px;
  }}
  .section-head h2 {{ font-size: 24px; font-weight: 800; }}
  .section-head p {{ font-size: 12px; color: var(--text-muted); }}
  .matrix-grid {{
    flex: 1; display: grid; grid-template-columns: 1fr 1fr; gap: 18px; min-height: 0;
  }}
  .matrix-card {{
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 14px; padding: 14px 16px; display: flex; flex-direction: column; min-height: 0;
  }}
  .matrix-card.win-card {{ border-top: 3px solid #10B981; }}
  .matrix-card.loss-card {{ border-top: 3px solid #F43F5E; }}
  .matrix-card h3 {{
    font-size: 15px; font-weight: 700; margin-bottom: 10px;
    display: flex; justify-content: space-between; align-items: center;
  }}
  .matrix-table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  .matrix-table th {{
    text-align: left; color: var(--text-muted); font-weight: 600; font-size: 11px;
    padding: 6px 6px; border-bottom: 1px solid var(--border);
  }}
  .matrix-table td {{
    padding: 9px 6px; border-bottom: 1px solid rgba(148,163,184,0.08);
    vertical-align: middle;
  }}
  .jump-row {{ cursor: pointer; transition: background 0.15s; }}
  .jump-row:hover {{ background: rgba(56,189,248,0.09); }}
  .sym-code {{ font-weight: 700; font-size: 12px; white-space: nowrap; }}
  .sym-name {{ font-size: 11px; color: var(--text-muted); white-space: nowrap; }}
  .matrix-table td.mono {{ white-space: nowrap; }}
  .arch-tag {{ font-weight: 600; font-size: 12px; color: #E2E8F0; }}
  .arch-sub {{ font-size: 11px; color: var(--text-muted); margin-top: 2px; }}

  .id-pill {{
    display: inline-block; padding: 3px 8px; border-radius: 6px;
    font-size: 11px; font-weight: 800; letter-spacing: 0.03em;
  }}
  .pill-win {{ background: rgba(16,185,129,0.18); color: #34D399; border: 1px solid rgba(16,185,129,0.4); }}
  .pill-loss {{ background: rgba(244,63,94,0.18); color: #FB7185; border: 1px solid rgba(244,63,94,0.4); }}
  .outcome-badge {{
    padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700;
  }}
  .badge-win {{ background: rgba(16,185,129,0.18); color: #34D399; border: 1px solid rgba(16,185,129,0.45); }}
  .badge-loss {{ background: rgba(244,63,94,0.18); color: #FB7185; border: 1px solid rgba(244,63,94,0.45); }}

  .slide-header {{
    display: flex; justify-content: space-between; align-items: center; gap: 12px;
    margin-bottom: 4px;
  }}
  .header-left {{ display: flex; align-items: center; gap: 10px; min-width: 0; }}
  .trade-title {{ font-size: 20px; font-weight: 800; white-space: nowrap; }}
  .arch-chip {{
    font-size: 11px; font-weight: 600; color: var(--gold);
    background: rgba(245,158,11,0.12); border: 1px solid rgba(245,158,11,0.32);
    padding: 3px 10px; border-radius: 999px; white-space: nowrap;
  }}
  .header-right {{ display: flex; align-items: center; gap: 12px; white-space: nowrap; }}
  .hero-ret {{ font-size: 22px; font-weight: 800; }}
  .hero-pnl {{ font-size: 14px; font-weight: 700; opacity: 0.9; }}
  .trade-headline {{
    font-size: 13px; color: #CBD5E1; margin-bottom: 10px;
  }}
  .trade-body {{
    flex: 1; display: grid; grid-template-columns: 1.85fr 1fr; gap: 16px; min-height: 0;
  }}
  .chart-panel {{
    background: var(--bg-card); border: 1px solid var(--border); border-radius: 14px;
    padding: 10px 12px; display: flex; flex-direction: column; min-height: 0;
  }}
  .chart-legend {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 12px;
    font-size: 11px; color: var(--text-muted); margin-bottom: 6px;
  }}
  .chart-legend span {{ display: inline-flex; align-items: center; gap: 5px; }}
  .lg-line {{ display: inline-block; width: 14px; height: 2px; }}
  .lg-dash {{ display: inline-block; width: 14px; height: 0; border-top: 2px dashed; }}
  .lg-dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; }}
  .lg-box {{ display: inline-block; width: 12px; height: 9px; border-radius: 2px; }}
  .legend-hint {{ margin-left: auto; color: #64748B; font-size: 10px; }}
  .canvas-wrap {{ position: relative; flex: 1; min-height: 0; width: 100%; }}
  .canvas-wrap canvas {{ width: 100%; height: 100%; display: block; cursor: crosshair; }}
  .chart-tooltip {{
    position: absolute; top: 8px; left: 8px; pointer-events: none;
    background: rgba(11, 17, 32, 0.92); border: 1px solid rgba(56,189,248,0.35);
    border-radius: 8px; padding: 6px 10px; font-size: 11px; line-height: 1.5;
    display: none; z-index: 20; box-shadow: 0 8px 24px rgba(0,0,0,0.4);
  }}

  .info-panel {{
    display: flex; flex-direction: column; gap: 9px; min-height: 0; overflow: hidden;
  }}
  .exec-strip {{
    background: var(--bg-card); border: 1px solid var(--border); border-radius: 10px;
    padding: 9px 12px; display: grid; grid-template-columns: 1fr; gap: 5px;
  }}
  .exec-strip > div {{
    display: flex; justify-content: space-between; align-items: center; font-size: 11.5px;
  }}
  .exec-strip span {{ color: var(--text-muted); }}

  .timeline-card {{
    background: var(--bg-card); border: 1px solid var(--border); border-radius: 10px;
    padding: 9px 12px 14px;
  }}
  .tl-head {{
    display: flex; justify-content: space-between; font-size: 11px; color: var(--text-muted);
    margin-bottom: 12px;
  }}
  .tl-track {{
    position: relative; height: 10px; border-radius: 999px;
    background: rgba(148,163,184,0.15); margin: 8px 8px 6px;
  }}
  .tl-right-zone {{
    position: absolute; left: 50%; right: 0; top: 0; bottom: 0;
    background: rgba(245,158,11,0.35); border-radius: 0 999px 999px 0;
    border-left: 1px dashed var(--gold);
  }}
  .tl-mid-mark {{
    position: absolute; left: 50%; top: 13px; transform: translateX(-50%);
    font-size: 9px; color: var(--gold); font-family: monospace;
  }}
  .tl-dot {{
    position: absolute; top: 50%; width: 10px; height: 10px; border-radius: 50%;
    transform: translate(-50%, -50%);
    background: #94A3B8; border: 2px solid #0B1120;
  }}
  .tl-dot.right-dot {{ background: var(--sky); }}
  .tl-dot span {{
    position: absolute; bottom: 11px; left: 50%; transform: translateX(-50%);
    font-size: 9px; color: #E2E8F0; font-family: monospace; white-space: nowrap;
  }}

  .kpi-grid {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 7px;
  }}
  .kpi-box {{
    background: var(--bg-card); border: 1px solid var(--border); border-radius: 9px;
    padding: 7px 10px; display: flex; flex-direction: column; gap: 2px;
  }}
  .kpi-box span {{ font-size: 10.5px; color: var(--text-muted); }}
  .kpi-box strong {{ font-size: 12px; color: #F8FAFC; }}

  .audit-banner {{
    border-radius: 9px; padding: 8px 10px; font-size: 11px; line-height: 1.48;
  }}
  .audit-whipsaw {{
    background: rgba(245,158,11,0.12); border: 1px solid rgba(245,158,11,0.38); color: #FDE68A;
  }}
  .audit-realbreak {{
    background: rgba(244,63,94,0.11); border: 1px solid rgba(244,63,94,0.34); color: #FECDD3;
  }}

  .takeaway-card {{
    flex: 1; background: var(--bg-card-2); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 12px; display: flex; flex-direction: column; min-height: 0; overflow-y: auto;
  }}
  .tk-title {{
    font-size: 11.5px; font-weight: 700; color: var(--sky); margin-bottom: 6px;
    letter-spacing: 0.04em;
  }}
  .takeaway-card ul {{ padding-left: 16px; display: flex; flex-direction: column; gap: 6px; }}
  .takeaway-card li {{ font-size: 11.5px; line-height: 1.5; color: #E2E8F0; }}

  .summary-grid {{
    flex: 1; display: grid; grid-template-columns: 1.15fr 1fr; gap: 18px; min-height: 0;
  }}
  .sum-card {{
    background: var(--bg-card); border: 1px solid var(--border); border-radius: 14px;
    padding: 16px 18px; display: flex; flex-direction: column; gap: 12px;
  }}
  .sum-card h3 {{ font-size: 15px; font-weight: 700; color: #F8FAFC; }}
  .cmp-table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  .cmp-table th {{
    text-align: left; padding: 7px 8px; color: var(--text-muted);
    border-bottom: 1px solid var(--border); font-size: 11px;
  }}
  .cmp-table td {{
    padding: 9px 8px; border-bottom: 1px solid rgba(148,163,184,0.1);
  }}
  .next-item {{
    background: var(--bg-card-2); border: 1px solid var(--border); border-left: 3px solid var(--gold);
    border-radius: 10px; padding: 11px 13px;
  }}
  .next-item h4 {{ font-size: 13px; font-weight: 700; color: #FDE68A; margin-bottom: 4px; }}
  .next-item p {{ font-size: 12px; color: #CBD5E1; line-height: 1.5; }}

  .bottom-nav {{
    position: fixed; bottom: 10px; left: 24px; right: 24px; height: 34px;
    display: flex; align-items: center; justify-content: space-between;
    z-index: 150; pointer-events: none;
  }}
  .key-hint {{ font-size: 11px; color: #64748B; pointer-events: auto; }}
  .ctrl-group {{
    display: flex; align-items: center; gap: 10px; pointer-events: auto;
    background: rgba(17, 26, 46, 0.88); border: 1px solid var(--border);
    padding: 4px 10px; border-radius: 999px; backdrop-filter: blur(8px);
  }}
  .ctrl-btn {{
    background: rgba(255,255,255,0.08); border: none; color: #fff;
    width: 26px; height: 26px; border-radius: 50%; cursor: pointer;
    font-size: 13px; display: inline-flex; align-items: center; justify-content: center;
  }}
  .ctrl-btn:hover {{ background: rgba(56,189,248,0.28); }}
  .slide-count {{ font-size: 12px; color: var(--text-muted); min-width: 52px; text-align: center; }}
</style>
</head>
<body>
<div class="progress-bar" id="progressBar"></div>

<div class="top-nav">
  <div class="brand-mark"><span class="brand-dot"></span>CAISEN · PURE NECKLINE v2 CASEBOOK</div>
  <div class="pill-bar" id="pillBar">{nav_pills_html}</div>
</div>

<div class="deck">
  <section class="slide active" data-slide="1">
    <div class="cover-wrap">
      <div class="cover-eyebrow">1,000 标的全历史回测 · 真实 K 线与冻结颈线复盘</div>
      <h1 class="cover-title">纯颈线大底 v2<br/>10 笔典型交易实战复盘报告</h1>
      <p class="cover-sub">
        精选 <strong>5 笔经典止盈成功</strong> 与 <strong>5 笔典型止损失败</strong> 真实交易（全部来自 2024–2025 实盘行情回放），逐笔还原日 K 线、冻结颈线、独立触点分布、右半段蓄势区、突破量能与第一测幅目标/止损线，直观看清「什么形态能赚大钱」与「哪些根因导致止损」。
      </p>
      <div class="cover-kpis">
        <div class="cover-kpi"><div class="lbl">主底交易笔数</div><div class="val mono">2,128</div><div class="sub">较 v1 精简 49.8%</div></div>
        <div class="cover-kpi"><div class="lbl">主底胜率</div><div class="val mono">32.99%</div><div class="sub">全组合 33.66%</div></div>
        <div class="cover-kpi"><div class="lbl">主底盈亏比 PF</div><div class="val mono">1.323</div><div class="sub">较基线 +0.166</div></div>
        <div class="cover-kpi"><div class="lbl">单笔均收益</div><div class="val mono">+1.92%</div><div class="sub">较 v1 +74.5%</div></div>
        <div class="cover-kpi"><div class="lbl">全组合最大回撤</div><div class="val mono">1.38%</div><div class="sub">较基线 -68.6%</div></div>
      </div>
      <div class="evo-strip">
        <div class="evo-card">
          <h4>基线 v17（W底 + 头肩底）</h4>
          <p>主底 6,186 笔 · 胜率 31.15% · PF 1.157 · 全组合最大回撤 4.39%</p>
        </div>
        <div class="evo-card">
          <h4>纯颈线 v1（去形态校验）</h4>
          <p>主底 4,239 笔 · 胜率 31.38% · PF 1.181 · 全组合最大回撤 2.80%</p>
        </div>
        <div class="evo-card highlight">
          <h4>纯颈线 v2（跨度 &gt;=6月 + 右半段蓄势）</h4>
          <p>主底 2,128 笔 · 胜率 32.99% · PF 1.323 · 均收益 +1.92% · 回撤 1.38%</p>
        </div>
      </div>
      <div class="cover-actions">
        <button class="cta-btn cta-primary" onclick="goSlide(2)">查看 10 笔交易总览 →</button>
        <button class="cta-btn cta-ghost" onclick="goSlide(3)">直接进入 W1 首笔成功复盘</button>
        <button class="cta-btn cta-ghost" onclick="goSlide(8)">直接进入 L1 首笔失败复盘</button>
      </div>
    </div>
  </section>

  <section class="slide" data-slide="2">
    <div class="section-head">
      <div>
        <h2>10 笔精选样本总览矩阵</h2>
        <p>覆盖 5 类典型高胜率成功结构 vs 5 类核心失败根因（点击任意一行直接跳转至该笔 K 线复盘页）</p>
      </div>
      <div class="mono" style="font-size:12px;color:var(--text-muted)">数据源：full1000-pure-neckline-v2-20261128</div>
    </div>
    <div class="matrix-grid">
      <div class="matrix-card win-card">
        <h3><span>✓ 5 笔成功样本（止盈达标）</span><span class="mono win-text" style="font-size:12px">均收益 +{avg_win_ret:.1f}%</span></h3>
        <table class="matrix-table">
          <thead><tr><th>编号</th><th>标的</th><th>典型特征</th><th>追高</th><th>量比</th><th>收益</th><th>盈亏</th></tr></thead>
          <tbody>{win_rows}</tbody>
        </table>
      </div>
      <div class="matrix-card loss-card">
        <h3><span>✕ 5 笔失败样本（止损出局）</span><span class="mono loss-text" style="font-size:12px">均收益 {avg_loss_ret:.1f}%</span></h3>
        <table class="matrix-table">
          <thead><tr><th>编号</th><th>标的</th><th>失败根因</th><th>追高</th><th>量比</th><th>收益</th><th>盈亏</th></tr></thead>
          <tbody>{loss_rows}</tbody>
        </table>
      </div>
    </div>
  </section>

  {"".join(trade_slides_html)}

  <section class="slide" data-slide="13">
    <div class="section-head">
      <div>
        <h2>复盘总结：成功 vs 失败共性规律与 v3 优化方向</h2>
        <p>结合 10 笔逐笔案例与 1,000 标的 2,128 笔纯颈线 v2 全量诊断结论</p>
      </div>
    </div>
    <div class="summary-grid">
      <div class="sum-card">
        <h3>10 笔精选样本 &amp; 全样本特征对照</h3>
        <table class="cmp-table">
          <thead><tr><th>核心维度</th><th class="win-text">5 笔成功样本均值</th><th class="loss-text">5 笔失败样本均值</th><th>全量 2,128 笔 v2 统计证据</th></tr></thead>
          <tbody>
            <tr><td><strong>入场追高%</strong></td><td class="mono win-text">{avg_win_chase:+.1f}%</td><td class="mono loss-text">{avg_loss_chase:+.1f}%</td><td>&lt;3% PF <strong>1.574</strong> vs &gt;=10% 突破净亏 -¥54.8万</td></tr>
            <tr><td><strong>突破量比</strong></td><td class="mono win-text">{avg_win_vr:.2f}x</td><td class="mono loss-text">{avg_loss_vr:.2f}x</td><td>缩量 (&lt;1.0x) 缺乏承接，放量 1.5–3x 更稳健</td></tr>
            <tr><td><strong>颈线历史分位</strong></td><td class="mono win-text">{avg_win_pos:.1f}%</td><td class="mono loss-text">{avg_loss_pos:.1f}%</td><td>both/position_only PF <strong>1.385</strong> vs drawdown_only 1.081</td></tr>
            <tr><td><strong>触点分布结构</strong></td><td>多触点 / 双端 / 3点杯柄</td><td>右端4点扎堆 / 缩量假破</td><td>both_ends PF <strong>2.011</strong>；&gt;=4 触点 PF <strong>1.479</strong></td></tr>
            <tr><td><strong>单笔均收益</strong></td><td class="mono win-text">{avg_win_ret:+.1f}%</td><td class="mono loss-text">{avg_loss_ret:+.1f}%</td><td>主底整体 PF <strong>1.323</strong>，盈亏比 2.73 : 1</td></tr>
          </tbody>
        </table>
        <div style="font-size:12px;color:var(--text-muted);line-height:1.6;margin-top:auto;">
          <strong>核心结论：</strong>v2 的「首末触点跨度 &gt;=6 月 + 右半段蓄势」已经大幅净化了结构质量；当前剩余亏损的大头已不再来自结构误判，而是集中在<strong>执行追高距离</strong>与<strong>边界低位分支</strong>。
        </div>
      </div>
      <div class="sum-card">
        <h3>下一步最值得回测验证的 3 个高杠杆优化（v3 候选）</h3>
        <div class="next-item">
          <h4>1. 突破追高距离上限 / 回调挂单（解决 L1 痛点）</h4>
          <p>全量 2,933 次止损中 <strong>1,190 次（40.6%）未破颈线即被 -8% 洗出</strong>（入场高出颈线中位数 8.11%）。限制突破收盘/次日入场高出颈线 &lt;= 8%，可同时砍掉高追高负期望单。</p>
        </div>
        <div class="next-item">
          <h4>2. 收紧 drawdown_only 低位分支（解决 L3 痛点）</h4>
          <p>drawdown_only 组（387 笔）PF 仅 <strong>1.081</strong>，原因在于历史高位腰斩后的 50%+ 半山腰仍能通过。建议对其叠加历史分位上限（如 &lt;= 50%）或要求更深回撤（&gt;= 50%）。</p>
        </div>
        <div class="next-item">
          <h4>3. 突破量能下限 + 区分止损机制（解决 L2 &amp; L1 痛点）</h4>
          <p>测试突破日最低量比门槛（如 &gt;= 1.0x 剔除 L2 类无量假破），并对比「固定 -8% 止损」与「收盘有效跌破冻结颈线止损 + 硬底线兜底」的真实回撤与收益表现。</p>
        </div>
      </div>
    </div>
  </section>
</div>

<div class="bottom-nav">
  <div class="key-hint">快捷键：← / → 翻页 · Home 封面 · End 总结 · 悬停 K 线查看精确数据</div>
  <div class="ctrl-group">
    <button class="ctrl-btn" onclick="prevSlide()" title="上一页">←</button>
    <span class="slide-count mono"><span id="curNum">1</span> / <span id="totNum">13</span></span>
    <button class="ctrl-btn" onclick="nextSlide()" title="下一页">→</button>
  </div>
</div>

<script>
const TRADES = {trades_json};
const TOTAL_SLIDES = 13;
let currentSlide = 1;
const chartStates = {{}};

function fmtPrice(v, dec) {{
  return (v === null || v === undefined || Number.isNaN(v)) ? '—' : Number(v).toFixed(dec);
}}

function drawTradeChart(tradeIdx, hoverIndex = null) {{
  const canvas = document.getElementById('chart-' + tradeIdx);
  if (!canvas) return;
  const wrap = canvas.parentElement;
  const rect = wrap.getBoundingClientRect();
  if (rect.width < 40 || rect.height < 40) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);

  const W = rect.width;
  const H = rect.height;
  const t = TRADES[tradeIdx];
  const ch = t.chart;
  const candles = ch.candles;
  const N = candles.length;
  const dec = ch.decimals;

  const padL = 14, padR = 66, padT = 28, padB = 22;
  const plotW = W - padL - padR;
  const volH = Math.max(46, Math.round((H - padT - padB) * 0.22));
  const gapY = 12;
  const priceH = H - padT - padB - volH - gapY;
  const priceTop = padT;
  const priceBot = padT + priceH;
  const volTop = priceBot + gapY;
  const volBot = volTop + volH;

  let minP = Infinity, maxP = -Infinity, maxV = 0;
  for (let i = 0; i < N; i++) {{
    const c = candles[i];
    if (c[3] < minP) minP = c[3];
    if (c[2] > maxP) maxP = c[2];
    if (c[5] > maxV) maxV = c[5];
  }}
  minP = Math.min(minP, t.stop_price, ch.base_low_price);
  maxP = Math.max(maxP, t.target_price, t.frozen_neckline);
  const pMargin = (maxP - minP) * 0.11 || 1;
  minP -= pMargin * 0.65;
  maxP += pMargin * 0.90;

  const xOf = (i) => padL + ((i + 0.5) / N) * plotW;
  const yOf = (p) => priceTop + ((maxP - p) / (maxP - minP)) * priceH;
  const yVol = (v) => volBot - (maxV > 0 ? (v / maxV) * (volH - 6) : 0);

  chartStates[tradeIdx] = {{ padL, padR, plotW, priceTop, priceBot, volTop, volBot, N, xOf, yOf }};

  ctx.clearRect(0, 0, W, H);

  ctx.strokeStyle = 'rgba(148,163,184,0.10)';
  ctx.lineWidth = 1;
  ctx.font = '10px "JetBrains Mono", Menlo, monospace';
  ctx.fillStyle = '#64748B';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  const targetY = yOf(t.target_price);
  const stopY = yOf(t.stop_price);
  const gridSteps = 5;
  for (let g = 0; g <= gridSteps; g++) {{
    const p = minP + ((maxP - minP) * g) / gridSteps;
    const y = Math.round(yOf(p)) + 0.5;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    if (Math.abs(y - targetY) >= 16 && Math.abs(y - stopY) >= 16) {{
      ctx.fillText(fmtPrice(p, dec), W - padR + 6, y);
    }}
  }}

  ctx.strokeStyle = 'rgba(148,163,184,0.16)';
  ctx.beginPath(); ctx.moveTo(padL, volTop - 4); ctx.lineTo(W - padR, volTop - 4); ctx.stroke();

  if (ch.mid_50_i !== null && ch.last_touch_i > ch.mid_50_i) {{
    const rx1 = xOf(ch.mid_50_i);
    const rx2 = xOf(ch.last_touch_i);
    ctx.fillStyle = 'rgba(245, 158, 11, 0.08)';
    ctx.fillRect(rx1, priceTop, rx2 - rx1, priceH);
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.35)';
    ctx.beginPath(); ctx.moveTo(rx1, priceTop); ctx.lineTo(rx1, priceBot); ctx.stroke();
    ctx.restore();
    ctx.fillStyle = 'rgba(245, 158, 11, 0.75)';
    ctx.font = '9.5px sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText('右半段蓄势区 [50%,100%]', rx1 + 4, priceTop + 10);
  }}

  if (ch.entry_i !== null && ch.exit_i !== null) {{
    const hx1 = xOf(ch.entry_i);
    const hx2 = xOf(ch.exit_i);
    ctx.fillStyle = t.outcome === 'win' ? 'rgba(16,185,129,0.09)' : 'rgba(244,63,94,0.09)';
    ctx.fillRect(hx1, priceTop, Math.max(4, hx2 - hx1), priceH);
  }}

  const drawHorizRef = (price, color, label, fromI) => {{
    const y = yOf(price);
    const x1 = xOf(Math.max(0, fromI));
    const x2 = W - padR;
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.3;
    ctx.beginPath(); ctx.moveTo(x1, y); ctx.lineTo(x2, y); ctx.stroke();
    ctx.restore();
    ctx.fillStyle = color;
    ctx.fillRect(W - padR + 2, y - 8, 58, 16);
    ctx.fillStyle = '#071019';
    ctx.font = 'bold 9.5px "JetBrains Mono", monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(fmtPrice(price, dec), W - padR + 5, y);
  }};
  drawHorizRef(t.target_price, '#34D399', '目标', ch.signal_i);
  drawHorizRef(t.stop_price, '#FB7185', '止损', ch.entry_i);

  const barStep = plotW / N;
  const bodyW = Math.max(1.4, Math.min(7, barStep * 0.66));
  for (let i = 0; i < N; i++) {{
    const c = candles[i];
    const x = xOf(i);
    const isUp = c[4] >= c[1];
    const col = isUp ? '#EF4444' : '#10B981';

    ctx.strokeStyle = col;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, yOf(c[2]));
    ctx.lineTo(x, yOf(c[3]));
    ctx.stroke();

    const yO = yOf(c[1]), yC = yOf(c[4]);
    const topY = Math.min(yO, yC);
    const bh = Math.max(1.2, Math.abs(yC - yO));
    ctx.fillStyle = col;
    ctx.fillRect(x - bodyW / 2, topY, bodyW, bh);

    const vy = yVol(c[5]);
    ctx.fillStyle = i === ch.signal_i ? '#FBBF24' : (isUp ? 'rgba(239,68,68,0.48)' : 'rgba(16,185,129,0.45)');
    ctx.fillRect(x - bodyW / 2, vy, bodyW, volBot - vy);
  }}

  ctx.strokeStyle = 'rgba(245,158,11,0.85)';
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  let started = false;
  for (let i = 0; i < N; i++) {{
    const mv = candles[i][6];
    if (mv === null) continue;
    const x = xOf(i), y = yVol(mv);
    if (!started) {{ ctx.moveTo(x, y); started = true; }} else {{ ctx.lineTo(x, y); }}
  }}
  ctx.stroke();

  const drawNeckSeg = (i1, i2, dashed) => {{
    if (i2 <= i1) return;
    ctx.save();
    if (dashed) ctx.setLineDash([5, 4]);
    ctx.strokeStyle = '#F59E0B';
    ctx.lineWidth = dashed ? 1.8 : 2.3;
    ctx.beginPath();
    ctx.moveTo(xOf(i1), yOf(candles[i1][7]));
    ctx.lineTo(xOf(i2), yOf(candles[i2][7]));
    ctx.stroke();
    ctx.restore();
  }};
  drawNeckSeg(ch.first_touch_i, ch.frozen_i, false);
  drawNeckSeg(ch.frozen_i, Math.min(N - 1, Math.max(ch.exit_i + 8, ch.signal_i + 10)), true);

  // Bounding-box registry to prevent floating label overlaps (reserve dots + candles)
  const placedBoxes = [];
  const boxOverlaps = (a, b) => !(a.x2 <= b.x1 - 2 || a.x1 >= b.x2 + 2 || a.y2 <= b.y1 - 2 || a.y1 >= b.y2 + 2);
  const reserveDot = (dx, dy) => placedBoxes.push({{ x1: dx - 6, y1: dy - 6, x2: dx + 6, y2: dy + 6 }});
  for (let k = 0; k < ch.touches.length; k++) reserveDot(xOf(ch.touches[k].i), yOf(ch.touches[k].level));
  if (ch.signal_i >= 0 && ch.signal_i < N) reserveDot(xOf(ch.signal_i), yOf(t.breakout_close));
  if (ch.entry_i >= 0 && ch.entry_i < N) reserveDot(xOf(ch.entry_i), yOf(t.entry_price));
  if (ch.exit_i >= 0 && ch.exit_i < N) reserveDot(xOf(ch.exit_i), yOf(t.exit_price));

  const placeBadgeBox = (cx, preferY, tw, th, dir) => {{
    const minX = padL + 2;
    const maxX = W - padR - tw - 2;
    const xOffsets = [0, -34, 34, -68, 68];
    const ySteps = [0, 1, 2, 3, 4, -1, -2];
    for (let s = 0; s < ySteps.length; s++) {{
      for (let xo = 0; xo < xOffsets.length; xo++) {{
        const bx = Math.max(minX, Math.min(maxX, cx + xOffsets[xo] - tw / 2));
        const cy = Math.max(priceTop + th / 2 + 2, Math.min(priceBot - th / 2 - 4, preferY + dir * ySteps[s] * (th + 5)));
        const cand = {{ x1: bx, y1: cy - th / 2, x2: bx + tw, y2: cy + th / 2, cx: bx + tw / 2, cy }};
        if (!placedBoxes.some((b) => boxOverlaps(cand, b))) {{
          placedBoxes.push(cand);
          return cand;
        }}
      }}
    }}
    const bx = Math.max(minX, Math.min(maxX, cx - tw / 2));
    const fallbackCy = Math.max(priceTop + th / 2 + 2, Math.min(priceBot - th / 2 - 4, preferY + dir * 2 * (th + 5)));
    const fallback = {{ x1: bx, y1: fallbackCy - th / 2, x2: bx + tw, y2: fallbackCy + th / 2, cx: bx + tw / 2, cy: fallbackCy }};
    placedBoxes.push(fallback);
    return fallback;
  }};

  if (ch.base_low_i !== null) {{
    const bx = xOf(ch.base_low_i);
    const by = yOf(ch.base_low_price);
    ctx.fillStyle = '#A78BFA';
    ctx.beginPath();
    ctx.moveTo(bx, by + 3); ctx.lineTo(bx - 4.5, by + 10); ctx.lineTo(bx + 4.5, by + 10);
    ctx.closePath(); ctx.fill();
    const blTxt = '低点 ' + fmtPrice(ch.base_low_price, dec);
    ctx.font = 'bold 9.5px sans-serif';
    const tw = ctx.measureText(blTxt).width + 6;
    const box = placeBadgeBox(bx, Math.min(priceBot - 10, by + 22), tw, 14, 1);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(blTxt, box.cx, box.cy);
  }}

  for (let k = 0; k < ch.touches.length; k++) {{
    const tp = ch.touches[k];
    const tx = xOf(tp.i);
    const ty = yOf(tp.level);
    ctx.fillStyle = '#38BDF8';
    ctx.beginPath(); ctx.arc(tx, ty, 4, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#0B1120'; ctx.lineWidth = 1.5; ctx.stroke();

    const txt = tp.label + ' (' + Math.round(tp.u_pct) + '%)';
    ctx.font = 'bold 9.5px "JetBrains Mono", monospace';
    const tw = ctx.measureText(txt).width + 8;
    const box = placeBadgeBox(tx, ty - 18, tw, 15, -1);
    if (Math.hypot(box.cx - tx, box.cy - ty) > 22) {{
      ctx.strokeStyle = 'rgba(56,189,248,0.45)';
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(tx, ty); ctx.lineTo(box.cx, box.cy); ctx.stroke();
    }}
    ctx.fillStyle = 'rgba(11,17,32,0.92)';
    ctx.fillRect(box.x1, box.y1, tw, 15);
    ctx.strokeStyle = 'rgba(56,189,248,0.6)';
    ctx.lineWidth = 1;
    ctx.strokeRect(box.x1, box.y1, tw, 15);
    ctx.fillStyle = '#7DD3FC';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(txt, box.cx, box.cy);
  }}

  const drawEventTag = (idx, dotPrice, anchorPrice, label, bg, fg, above) => {{
    if (idx < 0 || idx >= N) return;
    const ex = xOf(idx);
    const ey = yOf(dotPrice);
    const ay = yOf(anchorPrice);
    ctx.fillStyle = bg;
    ctx.beginPath(); ctx.arc(ex, ey, 4.2, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#0B1120'; ctx.lineWidth = 1.4; ctx.stroke();
    ctx.font = 'bold 10px sans-serif';
    const tw = ctx.measureText(label).width + 10;
    const dir = above ? -1 : 1;
    const box = placeBadgeBox(ex, ay + dir * 20, tw, 16, dir);
    if (Math.hypot(box.cx - ex, box.cy - ey) > 20) {{
      ctx.strokeStyle = bg;
      ctx.globalAlpha = 0.65;
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(ex, ey); ctx.lineTo(box.cx, box.cy); ctx.stroke();
      ctx.globalAlpha = 1.0;
    }}
    ctx.fillStyle = bg;
    ctx.fillRect(box.x1, box.y1, tw, 16);
    ctx.fillStyle = fg;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, box.cx, box.cy);
  }};
  const sigHi = (ch.signal_i >= 0 && ch.signal_i < N) ? candles[ch.signal_i][2] : t.breakout_close;
  const entLo = (ch.entry_i >= 0 && ch.entry_i < N) ? candles[ch.entry_i][3] : t.entry_price;
  const extAnchor = (ch.exit_i >= 0 && ch.exit_i < N) ? (t.outcome === 'win' ? candles[ch.exit_i][2] : candles[ch.exit_i][3]) : t.exit_price;
  drawEventTag(ch.signal_i, t.breakout_close, sigHi, '突破', '#F59E0B', '#0B1120', true);
  drawEventTag(ch.entry_i, t.entry_price, entLo, '买 ' + fmtPrice(t.entry_price, dec), '#38BDF8', '#04131E', false);
  drawEventTag(
    ch.exit_i,
    t.exit_price,
    extAnchor,
    (t.outcome === 'win' ? '盈 ' : '损 ') + fmtPrice(t.exit_price, dec),
    t.outcome === 'win' ? '#10B981' : '#F43F5E',
    '#FFFFFF',
    t.outcome === 'win'
  );

  ctx.fillStyle = '#64748B';
  ctx.font = '10px "JetBrains Mono", monospace';
  ctx.textBaseline = 'top';
  const tickCount = 6;
  for (let m = 0; m <= tickCount; m++) {{
    const idx = Math.min(N - 1, Math.round((m * (N - 1)) / tickCount));
    ctx.textAlign = m === 0 ? 'left' : (m === tickCount ? 'right' : 'center');
    ctx.fillText(candles[idx][0].slice(2), xOf(idx), volBot + 5);
  }}

  ctx.fillStyle = '#64748B';
  ctx.font = '9.5px sans-serif';
  ctx.textAlign = 'left';
  ctx.fillText('成交量 / MA20', padL + 2, volTop + 2);

  if (hoverIndex !== null && hoverIndex >= 0 && hoverIndex < N) {{
    const hx = xOf(hoverIndex);
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = 'rgba(226,232,240,0.45)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(hx, priceTop); ctx.lineTo(hx, volBot); ctx.stroke();
    ctx.restore();
  }}
}}

function bindChartHover(tradeIdx) {{
  const canvas = document.getElementById('chart-' + tradeIdx);
  const tip = document.getElementById('tooltip-' + tradeIdx);
  if (!canvas || !tip) return;

  canvas.addEventListener('mousemove', (e) => {{
    const st = chartStates[tradeIdx];
    if (!st) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    if (mx < st.padL || mx > rect.width - st.padR) {{
      tip.style.display = 'none';
      drawTradeChart(tradeIdx, null);
      return;
    }}
    const idx = Math.max(0, Math.min(st.N - 1, Math.floor(((mx - st.padL) / st.plotW) * st.N)));
    const t = TRADES[tradeIdx];
    const c = t.chart.candles[idx];
    const dec = t.chart.decimals;
    const prevC = idx > 0 ? t.chart.candles[idx - 1][4] : c[1];
    const chg = prevC > 0 ? ((c[4] / prevC - 1) * 100).toFixed(2) : '0.00';
    const vr = c[6] && c[6] > 0 ? (c[5] / c[6]).toFixed(2) + 'x' : '—';
    const chgColor = Number(chg) >= 0 ? '#EF4444' : '#10B981';

    tip.innerHTML =
      `<div class="mono" style="color:#38BDF8;font-weight:700">${{c[0]}}</div>` +
      `<div class="mono">开 ${{fmtPrice(c[1], dec)}} · 高 ${{fmtPrice(c[2], dec)}} · 低 ${{fmtPrice(c[3], dec)}} · 收 <strong style="color:${{chgColor}}">${{fmtPrice(c[4], dec)}} (${{Number(chg)>=0?'+':''}}${{chg}}%)</strong></div>` +
      `<div class="mono" style="color:#94A3B8">颈线位 ${{fmtPrice(c[7], dec)}} · 量比 ${{vr}}</div>`;
    tip.style.display = 'block';
    drawTradeChart(tradeIdx, idx);
  }});

  canvas.addEventListener('mouseleave', () => {{
    tip.style.display = 'none';
    drawTradeChart(tradeIdx, null);
  }});
}}

function goSlide(n) {{
  currentSlide = Math.max(1, Math.min(TOTAL_SLIDES, n));
  document.querySelectorAll('.slide').forEach((el) => {{
    const s = Number(el.dataset.slide);
    el.classList.toggle('active', s === currentSlide);
  }});
  document.querySelectorAll('.nav-pill').forEach((btn) => {{
    btn.classList.toggle('active', Number(btn.dataset.target) === currentSlide);
  }});
  document.getElementById('curNum').textContent = currentSlide;
  document.getElementById('totNum').textContent = TOTAL_SLIDES;
  document.getElementById('progressBar').style.width = ((currentSlide / TOTAL_SLIDES) * 100) + '%';

  if (currentSlide >= 3 && currentSlide <= 12) {{
    const tIdx = currentSlide - 3;
    requestAnimationFrame(() => drawTradeChart(tIdx, null));
  }}
}}

function nextSlide() {{ goSlide(currentSlide + 1); }}
function prevSlide() {{ goSlide(currentSlide - 1); }}

document.addEventListener('keydown', (e) => {{
  if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') {{ e.preventDefault(); nextSlide(); }}
  else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {{ e.preventDefault(); prevSlide(); }}
  else if (e.key === 'Home') {{ e.preventDefault(); goSlide(1); }}
  else if (e.key === 'End') {{ e.preventDefault(); goSlide(TOTAL_SLIDES); }}
}});

window.addEventListener('resize', () => {{
  if (currentSlide >= 3 && currentSlide <= 12) {{
    drawTradeChart(currentSlide - 3, null);
  }}
}});

TRADES.forEach((_, i) => bindChartHover(i));
goSlide(1);
</script>
</body>
</html>
'''


def main():
    instruments = {(item.kind, item.code): item for item in discover_instruments(ROOT)}
    trades = []
    for spec in TRADE_SPECS:
        payload = _build_trade_payload(spec, instruments)
        trades.append(payload)
        print(
            f"[OK] {payload['id']} {payload['kind']}:{payload['code']} ({payload['name']}) | "
            f"bars={len(payload['chart']['candles'])} touches={len(payload['chart']['touches'])} | "
            f"ret={payload['return_pct']:+.2f}% chase={payload['chase_pct']:+.1f}% "
            f"closed_below_neck={payload['closed_below_neck_in_hold']} "
            f"post_max={payload['post_max_vs_entry_pct']}%"
        )

    html = _render_html(trades)
    OUTPUT_HTML.write_text(html, encoding="utf-8")
    print(f"\nWrote {OUTPUT_HTML} ({len(html):,} bytes, 13 slides, {len(trades)} trades)")


if __name__ == "__main__":
    main()
