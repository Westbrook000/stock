"""Thin Python 3.9-compatible CLI for Caisen 1d pure_neckline_bottom alert pool."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from caisen.services.neckline_alerts import (
    DEFAULT_ALERT_CONFIG,
    NecklineAlertService,
    build_main_card,
    build_recommendation_alert_card,
    full_scan_single_flight_lock,
)
from caisen.storage import clear_repository_cache, resolve_repository
from caisen.storage.repository import beijing_now_str

LOCK_PATH = Path("state/locks/full_market_scan.lock")


def _parse_config_value(key: str, raw: str) -> Any:
    default = DEFAULT_ALERT_CONFIG.get(key)
    if isinstance(default, bool):
        low = raw.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
        raise ValueError(f"配置项 {key} 需要布尔值 (true/false)")
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw


def _emit(payload: Any, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m caisen.cli",
        description="Caisen 1d pure_neckline_bottom recommendation & alert pool CLI",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    sub = parser.add_subparsers(dest="command", required=True)

    p_cand = sub.add_parser("candidates", help="List 1d pure_neckline_bottom candidates")
    p_cand.add_argument("--run-id", default="latest")
    p_cand.add_argument("--strict", action="store_true")
    p_cand.add_argument("--json", action="store_true", dest="sub_json")

    p_snap = sub.add_parser("snapshot", help="Show immutable snapshot for one symbol")
    p_snap.add_argument("--run-id", required=True)
    p_snap.add_argument("--code", required=True)
    p_snap.add_argument("--json", action="store_true", dest="sub_json")

    p_card = sub.add_parser("card-preview", help="Write offline Feishu Card 2.0 JSON preview")
    p_card.add_argument("--run-id", default="latest")
    p_card.add_argument("--out", required=True)
    p_card.add_argument("--json", action="store_true", dest="sub_json")

    p_pool = sub.add_parser("pool", help="Manage Intraday Alert Pool synced to stock-monitor")
    pool_sub = p_pool.add_subparsers(dest="pool_command", required=True)

    p_pl = pool_sub.add_parser("list", help="List alert pool entries")
    p_pl.add_argument("--status", default=None)
    p_pl.add_argument("--json", action="store_true", dest="sub_json")

    p_pe = pool_sub.add_parser("enroll", help="Enroll one symbol into the alert pool")
    p_pe.add_argument("code")
    p_pe.add_argument("--run-id", default="latest")
    p_pe.add_argument("--dry-run", action="store_true")
    p_pe.add_argument("--json", action="store_true", dest="sub_json")

    p_pb = pool_sub.add_parser("enroll-batch", help="Enroll today's recommended batch")
    p_pb.add_argument("--run-id", default="latest")
    p_pb.add_argument("--dry-run", action="store_true")
    p_pb.add_argument("--json", action="store_true", dest="sub_json")

    p_pr = pool_sub.add_parser("remove", help="Remove one symbol from the alert pool")
    p_pr.add_argument("code")
    p_pr.add_argument("--reason", default="cli")
    p_pr.add_argument("--dry-run", action="store_true")
    p_pr.add_argument("--json", action="store_true", dest="sub_json")

    p_cfg = sub.add_parser("config", help="View or edit quality filter and pool configuration")
    cfg_sub = p_cfg.add_subparsers(dest="config_command", required=True)
    p_cg = cfg_sub.add_parser("get", help="Get current configuration")
    p_cg.add_argument("--json", action="store_true", dest="sub_json")
    p_cs = cfg_sub.add_parser("set", help="Set one configuration value")
    p_cs.add_argument("key")
    p_cs.add_argument("value")
    p_cs.add_argument("--json", action="store_true", dest="sub_json")

    p_pipe = sub.add_parser("pipeline", help="Run post-close pipeline")
    pipe_sub = p_pipe.add_subparsers(dest="pipeline_command", required=True)
    p_pc = pipe_sub.add_parser("close", help="Cleanup, refresh main card, and push new recommendations")
    p_pc.add_argument("--run-id", default="latest")
    p_pc.add_argument("--dry-run", action="store_true")
    p_pc.add_argument("--skip-refresh", action="store_true")
    p_pc.add_argument("--json", action="store_true", dest="sub_json")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    as_json = bool(args.as_json or getattr(args, "sub_json", False))

    try:
        repo = resolve_repository()
        svc = NecklineAlertService(repo)

        if args.command == "candidates":
            strict = True if args.strict else None
            _emit(svc.get_recommendations(run_id=args.run_id, strict=strict), as_json=as_json)
            return 0

        if args.command == "snapshot":
            snap = svc.get_snapshot(args.run_id, args.code)
            if snap is None:
                print(json.dumps({"error": f"snapshot not found: {args.run_id}/{args.code}"}, ensure_ascii=False), file=sys.stderr)
                return 1
            _emit(snap, as_json=as_json)
            return 0

        if args.command == "card-preview":
            recs = svc.get_recommendations(run_id=args.run_id)
            run_id = str(recs.get("run_id") or "none")
            pool_count = len(svc.list_pool(status="active"))
            bundle = {
                "main_card": build_main_card(recs, pool_count=pool_count, run_id=run_id),
                "alert_card": build_recommendation_alert_card(recs, run_id=run_id),
            }
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
            _emit({"ok": True, "out": str(out_path), "run_id": run_id}, as_json=as_json)
            return 0

        if args.command == "pool":
            if args.pool_command == "list":
                items = svc.list_pool(status=args.status)
                _emit({"items": items, "total": len(items)}, as_json=as_json)
                return 0
            if args.pool_command == "enroll":
                res = svc.enroll_symbol(args.code, run_id=args.run_id, enrolled_via="cli", dry_run=args.dry_run)
                _emit(res, as_json=as_json)
                return 2 if res.get("sync_status") == "conflict" else 0
            if args.pool_command == "enroll-batch":
                res = svc.enroll_batch(run_id=args.run_id, enrolled_via="cli", dry_run=args.dry_run)
                _emit(res, as_json=as_json)
                return 0
            if args.pool_command == "remove":
                res = svc.remove_symbol(args.code, reason=args.reason, dry_run=args.dry_run)
                _emit(res, as_json=as_json)
                return 0

        if args.command == "config":
            if args.config_command == "get":
                _emit(svc.get_config(), as_json=as_json)
                return 0
            if args.config_command == "set":
                parsed_val = _parse_config_value(args.key, args.value)
                _emit(svc.update_config({args.key: parsed_val}), as_json=as_json)
                return 0

        if args.command == "pipeline" and args.pipeline_command == "close":
            today = beijing_now_str()[:10]
            active_run = svc.has_active_full_scan()
            if active_run:
                _emit({"ok": True, "skipped": True, "reason": f"已有全量扫描运行中：{active_run}"}, as_json=as_json)
                return 0
            with full_scan_single_flight_lock(LOCK_PATH) as acquired:
                if not acquired:
                    _emit({"ok": True, "skipped": True, "reason": "单飞锁已被占用"}, as_json=as_json)
                    return 0
                target_run_id = args.run_id if args.run_id != "latest" else svc.resolve_latest_completed_run_id()
                if not target_run_id:
                    out = svc.send_failure_warning("未找到已完成的全市场扫描批次", trading_date=today, dry_run=args.dry_run)
                    _emit({"ok": False, "warning": out}, as_json=as_json)
                    return 1
                run_meta = repo.get_scan_run(target_run_id) or {}
                total_cnt = int(run_meta.get("total") or 0)
                scanned_cnt = int(run_meta.get("scanned") or 0)
                run_err = str(run_meta.get("error") or "").strip()
                if run_meta.get("status") != "completed" or run_err or (total_cnt > 0 and scanned_cnt < total_cnt * 0.9):
                    out = svc.send_failure_warning(
                        f"批次 {target_run_id[:8]} 状态异常或覆盖率不足（{scanned_cnt}/{total_cnt} {run_err}）",
                        trading_date=today,
                        dry_run=args.dry_run,
                    )
                    _emit({"ok": False, "warning": out}, as_json=as_json)
                    return 1
                cleanup = svc.run_post_close_cleanup(target_run_id, current_trading_date=today, dry_run=args.dry_run)
                summary = (
                    f"自动移出 {len(cleanup['removed'])} 只"
                    + (f"（含突破确认转跟踪提示：{', '.join(cleanup['breakout_confirmed_prompts'])}）" if cleanup["breakout_confirmed_prompts"] else "")
                    if cleanup["removed"]
                    else None
                )
                published = svc.publish_close_cards(
                    target_run_id,
                    trading_date=today,
                    cleanup_summary=summary,
                    dry_run=args.dry_run,
                )
                _emit(
                    {
                        "ok": True,
                        "run_id": target_run_id,
                        "dry_run": args.dry_run,
                        "cleanup": cleanup,
                        "published": {k: v for k, v in published.items() if k != "main_card"},
                    },
                    as_json=as_json,
                )
                return 0

        parser.error("unsupported command")
        return 2
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    finally:
        clear_repository_cache()


if __name__ == "__main__":
    raise SystemExit(main())
