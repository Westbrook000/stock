#!/usr/bin/env python3
"""Run one 1,000-account comparison variant on a verified frozen snapshot."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from caisen.daily_research import run_daily_research  # noqa: E402
from caisen.paired_replay import VARIANT_NAMES  # noqa: E402
from caisen.research_config import resolve_named_experiment  # noqa: E402
from summarize_paired_breakout_replay import verify_input_snapshot  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANT_NAMES[1:], required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2, 4, 6, 8, 10), default=10)
    parser.add_argument("--symbol", action="append", default=[], metavar="KIND:CODE",
                        help="optional account filter for a quick runner check; repeat as needed")
    parser.add_argument("--near-parallel", action="store_true",
                        help="enable the 80–100%% terminal-width bull-flag geometry")
    args = parser.parse_args()

    snapshot_root, manifest, universe, digest = verify_input_snapshot(args.snapshot)
    config = resolve_named_experiment("v8")
    if hasattr(config, "bull_flag_v2_near_parallel_mode"):
        config = replace(config, bull_flag_v2_near_parallel_mode=args.near_parallel)
    elif args.near_parallel:
        raise SystemExit("this source revision does not support near-parallel flag geometry")
    if args.variant == "frozen_confirmation" and args.near_parallel:
        raise SystemExit("frozen_confirmation must keep near-parallel flag geometry disabled")
    if args.variant == "frozen_confirmation_flag" and not args.near_parallel:
        raise SystemExit("frozen_confirmation_flag requires --near-parallel")
    symbols = []
    for item in args.symbol:
        kind, separator, code = item.partition(":")
        if not separator or kind not in {"stock", "etf"} or not code:
            raise SystemExit("--symbol must use stock:CODE or etf:CODE")
        symbols.append((kind, code))

    result = run_daily_research(
        snapshot_root / "universe.json", args.output,
        date_to=manifest["date_to"], root=snapshot_root,
        symbols=symbols or None,
        workers=args.workers, execution_mode="spawn", recognizer="boundary_first",
        recognition_config=config, include_pattern_history=True)
    print(json.dumps({"status": result.get("status"),
                      "variant": args.variant,
                      "snapshot_id": manifest["id"],
                      "snapshot_manifest_sha256": digest,
                      "account_count": result.get("summary", {}).get("account_count"),
                      "summary": result.get("summary"),
                      "timings": result.get("timings"),
                      "output": str(args.output.resolve())}, ensure_ascii=False))
    if result.get("status") != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
