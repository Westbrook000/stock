"""Frozen research universe loading, CSV bar reading, and tick provenance."""
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo

import pandas as pd

from ..market_data import ALIASES, TICK_RULE_VERSION, TICK_SIZE_SOURCE_URLS, resolve_instrument_tick
from .research_benchmark import BENCHMARK_TARGET_SESSIONS, atomic_write

UNIVERSE_ID = "daily_800_stock_200_etf_v1"
UNIVERSE_DATE = "2026-11-01"
UNIVERSE_SEED = 20261101
_REPO_ROOT = Path(__file__).resolve().parents[2]


def create_universe(
    instruments: Sequence[Any],
    path: str | Path,
    seed: int = UNIVERSE_SEED,
    sampled_on: str = UNIVERSE_DATE,
    *,
    atomic_write_fn: Callable[[str | Path, str], None] = atomic_write,
) -> dict[str, Any]:
    """Freeze a reproducible 800-stock/200-ETF sample from local files."""
    resolved_path = Path(path)
    if resolved_path.exists():
        return load_universe(resolved_path)
    by_kind = {
        kind: sorted({str(item.code) for item in instruments if item.kind == kind}) for kind in ("stock", "etf")
    }
    if len(by_kind["stock"]) < 800 or len(by_kind["etf"]) < 200:
        raise ValueError("local inventory is insufficient for the fixed sample")
    rng = random.Random(int(seed))
    stocks = sorted(rng.sample(by_kind["stock"], 800))
    etfs = sorted(rng.sample(by_kind["etf"], 200))
    payload: dict[str, Any] = {
        "id": UNIVERSE_ID,
        "date": str(sampled_on),
        "seed": int(seed),
        "source": "local data/stocks and data/etfs CSV inventory",
        "inventory_counts": {"stock": len(by_kind["stock"]), "etf": len(by_kind["etf"])},
        "counts": {"stock": len(stocks), "etf": len(etfs), "total": len(stocks) + len(etfs)},
        "stocks": stocks,
        "etfs": etfs,
    }
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_fn(resolved_path, json.dumps(payload, ensure_ascii=False, indent=2))
    return payload


def load_universe(path: str | Path, allow_test: bool = False) -> dict[str, Any]:
    """Load and validate a frozen research universe JSON manifest."""
    payload: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    for kind in ("stocks", "etfs"):
        values = payload.get(kind)
        if not isinstance(values, list) or any(not isinstance(code, str) for code in values):
            raise ValueError("universe %s must be a list of symbol strings" % kind)
        if len(values) != len(set(values)):
            raise ValueError("universe %s contains duplicate symbols" % kind)
        if values != sorted(values):
            raise ValueError("universe %s must be sorted" % kind)
    counts = payload.get("counts", {})
    if not allow_test and (
        payload.get("id") != UNIVERSE_ID
        or len(payload["stocks"]) != 800
        or len(payload["etfs"]) != 200
        or (counts and counts != {"stock": 800, "etf": 200, "total": 1000})
    ):
        raise ValueError("universe must be %s with exactly 800 stocks and 200 ETFs" % UNIVERSE_ID)
    return payload


def client_date() -> str:
    """Return today's ISO date in Asia/Shanghai."""
    return datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()


def instrument_tick(root: str | Path, instrument: Any) -> tuple[float, str]:
    """Resolve tick size and tick rule source for an instrument."""
    from ..market_data.snapshot import MANIFEST, REGISTRY

    root_path = Path(root)
    if (root_path / MANIFEST).is_file():
        reg_path = root_path / REGISTRY
        if not reg_path.is_file() and (root_path / "caisen-system" / REGISTRY).is_file():
            reg_path = root_path / "caisen-system" / REGISTRY
        registry = json.loads(reg_path.read_text(encoding="utf-8"))
        return resolve_instrument_tick(
            root_path,
            instrument,
            registry.get("instruments", {}).get(f"{instrument.kind}:{instrument.code}", {}),
        )
    return resolve_instrument_tick(root_path, instrument)


def current_execution_source_hashes() -> dict[str, str]:
    """Hash core execution and recognition source files for benchmark parity checks."""
    names = (
        "caisen/pattern_engine/session.py",
        "caisen/pattern_engine/main_bottoms.py",
        "caisen/pattern_engine/structure_boundary.py",
        "caisen/market_data/bars.py",
        "caisen/rules/patterns.v2.json",
        "caisen/backtest/fixed_runner.py",
        "caisen/research_config.py",
        "caisen/backtest/research_runner.py",
        "scripts/benchmark_current_rule_workers.py",
    )
    hashes: dict[str, str] = {}
    for name in names:
        digest = hashlib.sha256()
        with (_REPO_ROOT / name).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        hashes[name] = digest.hexdigest()
    return hashes


def is_sha256_hex(value: Any) -> bool:
    """Return True when value is a 64-character hex digest."""
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdefABCDEF" for character in value)
    )


def load_research_bars(instrument: Any, root: str | Path = ".") -> dict[str, Any]:
    """Read one local CSV directly; record stat revision without hash gates."""
    path = Path(instrument.path)
    before = path.stat()
    raw = pd.read_csv(path, encoding="utf-8-sig")
    after = path.stat()
    if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
        raise RuntimeError("market file changed while being read")
    names = {str(column).lstrip("\ufeff").lower(): column for column in raw.columns}
    rename: dict[Any, str] = {}
    for canonical, aliases in ALIASES.items():
        found = next((names[alias.lower()] for alias in aliases if alias.lower() in names), None)
        if found is not None:
            rename[found] = canonical
    bars = raw.rename(columns=rename).copy()
    required = ["date", "open", "high", "low", "close", "volume"]
    missing = [column for column in required if column not in bars.columns]
    if missing:
        raise ValueError("missing required columns: " + ", ".join(missing))
    bars = bars[required]
    bars["date"] = pd.to_datetime(bars["date"], errors="coerce")
    for column in required[1:]:
        bars[column] = pd.to_numeric(bars[column], errors="coerce")
    valid = pd.DataFrame(bars[required]).notna().all(axis=1)
    prices = bars[["open", "high", "low", "close"]]
    valid &= (prices > 0).all(axis=1)
    valid &= bars["volume"] >= 0
    valid &= bars["high"] >= bars[["open", "low", "close"]].max(axis=1)
    valid &= bars["low"] <= bars[["open", "high", "close"]].min(axis=1)
    rejected_rows = int((~valid).sum())
    bars = bars.loc[valid].sort_values("date", kind="mergesort")
    bars = bars.drop_duplicates("date", keep="last").reset_index(drop=True)
    tick_size, tick_source = instrument_tick(root, instrument)
    bars.attrs["quality"] = {
        "tick_size": tick_size,
        "tick_size_source": tick_source,
        "tick_rule_version": TICK_RULE_VERSION,
    }
    data_revision = "mtime_ns:%d,size:%d" % (after.st_mtime_ns, after.st_size)
    return {
        "bars": bars,
        "data_revision": data_revision,
        "first_date": bars.date.min().date().isoformat() if not bars.empty else None,
        "last_date": bars.date.max().date().isoformat() if not bars.empty else None,
        "normalized_rows": len(bars),
        "rejected_rows": rejected_rows,
        "tick_size": tick_size,
        "tick_size_source": tick_source,
        "tick_size_source_urls": list(TICK_SIZE_SOURCE_URLS.values()),
        "tick_rule_version": TICK_RULE_VERSION,
        "source": "local_csv",
    }


def select_benchmark_members(records: Sequence[Mapping[str, Any]], per_history: int = 2) -> list[dict[str, Any]]:
    """Choose near-target histories while balancing stock and ETF members."""
    count = max(1, int(per_history))
    kind_order: dict[str, int] = {"stock": 0, "etf": 1}
    selected: list[dict[str, Any]] = []
    for band in ("short", "medium", "long"):
        target = BENCHMARK_TARGET_SESSIONS[band]
        eligible = [dict(item) for item in records if item.get("history_band") == band]
        eligible.sort(
            key=lambda item: (
                abs(int(item.get("sessions", 0)) - target),
                kind_order.get(str(item.get("kind", "")), 2),
                str(item.get("code", "")),
            )
        )
        band_selected: list[dict[str, Any]] = []
        if count >= 2:
            per_kind = count // 2
            for kind in ("stock", "etf"):
                same_kind = [item for item in eligible if item.get("kind") == kind]
                band_selected.extend(same_kind[:per_kind])
        selected_keys = {(item.get("kind"), item.get("code")) for item in band_selected}
        if len(band_selected) < count:
            for item in eligible:
                key = (item.get("kind"), item.get("code"))
                if key in selected_keys:
                    continue
                band_selected.append(item)
                selected_keys.add(key)
                if len(band_selected) >= count:
                    break
        band_selected.sort(
            key=lambda item: (
                kind_order.get(str(item.get("kind", "")), 2),
                abs(int(item.get("sessions", 0)) - target),
                str(item.get("code", "")),
            )
        )
        selected.extend(band_selected[:count])
    return selected
