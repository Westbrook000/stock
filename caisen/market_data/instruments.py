"""Instrument discovery and exchange tick-size resolution."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

TICK_SIZE_SOURCE_URLS: dict[str, str] = {
    "sse": "https://www.sse.com.cn/lawandrules/sselawsrules2025/fund/trading/c/c_20260424_10817739.shtml",
    "szse": "https://docs.static.szse.cn/www/lawrules/rule/trade/current/W020260424690713155663.pdf",
}
TICK_RULE_VERSION = "exchange-asset-class-tick-v1"


@dataclass(frozen=True)
class InstrumentFile:
    """One local instrument CSV discovered for analysis."""

    code: str
    kind: str
    path: str
    status: str = "discovered"


def instruments_registry_path(root: str | Path) -> Path:
    """Resolve the instrument registry path from CAISEN_INSTRUMENTS or repo config."""
    explicit = os.environ.get("CAISEN_INSTRUMENTS")
    if explicit:
        return Path(explicit)
    root_path = Path(root)
    direct = root_path / "config" / "instruments.json"
    if direct.exists():
        return direct
    snapshot_nested = root_path / "caisen-system" / "config" / "instruments.json"
    if snapshot_nested.exists():
        return snapshot_nested
    return direct


_instruments_registry_path = instruments_registry_path


def resolve_instrument_tick(
    root: str | Path,
    instrument: InstrumentFile,
    registry_entry: dict[str, Any] | None = None,
) -> tuple[float, str]:
    """Resolve registry overrides, then the instrument-kind exchange tick rule.

    Exchange defaults reflect current order-price increments only; they do not
    reconstruct historical tick schedules or adjustment-basis changes.
    """
    entry: Any = registry_entry
    if entry is None:
        registry_path = instruments_registry_path(root)
        try:
            loaded: Any = json.loads(registry_path.read_text(encoding="utf-8"))
            loaded_dict = cast("dict[str, Any]", loaded) if isinstance(loaded, dict) else {}
            raw_entries: Any = loaded_dict.get("instruments", {})
            entries = cast("dict[str, Any]", raw_entries) if isinstance(raw_entries, dict) else {}
            entry = entries.get(f"{instrument.kind}:{instrument.code}", {})
        except (OSError, ValueError, TypeError):
            entry = {}
    if not isinstance(entry, dict):
        entry = {}
    entry_dict = cast("dict[str, Any]", entry)
    if entry_dict.get("tick_size") is not None:
        tick_size = float(entry_dict["tick_size"])
        if not math.isfinite(tick_size) or tick_size <= 0:
            raise ValueError("registry tick_size must be a positive finite number")
        return tick_size, "registry"
    asset_class = str(entry_dict.get("exchange_asset_class") or instrument.kind).lower()
    if asset_class == "etf":
        return 0.001, "exchange_asset_class"
    if asset_class == "stock":
        return 0.01, "exchange_asset_class"
    raise ValueError(f"unsupported exchange asset class for tick-size default: {asset_class}")


def discover_instruments(root: str | Path = ".") -> list[InstrumentFile]:
    """List current stock and ETF CSV inputs in deterministic order."""
    root_path = Path(root)
    instruments: list[InstrumentFile] = []
    for kind, folder in (("stock", "stocks"), ("etf", "etfs")):
        directory = root_path / "data" / folder
        if not directory.is_dir():
            continue
        for path in directory.glob("*.csv"):
            instruments.append(InstrumentFile(code=path.stem, kind=kind, path=str(path)))
    order = {"stock": 0, "etf": 1}
    return sorted(instruments, key=lambda item: (order[item.kind], item.code, item.path))
