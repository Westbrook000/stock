"""Daily OHLCV normalization, CSV loading, transparent Parquet caching, and inventory audit."""
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .instruments import (
    TICK_RULE_VERSION,
    TICK_SIZE_SOURCE_URLS,
    InstrumentFile,
    instruments_registry_path,
    resolve_instrument_tick,
)

ALIASES: dict[str, list[str]] = {
    "date": ["date", "日期", "交易日期"],
    "code": ["code", "代码", "证券代码"],
    "name": ["name", "名称", "证券简称"],
    "open": ["open", "开盘"],
    "high": ["high", "最高"],
    "low": ["low", "最低"],
    "close": ["close", "收盘"],
    "volume": ["volume", "成交量", "成交股数"],
}

PARQUET_CACHE_VERSION = "1"
_REQUIRED_COLUMNS = ["date", "open", "high", "low", "close", "volume"]


@dataclass
class MarketDataResult:
    """Normalized market bars paired with provenance and data-quality metadata."""

    instrument: InstrumentFile
    bars: pd.DataFrame = field(default_factory=pd.DataFrame)
    source: str = "local_csv"
    file_sha256: str | None = None
    data_version: str = "unknown"
    adjustment_basis: str = "unknown"
    first_date: str | None = None
    last_date: str | None = None
    quality_status: str = "unavailable"
    warnings: list[str] = field(default_factory=list)
    rejected_rows: int = 0
    segments: list[dict[str, Any]] = field(default_factory=list)
    calendar_version: str | None = None
    provisional_bars: pd.DataFrame = field(default_factory=pd.DataFrame)
    source_rows: int = 0
    normalized_rows: int = 0


def _parquet_cache_path(csv_path: Path) -> Path:
    return csv_path.with_suffix(".parquet")


def invalidate_parquet_cache(csv_path: str | Path) -> None:
    """Remove the Parquet sidecar cache for a CSV file if it exists."""
    try:
        _parquet_cache_path(Path(csv_path)).unlink()
    except FileNotFoundError:
        pass
    except OSError:
        pass


def _read_parquet_cache(
    csv_path: Path,
    instrument: InstrumentFile,
    csv_stat: os.stat_result,
) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    parquet_path = _parquet_cache_path(csv_path)
    if not parquet_path.is_file():
        return None
    try:
        table = pq.read_table(parquet_path)
        raw_meta = table.schema.metadata or {}
        if raw_meta.get(b"cache_schema_version", b"").decode("utf-8") != PARQUET_CACHE_VERSION:
            return None
        if int(raw_meta.get(b"csv_mtime_ns", b"-1").decode("utf-8")) != csv_stat.st_mtime_ns:
            return None
        if int(raw_meta.get(b"csv_size", b"-1").decode("utf-8")) != csv_stat.st_size:
            return None
        if raw_meta.get(b"instrument_code", b"").decode("utf-8") != str(instrument.code):
            return None
        if raw_meta.get(b"instrument_kind", b"").decode("utf-8") != str(instrument.kind):
            return None
        metadata: dict[str, Any] = {
            "file_sha256": raw_meta[b"file_sha256"].decode("utf-8"),
            "source_rows": int(raw_meta[b"source_rows"].decode("utf-8")),
            "rejected_rows": int(raw_meta[b"rejected_rows"].decode("utf-8")),
            "duplicate_rows": int(raw_meta[b"duplicate_rows"].decode("utf-8")),
            "csv_warnings": json.loads(raw_meta[b"csv_warnings"].decode("utf-8")),
            "data_breaks": json.loads(raw_meta[b"data_breaks"].decode("utf-8")),
            "segments": json.loads(raw_meta[b"segments"].decode("utf-8")),
        }
        frame = table.to_pandas()
        return frame, metadata
    except (OSError, ValueError, KeyError, json.JSONDecodeError, pa.ArrowException):
        return None


def _write_parquet_cache(
    csv_path: Path,
    instrument: InstrumentFile,
    csv_stat: os.stat_result,
    frame: pd.DataFrame,
    cache_meta: dict[str, Any],
) -> None:
    parquet_path = _parquet_cache_path(csv_path)
    temp_name: str | None = None
    try:
        table = pa.Table.from_pandas(frame, preserve_index=False)
        existing_meta = dict(table.schema.metadata or {})
        existing_meta.update(
            {
                b"cache_schema_version": PARQUET_CACHE_VERSION.encode("utf-8"),
                b"csv_mtime_ns": str(csv_stat.st_mtime_ns).encode("utf-8"),
                b"csv_size": str(csv_stat.st_size).encode("utf-8"),
                b"instrument_code": str(instrument.code).encode("utf-8"),
                b"instrument_kind": str(instrument.kind).encode("utf-8"),
                b"file_sha256": str(cache_meta["file_sha256"]).encode("utf-8"),
                b"source_rows": str(cache_meta["source_rows"]).encode("utf-8"),
                b"rejected_rows": str(cache_meta["rejected_rows"]).encode("utf-8"),
                b"duplicate_rows": str(cache_meta["duplicate_rows"]).encode("utf-8"),
                b"csv_warnings": json.dumps(cache_meta["csv_warnings"], ensure_ascii=False).encode("utf-8"),
                b"data_breaks": json.dumps(cache_meta["data_breaks"]).encode("utf-8"),
                b"segments": json.dumps(cache_meta["segments"]).encode("utf-8"),
            }
        )
        table = table.replace_schema_metadata(existing_meta)
        fd, temp_name = tempfile.mkstemp(prefix=parquet_path.name + ".", suffix=".tmp", dir=parquet_path.parent)
        os.close(fd)
        pq.write_table(table, temp_name)
        os.replace(temp_name, parquet_path)
    except (OSError, pa.ArrowException, ValueError, TypeError):
        if temp_name is not None:
            try:
                os.unlink(temp_name)
            except OSError:
                pass


def _build_daily_result(
    instrument: InstrumentFile,
    root: str | Path,
    path: Path,
    normalized: pd.DataFrame,
    file_sha256: str,
    source_rows: int,
    rejected_rows: int,
    duplicate_rows: int,
    warnings: list[str],
    data_breaks: list[int],
    segments: list[dict[str, Any]],
) -> MarketDataResult:
    adjustment, source_api, registry_quality, refresh_metadata = _instrument_metadata(
        root, instrument, file_sha256
    )
    tick_size = registry_quality["tick_size"]
    tick_source = registry_quality["tick_size_source"]
    version_material = "market-normalize-v3|%s|%s|%s|%s|%s|%s|%s" % (
        file_sha256,
        instrument.kind,
        instrument.code,
        adjustment,
        TICK_RULE_VERSION,
        tick_size,
        tick_source,
    )
    data_version = hashlib.sha256(version_material.encode("utf-8")).hexdigest()[:20]
    status = "usable" if not warnings else "usable_with_warnings"
    normalized.attrs["quality"] = {
        **registry_quality,
        "volume_unit_verified": bool(registry_quality.get("volume_unit_verified")),
        "corporate_actions_verified": bool(registry_quality.get("corporate_actions_verified")),
        "data_breaks": data_breaks,
        "quality_status": status,
        "warnings": list(warnings),
        "rejected_rows": rejected_rows,
        "duplicate_rows": duplicate_rows,
    }
    normalized.attrs["provenance"] = {
        "source": "local_csv",
        "source_api": source_api,
        "path": str(path),
        "file_sha256": file_sha256,
        "data_version": data_version,
        "history_basis": "current_snapshot",
        "adjustment_basis": adjustment,
        "latest_date": str(normalized["date"].iloc[-1].date()),
        "refresh": refresh_metadata,
        "tick_size": tick_size,
        "tick_size_source": tick_source,
        "tick_rule_version": TICK_RULE_VERSION,
    }
    return MarketDataResult(
        instrument=instrument,
        bars=normalized,
        source="local_csv",
        file_sha256=file_sha256,
        data_version=data_version,
        adjustment_basis=adjustment,
        first_date=str(normalized["date"].iloc[0].date()),
        last_date=str(normalized["date"].iloc[-1].date()),
        quality_status=status,
        warnings=warnings,
        rejected_rows=rejected_rows,
        segments=segments,
        source_rows=source_rows,
        normalized_rows=len(normalized),
    )


def load_daily_bars(instrument: InstrumentFile, root: str | Path = ".") -> MarketDataResult:
    """Load a local instrument file with transparent Parquet caching and provenance."""
    path = Path(instrument.path)
    try:
        csv_stat = path.stat()
    except OSError as exc:
        return MarketDataResult(instrument, warnings=[f"file unavailable: {exc}"])

    cached = _read_parquet_cache(path, instrument, csv_stat)
    if cached is not None:
        cached_frame, meta = cached
        return _build_daily_result(
            instrument=instrument,
            root=root,
            path=path,
            normalized=cached_frame,
            file_sha256=meta["file_sha256"],
            source_rows=meta["source_rows"],
            rejected_rows=meta["rejected_rows"],
            duplicate_rows=meta["duplicate_rows"],
            warnings=list(meta["csv_warnings"]),
            data_breaks=list(meta["data_breaks"]),
            segments=list(meta["segments"]),
        )

    warnings: list[str] = []
    try:
        raw_bytes = path.read_bytes()
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        return MarketDataResult(instrument, warnings=[f"file unavailable: {exc}"])

    names = {str(column).lstrip("\ufeff").lower(): column for column in frame.columns}
    rename: dict[Any, str] = {}
    for canonical, aliases in ALIASES.items():
        found = next((names[alias.lower()] for alias in aliases if alias.lower() in names), None)
        if found is not None:
            rename[found] = canonical
    normalized = frame.rename(columns=rename).copy()
    source_rows = int(len(normalized))
    missing = [column for column in _REQUIRED_COLUMNS if column not in normalized]
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if missing:
        return MarketDataResult(
            instrument,
            source="local_csv",
            file_sha256=file_sha256,
            quality_status="unavailable",
            warnings=["missing required columns: " + ", ".join(missing)],
            source_rows=source_rows,
        )

    parsed_dates = pd.to_datetime(normalized["date"], errors="coerce")
    for column in ("open", "high", "low", "close", "volume"):
        normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
    normalized["date"] = parsed_dates
    valid = normalized[_REQUIRED_COLUMNS].notna().all(axis=1)
    prices = normalized[["open", "high", "low", "close"]]
    valid &= (prices > 0).all(axis=1)
    valid &= normalized["volume"] >= 0
    valid &= normalized["high"] >= normalized[["open", "low", "close"]].max(axis=1)
    valid &= normalized["low"] <= normalized[["open", "high", "close"]].min(axis=1)
    rejected_rows = int((~valid).sum())
    if rejected_rows:
        warnings.append(f"rejected {rejected_rows} malformed OHLCV row(s)")
    normalized = normalized.loc[valid].copy()

    if "code" in normalized.columns:
        expected = str(instrument.code).strip()
        row_codes = normalized["code"].map(lambda value: _normalize_code(value, expected))  # type: ignore[reportUnknownLambdaType]
        if bool((row_codes != expected).any()):
            warnings.append(f"row code mismatch for instrument {expected}")
    if "name" in normalized.columns:
        names_in_file = normalized["name"].dropna().astype(str).str.strip()
        if names_in_file.nunique() > 1:
            warnings.append("multiple instrument names in source file")

    duplicate_rows = int(normalized["date"].duplicated(keep="last").sum())
    if duplicate_rows:
        warnings.append(f"removed {duplicate_rows} duplicate date row(s), keeping last")
    normalized = (
        normalized.sort_values("date", kind="mergesort")
        .drop_duplicates("date", keep="last")
        .reset_index(drop=True)
    )
    if normalized.empty:
        return MarketDataResult(
            instrument,
            source="local_csv",
            file_sha256=file_sha256,
            quality_status="insufficient",
            warnings=warnings + ["no usable bars"],
            rejected_rows=rejected_rows,
            source_rows=source_rows,
        )

    prior_close = normalized["close"].shift(1)
    overnight_move = (normalized["open"] / prior_close - 1.0).abs()
    data_breaks = [int(index) for index in normalized.index[(overnight_move > 0.35).fillna(False)]]
    normalized["segment_id"] = 0
    for index in data_breaks:
        normalized.loc[index:, "segment_id"] += 1
    if data_breaks:
        warnings.append(f"unverified price discontinuity split {len(data_breaks)} segment(s)")

    segments: list[dict[str, Any]] = []
    for segment_id, group in normalized.groupby("segment_id", sort=True):
        segments.append(
            {
                "segment_id": int(segment_id),
                "start_date": str(group["date"].iloc[0].date()),
                "end_date": str(group["date"].iloc[-1].date()),
                "bar_count": int(len(group)),
            }
        )

    _write_parquet_cache(
        path,
        instrument,
        csv_stat,
        normalized,
        {
            "file_sha256": file_sha256,
            "source_rows": source_rows,
            "rejected_rows": rejected_rows,
            "duplicate_rows": duplicate_rows,
            "csv_warnings": warnings,
            "data_breaks": data_breaks,
            "segments": segments,
        },
    )

    return _build_daily_result(
        instrument=instrument,
        root=root,
        path=path,
        normalized=normalized,
        file_sha256=file_sha256,
        source_rows=source_rows,
        rejected_rows=rejected_rows,
        duplicate_rows=duplicate_rows,
        warnings=warnings,
        data_breaks=data_breaks,
        segments=segments,
    )


def _normalize_code(value: Any, expected: str) -> str:
    if pd.isna(value):
        return ""
    code = re.sub(r"\.0$", "", str(value)).strip()
    if code.isdigit() and expected.isdigit():
        return code.zfill(len(expected))
    return code


def _instrument_metadata(
    root: str | Path,
    instrument: InstrumentFile,
    raw_hash: str,
) -> tuple[str, str, dict[str, Any], Any]:
    root_path = Path(root)
    basis_path = root_path / "data" / "market_data_current" / ".market-data-basis.json"
    adjustment = "unknown"
    source_api = "unknown"
    refresh_metadata = None
    if basis_path.is_file():
        try:
            basis = json.loads(basis_path.read_text(encoding="utf-8"))
            adjustment = str(basis.get("adjustment_by_kind", {}).get(instrument.kind, adjustment))
            source_api = str(basis.get("source_apis", {}).get(instrument.kind, source_api))
        except (OSError, ValueError):
            pass
    registry_path = instruments_registry_path(root_path)
    entry: dict[str, Any] = {}
    quality: dict[str, Any]
    if registry_path.is_file():
        try:
            entries = json.loads(registry_path.read_text(encoding="utf-8")).get("instruments", {})
            raw_entry = entries.get(f"{instrument.kind}:{instrument.code}", {})
            if isinstance(raw_entry, dict):
                entry = raw_entry
            bound = entry.get("data_file_sha256") == raw_hash
            quality = {
                "registry_hash_bound": bool(bound),
                "volume_unit_verified": bool(bound and entry.get("volume_unit_verified")),
                "corporate_actions_verified": bool(bound and entry.get("corporate_actions_verified")),
                "trading_rules_verified": bool(bound and entry.get("trading_rules_verified")),
                "category": entry.get("category", "unclassified"),
                "lot_size": int(entry.get("lot_size", 100)),
            }
        except (OSError, ValueError, TypeError):
            quality = {"registry_hash_bound": False}
    else:
        quality = {}
    tick_size, tick_source = resolve_instrument_tick(root_path, instrument, entry)
    quality.update(
        {
            "tick_size": tick_size,
            "tick_size_source": tick_source,
            "tick_size_source_urls": list(TICK_SIZE_SOURCE_URLS.values()),
        }
    )
    return adjustment, source_api, quality, refresh_metadata


def _hash_frame_bytes(frame: pd.DataFrame, *, index: bool) -> bytes:
    pd_util: Any = getattr(pd, "util")
    return bytes(pd_util.hash_pandas_object(frame, index=index).to_numpy().tobytes())


def normalize_bars(
    frame: pd.DataFrame,
    code: str = "",
    kind: str = "stock",
    source: str = "unknown",
) -> pd.DataFrame:
    """Normalize an OHLCV DataFrame and isolate large overnight price discontinuities."""
    names = {str(c).lstrip("\ufeff").lower(): c for c in frame.columns}
    rename: dict[Any, str] = {}
    for canonical, aliases in ALIASES.items():
        found = next((names[a.lower()] for a in aliases if a.lower() in names), None)
        if found is not None:
            rename[found] = canonical
    out = frame.rename(columns=rename).copy()
    missing = [c for c in _REQUIRED_COLUMNS if c not in out]
    if missing:
        raise ValueError("missing required bar columns: " + ", ".join(missing))
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = (
        out.dropna(subset=_REQUIRED_COLUMNS)
        .sort_values("date", kind="mergesort")
        .drop_duplicates("date", keep="last")
        .reset_index(drop=True)
    )
    bad = (
        (out["high"] < out[["open", "low", "close"]].max(axis=1))
        | (out["low"] > out[["open", "high", "close"]].min(axis=1))
        | (out["volume"] < 0)
    )
    if bool(bad.any()):
        raise ValueError("invalid OHLCV rows")
    # Large unverified overnight repricings can be splits, bad adjustments, or corrupt rows.
    # Keep the bars for inspection, but isolate both sides so geometry cannot bridge them.
    prior_close = out["close"].shift(1)
    overnight_move = (out["open"] / prior_close - 1.0).abs()
    data_breaks = [int(i) for i in out.index[(overnight_move > 0.35).fillna(False)]]
    out["segment_id"] = 0
    for i in data_breaks:
        out.loc[i:, "segment_id"] += 1
    quality_attrs: dict[str, Any] = {
        "volume_unit_verified": False,
        "corporate_actions_verified": False,
        "data_breaks": data_breaks,
        "data_break_rule": "overnight_gap_gt_35pct_v1",
    }
    out.attrs["quality"] = quality_attrs
    hash_bytes = _hash_frame_bytes(out, index=True)
    provenance_attrs: dict[str, Any] = {
        "source": source,
        "code": code,
        "kind": kind,
        "data_version": hashlib.sha256(hash_bytes).hexdigest()[:16],
    }
    out.attrs["provenance"] = provenance_attrs
    return out


def load_local_history(code: str, kind: str, root: str = ".") -> pd.DataFrame | None:
    """Load local CSV history (using warm Parquet cache when valid) in legacy DataFrame format."""
    if kind not in ("stock", "etf") or not re.fullmatch(r"[A-Za-z0-9_-]{1,16}", str(code)):
        raise ValueError("unsupported instrument identifier or kind")
    folder = "stocks" if kind == "stock" else "etfs"
    path = Path(root) / "data" / folder / f"{code}.csv"
    if not path.exists():
        return None

    instrument = InstrumentFile(str(code), kind, str(path))
    file_sha256: str | None = None
    out: pd.DataFrame | None = None
    try:
        csv_stat = path.stat()
        cached = _read_parquet_cache(path, instrument, csv_stat)
        if cached is not None:
            cached_frame, meta = cached
            if meta["rejected_rows"] == 0 and not cached_frame.empty:
                out = cached_frame
                data_breaks = list(meta["data_breaks"])
                file_sha256 = str(meta["file_sha256"])
                cached_quality: dict[str, Any] = {
                    "volume_unit_verified": False,
                    "corporate_actions_verified": False,
                    "data_breaks": data_breaks,
                    "data_break_rule": "overnight_gap_gt_35pct_v1",
                }
                out.attrs["quality"] = cached_quality
                hash_bytes = _hash_frame_bytes(out, index=True)
                cached_provenance: dict[str, Any] = {
                    "source": "legacy_csv",
                    "code": code,
                    "kind": kind,
                    "data_version": hashlib.sha256(hash_bytes).hexdigest()[:16],
                }
                out.attrs["provenance"] = cached_provenance
    except OSError:
        out = None

    if out is None:
        frame = pd.read_csv(path, encoding="utf-8-sig")
        out = normalize_bars(frame, code=code, kind=kind, source="legacy_csv")
        file_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()

    provenance = cast("dict[str, Any]", out.attrs["provenance"])
    quality = cast("dict[str, Any]", out.attrs["quality"])
    provenance["file_sha256"] = file_sha256
    provenance["cutoff"] = str(out["date"].max().date()) if len(out) else None
    registry = instruments_registry_path(root)
    entry: dict[str, Any] = {}
    if registry.is_file():
        entries = json.loads(registry.read_text(encoding="utf-8")).get("instruments", {})
        raw_entry = entries.get(f"{kind}:{code}", {})
        if isinstance(raw_entry, dict):
            entry = raw_entry
        bound = entry.get("data_file_sha256") == provenance["file_sha256"]
        quality.update(
            {
                "volume_unit_verified": bool(bound and entry.get("volume_unit_verified")),
                "corporate_actions_verified": bool(bound and entry.get("corporate_actions_verified")),
                "registry_hash_bound": bool(bound),
                "lot_size": int(entry.get("lot_size", 100)),
                "settlement_days": int(entry.get("settlement_days", 1)),
                "trading_rules_verified": bool(bound and entry.get("trading_rules_verified")),
                "price_limit_pct": entry.get("price_limit_pct"),
                "category": entry.get("category", "unclassified"),
            }
        )
    tick_size, tick_source = resolve_instrument_tick(root, instrument, entry)
    quality.update(
        {
            "tick_size": tick_size,
            "tick_size_source": tick_source,
            "tick_size_source_urls": list(TICK_SIZE_SOURCE_URLS.values()),
        }
    )
    version_material = "market-local-history-v2|%s|%s|%s|%s|%s" % (
        quality.get("data_version"),
        TICK_RULE_VERSION,
        tick_size,
        tick_source,
        kind,
    )
    digest = hashlib.sha256(version_material.encode("utf-8")).hexdigest()[:16]
    quality["data_version"] = digest
    provenance["data_version"] = digest
    provenance["tick_size"] = tick_size
    provenance["tick_size_source"] = tick_source
    provenance["tick_rule_version"] = TICK_RULE_VERSION
    return out


def audit_market_inventory(root: str | Path = ".") -> dict[str, Any]:
    """Read every discovered local CSV and return a reproducible audit summary."""
    from .instruments import discover_instruments

    instruments = discover_instruments(root)
    files: list[dict[str, Any]] = []
    counts = {"readable": 0, "warning": 0, "insufficient": 0, "failed": 0}
    for item in instruments:
        result = load_daily_bars(item, root=root)
        readable = not result.bars.empty
        warned = result.quality_status == "usable_with_warnings"
        if readable:
            counts["readable"] += 1
        if warned:
            counts["warning"] += 1
        if result.quality_status == "insufficient":
            counts["insufficient"] += 1
        elif result.quality_status == "unavailable":
            counts["failed"] += 1
        files.append(
            {
                "code": item.code,
                "kind": item.kind,
                "path": item.path,
                "quality_status": result.quality_status,
                "readable": readable,
                "warning": warned,
                "first_date": result.first_date,
                "last_date": result.last_date,
                "source_rows": result.source_rows,
                "normalized_rows": result.normalized_rows,
                "rejected_rows": result.rejected_rows,
                "file_sha256": result.file_sha256,
                "data_version": result.data_version,
                "warnings": list(result.warnings),
            }
        )
    return {
        "inventory_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "discovered": len(instruments),
        "stock_count": sum(item.kind == "stock" for item in instruments),
        "etf_count": sum(item.kind == "etf" for item in instruments),
        **counts,
        "files": files,
    }
