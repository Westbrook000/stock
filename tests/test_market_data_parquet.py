from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

from caisen.market_data import (
    InstrumentFile,
    TICK_RULE_VERSION,
    load_daily_bars,
    load_local_history,
    refresh_one,
)


def _seed_stock_csv(root: Path, code: str = "000001", rows: list[str] | None = None) -> Path:
    folder = root / "data" / "stocks"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{code}.csv"
    body = rows or [
        "2026-01-05,000001,样本,10.0,11.0,9.5,10.5,1000",
        "2026-01-06,000001,样本,10.5,12.0,10.0,11.5,1200",
    ]
    path.write_text(
        "\ufeff日期,代码,名称,开盘,最高,最低,收盘,成交量\n" + "\n".join(body) + "\n",
        encoding="utf-8",
    )
    return path


def _seed_basis(root: Path) -> None:
    basis_dir = root / "data" / "market_data_current"
    basis_dir.mkdir(parents=True, exist_ok=True)
    (basis_dir / ".market-data-basis.json").write_text(
        json.dumps({"adjustment_by_kind": {"stock": "qfq", "etf": "raw"}}),
        encoding="utf-8",
    )


def test_parquet_cache_created_and_preserves_exact_csv_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _seed_basis(tmp_path)
    csv_path = _seed_stock_csv(
        tmp_path,
        rows=[
            "2026-01-05,000001,样本,10.0,11.0,9.5,10.5,1000",
            "bad-date,000001,样本,10.0,11.0,9.5,10.5,1000",
            "2026-01-06,000001,样本,10.5,12.0,10.0,11.5,1200",
            "2026-01-06,000001,样本,10.5,12.5,10.0,11.8,1300",
            "2026-01-07,000001,样本,20.0,21.0,19.5,20.5,1500",
        ],
    )
    instrument = InstrumentFile(code="000001", kind="stock", path=str(csv_path))

    first = load_daily_bars(instrument, root=tmp_path)
    parquet_path = csv_path.with_suffix(".parquet")
    assert parquet_path.is_file()

    def fail_read_csv(*args: object, **kwargs: object) -> pd.DataFrame:
        raise AssertionError("expected Parquet cache hit without re-reading CSV")

    monkeypatch.setattr(pd, "read_csv", fail_read_csv)
    cached = load_daily_bars(instrument, root=tmp_path)

    assert cached.data_version == first.data_version
    assert cached.file_sha256 == first.file_sha256
    assert cached.adjustment_basis == first.adjustment_basis
    assert cached.first_date == first.first_date
    assert cached.last_date == first.last_date
    assert cached.quality_status == first.quality_status
    assert cached.warnings == first.warnings
    assert cached.rejected_rows == first.rejected_rows
    assert cached.segments == first.segments
    assert cached.source_rows == first.source_rows
    assert cached.normalized_rows == first.normalized_rows
    assert cached.bars.index.equals(first.bars.index)
    assert cached.bars.dtypes.equals(first.bars.dtypes)
    pd.testing.assert_frame_equal(cached.bars, first.bars)
    assert cached.bars.attrs["quality"] == first.bars.attrs["quality"]
    assert cached.bars.attrs["provenance"] == first.bars.attrs["provenance"]
    assert cached.bars.attrs["provenance"]["tick_rule_version"] == TICK_RULE_VERSION


def test_parquet_cache_invalidates_when_csv_mtime_or_size_changes(tmp_path: Path) -> None:
    _seed_basis(tmp_path)
    csv_path = _seed_stock_csv(tmp_path)
    instrument = InstrumentFile(code="000001", kind="stock", path=str(csv_path))

    first = load_daily_bars(instrument, root=tmp_path)
    assert first.normalized_rows == 2

    # Append a new bar (changes both size and mtime)
    with csv_path.open("a", encoding="utf-8") as handle:
        handle.write("2026-01-08,000001,样本,11.5,12.5,11.0,12.0,1400\n")

    updated = load_daily_bars(instrument, root=tmp_path)
    assert updated.normalized_rows == 3
    assert updated.last_date == "2026-01-08"
    assert updated.data_version != first.data_version

    # Touch mtime without changing size: cache should rebuild cleanly
    stat = csv_path.stat()
    os.utime(csv_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    table_meta = pq.read_metadata(csv_path.with_suffix(".parquet")).metadata or {}
    assert int(table_meta[b"csv_mtime_ns"]) == stat.st_mtime_ns
    rebuilt = load_daily_bars(instrument, root=tmp_path)
    assert rebuilt.normalized_rows == 3
    table_meta_after = pq.read_metadata(csv_path.with_suffix(".parquet")).metadata or {}
    assert int(table_meta_after[b"csv_mtime_ns"]) == stat.st_mtime_ns + 1_000_000


def test_corrupt_parquet_cache_falls_back_to_csv_and_rebuilds(tmp_path: Path) -> None:
    csv_path = _seed_stock_csv(tmp_path)
    instrument = InstrumentFile(code="000001", kind="stock", path=str(csv_path))
    parquet_path = csv_path.with_suffix(".parquet")
    parquet_path.write_bytes(b"not-a-valid-parquet-file")

    result = load_daily_bars(instrument, root=tmp_path)
    assert result.normalized_rows == 2
    assert pq.read_table(parquet_path).num_rows == 2


def test_load_local_history_matches_csv_when_parquet_cache_is_warm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = _seed_stock_csv(tmp_path)
    instrument = InstrumentFile(code="000001", kind="stock", path=str(csv_path))

    uncached = load_local_history("000001", "stock", root=str(tmp_path))
    assert uncached is not None

    # Warm the Parquet cache via load_daily_bars
    load_daily_bars(instrument, root=tmp_path)

    def fail_read_csv(*args: object, **kwargs: object) -> pd.DataFrame:
        raise AssertionError("expected load_local_history to use warm Parquet cache")

    monkeypatch.setattr(pd, "read_csv", fail_read_csv)
    cached = load_local_history("000001", "stock", root=str(tmp_path))
    assert cached is not None
    pd.testing.assert_frame_equal(cached, uncached)
    assert cached.attrs["quality"] == uncached.attrs["quality"]
    assert cached.attrs["provenance"] == uncached.attrs["provenance"]


def test_refresh_updates_parquet_cache_on_success_and_preserves_old_on_failure(tmp_path: Path) -> None:
    csv_path = _seed_stock_csv(tmp_path)
    instrument = InstrumentFile(code="000001", kind="stock", path=str(csv_path))
    initial = load_daily_bars(instrument, root=tmp_path)
    parquet_path = csv_path.with_suffix(".parquet")
    assert parquet_path.is_file()
    old_csv_bytes = csv_path.read_bytes()
    old_parquet_bytes = parquet_path.read_bytes()

    def failing_provider(code: str, kind: str) -> pd.DataFrame:
        raise RuntimeError("network error")

    with pytest.raises(RuntimeError, match="network error"):
        refresh_one(tmp_path, "000001", "stock", provider=failing_provider)

    assert csv_path.read_bytes() == old_csv_bytes
    assert parquet_path.read_bytes() == old_parquet_bytes

    new_dates = pd.bdate_range("2026-02-02", periods=5)
    new_frame = pd.DataFrame(
        {
            "date": new_dates,
            "open": [12.0, 12.1, 12.2, 12.3, 12.4],
            "high": [12.5, 12.6, 12.7, 12.8, 12.9],
            "low": [11.8, 11.9, 12.0, 12.1, 12.2],
            "close": [12.2, 12.3, 12.4, 12.5, 12.6],
            "volume": [2000, 2100, 2200, 2300, 2400],
            "name": ["新样本"] * 5,
        }
    )
    refresh_one(tmp_path, "000001", "stock", provider=lambda code, kind: new_frame)

    refreshed = load_daily_bars(instrument, root=tmp_path)
    assert refreshed.normalized_rows == 5
    assert refreshed.first_date == "2026-02-02"
    assert refreshed.data_version != initial.data_version
    assert pq.read_table(parquet_path).num_rows == 5


def test_verify_snapshot_accepts_caisen_system_registry_path(tmp_path: Path) -> None:
    import hashlib
    import json

    from caisen.market_data.snapshot import SNAPSHOT_DATE, SNAPSHOT_ID, verify_snapshot

    stocks = [f"{i:06d}" for i in range(800)]
    etfs = [f"{500000 + i:06d}" for i in range(200)]
    universe = {"id": SNAPSHOT_ID, "date": SNAPSHOT_DATE, "stocks": stocks, "etfs": etfs}
    universe_path = tmp_path / "universe.json"
    universe_path.write_text(json.dumps(universe), encoding="utf-8")

    registry_rel = "caisen-system/config/instruments.json"
    registry_path = tmp_path / registry_rel
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text("{}", encoding="utf-8")

    files: dict[str, str] = {
        "universe.json": hashlib.sha256(universe_path.read_bytes()).hexdigest(),
        registry_rel: hashlib.sha256(registry_path.read_bytes()).hexdigest(),
    }
    for folder, codes in (("stocks", stocks), ("etfs", etfs)):
        data_dir = tmp_path / "data" / folder
        data_dir.mkdir(parents=True, exist_ok=True)
        for code in codes:
            rel = f"data/{folder}/{code}.csv"
            p = tmp_path / rel
            p.write_text("date,open,high,low,close,volume\n", encoding="utf-8")
            files[rel] = hashlib.sha256(p.read_bytes()).hexdigest()

    manifest = {"id": SNAPSHOT_ID, "date_to": SNAPSHOT_DATE, "files": files}
    (tmp_path / "snapshot-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    result = verify_snapshot(tmp_path)
    assert result["id"] == SNAPSHOT_ID
    assert result["date_to"] == SNAPSHOT_DATE


def test_default_snapshot_root_resolves_sibling_of_repo_root(monkeypatch: pytest.MonkeyPatch) -> None:
    from caisen.market_data.snapshot import PROJECT, SNAPSHOT_ID, default_snapshot_root

    monkeypatch.delenv("CAISEN_RESEARCH_SNAPSHOT", raising=False)
    assert default_snapshot_root() == PROJECT.parent / "caisen-backtest-snapshots" / SNAPSHOT_ID
