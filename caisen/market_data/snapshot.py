"""Immutable inputs for the 1,000-instrument daily research baseline."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[2]
SNAPSHOT_ID = "caisen-full1000-20261207-v1"
SNAPSHOT_DATE = "2026-12-07"
MANIFEST = "snapshot-manifest.json"
UNIVERSE = "universe.json"
REGISTRY = Path("config/instruments.json")
FOLDERS: dict[str, str] = {"stock": "stocks", "etf": "etfs"}


def default_snapshot_root() -> Path:
    """Return the default or environment-configured Frozen Research Snapshot directory."""
    return Path(
        os.environ.get(
            "CAISEN_RESEARCH_SNAPSHOT",
            str(PROJECT.parent / "caisen-backtest-snapshots" / SNAPSHOT_ID),
        )
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _symbol_path(kind: str, code: str) -> Path:
    if not re.fullmatch(r"[0-9]{6}", code):
        raise ValueError(f"invalid snapshot symbol: {code!r}")
    return Path("data") / FOLDERS[kind] / f"{code}.csv"


def _universe_files(universe: dict[str, Any]) -> set[str]:
    return {
        _symbol_path(kind, code).as_posix()
        for kind, folder in FOLDERS.items()
        for code in universe[folder]
    }


def verify_snapshot(root: str | Path) -> dict[str, str]:
    """Verify Frozen Research Snapshot manifest completeness and SHA-256 digests."""
    resolved = Path(root).resolve()
    manifest_path = resolved / MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("id") != SNAPSHOT_ID or manifest.get("date_to") != SNAPSHOT_DATE:
        raise ValueError(f"unexpected research snapshot: {manifest_path}")
    universe = json.loads((resolved / UNIVERSE).read_text(encoding="utf-8"))
    expected = _universe_files(universe)
    allowed_file_sets = (
        expected | {UNIVERSE, REGISTRY.as_posix()},
        expected | {UNIVERSE, f"caisen-system/{REGISTRY.as_posix()}"},
    )
    if (
        len(universe["stocks"]) != 800
        or len(universe["etfs"]) != 200
        or len(expected) != 1000
        or set(manifest["files"]) not in allowed_file_sets
    ):
        raise ValueError(f"incomplete research snapshot: {manifest_path}")
    for name, digest in manifest["files"].items():
        if _sha256(resolved / name) != digest:
            raise ValueError(f"research snapshot hash mismatch: {name}")
    return {
        "id": str(manifest["id"]),
        "date_to": str(manifest["date_to"]),
        "manifest_sha256": _sha256(manifest_path),
    }


def capture_snapshot(
    root: str | Path,
    source_root: str | Path,
    universe_path: str | Path,
    reference_report: str | Path,
) -> dict[str, str]:
    """Capture inputs that still match the completed reference run's file revisions."""
    root_path = Path(root)
    source_path = Path(source_root)
    universe_file = Path(universe_path)
    if root_path.exists():
        raise FileExistsError(root_path)
    report = json.loads(Path(reference_report).read_text(encoding="utf-8"))
    if report.get("status") != "complete" or report.get("date_to") != SNAPSHOT_DATE:
        raise ValueError("the reference must be a completed 2026-12-07 run")
    revisions: dict[str, str] = {
        _symbol_path(row["kind"], row["code"]).as_posix(): row["provenance"]["data_revision"]
        for row in report["account_summaries"]
        if row["status"] == "complete"
    }
    universe = json.loads(universe_file.read_text(encoding="utf-8"))
    if set(revisions) != _universe_files(universe):
        raise ValueError("reference accounts do not match the frozen sample")

    root_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root_path.parent, prefix=".capture-") as staging:
        snapshot = Path(staging) / SNAPSHOT_ID
        snapshot.mkdir()
        files: dict[str, str] = {}
        for name, expected in sorted(revisions.items()):
            source = source_path / name
            target = snapshot / name
            target.parent.mkdir(parents=True, exist_ok=True)
            before = source.stat()
            if f"mtime_ns:{before.st_mtime_ns},size:{before.st_size}" != expected:
                raise ValueError(f"market file differs from the reference run: {name}")
            shutil.copy2(source, target)
            digest = _sha256(target)
            after = source.stat()
            if (before.st_mtime_ns, before.st_size, before.st_ino) != (
                after.st_mtime_ns,
                after.st_size,
                after.st_ino,
            ):
                raise ValueError(f"market file changed during capture: {name}")
            files[name] = digest
        registry = Path(os.environ.get("CAISEN_INSTRUMENTS", str(source_path / REGISTRY)))
        for source, rel_name in ((universe_file, Path(UNIVERSE)), (registry, REGISTRY)):
            target = snapshot / rel_name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            files[rel_name.as_posix()] = _sha256(target)
        (snapshot / MANIFEST).write_text(
            json.dumps(
                {
                    "id": SNAPSHOT_ID,
                    "date_to": SNAPSHOT_DATE,
                    "reference_run_id": report["run_id"],
                    "files": files,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        identity = verify_snapshot(snapshot)
        snapshot.rename(root_path)
    return identity
