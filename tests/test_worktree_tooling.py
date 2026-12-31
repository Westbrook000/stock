from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest


def test_bootstrap_worktree_builds_local_accel_native_without_symlinking(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "bootstrap_worktree.sh"

    source_repo = tmp_path / "source"
    target_wt = tmp_path / "worktree"
    (source_repo / "caisen").mkdir(parents=True)
    (source_repo / ".venv").mkdir()
    (source_repo / "frontend" / "node_modules").mkdir(parents=True)
    source_so = source_repo / "caisen" / "_accel_native.so"
    source_so.write_bytes(b"original-source-binary")
    original_mtime = source_so.stat().st_mtime

    (target_wt / "caisen").mkdir(parents=True)
    (target_wt / "caisen" / "_accel.c").write_text("int caisen_dummy(void) { return 42; }\n", encoding="utf-8")
    # Simulate a pre-existing symlink pointing to source repo's binary
    (target_wt / "caisen" / "_accel_native.so").symlink_to(source_so)

    env = {**os.environ, "CAISEN_SOURCE_REPO": str(source_repo)}
    subprocess.run(["sh", str(script), str(target_wt)], env=env, check=True, capture_output=True, text=True)

    dst_so = target_wt / "caisen" / "_accel_native.so"
    assert dst_so.exists()
    assert not dst_so.is_symlink()
    assert source_so.read_bytes() == b"original-source-binary"
    assert source_so.stat().st_mtime == original_mtime
    assert (target_wt / ".venv").is_symlink()
    assert (target_wt / "frontend" / "node_modules").is_symlink()


def test_update_symbol_names_blocks_live_network_fetch_by_default(tmp_path: Path) -> None:
    from caisen.market_data.names import update_symbol_names

    with pytest.raises(RuntimeError, match="blocked in unit tests"):
        update_symbol_names(tmp_path)
