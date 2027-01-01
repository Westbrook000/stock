"""Tests for repository tooling gates and worktree bootstrap."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_bootstrap_worktree_links_runtime_artifacts_idempotently(tmp_path: Path) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    (source / "frontend" / "node_modules").mkdir(parents=True)
    (source / "caisen").mkdir(parents=True)
    (source / "caisen" / "_accel_native.so").write_bytes(b"so-bytes")
    (source / ".venv" / "bin").mkdir(parents=True)

    (target / "frontend").mkdir(parents=True)
    (target / "caisen").mkdir(parents=True)

    script = REPO_ROOT / "scripts" / "bootstrap_worktree.sh"
    env = {**os.environ, "CAISEN_SOURCE_REPO": str(source)}

    first = subprocess.run(["sh", str(script), str(target)], env=env, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    assert (target / "frontend" / "node_modules").is_symlink()
    assert (target / "frontend" / "node_modules").resolve() == (source / "frontend" / "node_modules").resolve()
    assert (target / "caisen" / "_accel_native.so").is_file()
    assert not (target / "caisen" / "_accel_native.so").is_symlink()
    assert (target / "caisen" / "_accel_native.so").read_bytes() == b"so-bytes"
    assert (target / ".venv").is_symlink()

    second = subprocess.run(["sh", str(script), str(target)], env=env, capture_output=True, text=True)
    assert second.returncode == 0, second.stderr


def test_check_tests_and_pre_push_enforce_uv_lock_check() -> None:
    check_tests = (REPO_ROOT / "scripts" / "check_tests.sh").read_text(encoding="utf-8")
    pre_push = (REPO_ROOT / ".githooks" / "pre-push").read_text(encoding="utf-8")
    assert "uv lock --check" in check_tests
    assert "uv lock --check" in pre_push
