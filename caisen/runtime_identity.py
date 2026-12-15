"""Capture Git provenance for the worktree that supplied the running code."""

import os
import re
import subprocess
from pathlib import Path


def capture_source_identity(repo_root=None):
    """Read the commit and dirty state without relying on the caller's cwd."""
    root = Path(repo_root or Path(__file__).resolve().parents[1]).resolve()
    # Git hooks and temporary indexes can redirect an inherited Git invocation
    # away from the source worktree, even when -C points at the intended root.
    env = {key: value for key, value in os.environ.items()
           if key not in {"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"}}

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(root), *args], env=env, stderr=subprocess.DEVNULL,
            text=True, timeout=5,
        ).strip()

    try:
        if Path(git("rev-parse", "--show-toplevel")).resolve() != root:
            return {"commit": None, "dirty": None}
        commit = git("rev-parse", "--verify", "HEAD")
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
            return {"commit": None, "dirty": None}
        output = git("status", "--porcelain=v1", "--untracked-files=normal", "--ignore-submodules=none")
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(output)}


LOADED_SOURCE_IDENTITY = capture_source_identity()
