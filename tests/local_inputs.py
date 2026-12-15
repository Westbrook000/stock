"""Checks for optional local market cases outside the repository."""

from pathlib import Path

import pytest


def require_local_input(path):
    path = Path(path)
    if not path.is_file():
        pytest.skip(f"local research input is unavailable: {path.name}")
    return path
