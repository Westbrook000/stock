"""Unified batch and incremental recognition contracts for caisen.pattern_engine."""

from __future__ import annotations

import sys
from typing import Any, Callable, Optional, Protocol, Sequence

import pandas as pd

from caisen.schemas import Pattern, Pivot


def resolve_legacy_hook(module_name: str, attr_name: str, default: Any) -> Any:
    """Allow tests that monkeypatch legacy module paths to intercept pattern_engine calls."""
    mod = sys.modules.get(module_name)
    if mod is not None:
        return getattr(mod, attr_name, default)
    return default


class IncrementalTracker(Protocol):
    """Protocol implemented by incremental pattern trackers (pure neckline, support spring, pole patterns)."""

    def step(self, *args: Any, **kwargs: Any) -> Any: ...


class RecognitionSession(Protocol):
    """Unified incremental recognition session contract."""

    @property
    def bars(self) -> pd.DataFrame: ...

    def step(
        self,
        bar: Any,
        emit_signals: bool = True,
        emit_patterns: bool = True,
        emit_watch: bool = True,
    ) -> dict[str, Any]: ...

    def run_to_end(
        self,
        bars: pd.DataFrame,
        trade_start: Optional[str] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> dict[str, Any]: ...


class BatchRecognizer(Protocol):
    """Unified batch recognition contract."""

    def __call__(
        self,
        bars: pd.DataFrame,
        code: str = "",
        kind: str = "stock",
        timeframe: str = "1d",
        **kwargs: Any,
    ) -> Sequence[Pattern]: ...


__all__ = [
    "BatchRecognizer",
    "IncrementalTracker",
    "Pattern",
    "Pivot",
    "RecognitionSession",
]
