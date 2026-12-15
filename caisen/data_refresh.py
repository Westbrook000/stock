"""Backward-compatible re-exports for ``caisen.market_data.refresh``."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from caisen.market_data.refresh import (
    PROVIDER_RETRY_ATTEMPTS,
    PROVIDER_RETRY_BASE_SECONDS,
    SOURCE_NAME,
    ProviderRetriesExhausted,
    _atomic_write,
    _fetch_with_retry,
    _is_transient_provider_error,
    _normalize,
    fetch_history,
)
from caisen.market_data.refresh import (
    refresh_one as _refresh_one_impl,
)


def refresh_one(
    root: str | Path,
    code: str,
    kind: str,
    provider: Callable[[str, str], pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Serialize market and source-basis writes, honoring module-level patch hooks."""
    return _refresh_one_impl(
        root,
        code,
        kind,
        provider=provider,
        atomic_write_fn=_atomic_write,
        sleep_fn=time.sleep,
    )


__all__ = [
    "PROVIDER_RETRY_ATTEMPTS",
    "PROVIDER_RETRY_BASE_SECONDS",
    "ProviderRetriesExhausted",
    "SOURCE_NAME",
    "_atomic_write",
    "_fetch_with_retry",
    "_is_transient_provider_error",
    "_normalize",
    "fetch_history",
    "refresh_one",
]
