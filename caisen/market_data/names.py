"""Local code-to-name lookup for stocks and ETFs.

The market history providers used for bars do not return instrument names.
Refresh jobs fetch a bulk name list once and merge it into this local file so
pages can display names without depending on the network at request time.
"""
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, cast

import pandas as pd

NAMES_RELATIVE_PATH = Path("data") / "symbol_names.json"
KINDS = ("stock", "etf")
_CACHE: Dict[Tuple[str, int, int], Dict[str, Dict[str, str]]] = {}
_STOCK_CODE_COLUMNS = ("code", "代码", "证券代码")
_STOCK_NAME_COLUMNS = ("name", "名称", "证券简称")
_ETF_CODE_COLUMNS = ("代码", "code", "基金代码")
_ETF_NAME_COLUMNS = ("名称", "name", "基金简称")


def symbol_names_path(root: str | Path) -> Path:
    return Path(root) / NAMES_RELATIVE_PATH


def _clean_code(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, float):
        if pd.isna(raw):
            return ""
        raw = int(raw)
    text = str(raw).strip().lower()
    match = re.search(r"(\d{6})$", text)
    if match:
        return match.group(1)
    digits = re.sub(r"\D", "", text)
    if digits and len(digits) <= 6:
        return digits.zfill(6)
    return ""


def _clean_name(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, float) and pd.isna(raw):
        return ""
    return re.sub(r"\s+", "", str(raw))


def is_placeholder_symbol_name(name: Any, code: Any) -> bool:
    """Return True when a stored name is empty or merely repeats the code."""
    cleaned_code = _clean_code(code)
    cleaned_name = _clean_name(name)
    if not cleaned_name or not cleaned_code or cleaned_name == cleaned_code:
        return True
    return (
        cleaned_name.isdigit()
        and len(cleaned_code) == 6
        and cleaned_name.zfill(6) == cleaned_code
    )


def _empty_map() -> Dict[str, Dict[str, str]]:
    return {"stock": {}, "etf": {}}


def _store_name(target: Dict[str, str], raw_code: Any, raw_name: Any) -> None:
    code = _clean_code(raw_code)
    name = _clean_name(raw_name)
    if code and name and not is_placeholder_symbol_name(name, code):
        target[code] = name


def _normalize_kind_map(value: Any) -> Dict[str, str]:
    if not isinstance(value, dict):
        return {}
    result: Dict[str, str] = {}
    for raw_code, raw_name in cast(Mapping[Any, Any], value).items():
        _store_name(result, raw_code, raw_name)
    return result


def _read_file(path: Path) -> Dict[str, Dict[str, str]]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _empty_map()
    if not isinstance(loaded, dict):
        return _empty_map()
    record = cast(Mapping[str, Any], loaded)
    return {
        "stock": _normalize_kind_map(record.get("stock")),
        "etf": _normalize_kind_map(record.get("etf")),
    }


def load_symbol_names(root: str | Path) -> Dict[str, Dict[str, str]]:
    """Read the cached names map, returning empty maps when unavailable."""
    path = symbol_names_path(root)
    try:
        stat = path.stat()
    except OSError:
        return _empty_map()
    cache_key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    cached = _CACHE.get(cache_key)
    if cached is not None:
        return {"stock": dict(cached["stock"]), "etf": dict(cached["etf"])}
    loaded = _read_file(path)
    _CACHE.clear()
    _CACHE[cache_key] = loaded
    return {"stock": dict(loaded["stock"]), "etf": dict(loaded["etf"])}


def lookup_symbol_name(root: str | Path, kind: str, code: str) -> Optional[str]:
    """Return a mapped display name distinct from the code, or None when unavailable."""
    cleaned_kind = kind if kind in KINDS else ""
    cleaned_code = _clean_code(code)
    if not cleaned_kind or not cleaned_code:
        return None
    names_by_kind = load_symbol_names(root).get(cleaned_kind, {})
    name = names_by_kind.get(cleaned_code)
    if not name or is_placeholder_symbol_name(name, cleaned_code):
        return None
    return name


def resolve_display_name(
    root: str | Path,
    kind: str,
    code: str,
    persisted_name: Any = None,
) -> Optional[str]:
    """Prefer the local name map, falling back to a distinct persisted name."""
    resolved = lookup_symbol_name(root, kind, code)
    if resolved:
        return resolved
    if persisted_name is not None and not is_placeholder_symbol_name(persisted_name, code):
        cleaned = _clean_name(persisted_name)
        return cleaned or None
    return None


def _first_column(columns: List[str], candidates: Tuple[str, ...]) -> Optional[str]:
    by_lower = {str(column).strip().lower(): column for column in columns}
    for candidate in candidates:
        match = by_lower.get(candidate.lower())
        if match is not None:
            return match
    return None


def _parse_frame(
    frame: Any,
    code_columns: Tuple[str, ...],
    name_columns: Tuple[str, ...],
) -> Dict[str, str]:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return {}
    columns = [str(column) for column in frame.columns]
    code_column = _first_column(columns, code_columns)
    name_column = _first_column(columns, name_columns)
    if code_column is None or name_column is None:
        return {}
    result: Dict[str, str] = {}
    for code_raw, name_raw in zip(frame[code_column], frame[name_column]):
        _store_name(result, code_raw, name_raw)
    return result


def fetch_symbol_names() -> Dict[str, Dict[str, str]]:
    """Fetch bulk stock and ETF names from AkShare. Raises when both fail."""
    try:
        import akshare as ak  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - depends on optional runtime install
        raise RuntimeError("更新名称需要安装 AkShare：pip install -r requirements.txt") from exc

    result: Dict[str, Dict[str, str]] = {}
    errors: List[str] = []
    try:
        stock_names = _parse_frame(
            ak.stock_info_a_code_name(),
            _STOCK_CODE_COLUMNS,
            _STOCK_NAME_COLUMNS,
        )
        if stock_names:
            result["stock"] = stock_names
        else:
            errors.append("stock_info_a_code_name returned no names")
    except Exception as exc:  # noqa: BLE001 - keep other kind usable on provider failure
        errors.append(f"stock: {exc}")

    etf_errors: List[str] = []
    for loader in (
        lambda: ak.fund_etf_spot_em(),
        lambda: ak.fund_etf_category_sina(symbol="ETF基金"),
    ):
        try:
            etf_names = _parse_frame(loader(), _ETF_CODE_COLUMNS, _ETF_NAME_COLUMNS)
            if etf_names:
                result["etf"] = etf_names
                break
            etf_errors.append("returned no names")
        except Exception as exc:  # noqa: BLE001 - try the fallback provider
            etf_errors.append(str(exc))
    else:
        errors.append("etf: " + "; ".join(etf_errors))

    if not result:
        raise RuntimeError("名称源拉取失败：" + "；".join(errors))
    return result


def _atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as temp:
            temp.write(content)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def update_symbol_names(
    root: str | Path,
    provider: Optional[Callable[[], Dict[str, Dict[str, str]]]] = None,
) -> Dict[str, Any]:
    """Merge freshly fetched names over the stored map and atomically persist it."""
    fetch = provider or fetch_symbol_names
    updates = fetch()
    current = load_symbol_names(root)
    merged: Dict[str, Dict[str, str]] = {
        "stock": dict(current["stock"]),
        "etf": dict(current["etf"]),
    }
    updated_kinds: List[str] = []
    for kind in KINDS:
        rows = _normalize_kind_map(updates.get(kind))
        if rows:
            merged[kind].update(rows)
            updated_kinds.append(kind)
    if not updated_kinds:
        raise RuntimeError("名称源未返回任何有效名称")
    updated_at = datetime.now(timezone.utc).isoformat()
    payload = {
        "updated_at": updated_at,
        "stock": merged["stock"],
        "etf": merged["etf"],
    }
    content = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    _atomic_write(symbol_names_path(root), content.encode("utf-8"))
    return {
        "updated_at": updated_at,
        "updated_kinds": updated_kinds,
        "stock_count": len(merged["stock"]),
        "etf_count": len(merged["etf"]),
    }
