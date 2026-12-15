"""Official XSHG trading calendar and causal weekly bar aggregation."""
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import hashlib
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any, cast, overload

import pandas as pd

from .bars import MarketDataResult


class ChinaXSHGCalendar:
    """Official XSHG closure dates for verified years; library dates are previews only."""

    def __init__(self) -> None:
        data_path = Path(__file__).resolve().parents[1] / "data" / "xshg-official-closures.json"
        self._official_data: dict[str, Any] = json.loads(data_path.read_text(encoding="utf-8"))
        self._verified_years: set[int] = {int(year) for year in self._official_data["verified_years"]}
        self._closed_by_year: dict[int, tuple[tuple[date, date], ...]] = {
            int(year): tuple(
                (date.fromisoformat(first), date.fromisoformat(last))
                for first, last in details["closed_ranges"]
            )
            for year, details in self._official_data["years"].items()
        }
        try:
            import exchange_calendars as exchange_calendars  # type: ignore[import-not-found]

            self._library_version: str = str(exchange_calendars.__version__)
            self._calendar: Any = exchange_calendars.get_calendar(
                "XSHG", start="2000-01-01", end="2025-12-31"
            )
        except ImportError:  # pragma: no cover - optional preview dependency
            self._library_version = "unavailable"
            self._calendar = None
        self._week_cache: dict[date, tuple[pd.Timestamp, ...]] = {}
        self.version: str = f"xshg-sse-official-2020-2026-v1+preview-library-{self._library_version}"

    def last_session_of_week(self, week_start: Any) -> pd.Timestamp | None:
        sessions = self.sessions_of_week(week_start)
        return sessions[-1] if sessions else None

    def first_session_of_week(self, week_start: Any) -> pd.Timestamp | None:
        sessions = self.sessions_of_week(week_start)
        return sessions[0] if sessions else None

    def sessions_of_week(self, week_start: Any) -> tuple[pd.Timestamp, ...] | None:
        start = cast(pd.Timestamp, pd.Timestamp(week_start)).date()
        if start in self._week_cache:
            return self._week_cache[start]
        sessions: list[pd.Timestamp] = []
        for offset in range(5):
            current = start + timedelta(days=offset)
            if current.year < 2000 or current.year > 2026:
                return None
            if current.year in self._verified_years:
                is_session = current.weekday() < 5 and not any(
                    first <= current <= last for first, last in self._closed_by_year[current.year]
                )
            else:
                if self._calendar is None:
                    return None
                is_session = bool(self._calendar.is_session(pd.Timestamp(current)))
            if is_session:
                sessions.append(cast(pd.Timestamp, pd.Timestamp(current)))
        result = tuple(sessions)
        self._week_cache[start] = result
        return result

    def is_week_verified(self, week_start: Any) -> bool:
        return int(cast(pd.Timestamp, pd.Timestamp(week_start)).year) in self._verified_years


_default_china_calendar: ChinaXSHGCalendar | None = None


def default_china_calendar() -> ChinaXSHGCalendar | None:
    """Return the configured calendar, or None when its dependency is unavailable."""
    global _default_china_calendar
    if _default_china_calendar is None:
        try:
            _default_china_calendar = ChinaXSHGCalendar()
        except (ImportError, RuntimeError, ValueError):
            return None
    return _default_china_calendar


class ObservedFridayCalendar:
    """Conservative fallback; short holiday weeks stay provisional."""

    version = "observed-friday-fallback-v1"

    def last_session_of_week(self, week_start: Any) -> pd.Timestamp:
        return cast(pd.Timestamp, pd.Timestamp(week_start) + pd.Timedelta(days=4))


@overload
def aggregate_weekly(bars: MarketDataResult, calendar: Any = None) -> MarketDataResult: ...


@overload
def aggregate_weekly(bars: pd.DataFrame, calendar: Any = None) -> pd.DataFrame: ...


def aggregate_weekly(
    bars: pd.DataFrame | MarketDataResult,
    calendar: Any = None,
) -> pd.DataFrame | MarketDataResult:
    """Aggregate complete weeks; preserve unfinished weeks as preview bars.

    DataFrame input returns a DataFrame for existing callers. MarketDataResult
    input returns a MarketDataResult with completed and provisional bars.
    """
    is_result = isinstance(bars, MarketDataResult)
    daily_result = bars if is_result else None
    frame = (bars.bars if is_result else bars).copy()
    if frame.empty:
        if is_result and daily_result is not None:
            return _weekly_result(daily_result, frame, frame, calendar, [])
        return frame
    frame["date"] = pd.to_datetime(frame["date"])
    calendar_version = str(getattr(calendar, "version", "unknown")) if calendar is not None else "unknown"
    source_attrs = bars.bars.attrs if isinstance(bars, MarketDataResult) else bars.attrs
    latest_available = min(frame["date"].max(), pd.Timestamp.now(tz="Asia/Shanghai").tz_localize(None))
    grouping = frame.copy()
    grouping["week_start"] = grouping["date"].dt.normalize() - pd.to_timedelta(grouping["date"].dt.weekday, unit="D")
    if "segment_id" not in grouping:
        grouping["segment_id"] = 0
    first_available_by_week = grouping.groupby("week_start", sort=False)["date"].min().dt.normalize()
    columns = ["week_start", "segment_id", "date", "open", "high", "low", "close", "volume"]
    unverified_calendar_weeks = False
    if calendar is None:
        weekly = (
            grouping.sort_values("date", kind="mergesort")
            .groupby(["week_start", "segment_id"], sort=True)
            .agg(
                date=("date", "max"),
                open=("open", "first"),
                high=("high", "max"),
                low=("low", "min"),
                close=("close", "last"),
                volume=("volume", "sum"),
            )
            .reset_index()
        )
        weekly["segment_id"] = weekly["segment_id"].astype(int)
        completed = pd.DataFrame(columns=pd.Index(columns))
        preview = cast(pd.DataFrame, weekly[columns].reset_index(drop=True))
    else:
        completed_rows: list[dict[str, Any]] = []
        preview_rows: list[dict[str, Any]] = []
        for group_key, group in grouping.groupby(["week_start", "segment_id"], sort=True):
            week_start_raw, segment_id_raw = cast("tuple[Any, Any]", group_key)
            week_start = cast(pd.Timestamp, pd.Timestamp(week_start_raw))
            segment_id = int(segment_id_raw)
            try:
                final_session_raw = calendar.last_session_of_week(week_start.date())
                final_session = (
                    cast(pd.Timestamp, pd.Timestamp(final_session_raw)).normalize()
                    if final_session_raw is not None
                    else None
                )
                first_fn = getattr(calendar, "first_session_of_week", None)
                first_value = first_fn(week_start.date()) if first_fn else week_start
                first_session = (
                    cast(pd.Timestamp, pd.Timestamp(first_value)).normalize()
                    if first_value is not None
                    else None
                )
            except (TypeError, ValueError, KeyError):
                final_session = None
                first_session = None
            row: dict[str, Any] = {
                "week_start": week_start,
                "segment_id": segment_id,
                "date": cast(pd.Timestamp, pd.Timestamp(cast(Any, group["date"].max()))),
                "open": float(group.iloc[0]["open"]),
                "high": float(group["high"].max()),
                "low": float(group["low"].min()),
                "close": float(group.iloc[-1]["close"]),
                "volume": float(group["volume"].sum()),
            }
            first_available_date = first_available_by_week.loc[week_start_raw]
            is_verified_fn = getattr(calendar, "is_week_verified", None)
            verified = bool(is_verified_fn(week_start)) if callable(is_verified_fn) else True
            if not verified:
                unverified_calendar_weeks = True
            complete = bool(
                verified
                and final_session is not None
                and first_session is not None
                and first_available_date == first_session
                and final_session <= latest_available.normalize()
                and bool((group["date"].dt.normalize() == final_session).any())
            )
            (completed_rows if complete else preview_rows).append(row)
        completed = pd.DataFrame(completed_rows, columns=pd.Index(columns))
        preview = pd.DataFrame(preview_rows, columns=pd.Index(columns))

    completed_count = len(completed)
    for output in (completed, preview):
        output.attrs.update(source_attrs)
    warnings: list[str] = []
    if calendar is None:
        warnings.append("verified exchange calendar unavailable; weekly bars are preview-only")
    elif calendar_version == ObservedFridayCalendar.version:
        warnings.append("weekly calendar uses observed-Friday fallback; holiday sessions are not verified")
    if calendar is not None and not isinstance(bars, pd.DataFrame) and unverified_calendar_weeks:
        warnings.append(
            "historical exchange-calendar sessions are not independently verified; those weeks are preview-only"
        )
    if not completed_count:
        warnings.append("no completed weekly bars; latest week is preview-only")
    quality: dict[str, Any] = dict(source_attrs.get("quality", {}))
    quality.update(
        {
            "weekly_status": "usable_with_warnings" if completed_count else "incomplete_week_preview",
            "weekly_calendar_verified": (
                bool(completed_count)
                and calendar is not None
                and calendar_version != ObservedFridayCalendar.version
                and calendar_version != "unknown"
            ),
            "calendar_version": calendar_version,
            "warnings": list(quality.get("warnings", [])) + warnings,
        }
    )
    completed.attrs["quality"] = quality
    completed.attrs["preview_bars"] = preview
    completed.attrs["calendar_version"] = calendar_version
    preview.attrs["quality"] = quality
    if is_result and daily_result is not None:
        return _weekly_result(daily_result, completed, preview, calendar, warnings)
    return completed


def _weekly_result(
    daily_result: MarketDataResult,
    completed: pd.DataFrame,
    preview: pd.DataFrame,
    calendar: Any,
    warnings: list[str],
) -> MarketDataResult:
    calendar_version = str(getattr(calendar, "version", "unknown")) if calendar is not None else "unknown"
    all_warnings = list(daily_result.warnings) + list(warnings)
    if calendar is None:
        all_warnings.append("verified exchange calendar unavailable; weekly bars are preview-only")
    elif calendar_version == ObservedFridayCalendar.version:
        all_warnings.append("weekly calendar uses observed-Friday fallback; holiday sessions are not verified")
    if (
        calendar is not None
        and hasattr(calendar, "is_week_verified")
        and not completed.empty
        and any(
            not calendar.is_week_verified(start)
            for start in (completed["week_start"] if "week_start" in completed.columns else ())
        )
    ):
        all_warnings.append(
            "historical exchange-calendar sessions are not independently verified; those weeks are preview-only"
        )
    if completed.empty and "no completed weekly bars; latest week is preview-only" not in all_warnings:
        all_warnings.append("no completed weekly bars; latest week is preview-only")
    status = "insufficient" if completed.empty else ("usable_with_warnings" if all_warnings else "usable")
    digest_source = (
        daily_result.data_version
        + "|weekly-v2|"
        + calendar_version
        + "|"
        + (_frame_hash(completed) if not completed.empty else "empty")
    )
    digest = hashlib.sha256(digest_source.encode("utf-8")).hexdigest()[:20]
    return MarketDataResult(
        instrument=daily_result.instrument,
        bars=completed,
        source=daily_result.source,
        file_sha256=daily_result.file_sha256,
        data_version=digest,
        adjustment_basis=daily_result.adjustment_basis,
        first_date=str(completed["date"].min().date()) if not completed.empty else None,
        last_date=str(completed["date"].max().date()) if not completed.empty else None,
        quality_status=status,
        warnings=all_warnings,
        rejected_rows=daily_result.rejected_rows,
        segments=daily_result.segments,
        calendar_version=calendar_version,
        provisional_bars=preview,
        source_rows=daily_result.source_rows,
        normalized_rows=len(completed),
    )


def _frame_hash(frame: pd.DataFrame) -> str:
    """Hash the normalized analysis bars used to derive an aggregate version."""
    columns = [
        column
        for column in ("week_start", "date", "open", "high", "low", "close", "volume", "segment_id")
        if column in frame.columns
    ]
    pd_util: Any = getattr(pd, "util")
    hash_bytes = bytes(pd_util.hash_pandas_object(frame[columns], index=False).to_numpy().tobytes())
    return hashlib.sha256(hash_bytes).hexdigest()
