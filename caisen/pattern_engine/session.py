"""Append-only daily signals for the four supported bullish patterns."""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from bisect import bisect_left
from dataclasses import replace
import time
from typing import Any, List

import numpy as np
import pandas as pd

from caisen.pattern_engine.main_bottoms import (
    MAIN_RULES, PIVOT_SCALES, _make_main_pattern, _qualify_neckline_slope,
    _subtract_calendar_years_str,
    _structure_candidates, _PotentialNecklinePairCache,
    _neckline_decline_check, _neckline_formation_coverage,
    _neckline_candidate_reversal_atr_multiple, _neckline_candidate_scale,
    _minimum_neckline_test_count, _same_neckline_boundary_phase,
    _neckline_test_tolerance_at,
)
from caisen.pattern_engine.patterns import PATTERN_LABELS
from caisen.pattern_engine.primitives import (
    flag_structure_exit_buffer,
    invalidation_atr_buffer,
    line_from_points as _line,
    line_value_at as _at,
)
from caisen.pattern_engine.contracts import resolve_legacy_hook
from caisen.schemas import Pattern, Pivot

from caisen.research_config import recognition_context_snapshot

ENGINE_VERSION = "caisen-joint-pattern-session-v14-triangle-first-upper-touch"
BOUNDARY_FIRST_ENGINE_VERSION = ENGINE_VERSION
SOURCE_RULE_VERSION = str(MAIN_RULES.get("source_rule_version", "unknown"))


class DailyRecognitionSession:
    """Causal daily recognizer. Bars, ATR and confirmed pivots are retained."""

    def __init__(self, code, kind, tick_size=0.01, progress_callback=None, total_bars=None,
                 boundary_first=False, include_main_structures=True, timeframe="1d",
                 provenance=None, prior_price_context=None, coordinate_offset=0, scan_pattern_types=None):
        self.code, self.kind = str(code), str(kind)
        self.timeframe = str(timeframe)
        if self.timeframe not in {"1d", "1w"}:
            raise ValueError("timeframe must be '1d' or '1w'")
        self.boundary_first = bool(boundary_first)
        self.include_main_structures = bool(include_main_structures)
        self.tick_size = max(float(tick_size), 1e-6)
        self.provenance = deepcopy(provenance or {})
        self.prior_price_context = prior_price_context
        self.coordinate_offset = int(coordinate_offset)
        provided_context = self.provenance.get("recognition_context")
        self.recognition_context: dict[str, Any] = deepcopy(
            provided_context if provided_context is not None else recognition_context_snapshot()
        )
        self.recognition_context.setdefault("recognition_experiment", None)
        self.recognition_config = None
        from caisen.research_config import current_recognition_experiment
        self.recognition_config = current_recognition_experiment()
        admission = getattr(self.recognition_config, "admission_types", None)
        self.only_support_spring = bool(
            self.recognition_config is not None
            and admission == frozenset({"support_spring"})
        )
        self.only_pole_patterns = bool(
            self.recognition_config is not None
            and admission is not None
            and len(admission) > 0
            and admission <= frozenset({"bull_flag", "triangle_top"})
        )
        if self.only_support_spring or self.only_pole_patterns:
            self.include_main_structures = False
        scan_types = None if scan_pattern_types is None else frozenset(scan_pattern_types)
        self.scan_pattern_types = scan_types
        self.scan_bull_flag = scan_types is None or "bull_flag" in scan_types
        if scan_types is not None:
            self.include_main_structures &= bool(scan_types & {"pure_neckline_bottom", "triangle_bottom"})
        self.pure_neckline_mode = bool(
            not self.only_support_spring
            and not self.only_pole_patterns
            and self.recognition_config is not None
            and getattr(self.recognition_config, "pure_neckline_mode", False)
        )
        self.recognition_context.setdefault("engine_version", ENGINE_VERSION)
        self.recognition_context.setdefault("source_rule_version", SOURCE_RULE_VERSION)
        self.recognition_context.setdefault("tick_size", self.tick_size)
        self.recognition_context.setdefault("tick_size_source",
                                            self.provenance.get("tick_size_source", "explicit_or_session"))
        self.recognition_context.setdefault("data_version", self.provenance.get("data_version", "unknown"))
        self.provenance["recognition_context"] = deepcopy(self.recognition_context)
        if self.pure_neckline_mode and (scan_types is None or "pure_neckline_bottom" in scan_types):
            from caisen.pattern_engine.pure_neckline import PureNecklineTracker
            self.pure_neckline_tracker = PureNecklineTracker(
                self.code, self.kind, self.timeframe, self.tick_size,
                self.recognition_config, self.recognition_context, self.prior_price_context,
            )
        else:
            self.pure_neckline_tracker = None
        self.support_spring_mode = bool(
            not self.only_pole_patterns
            and self.recognition_config is not None
            and getattr(self.recognition_config, "support_spring_mode", False)
            and (scan_types is None or "support_spring" in scan_types)
        )
        if self.support_spring_mode:
            from caisen.pattern_engine.support_spring import SupportSpringTracker
            self.support_spring_tracker = SupportSpringTracker(
                self.code, self.kind, self.timeframe, self.tick_size,
                self.recognition_config, self.recognition_context, self.prior_price_context,
            )
        else:
            self.support_spring_tracker = None
        self.bull_flag_v2_mode = bool(
            not self.only_support_spring
            and self.recognition_config is not None
            and getattr(self.recognition_config, "bull_flag_v2_mode", False)
            and self.scan_bull_flag
        )
        self.triangle_top_mode = bool(
            not self.only_support_spring
            and self.recognition_config is not None
            and getattr(self.recognition_config, "triangle_top_mode", False)
            and (scan_types is None or "triangle_top" in scan_types)
        )
        if self.bull_flag_v2_mode or self.triangle_top_mode:
            from caisen.pattern_engine.pole_patterns import PolePatternTracker
            pole_config = self.recognition_config if (scan_types is None or self.recognition_config is None) else replace(
                self.recognition_config,
                bull_flag_v2_mode=self.bull_flag_v2_mode,
                triangle_top_mode=self.triangle_top_mode,
            )
            self.pole_pattern_tracker = PolePatternTracker(
                self.code, self.kind, self.timeframe, self.tick_size,
                pole_config, self.recognition_context, self.prior_price_context,
            )
        else:
            self.pole_pattern_tracker = None
        self.progress_callback = progress_callback
        self.total_bars = int(total_bars) if total_bars is not None else None
        self.progress_started_at = time.perf_counter()
        self.last_progress_at = 0.0
        self.bars: List[dict] = []
        self.bar_dates: List[pd.Timestamp] = []
        self.date_strings: List[str] = []
        self._date_index_cache = {}
        self._date_index_cache_length = 0
        self._pressure_window_cache_key = None
        self._pressure_window_cache = []
        self.open_values: List[float] = []
        self.high_values: List[float] = []
        self.low_values: List[float] = []
        self.close_values: List[float] = []
        self.volume_values: List[float] = []
        self.atr_values: List[float] = []
        self.scale_states = {name: self._new_zigzag() for name, _, _ in PIVOT_SCALES}
        self.scale_pivots = {name: [] for name, _, _ in PIVOT_SCALES}
        self.low_pivot_range_size = 1
        self.low_pivot_range_tree = np.full(2, np.inf, dtype=float)
        self.pressure = {"candidate": None, "pivots": []}
        self.support = {"candidate": None, "pivots": []}
        self._pressure_pivot_revision = 0
        self._topology_pressure_revision = 0
        self.local_raw: list[tuple[int, str, float, float]] = []
        self.local_pivots: List[Pivot] = []
        self.active = {}
        self.retired_patterns = {}
        self.pattern_lifecycle_registry = {}
        self.consumed_neckline_phases = {}
        self.boundary_crossing_cache = {}
        self.emitted_ids = set()
        self.emitted_events = []
        self.neckline_candidate_cache = {}
        self.neckline_pair_cache = {}
        self.neckline_coverage_cache = OrderedDict()
        self.neckline_potential_pair_cache = (_PotentialNecklinePairCache()
                                              if self.boundary_first else None)
        self.flag_candidates = {}
        self.flag_formations = {}
        self.flag_instances = {}
        self._flag_floor_checked = {}
        self._flag_geometry_cache = {}
        self.last_signal_date = None
        self.performance = {"bars_appended": 0, "atr_updates": 0,
                            "pivot_updates": 0, "candidate_refreshes": 0,
                            "candidate_evaluations": 0, "prefix_frame_builds": 0,
                            "pressure_window_builds": 0, "pressure_window_cache_hits": 0,
                            "date_index_builds": 0}
        self._prefix_frame_cache = None
        self._prefix_frame_cache_length = -1
        self._growing_buffers = {}

    def _ensure_bar_views(self):
        """Synchronize columnar bar caches when callers populate `self.bars` directly."""
        bar_count = len(self.bars)
        if len(self.date_strings) != bar_count:
            self.date_strings = [str(pd.Timestamp(bar["date"]).date()) for bar in self.bars]
        if len(self.open_values) != bar_count:
            self.open_values = [float(bar["open"]) if "open" in bar else np.nan for bar in self.bars]
        if len(self.high_values) != bar_count:
            self.high_values = [float(bar["high"]) if "high" in bar else np.nan for bar in self.bars]
        if len(self.low_values) != bar_count:
            self.low_values = [float(bar["low"]) if "low" in bar else np.nan for bar in self.bars]
        if len(self.close_values) != bar_count:
            self.close_values = [float(bar["close"]) if "close" in bar else np.nan for bar in self.bars]

    def _cached_float_array(self, attr_name: str, values: List[float]) -> np.ndarray:
        """Return a cached float64 ndarray view for `values` using an exponentially growing buffer."""
        n = len(values)
        entry = self._growing_buffers.get(attr_name)
        if entry is None:
            cap = max(256, n)
            buf = np.empty(cap, dtype=float)
            if n:
                buf[:n] = values
            self._growing_buffers[attr_name] = [buf, n]
            return buf[:n]
        buf, filled = entry
        if n == filled:
            return buf[:n]
        if n < filled:
            buf[:n] = values
            entry[1] = n
            return buf[:n]
        if n > len(buf):
            new_cap = max(256, len(buf))
            while new_cap < n:
                new_cap *= 2
            new_buf = np.empty(new_cap, dtype=float)
            if filled:
                new_buf[:filled] = buf[:filled]
            buf = new_buf
            entry[0] = buf
        buf[filled:n] = values[filled:n]
        entry[1] = n
        return buf[:n]

    def _frame_for_current_prefix(self):
        """Build one reusable frame and immutable numeric views for this prefix."""
        if (self._prefix_frame_cache is not None
                and self._prefix_frame_cache_length == len(self.bars)):
            return self._prefix_frame_cache
        if (len(self.bar_dates) == len(self.bars) and len(self.open_values) == len(self.bars)
                and len(self.volume_values) == len(self.bars)):
            frame = pd.DataFrame({
                "date": self.bar_dates,
                "open": self.open_values,
                "high": self.high_values,
                "low": self.low_values,
                "close": self.close_values,
                "volume": self.volume_values,
            })
            date_index = pd.DatetimeIndex(self.bar_dates)
        else:
            frame = pd.DataFrame(self.bars)
            date_index = pd.DatetimeIndex(frame.date)
        frame.attrs["provenance"] = self.provenance
        frame.attrs["date_strings"] = self.date_strings
        if self.prior_price_context is not None:
            frame.attrs["prior_price_context"] = self.prior_price_context
        frame.attrs["neckline_date_index"] = date_index
        frame.attrs["neckline_high_values"] = self._cached_float_array("_high_arr_cache", self.high_values)
        frame.attrs["neckline_low_values"] = self._cached_float_array("_low_arr_cache", self.low_values)
        frame.attrs["neckline_close_values"] = self._cached_float_array("_close_arr_cache", self.close_values)
        self._prefix_frame_cache = frame
        self._prefix_frame_cache_length = len(self.bars)
        self.performance["prefix_frame_builds"] += 1
        return frame

    def _index_for_date(self, date):
        """Resolve a date through a prefix-scoped map instead of a linear scan."""
        if self._date_index_cache_length != len(self.date_strings):
            self._date_index_cache = {value: index for index, value in enumerate(self.date_strings)}
            self._date_index_cache_length = len(self.date_strings)
            self.performance["date_index_builds"] += 1
        return self._date_index_cache.get(str(date))

    def _pressure_pivots_in_observation_window(self):
        """Reuse the sorted, observation-anchored pressure window per appended bar."""
        if not self.bars or not self.pressure["pivots"]:
            return []
        self._ensure_bar_views()
        bar_index = len(self.bars) - 1
        cache_key = (bar_index, self._pressure_pivot_revision, self.timeframe)
        if cache_key == self._pressure_window_cache_key:
            self.performance["pressure_window_cache_hits"] += 1
            return self._pressure_window_cache
        years = int(MAIN_RULES.get("timeframes", {}).get(self.timeframe, {}).get(
            "structure_window_calendar_years", 5 if self.timeframe == "1d" else 10))
        cutoff_str = _subtract_calendar_years_str(self.date_strings[-1], years)
        search_start = bisect_left(self.date_strings, cutoff_str)
        window = [pivot for pivot in self.pressure["pivots"] if pivot.index >= search_start]
        if any(window[index - 1].index > window[index].index for index in range(1, len(window))):
            window.sort(key=lambda pivot: pivot.index)
        self._pressure_window_cache_key = cache_key
        self._pressure_window_cache = window
        self.performance["pressure_window_builds"] += 1
        return window

    def _prepare_neckline_frame(self, frame):
        """Attach the numeric history views shared by every candidate evaluation."""
        frame.attrs["neckline_candidate_cache"] = self.neckline_candidate_cache
        frame.attrs["neckline_pair_cache"] = self.neckline_pair_cache
        frame.attrs["neckline_coverage_cache"] = self.neckline_coverage_cache
        frame.attrs["joint_first_crossing_cache"] = self.boundary_crossing_cache
        if self.neckline_potential_pair_cache is not None:
            frame.attrs["neckline_potential_pair_cache"] = self.neckline_potential_pair_cache
        frame.attrs["date_strings"] = self.date_strings
        for name in ("high", "low", "close"):
            key = f"neckline_{name}_values"
            if key not in frame.attrs:
                frame.attrs[key] = np.asarray(pd.to_numeric(frame[name], errors="coerce"), dtype=float)
        frame.attrs["neckline_atr_values"] = self._cached_float_array("_atr_arr_cache", self.atr_values)
        date_index = frame.attrs.get("neckline_date_index")
        if date_index is None or len(date_index) != len(frame):
            date_index = pd.DatetimeIndex(frame.date)
            frame.attrs["neckline_date_index"] = date_index
        if "neckline_coverage_tolerances" not in frame.attrs:
            minimum_ticks = int(MAIN_RULES.get("neckline_tests", {}).get("minimum_tolerance_ticks", 2))
            tolerance_atr = float(MAIN_RULES.get("neckline_tests", {}).get("tolerance_atr", 0.5))
            atr_values = frame.attrs["neckline_atr_values"]
            frame.attrs["neckline_coverage_tolerances"] = np.maximum(
                minimum_ticks * self.tick_size,
                np.where(np.isfinite(atr_values), tolerance_atr * atr_values, 0.0))
        return frame

    @staticmethod
    def _candidate_geometry_key(candidate):
        return (candidate["family"], tuple((int(p.index), p.kind)
                                            for p in candidate["sequence"]))

    @staticmethod
    def _keep_frozen_boundary(current, replacement):
        """Keep the first paired boundary for a live structure instance.

        A later pressure touch can produce a better ranked alternative, but it
        cannot silently redraw a boundary that was already frozen for this
        structure. A distinct boundary can only be considered after the
        current instance reaches a terminal state and is re-created from new
        confirmed evidence.
        """
        if current is None:
            return replacement
        if replacement is None:
            return current
        if current.state not in {"forming", "confirmed"}:
            return replacement
        current_details = {item.get("code"): item.get("value") for item in current.evidence}
        selection = current_details.get("neckline_selection") or {}
        if not selection.get("line_frozen_at"):
            return replacement
        from caisen.pattern_engine.structure_boundary import attach_joint_lifecycle
        current_lifecycle = attach_joint_lifecycle(current)
        replacement_lifecycle = attach_joint_lifecycle(replacement)
        if current_lifecycle["instance_id"] != replacement_lifecycle["instance_id"]:
            return current
        current_details = {item.get("code"): item.get("value") for item in current.evidence}
        replacement_details = {item.get("code"): item.get("value") for item in replacement.evidence}
        old_selection = current_details.get("neckline_selection") or {}
        new_selection = replacement_details.get("neckline_selection")
        if isinstance(new_selection, dict):
            for field in ("selected_line", "line_frozen_at", "freeze_date", "effective_start_date",
                          "selected_candidate_id", "independent_tests"):
                if field in old_selection:
                    new_selection[field] = deepcopy(old_selection[field])
        replacement.neckline = deepcopy(current.neckline)
        old_structure = current_details.get("main_structure") or {}
        new_structure = replacement_details.get("main_structure")
        if isinstance(new_structure, dict):
            for field in ("structure_known_at", "frozen_at", "frozen_at_index"):
                if field in old_structure:
                    new_structure[field] = deepcopy(old_structure[field])
        replacement_lifecycle = attach_joint_lifecycle(replacement)
        prior_events = current_lifecycle.get("events", [])
        prior_pair = next((event for event in prior_events if event.get("kind") == "paired"), None)
        if prior_pair:
            replacement_lifecycle["paired_at"] = current_lifecycle.get("paired_at")
            replacement_lifecycle["paired_at_status"] = current_lifecycle.get(
                "paired_at_status", "unknown_legacy_discovery_date")
            replacement_lifecycle["instance_discovered_at"] = current_lifecycle.get(
                "instance_discovered_at", current_lifecycle.get("paired_at"))
            replacement_lifecycle["instance_discovery_kind"] = current_lifecycle.get(
                "instance_discovery_kind", replacement_lifecycle["paired_at_status"])
            replacement_lifecycle["line_known_at"] = current_lifecycle.get("line_known_at")
            replacement_lifecycle["structure_known_at"] = current_lifecycle.get("structure_known_at")
            replacement_lifecycle["boundary_selected_at"] = current_lifecycle.get("boundary_selected_at")
        combined = []
        seen = set()
        new_events = replacement_lifecycle.get("events", [])
        if prior_pair:
            new_events = [event for event in new_events
                          if event.get("kind") != "paired" or
                          event.get("boundary_version_id") != prior_pair.get("boundary_version_id")]
        for event in prior_events + new_events:
            identity = (event.get("occurred_at", event.get("date")), event.get("kind"),
                        event.get("boundary_version_id"), event.get("close"))
            if identity not in seen:
                combined.append(deepcopy(event))
                seen.add(identity)
        combined.sort(key=lambda event: (event.get("date", ""), event.get("sequence", 0)))
        for sequence, event in enumerate(combined, start=1):
            event["sequence"] = sequence
            event["instance_id"] = replacement_lifecycle["instance_id"]
        replacement_lifecycle["events"] = combined
        for item in replacement.evidence:
            if item.get("code") == "joint_lifecycle":
                item["value"] = replacement_lifecycle
                break
        return replacement

    @staticmethod
    def _pattern_boundary_phase(pattern, consumed_index, reason):
        detail = {item["code"]: item["value"] for item in pattern.evidence}
        selection = detail.get("neckline_selection", {})
        tests = detail.get("neckline_tests", [])
        line = pattern.neckline or selection.get("selected_line")
        if not line:
            return None
        return {"line": dict(line), "tests": tests,
                "consumed_index": int(consumed_index),
                "candidate_id": ((tests[0].get("pair_id") if tests else None)
                                 or selection.get("selected_candidate_id")),
                "reason": reason}

    def _remember_consumed_boundary(self, candidate, phase):
        if phase is None:
            return
        phase.setdefault("phase_tolerance", _neckline_test_tolerance_at(
            phase["consumed_index"], self.atr_values, self.tick_size))
        key = self._candidate_geometry_key(candidate)
        phases = self.consumed_neckline_phases.setdefault(key, [])
        if not any(_same_neckline_boundary_phase(previous, phase, self.tick_size)
                   for previous in phases):
            phases.append(phase)

    def _boundary_is_consumed(self, candidate, phase):
        return any(_same_neckline_boundary_phase(previous, phase, self.tick_size)
                   for previous in self.consumed_neckline_phases.get(
                       self._candidate_geometry_key(candidate), ()))

    def _record_premature_boundary(self, candidate, pattern, index, level, buffer, previous_atr):
        details = {item["code"]: item["value"] for item in pattern.evidence}
        selection = details["neckline_selection"]
        line = dict(pattern.neckline)
        tests = details.get("neckline_tests", [])
        date = self.date_strings[index]
        early = {"date": date, "index": index, "close": self.close_values[index],
                 "frozen_neckline": level, "required_close": level + buffer,
                 "atr14_previous": previous_atr, "tolerance": buffer,
                 "candidate_id": selection.get("selected_candidate_id"),
                 "line": line, "tests": tests}
        phase = {"line": line, "tests": tests, "consumed_index": index,
                 "candidate_id": early["candidate_id"],
                 "reason": "breakout_before_minimum_structure_duration"}
        new_phase = not self._boundary_is_consumed(candidate, phase)
        self._remember_consumed_boundary(candidate, phase)
        existing = selection.setdefault("early_breakouts", [])
        if not any(item.get("date") == date and item.get("candidate_id") == early["candidate_id"]
                   for item in existing):
            existing.append(early)
        details["main_structure"].update(early_breakout_consumed=True, terminal_state="expired",
                                         structure_end_date=date, signal_eligible=False,
                                         eligibility_reason="terminal_state")
        pattern.state = "expired"
        pattern.last_observed_date = self.date_strings[-1]
        return new_phase

    def _audit_proposed_boundary(self, candidate, pattern):
        """Check this line's own history, including dates when another line ranked first."""
        if pattern is None or pattern.state != "forming" or not pattern.neckline:
            return False
        from caisen.pattern_engine.structure_boundary import FrozenBoundary, first_buffered_crossing
        details = {item["code"]: item["value"] for item in pattern.evidence}
        selection = details.get("neckline_selection") or {}
        frozen = self._index_for_date(selection.get("line_frozen_at"))
        structure_known = self._index_for_date(selection.get("structure_known_at"))
        maturity = self._candidate_maturity_date(candidate)
        if frozen is None or structure_known is None or not maturity:
            return False
        end = bisect_left(self.date_strings, maturity) - 1
        ready = max(frozen, structure_known)
        if end < ready:
            return False
        if len(self.close_values) != len(self.bars):
            self.close_values = [float(bar["close"]) for bar in self.bars]
        rules = MAIN_RULES["breakout"]
        multiple = float(rules.get("close_buffer_previous_atr_multiple", 1.0))
        ticks = float(rules.get("minimum_buffer_ticks", 2))
        boundary = FrozenBoundary("audit", pattern.neckline["slope"], pattern.neckline["intercept"])
        first = first_buffered_crossing(
            self.close_values, self.atr_values, boundary, ready + 1, end, self.tick_size,
            self.boundary_crossing_cache, buffer_multiple=multiple, minimum_ticks=ticks)
        if first is None:
            return False
        previous_atr = self.atr_values[first - 1]
        return self._record_premature_boundary(candidate, pattern, first, boundary.value_at(first),
                                               max(ticks * self.tick_size, multiple * previous_atr),
                                               previous_atr)

    def _prepare_boundary_pairs(self):
        """Build reusable neckline pair gates before refreshing shape candidates."""
        if self.neckline_potential_pair_cache is None or len(self.bars) < 2:
            return
        self._ensure_bar_views()
        by_location = {}
        for pivots in self.scale_pivots.values():
            for pivot in pivots:
                key = (int(pivot.index), pivot.kind)
                current = by_location.get(key)
                if (current is None or float(pivot.scale.split("ATR")[0])
                        > float(current.scale.split("ATR")[0])):
                    by_location[key] = pivot
        candidate_scale = _neckline_candidate_scale()
        neckline_pivots = list(by_location.values())
        for pressure in self.pressure["pivots"]:
            main = by_location.get((pressure.index, pressure.kind))
            if main is None:
                neckline_pivots.append(pressure)
            else:
                neckline_pivots.append(Pivot(
                    pressure.index, pressure.date, pressure.price, pressure.kind,
                    pressure.confirmed_at, pressure.confirmed_date,
                    main.scale + "|" + candidate_scale))
        highs = self._cached_float_array("_high_arr_cache", self.high_values)
        atr_arr = self._cached_float_array("_atr_arr_cache", self.atr_values)
        minimum_ticks = float(MAIN_RULES.get("neckline_tests", {}).get(
            "minimum_tolerance_ticks", 2))
        tolerance_atr = float(MAIN_RULES.get("neckline_tests", {}).get("tolerance_atr", 0.5))
        tolerances = np.maximum(minimum_ticks * self.tick_size,
                                np.where(np.isfinite(atr_arr),
                                         tolerance_atr * atr_arr, 0.0))
        cutoff_str = _subtract_calendar_years_str(
            self.date_strings[-1], 10 if self.timeframe == "1w" else 6)
        minimum_index = bisect_left(self.date_strings, cutoff_str)
        self.neckline_potential_pair_cache.prune(minimum_index)
        self.neckline_potential_pair_cache.add(
            neckline_pivots, atr_arr, highs, tolerances,
            self.tick_size, self.timeframe, minimum_index=minimum_index)

    def _report_progress(self, force=False, phase="recognition"):
        callback = self.progress_callback
        if callback is None:
            return
        now = time.monotonic()
        if not force and now - self.last_progress_at < 2.0:
            return
        elapsed = max(0.0, time.perf_counter() - self.progress_started_at)
        callback({
            "phase": phase,
            "bars_completed": len(self.bars),
            "bars_total": self.total_bars,
            "current_date": self.date_strings[-1] if self.date_strings else None,
            "candidate_count": len(self.active),
            "candidate_evaluations": int(self.performance["candidate_evaluations"]),
            "elapsed_seconds": elapsed,
        })
        self.last_progress_at = now

    @staticmethod
    def _new_zigzag():
        return {"direction": 0, "high_index": 0, "low_index": 0}

    @property
    def events(self):
        return tuple(self.active.values())

    def _threshold(self, index, price, atr_multiple, percent_multiple):
        value = self.atr_values[index]
        if not np.isfinite(value) or value <= 0 or not np.isfinite(price) or price <= 0:
            return np.nan
        return max(atr_multiple * value, percent_multiple * abs(price), 2 * self.tick_size)

    def _append_scale_pivots(self, i):
        bar = self.bars[i]
        hi, lo, close = float(bar["high"]), float(bar["low"]), float(bar["close"])
        found = []
        for name, atr_multiple, percent_multiple in PIVOT_SCALES:
            state = self.scale_states[name]
            hi_i, lo_i = state["high_index"], state["low_index"]
            if hi > float(self.bars[hi_i]["high"]):
                hi_i = i
            if lo < float(self.bars[lo_i]["low"]):
                lo_i = i
            direction = state["direction"]
            pivot = None
            if direction == 0:
                down = self._threshold(hi_i, float(self.bars[hi_i]["high"]), atr_multiple, percent_multiple)
                up = self._threshold(lo_i, float(self.bars[lo_i]["low"]), atr_multiple, percent_multiple)
                down_move, up_move = float(self.bars[hi_i]["high"]) - close, close - float(self.bars[lo_i]["low"])
                down_ready = np.isfinite(down) and down_move >= down
                up_ready = np.isfinite(up) and up_move >= up
                if down_ready and (not up_ready or down_move / down >= up_move / up):
                    pivot = self._pivot(hi_i, "high", float(self.bars[hi_i]["high"]), i, f"{atr_multiple:g}ATR|{percent_multiple:.0%}")
                    direction, lo_i = -1, i
                elif up_ready:
                    pivot = self._pivot(lo_i, "low", float(self.bars[lo_i]["low"]), i, f"{atr_multiple:g}ATR|{percent_multiple:.0%}")
                    direction, hi_i = 1, i
            elif direction > 0:
                reverse = self._threshold(hi_i, float(self.bars[hi_i]["high"]), atr_multiple, percent_multiple)
                if hi > float(self.bars[hi_i]["high"]):
                    hi_i = i
                    reverse = self._threshold(hi_i, hi, atr_multiple, percent_multiple)
                if np.isfinite(reverse) and float(self.bars[hi_i]["high"]) - close >= reverse:
                    pivot = self._pivot(hi_i, "high", float(self.bars[hi_i]["high"]), i, f"{atr_multiple:g}ATR|{percent_multiple:.0%}")
                    direction, lo_i = -1, i
            else:
                reverse = self._threshold(lo_i, float(self.bars[lo_i]["low"]), atr_multiple, percent_multiple)
                if lo < float(self.bars[lo_i]["low"]):
                    lo_i = i
                    reverse = self._threshold(lo_i, lo, atr_multiple, percent_multiple)
                if np.isfinite(reverse) and close - float(self.bars[lo_i]["low"]) >= reverse:
                    pivot = self._pivot(lo_i, "low", float(self.bars[lo_i]["low"]), i, f"{atr_multiple:g}ATR|{percent_multiple:.0%}")
                    direction, hi_i = 1, i
            state.update(direction=direction, high_index=hi_i, low_index=lo_i)
            if pivot is not None:
                self.scale_pivots[name].append(pivot)
                self._index_low_pivot(pivot)
                found.append((name, pivot))
        self.performance["pivot_updates"] += len(found)
        return found

    def _pivot(self, index, kind, price, known, scale):
        date = str(pd.Timestamp(self.bars[index]["date"]).date())
        known_date = str(pd.Timestamp(self.bars[known]["date"]).date())
        return Pivot(index, date, float(price), kind, known, known_date, scale)

    def _ensure_low_pivot_range_capacity(self, last_index):
        while int(last_index) >= self.low_pivot_range_size:
            old_size = self.low_pivot_range_size
            old_tree = self.low_pivot_range_tree
            new_size = old_size * 2
            new_tree = np.full(2 * new_size, np.inf, dtype=float)
            new_tree[new_size:new_size + old_size] = old_tree[old_size:]
            for node in range(new_size - 1, 0, -1):
                new_tree[node] = min(new_tree[node * 2], new_tree[node * 2 + 1])
            self.low_pivot_range_size = new_size
            self.low_pivot_range_tree = new_tree

    def _index_low_pivot(self, pivot):
        """Maintain an append-updated range-min tree over confirmed low pivots."""
        if pivot.kind != "low":
            return
        index = int(pivot.index)
        self._ensure_low_pivot_range_capacity(index)
        tree = self.low_pivot_range_tree
        position = self.low_pivot_range_size + index
        if float(pivot.price) >= tree[position]:
            return
        tree[position] = float(pivot.price)
        position //= 2
        while position:
            updated = min(tree[position * 2], tree[position * 2 + 1])
            if tree[position] == updated:
                break
            tree[position] = updated
            position //= 2

    def _minimum_low_pivot(self, start, end):
        """Return minimum confirmed low-pivot price in the open index interval."""
        left, right = int(start) + 1, int(end)
        if left >= right:
            return None
        self._ensure_low_pivot_range_capacity(right - 1)
        size = self.low_pivot_range_size
        tree = self.low_pivot_range_tree
        left += size
        right += size
        minimum = np.inf
        while left < right:
            if left & 1:
                minimum = min(minimum, tree[left])
                left += 1
            if right & 1:
                right -= 1
                minimum = min(minimum, tree[right])
            left //= 2
            right //= 2
        return float(minimum) if np.isfinite(minimum) else None

    def _append_pressure_pivot(self, i):
        high = float(self.bars[i]["high"])
        close = float(self.bars[i]["close"])
        state = self.pressure
        candidate = state["candidate"]
        if candidate is None:
            if high >= float(self.bars[i - 1]["high"]):
                state["candidate"] = i
            return None
        if high > float(self.bars[candidate]["high"]):
            state["candidate"] = i
            return None
        reversal_multiple = _neckline_candidate_reversal_atr_multiple()
        reversal_distance = max(reversal_multiple * float(self.atr_values[candidate]), 2 * self.tick_size)
        if (np.isfinite(reversal_distance) and reversal_distance > 0
                and close <= float(self.bars[candidate]["high"]) - reversal_distance):
            pivot = self._pivot(candidate, "high", float(self.bars[candidate]["high"]), i,
                                f"neckline_test_{reversal_multiple:g}ATR")
            state["pivots"].append(pivot)
            state["candidate"] = None
            self.performance["pivot_updates"] += 1
            return pivot
        return None

    def _append_support_pivot(self, i):
        low = float(self.bars[i]["low"])
        close = float(self.bars[i]["close"])
        state = self.support
        candidate = state["candidate"]
        if candidate is None:
            if low <= float(self.bars[i - 1]["low"]):
                state["candidate"] = i
            return None
        if low < float(self.bars[candidate]["low"]):
            state["candidate"] = i
            return None
        reversal_multiple = _neckline_candidate_reversal_atr_multiple()
        reversal_distance = max(reversal_multiple * float(self.atr_values[candidate]), 2 * self.tick_size)
        if (np.isfinite(reversal_distance) and reversal_distance > 0
                and close >= float(self.bars[candidate]["low"]) + reversal_distance):
            pivot = self._pivot(candidate, "low", float(self.bars[candidate]["low"]), i,
                                f"support_spring_{reversal_multiple:g}ATR")
            state["pivots"].append(pivot)
            state["candidate"] = None
            self.performance["pivot_updates"] += 1
            return pivot
        return None

    def _candidate_maturity_date(self, candidate):
        """Compute a bottom candidate's calendar maturity once and retain it."""
        cached = candidate.get("maturity_date")
        if cached:
            return cached
        if candidate.get("family") not in {"w_bottom", "inverse_head_shoulders", "triangle_bottom"}:
            return None
        first_low = min((pivot for pivot in candidate["sequence"] if pivot.kind == "low"),
                        key=lambda pivot: pivot.index)
        months = int(MAIN_RULES.get("minimum_duration_calendar_months_by_timeframe", {}).get(
            self.timeframe, 6 if self.timeframe == "1d" else 12))
        maturity = pd.Timestamp(self.bars[first_low.index]["date"]) + pd.DateOffset(months=months)
        candidate["maturity_date"] = str(maturity.date())
        return candidate["maturity_date"]

    def _append_local_pivot(self, i):
        """Right-confirm a radius-two pivot for the existing bull-flag geometry."""
        center = i - 2
        if center < 2:
            return False
        left, right = center - 2, center + 2
        highs = [float(self.bars[j]["high"]) for j in range(left, right + 1)]
        lows = [float(self.bars[j]["low"]) for j in range(left, right + 1)]
        high = float(self.bars[center]["high"])
        low = float(self.bars[center]["low"])
        is_high = high == max(highs) and highs.count(high) == 1
        is_low = low == min(lows) and lows.count(low) == 1
        if is_high == is_low or not np.isfinite(self.atr_values[center]) or self.atr_values[center] <= 0:
            return False
        kind, price = ("high", high) if is_high else ("low", low)
        candidate = (center, kind, price, self.atr_values[center])
        if self.local_raw and kind == self.local_raw[-1][1]:
            better = price > self.local_raw[-1][2] if kind == "high" else price < self.local_raw[-1][2]
            if better:
                old_index = self.local_raw[-1][0]
                self.local_raw[-1] = candidate
                self.local_pivots[-1] = self._pivot(center, kind, price, i, "1.5ATR_radius2")
                self._retire_replaced_flag_candidates(old_index, self.date_strings[i])
                if len(self.local_pivots) >= 5:
                    sequence = tuple(self.local_pivots[-5:])
                    if [p.kind for p in sequence] == ["low", "high", "low", "high", "low"]:
                        self.flag_candidates[tuple(p.index for p in sequence)] = sequence
                self.performance["pivot_updates"] += 1
                return True
            return False
        if self.local_raw and abs(price - self.local_raw[-1][2]) < max(
                candidate[3], self.local_raw[-1][3]) * 1.5:
            return False
        self.local_raw.append(candidate)
        pivot = self._pivot(center, kind, price, i, "1.5ATR_radius2")
        self.local_pivots.append(pivot)
        if len(self.local_pivots) >= 5:
            sequence = tuple(self.local_pivots[-5:])
            if [p.kind for p in sequence] == ["low", "high", "low", "high", "low"]:
                self.flag_candidates[tuple(p.index for p in sequence)] = sequence
        self.performance["pivot_updates"] += 1
        return True

    def _retire_main_pattern(self, pattern, reason=None):
        if reason and pattern.state == "forming" and not pattern.confirmation_date:
            day = self.date_strings[-1]
            pattern.state = "invalidated"
            pattern.last_observed_date = day
            details = {item["code"]: item.get("value") for item in pattern.evidence}
            structure = details.get("main_structure")
            if isinstance(structure, dict):
                structure.update(terminal_state="invalidated", structure_end_date=day,
                                 signal_eligible=False, eligibility_reason="terminal_state")
            pattern.evidence.append({"code": "structure_window_invalidation", "value": {
                "date": day, "reason": reason}})
        lifecycle = self._attach_session_lifecycle(pattern)
        self.retired_patterns[lifecycle["instance_id"]] = deepcopy(pattern)

    def _triangle_window_reason(self, pattern, details, i, close):
        if pattern.pattern_type != "triangle_bottom" or not pattern.neckline:
            return None
        apex = (details.get("targets") or {}).get("triangle_apex_index")
        start = pattern.key_points.get("first_trough_index")
        if apex is None or start is None or apex <= start:
            return None
        ratio = (i - start) / (apex - start)
        prior_atr = self.atr_values[i - 1] if i > 0 else np.nan
        rules = MAIN_RULES["breakout"]
        if np.isfinite(prior_atr) and prior_atr > 0:
            required = _at(pattern.neckline, i) + max(
                float(rules["minimum_buffer_ticks"]) * self.tick_size,
                float(rules["close_buffer_previous_atr_multiple"]) * prior_atr)
            if close > required and not 0.5 <= ratio <= 0.75:
                return "triangle_first_breakout_outside_window"
        if ratio > 0.75:
            return "triangle_breakout_window_ended"
        return None

    def _maintain_candidates(self):
        if not self.bars:
            return
        self._ensure_bar_views()
        i = len(self.bars) - 1
        years = int(MAIN_RULES.get("timeframes", {}).get(self.timeframe, {}).get(
            "structure_window_calendar_years", 5 if self.timeframe == "1d" else 10))
        cutoff_str = _subtract_calendar_years_str(self.date_strings[i], years)
        retained = {}
        for key, candidate in self.active.items():
            sequence = candidate["sequence"]
            first = min(p.index for p in sequence)
            if self.date_strings[first] < cutoff_str:
                pattern = candidate.get("pattern")
                if pattern is not None:
                    self._retire_main_pattern(pattern, "structure_window_ended")
                continue
            known_at = candidate.get("structure_known_at")
            if known_at is None:
                scale_pivots = self.scale_pivots[candidate["scale"]]
                indexes = [p.index for p in sequence]
                lo, hi = min(indexes), max(indexes)
                known_at = max([p.confirmed_at for p in sequence] +
                               [p.confirmed_at for p in scale_pivots if lo <= p.index <= hi])
                candidate["structure_known_at"] = known_at
            pattern = candidate.get("pattern")
            if (pattern is not None and pattern.state in {"forming", "confirmed"}
                    and i > known_at):
                details = {item.get("code"): item.get("value") for item in pattern.evidence}
                structure = details.get("main_structure") or {}
                close = float(self.bars[i]["close"])
                buf = invalidation_atr_buffer(self.atr_values, i)
                terminal_code = None
                terminal_value = None
                if pattern.state == "confirmed" and pattern.neckline:
                    line_value = float(_at(pattern.neckline, i))
                    if close < line_value - buf:
                        terminal_code = "neckline_invalidation"
                        terminal_value = {"date": self.date_strings[i], "index": i,
                                          "level": line_value, "threshold": line_value - buf,
                                          "atr_buffer": buf, "close": close,
                                          "reason": "close_below_instance_frozen_boundary"}
                    else:
                        targets = details.get("targets") or {}
                        prices = targets.get("prices") or []
                        first_target = float(prices[0]) if prices else None
                        if (first_target is not None
                                and float(self.bars[i]["high"]) >= first_target):
                            terminal_code = "target_reached"
                            terminal_value = {"date": self.date_strings[i], "index": i,
                                              "price": first_target}
                elif pattern.state == "forming":
                    support = structure.get("support_lower", pattern.invalidation)
                    if support is not None and close < float(support) - buf:
                        terminal_code = "structure_invalidation"
                        terminal_value = {"date": self.date_strings[i], "index": i,
                                          "level": float(support), "threshold": float(support) - buf,
                                          "atr_buffer": buf, "close": close,
                                          "reason": "close_below_instance_structural_support"}
                    elif reason := self._triangle_window_reason(pattern, details, i, close):
                        self._remember_consumed_boundary(candidate, self._pattern_boundary_phase(pattern, i, reason))
                        self._retire_main_pattern(pattern, reason)
                        continue
                if terminal_code is not None:
                    evidence = next((item for item in pattern.evidence
                                     if item.get("code") == terminal_code), None)
                    if evidence is None:
                        pattern.evidence.append({"code": terminal_code, "value": terminal_value})
                    else:
                        evidence["value"] = terminal_value
                    terminal_state = ("target_reached" if terminal_code == "target_reached"
                                      else "invalidated")
                    structure.update({"terminal_state": terminal_state,
                                      "structure_end_date": self.date_strings[i],
                                      "signal_eligible": False,
                                      "eligibility_reason": "terminal_state"})
                    pattern.state = terminal_state
                    pattern.last_observed_date = self.date_strings[i]
                    lifecycle = self._attach_session_lifecycle(pattern)
                    terminal_snapshot = deepcopy(pattern)
                    self.retired_patterns[lifecycle["instance_id"]] = terminal_snapshot
                    continue
            elif pattern is None and i > known_at:
                low_points = [p for p in sequence if p.kind == "low"]
                if candidate["family"] == "triangle_bottom" and len(low_points) >= 2:
                    boundary = _at(_line((low_points[0].index, low_points[0].price),
                                         (low_points[-1].index, low_points[-1].price)), i)
                else:
                    boundary = min(float(p.price) for p in low_points)
                if float(self.bars[i]["close"]) < boundary:
                    continue
            retained[key] = candidate
        self.active = retained

    def _check_bull_flag(self):
        if len(self.flag_candidates) < 1 or len(self.bars) < 2:
            return []
        self._ensure_bar_views()
        i = len(self.bars) - 1
        minimum = 2 * self.tick_size
        prior_atr = self.atr_values[i - 1]
        usable_atr = np.isfinite(prior_atr) and prior_atr > 0
        out = []
        cutoff = max(0, i - 500)
        for key, seq in list(self.flag_candidates.items()):
            # Keep flag IDs stable when online analysis omits a leading history prefix.
            flag_prefix = "bull_flag" if self.timeframe == "1d" else "bull_flag:1w"
            anchor_key = "-".join(f"{p.index + self.coordinate_offset}:{p.kind}" for p in seq)
            pattern_id = f"{self.code}:{flag_prefix}:{anchor_key}"
            if seq[-1].index < cutoff:
                self.flag_candidates.pop(key, None)
                formation = self.flag_formations.get(pattern_id)
                if formation is not None and formation.state == "forming":
                    self._terminate_flag_formation(formation, "invalidated", self.date_strings[i],
                                                   "flag_search_window_exceeded", None)
                continue
            if not usable_atr or i < max(p.confirmed_at for p in seq):
                continue
            lo0, hi0, lo1, hi1, lo2 = [float(p.price) for p in seq]
            i0, i1, i2, i3, i4 = [p.index for p in seq]
            cache_seq_key = (key, tuple((p.index, float(p.price), p.confirmed_at) for p in seq))
            checked_through = self._flag_floor_checked.get(cache_seq_key)
            scan_start = seq[-1].confirmed_at if checked_through is None else checked_through + 1
            if scan_start <= i and any(
                self.close_values[j] < lo2 - invalidation_atr_buffer(self.atr_values, j)
                for j in range(scan_start, i + 1)
            ):
                self.flag_candidates.pop(key, None)
                self._flag_floor_checked.pop(cache_seq_key, None)
                self._flag_geometry_cache.pop(cache_seq_key, None)
                formation = self.flag_formations.get(pattern_id)
                if formation is not None and formation.state == "forming":
                    self._terminate_flag_formation(formation, "invalidated", self.date_strings[i],
                                                   "close_below_consolidation_low", lo2)
                continue
            self._flag_floor_checked[cache_seq_key] = i
            impulse, correction = hi0 - lo0, hi0 - lo2
            min_impulse_ratio = float(getattr(self.recognition_config, "bull_flag_min_impulse_ratio", 0.0) or 0.0)
            if min_impulse_ratio > 0.0 and (lo0 <= 0.0 or (impulse / lo0) < min_impulse_ratio - 1e-12):
                continue
            if (i1 - i0 < 4 or i4 - i1 < 5 or impulse <= 0 or
                    correction < impulse * 0.12 or correction > impulse * 0.50 or
                    lo1 <= lo0 or lo2 <= lo0 or hi1 >= hi0 or hi1 <= lo2):
                continue
            upper = _line((i1, hi0), (i3, hi1))
            if upper["slope"] >= 0:
                continue
            cached_geom = self._flag_geometry_cache.get(cache_seq_key)
            if cached_geom is None:
                formation_end = max(p.confirmed_at for p in seq)
                coverage = resolve_legacy_hook("caisen.pattern_engine.session", "_neckline_formation_coverage", _neckline_formation_coverage)(
                    np.asarray(self.high_values[i1:formation_end + 1], dtype=float),
                    np.asarray(self.atr_values[i1:formation_end + 1], dtype=float),
                    {"slope": upper["slope"], "intercept": _at(upper, i1)},
                    0, formation_end - i1, self.tick_size)
                section_passed = (
                    coverage["passed"]
                    and (max(self.high_values[i1:i4 + 1]) - min(self.low_values[i1:i4 + 1]) <= impulse * 0.60)
                )
                cached_geom = section_passed
                if i >= formation_end:
                    self._flag_geometry_cache[cache_seq_key] = cached_geom
            if not cached_geom:
                continue
            formation = self.flag_formations.get(pattern_id)
            if formation is None:
                known_index = max(p.confirmed_at for p in seq)
                known_date = self.date_strings[known_index]
                geometry = {"impulse": impulse, "correction_ratio": correction / impulse,
                            "known_at": known_date,
                            "anchors": [{"date": p.date, "price": float(p.price), "kind": p.kind}
                                        for p in seq]}
                candidate = Pattern(
                    pattern_id=pattern_id, code=self.code, kind=self.kind, timeframe=self.timeframe,
                    pattern_type="bull_flag", direction="bullish", state="forming",
                    formed_at=seq[0].date, confirmed_at=None,
                    key_points={**{key: value for n, p in enumerate(seq, 1) for key, value in (
                        (f"pivot_{n}_index", p.index), (f"pivot_{n}_date", p.date),
                        (f"pivot_{n}", float(p.price)), (f"pivot_{n}_kind", p.kind))},
                                "first_trough_index": i0, "latest_anchor_index": i4,
                                "pivot_scale": "flag"},
                    neckline=dict(upper), invalidation=lo2,
                    evidence=[{"code": "flag_geometry", "value": geometry},
                              {"code": "flag_lifecycle", "value": {"state": "forming",
                               "known_at": known_date, "anchors": geometry["anchors"], "events": []}},
                              {"code": "recognition_context", "value": deepcopy(
                                  self.provenance.get("recognition_context") or {
                                      "recognition_experiment": None})}],
                    data_version=self.provenance.get("data_version", "unknown"),
                    last_observed_date=known_date, rule_version=ENGINE_VERSION,
                    source_rule_version=SOURCE_RULE_VERSION)
                self.flag_formations[pattern_id] = candidate
                self._attach_session_lifecycle(candidate, discovered_at=known_date)
                required_at_pairing = _at(upper, i) + max(minimum, prior_atr)
                if float(self.bars[i]["close"]) > required_at_pairing:
                    lifecycle = next(item["value"] for item in candidate.evidence
                                     if item["code"] == "flag_lifecycle")
                    lifecycle["buffered_crossing_consumed_at"] = self.date_strings[i]
                    lifecycle["events"].append({"date": self.date_strings[i],
                                                "kind": "rejected_too_early",
                                                "boundary": float(_at(upper, i)),
                                                "required_close": float(required_at_pairing),
                                                "close": float(self.bars[i]["close"]),
                                                "reason": "buffered_crossing_on_pairing_day"})
                    self._terminate_flag_formation(candidate, "expired", self.date_strings[i],
                                                   "buffered_crossing_on_pairing_day",
                                                   float(_at(upper, i)))
                    self.flag_candidates.pop(key, None)
                    self.emitted_ids.add(pattern_id)
                continue
            upper = dict(formation.neckline)
            formation_lifecycle = next(item["value"] for item in formation.evidence
                                       if item["code"] == "flag_lifecycle")
            if formation_lifecycle.get("buffered_crossing_consumed_at"):
                continue
            required = _at(upper, i) + max(minimum, prior_atr)
            previous_required = _at(upper, i - 1) + max(
                minimum, self.atr_values[i - 2] if i > 1 else minimum)
            if float(self.bars[i]["close"]) > required and float(
                    self.bars[i - 1]["close"]) > previous_required:
                formation_lifecycle["buffered_crossing_consumed_at"] = self.date_strings[i]
                formation_lifecycle["events"].append({"date": self.date_strings[i],
                    "kind": "rejected_too_early", "boundary": float(_at(upper, i)),
                    "required_close": float(required), "close": float(self.bars[i]["close"]),
                    "reason": "buffered_crossing_previously_consumed"})
                continue
            if float(self.bars[i]["close"]) <= required:
                continue
            if pattern_id in self.emitted_ids:
                continue
            self.emitted_ids.add(pattern_id)
            date = str(pd.Timestamp(self.bars[i]["date"]).date())
            unlocked = float(self.bars[i]["close"]) > hi0
            first_target = float(lo2 + impulse) if unlocked else None
            pattern = Pattern(pattern_id=pattern_id, code=self.code, kind=self.kind, timeframe=self.timeframe,
                              pattern_type="bull_flag", direction="bullish", state="confirmed",
                              formed_at=seq[0].date, confirmed_at=i,
                              key_points={**deepcopy(formation.key_points),
                                          "first_trough_index": i0,
                                          "latest_anchor_index": i4,
                                          "pivot_scale": "flag"},
                              neckline=dict(upper), invalidation=lo2,
                              evidence=[{"code": "flag_geometry", "value": next(
                                          item["value"] for item in formation.evidence
                                          if item["code"] == "flag_geometry")},
                                        {"code": "flag_breakout", "value": {"date": date,
                                          "close": float(self.bars[i]["close"]),
                                          "frozen_boundary": float(_at(upper, i)),
                                          "required_close": float(required),
                                          "atr14_previous": float(prior_atr),
                                          "prior_high": hi0, "impulse_size": impulse,
                                          "pullback_low": lo2,
                                          "measured_target_locked": not unlocked,
                                          "flag_breakout_stage": ("prior_high_cleared" if unlocked
                                                                  else "channel_breakout"),
                                          "target": first_target}},
                                        {"code": "flag_lifecycle", "value": {
                                          "state": "confirmed", "known_at": formation.last_observed_date,
                                          "entry_eligible_at_confirmation": True,
                                          "entry_eligibility_at_confirmation_status": "known",
                                          "confirmation_selected_at": date,
                                          "target": first_target,
                                          "anchors": next(item["value"].get("anchors", [])
                                                           for item in formation.evidence
                                                           if item["code"] == "flag_geometry"),
                                          "events": [{"date": date, "kind": "confirmed",
                                                      "boundary": float(_at(upper, i))}]}},
                                        {"code": "joint_lifecycle", "value": deepcopy(next(
                                          item["value"] for item in formation.evidence
                                          if item.get("code") == "joint_lifecycle"))},
                                        {"code": "recognition_context", "value": deepcopy(
                                          next(item["value"] for item in formation.evidence
                                               if item["code"] == "recognition_context"))}],
                              data_version=formation.data_version,
                              confirmation_date=date, last_observed_date=date,
                              rule_version=ENGINE_VERSION, source_rule_version=SOURCE_RULE_VERSION)
            self._finalize_confirmed_bull_flag(pattern, date, formation.last_observed_date or date, out)
        return out

    def _finalize_confirmed_bull_flag(self, pattern, date, known_date, out):
        """Apply nested main-bottom suppression and register a confirmed bull_flag instance."""
        if getattr(self.recognition_config, "dynamic_flag_exit", False):
            breakout = next(item["value"] for item in pattern.evidence
                            if item.get("code") == "flag_breakout")
            if breakout.get("structure_exit_price") is not None:
                breakout["dynamic_structure_exit"] = {
                    "upper_rail": deepcopy(pattern.neckline),
                    "confirmation_index": int(pattern.confirmed_at),
                    "confirmation_atr14": self.atr_values[-1],
                    "confirmation_close": self.close_values[-1],
                    "tick_size": self.tick_size,
                }
        parent = self._main_parent_for_flag(pattern, date)
        flag_lifecycle = next(item["value"] for item in pattern.evidence
                              if item.get("code") == "flag_lifecycle")
        if parent is not None:
            pattern.parent_id = parent.pattern_id
            flag_lifecycle["entry_eligible_at_confirmation"] = False
            flag_lifecycle["selection_at_confirmation"] = {
                "date": date, "selected": False, "parent_pattern_id": parent.pattern_id,
                "rule": "active_main_structure_nested_suppression_v1"}
            pattern.evidence.append({"code": "execution_suppression", "value": {
                "suppressed": True, "reason": "nested_in_main_bottom",
                "parent_id": parent.pattern_id, "suppressed_at": date}})
        else:
            flag_lifecycle["selection_at_confirmation"] = {
                "date": date, "selected": True, "parent_pattern_id": None,
                "rule": "active_main_structure_nested_suppression_v1"}
        lifecycle = self._attach_session_lifecycle(
            pattern, discovered_at=known_date or date)
        self.flag_instances[pattern.pattern_id] = deepcopy(pattern)
        if parent is None and lifecycle.get("entry_eligible"):
            out.append(self._signal(pattern, date))

    def _main_parent_for_flag(self, flag, action_date):
        """Find an active main structure that suppresses this flag as of its confirmation."""
        pool = [candidate.get("pattern") for candidate in self.active.values()
                if candidate.get("pattern") is not None]
        if self.pure_neckline_tracker is not None:
            pool.extend(self.pure_neckline_tracker.confirmed_patterns)
        rank = {"2atr_5pct": 0, "3atr_8pct": 1, "5atr_12pct": 2, "pure_neckline": 2}
        pool = sorted((pattern for pattern in pool
                       if pattern.state in {"forming", "confirmed"}
                       and pattern.pattern_type in {"w_bottom", "inverse_head_shoulders",
                                                    "triangle_bottom", "pure_neckline_bottom"}),
                      key=lambda pattern: (rank.get(
                          str((pattern.key_points or {}).get("pivot_scale") or ""), -1),
                          pattern.pattern_id), reverse=True)
        for parent in pool:
            if flag.pattern_id in self._nested_ids([parent, flag], action_date):
                return parent
        return None

    def _attach_session_lifecycle(self, pattern, discovered_at=None):
        """Bind one observed Pattern object to its stable in-session instance history."""
        from caisen.pattern_engine.structure_boundary import JOINT_LIFECYCLE_SCHEMA_VERSION, attach_joint_lifecycle

        lifecycle = attach_joint_lifecycle(
            pattern, discovered_at=discovered_at,
            discovery_kind="session_observation" if discovered_at else "unknown_legacy_discovery_date")
        instance_id = lifecycle["instance_id"]
        previous = self.pattern_lifecycle_registry.get(instance_id)
        previous_selection = (previous or {}).get("selection_at_confirmation")
        current_selection = lifecycle.get("selection_at_confirmation")
        if previous_selection and current_selection != previous_selection:
            self._write_main_selection_evidence(pattern, previous_selection)
            lifecycle = attach_joint_lifecycle(
                pattern, discovered_at=discovered_at,
                discovery_kind="session_observation" if discovered_at else "unknown_legacy_discovery_date")
        if previous and previous.get("schema_version") == JOINT_LIFECYCLE_SCHEMA_VERSION:
            for key in ("paired_at", "paired_at_status", "instance_discovered_at",
                        "instance_discovery_kind", "line_known_at", "structure_known_at",
                        "boundary_selected_at"):
                lifecycle[key] = deepcopy(previous.get(key))
            combined = []
            seen = {}
            conflicts = deepcopy(previous.get("event_conflicts", []))
            prior_pairs = [event for event in previous.get("events", [])
                           if event.get("kind") == "paired"]
            new_events = lifecycle.get("events", [])
            if prior_pairs:
                prior_boundary_ids = {event.get("boundary_version_id") for event in prior_pairs}
                new_events = [event for event in new_events
                              if event.get("kind") != "paired"
                              or event.get("boundary_version_id") not in prior_boundary_ids]
            for event in previous.get("events", []):
                identity = (event.get("kind"), event.get("boundary_version_id"),
                            event.get("occurred_at", event.get("date")))
                seen[identity] = event
                combined.append(deepcopy(event))
            previous_terminal = previous.get("state_at") in {"expired", "invalidated", "target_reached"}
            for event in new_events:
                identity = (event.get("kind"), event.get("boundary_version_id"),
                            event.get("occurred_at", event.get("date")))
                old = seen.get(identity)
                if old is not None:
                    business_fields = ("close", "boundary", "required_close", "atr", "price",
                                       "reason", "line")
                    changed = {field: {"canonical": old.get(field), "observed": event.get(field)}
                               for field in business_fields if old.get(field) != event.get(field)}
                    if changed:
                        conflicts.append({"kind": "event_payload_conflict", "identity": identity,
                                          "recorded_at": previous.get("paired_at"),
                                          "fields": changed})
                    continue
                if previous_terminal and event.get("kind") in {
                        "confirmed", "invalidated", "target_reached"}:
                    conflicts.append({"kind": "terminal_instance_transition_blocked",
                                      "identity": identity, "observed_event": deepcopy(event),
                                      "recorded_at": previous.get("paired_at")})
                    continue
                combined.append(deepcopy(event))
                seen[identity] = event
            combined.sort(key=lambda event: (event.get("date", ""),
                                             event.get("sequence", 0), event.get("kind", "")))
            for sequence, event in enumerate(combined, start=1):
                event["sequence"] = sequence
                event["instance_id"] = instance_id
            lifecycle["events"] = combined
            if conflicts:
                lifecycle["event_conflicts"] = conflicts
                lifecycle["entry_eligible"] = False
                details = {item.get("code"): item.get("value") for item in pattern.evidence}
                structure = details.get("main_structure")
                if isinstance(structure, dict):
                    structure["signal_eligible"] = False
                    structure["eligibility_reason"] = "lifecycle_event_conflict"
                flag_lifecycle = details.get("flag_lifecycle")
                if isinstance(flag_lifecycle, dict):
                    flag_lifecycle["entry_eligible"] = False

            terminal_state = previous.get("state_at")
            if terminal_state in {"expired", "invalidated", "target_reached"}:
                pattern.state = terminal_state
                pattern.confirmation_date = previous.get("canonical_confirmation_date")
                pattern.confirmed_at = previous.get("canonical_confirmed_at")
                details = {item.get("code"): item.get("value") for item in pattern.evidence}
                structure = details.get("main_structure")
                if isinstance(structure, dict):
                    structure.update({"terminal_state": terminal_state, "signal_eligible": False,
                                      "eligibility_reason": "terminal_state"})
                flag_lifecycle = details.get("flag_lifecycle")
                if isinstance(flag_lifecycle, dict):
                    flag_lifecycle["state"] = terminal_state
                lifecycle["state_at"] = terminal_state
                lifecycle["canonical_confirmation_date"] = previous.get(
                    "canonical_confirmation_date")
                lifecycle["canonical_confirmed_at"] = previous.get("canonical_confirmed_at")
                lifecycle["entry_eligible"] = False
                if previous.get("entry_eligible_at_confirmation") is not None:
                    lifecycle["entry_eligible_at_confirmation"] = previous[
                        "entry_eligible_at_confirmation"]
                    lifecycle["entry_eligibility_at_confirmation_status"] = previous.get(
                        "entry_eligibility_at_confirmation_status")
            if previous_selection:
                lifecycle["selection_at_confirmation"] = deepcopy(previous_selection)
                lifecycle["selection_reason"] = previous.get("selection_reason")
                lifecycle["entry_eligible_at_confirmation"] = previous.get(
                    "entry_eligible_at_confirmation")
                lifecycle["entry_eligibility_at_confirmation_status"] = previous.get(
                    "entry_eligibility_at_confirmation_status")
            for item in pattern.evidence:
                if item.get("code") == "joint_lifecycle":
                    item["value"] = lifecycle
                    break
        self.pattern_lifecycle_registry[instance_id] = deepcopy(lifecycle)
        return lifecycle

    @staticmethod
    def _write_main_selection_evidence(pattern, selection):
        structure = None
        for item in pattern.evidence:
            if item.get("code") == "main_structure" and isinstance(item.get("value"), dict):
                structure = item["value"]
                structure["selection_at_confirmation"] = deepcopy(selection)
                structure["entry_eligible_at_confirmation"] = bool(selection.get("selected"))
                break
        if structure is None:
            return
        selected = bool(selection.get("selected"))
        value = {
            "selected": selected,
            "decided_at": selection.get("date"),
            "primary_pattern_id": selection.get("primary_pattern_id"),
            "primary_instance_id": selection.get("primary_instance_id"),
            "reason": selection.get("reason"),
        }
        for item in pattern.evidence:
            if item.get("code") == "main_selection":
                item["value"] = value
                break
        else:
            pattern.evidence.append({"code": "main_selection", "value": value})

    def _persist_main_selection(self, pattern, selection):
        lifecycle = self._attach_session_lifecycle(pattern)
        instance_id = lifecycle["instance_id"]
        previous = self.pattern_lifecycle_registry.get(instance_id) or {}
        canonical = previous.get("selection_at_confirmation") or selection
        aliases = [pattern]
        aliases.extend(candidate.get("pattern") for candidate in self.active.values())
        aliases.extend(self.retired_patterns.values())
        seen = set()
        for alias in aliases:
            if alias is None or id(alias) in seen:
                continue
            seen.add(id(alias))
            alias_lifecycle = next((item.get("value", {}) for item in alias.evidence
                                   if item.get("code") == "joint_lifecycle"), {})
            if alias_lifecycle.get("instance_id") != instance_id:
                continue
            self._write_main_selection_evidence(alias, canonical)
            self._attach_session_lifecycle(alias)
        return canonical

    def _terminate_flag_formation(self, pattern, state, date, reason, boundary):
        pattern.state = state
        pattern.last_observed_date = str(date)
        lifecycle = next(item["value"] for item in pattern.evidence
                         if item.get("code") == "flag_lifecycle")
        lifecycle["state"] = state
        lifecycle.setdefault("events", []).append({"date": str(date), "kind": state,
                                                     "boundary": boundary, "reason": reason})
        attached = self._attach_session_lifecycle(pattern)
        self.retired_patterns[attached["instance_id"]] = deepcopy(pattern)

    def _retire_replaced_flag_candidates(self, old_index, date):
        """Retire forming flags whose pivot anchor was replaced by a better pivot."""
        for key, sequence in list(self.flag_candidates.items()):
            if not any(p.index == old_index for p in sequence):
                continue
            self.flag_candidates.pop(key, None)
            for cache in (self._flag_floor_checked, self._flag_geometry_cache):
                for cache_key in list(cache):
                    if cache_key[0] == key:
                        cache.pop(cache_key, None)
            anchor_key = "-".join(f"{p.index + self.coordinate_offset}:{p.kind}" for p in sequence)
            flag_prefix = "bull_flag" if self.timeframe == "1d" else "bull_flag:1w"
            pattern_id = f"{self.code}:{flag_prefix}:{anchor_key}"
            formation = self.flag_formations.get(pattern_id)
            if formation is not None and formation.state == "forming":
                self._terminate_flag_formation(
                    formation, "invalidated", date, "flag_anchor_replaced", formation.invalidation)

    def _advance_flag_lifecycles(self, index):
        """Advance confirmed flag instances and invalidate them below consolidation support."""
        if index < 0 or index >= len(self.bars):
            return
        date = self.date_strings[index] if index < len(self.date_strings) else str(
            pd.Timestamp(self.bars[index]["date"]).date())
        row = self.bars[index]
        for pattern in self.flag_instances.values():
            coord_index = (
                index + self.coordinate_offset
                if (pattern.key_points or {}).get("pivot_scale") == "flag_v2"
                else index
            )
            if pattern.state != "confirmed" or coord_index <= int(pattern.confirmed_at):
                continue
            detail = {item.get("code"): item.get("value") for item in pattern.evidence}
            reentry = detail.get("flag_reentry")
            accounts = (self.pole_pattern_tracker.flag_pole_accounts
                        if self.pole_pattern_tracker is not None else None)
            if reentry and accounts is not None:
                account = accounts.get(reentry["pole_id"], {})
                if reentry["attempt_id"] in account.get("closed_attempts", ()):
                    continue
            breakout = detail.get("flag_breakout", {}) or {}
            geometry = detail.get("flag_geometry", {}) or {}
            boundary = pattern.invalidation
            if boundary is None:
                boundary = breakout.get("pullback_low", geometry.get("pullback_low"))
            if boundary is None:
                points = pattern.key_points or {}
                boundary = points.get("pullback_low", points.get("pivot_5"))
            if boundary is None:
                boundary = _at(pattern.neckline, coord_index)
            if boundary is not None:
                boundary = float(boundary)
            lifecycle = detail.get("flag_lifecycle", {}) or {}
            target = lifecycle.get("target")
            event = None
            unlocked_now = False
            structure_exit = breakout.get("structure_exit_price")
            buf = 0.0 if structure_exit is not None else invalidation_atr_buffer(self.atr_values, index)
            dynamic_exit = breakout.get("dynamic_structure_exit")
            if dynamic_exit:
                boundary = _at(dynamic_exit["upper_rail"], coord_index)
                buf = flag_structure_exit_buffer(self.atr_values[index - 1], dynamic_exit["tick_size"])
            target_live = not dynamic_exit or coord_index > int(pattern.confirmed_at) + 1
            if (structure_exit is not None and target_live and target is not None
                    and float(row["high"]) >= float(target)):
                pattern.state = "target_reached"
                event = {"date": date, "kind": "target_reached", "price": float(target),
                         "high": float(row["high"])}
            elif boundary is not None and float(row["close"]) < boundary - buf:
                pattern.state = "invalidated"
                event = {"date": date, "kind": "invalidated", "boundary": boundary,
                         "reason": ("close_below_dynamic_structure_exit" if dynamic_exit else
                                    "close_below_fixed_structure_exit" if structure_exit is not None
                                    else "close_below_consolidation_low"),
                         "threshold": boundary - buf, "atr_buffer": buf,
                         "close": float(row["close"])}
                if not dynamic_exit:
                    pattern.invalidation = boundary
            else:
                if target is None and not breakout.get("measured_target_locked"):
                    target = breakout.get("target")
                    lifecycle["target"] = target
                elif target is None and float(row["close"]) > float(
                        breakout.get("prior_high", float("inf"))):
                    impulse = float(breakout.get("impulse_size", 0.0))
                    pullback_low = breakout.get("pullback_low")
                    if pullback_low is None:
                        pullback_low = geometry.get("pullback_low")
                    if pullback_low is None:
                        pts = pattern.key_points or {}
                        pullback_low = pts.get("pullback_low", pts.get("pivot_5"))
                    base_price = float(pullback_low) if pullback_low is not None else float(boundary or 0.0)
                    target = base_price + impulse
                    lifecycle["target"] = target
                    breakout.update({"measured_target_locked": False,
                                     "flag_breakout_stage": "prior_high_cleared",
                                     "target": target,
                                     "target_unlocked_date": date})
                    pattern.targets = [float(target)]
                    unlocked_now = True
                    if structure_exit is not None:
                        lifecycle.setdefault("events", []).append({"kind": "target_unlocked", "date": date,
                                                                  "index": coord_index, "price": target})
                if structure_exit is not None and target is None:
                    breakout["pullback_low"] = min(float(breakout["pullback_low"]), float(row["low"]))
                if structure_exit is None and target is not None and float(row["high"]) >= float(target):
                    pattern.state = "target_reached"
                    event = {"date": date, "kind": "target_reached", "price": float(target),
                             "high": float(row["high"])}
            if event is None and not unlocked_now:
                continue
            if event is not None:
                lifecycle.setdefault("events", []).append(event)
                lifecycle["state"] = pattern.state
            pattern.last_observed_date = date
            for item in pattern.evidence:
                if item.get("code") == "flag_lifecycle":
                    item["value"] = lifecycle
                elif item.get("code") == "flag_breakout":
                    item["value"] = breakout
            attached = self._attach_session_lifecycle(pattern)
            if pattern.state in {"invalidated", "target_reached"}:
                self.retired_patterns[attached["instance_id"]] = deepcopy(pattern)

    def _record_flag_broker_events(self, broker_events):
        for pattern_id, event in broker_events:
            pattern = self.flag_instances[pattern_id]
            lifecycle = next(item["value"] for item in pattern.evidence if item["code"] == "flag_lifecycle")
            lifecycle["events"].append(event)
            lifecycle["position_state"] = "open" if event["kind"] == "broker_entry_filled" else "closed"
            pattern.last_observed_date = max(pattern.last_observed_date or "", event["date"])
        broker_events.clear()

    def _refresh_structures(self, changed_scales=None):
        """Refresh candidate sequences only when a confirmed large-scale pivot changes."""
        if not self.bars:
            return
        self._ensure_bar_views()
        pressure = self.pressure["pivots"]
        years = int(MAIN_RULES.get("timeframes", {}).get(self.timeframe, {}).get(
            "structure_window_calendar_years", 5 if self.timeframe == "1d" else 10))
        cutoff_str = _subtract_calendar_years_str(self.date_strings[-1], years)
        start_index = bisect_left(self.date_strings, cutoff_str)
        retained = {}
        for key, value in self.active.items():
            if min(p.index for p in value["sequence"]) >= start_index:
                retained[key] = value
            elif value.get("pattern") is not None:
                self._retire_main_pattern(value["pattern"], "structure_window_ended")
        self.active = retained
        low_arr = self._cached_float_array("_low_arr_cache", self.low_values)
        for scale, pivots in self.scale_pivots.items():
            if changed_scales is not None and scale not in changed_scales:
                continue
            recent = [p for p in pivots if p.index >= start_index]
            if not recent:
                continue
            allowed_families = {"triangle_bottom"} if self.pure_neckline_mode else None
            if self.scan_pattern_types is not None:
                allowed_families = self.scan_pattern_types if allowed_families is None else (
                    allowed_families & self.scan_pattern_types)
                if not allowed_families:
                    continue
            for family, seq in resolve_legacy_hook("caisen.pattern_engine.session", "_structure_candidates", _structure_candidates)(recent, self.timeframe, self.atr_values, self.tick_size,
                                                      low_values=low_arr,
                                                      shoulder_pivots=pressure,
                                                      fast_candidate_enumeration=self.boundary_first,
                                                      allowed_families=allowed_families):
                key = (family, scale, tuple((p.index, p.kind) for p in seq))
                if key not in self.active:
                    candidate = {"family": family, "scale": scale,
                                 "sequence": seq, "pattern": None,
                                 "needs_initial_eval": True}
                    self._candidate_maturity_date(candidate)
                    self.active[key] = candidate
            self.performance["candidate_refreshes"] += 1

    def _has_pressure_test_pair(self, candidate):
        if not self.pressure["pivots"]:
            return True
        sequence = candidate["sequence"]
        family = candidate["family"]
        low_points = sorted((p for p in sequence if p.kind == "low"), key=lambda p: p.index)
        test_rules = MAIN_RULES.get("neckline_tests", {})
        gap_key = ("minimum_separation_weekly_bars" if self.timeframe == "1w"
                   else "minimum_separation_daily_sessions")
        minimum_gap = int(test_rules.get(gap_key, 2 if self.timeframe == "1w" else 10))
        required_groups = _minimum_neckline_test_count()
        minimum_ticks = float(test_rules.get("minimum_tolerance_ticks", 2)) * self.tick_size
        tolerance_atr = float(test_rules.get("tolerance_atr", 0.5))
        pressure = self._pressure_pivots_in_observation_window()
        minimum_departure = float(test_rules.get("minimum_departure_atr", 1.0))

        def compatible_pair(left_points, right_points=None, fixed_line=None):
            same_group = right_points is None
            right_points = left_points if same_group else right_points
            for left_position, left in enumerate(left_points):
                candidates = right_points[left_position + 1:] if same_group else right_points
                for right in candidates:
                    if right.index - left.index < minimum_gap or float(left.price) <= 0:
                        continue
                    line = fixed_line or _qualify_neckline_slope(
                        _line((left.index, left.price), (right.index, right.price)),
                        left.index, right.index)
                    if line is None:
                        continue
                    between_low = self._minimum_low_pivot(left.index, right.index)
                    if between_low is None:
                        continue
                    departure = min(_at(line, left.index), _at(line, right.index)) - between_low
                    left_atr = (self.atr_values[left.confirmed_at]
                                if left.confirmed_at < len(self.atr_values) else np.nan)
                    right_atr = (self.atr_values[right.confirmed_at]
                                 if right.confirmed_at < len(self.atr_values) else np.nan)
                    reference_atr = max(float(left_atr) if np.isfinite(left_atr) else 0.0,
                                        float(right_atr) if np.isfinite(right_atr) else 0.0)
                    if (reference_atr > 0
                            and departure >= minimum_departure * reference_atr):
                        return True
            return False

        if family == "w_bottom":
            if len(low_points) < 2:
                return False
            first, last = low_points[0], low_points[-1]
            middle_highs = [p for points in self.scale_pivots.values() for p in points
                            if p.kind == "high" and first.index < p.index < last.index]
            middle_highs.extend(p for p in pressure if first.index < p.index < last.index)
            if not middle_highs:
                return False
            middle = max(middle_highs, key=lambda p: p.price)
            middle_tolerance = max(minimum_ticks, tolerance_atr * float(
                self.atr_values[middle.index])
                if middle.index < len(self.atr_values)
                and np.isfinite(self.atr_values[middle.index]) else 0.0)
            minimum_level = float(middle.price) - middle_tolerance
            maximum_level = float(middle.price) * (1.0 + float(test_rules.get(
                "w_bottom_rim_association_ceiling_relative", 0.2)))
            # The cached pressure slice already uses the same observation-anchored
            # 5y/10y geometry window as the batch selector.
            eligible = [p for p in pressure if float(p.price) <= maximum_level]
            eligible = [p for p in eligible if float(p.price) >= minimum_level]
            after = [p for p in eligible if p.index > first.index]
            prior = [p for p in eligible if p.index <= first.index]
            after_pair = (len(after) >= required_groups and compatible_pair(after))
            prior_and_after = (len(prior) + len(after) >= required_groups
                               and bool(prior) and bool(after)
                               and compatible_pair(prior, after))
            return after_pair or prior_and_after

        if family == "inverse_head_shoulders":
            if len(low_points) < 3:
                return False
            left, head, right = low_points[0], low_points[1], low_points[-1]
            ihs_rules = MAIN_RULES.get("inverse_head_shoulders_neckline", {})
            left_tests = [p for p in pressure if left.index < p.index < head.index]
            right_tests = [p for p in pressure if head.index < p.index < right.index]
            require_both = bool(ihs_rules.get("require_independent_test_on_each_reaction_leg", True))
            if require_both:
                return (len(left_tests) + len(right_tests) >= required_groups
                            and bool(left_tests and right_tests)
                            and compatible_pair(left_tests, right_tests))
            after = [p for p in pressure if p.index > left.index]
            return len(after) >= required_groups and compatible_pair(after)

        if family == "triangle_bottom":
            high_points = sorted((p for p in sequence if p.kind == "high"), key=lambda p: p.index)
            if len(low_points) < 2 or len(high_points) < 2:
                return False
            upper = _qualify_neckline_slope(
                _line((high_points[0].index, high_points[0].price),
                      (high_points[-1].index, high_points[-1].price)),
                high_points[0].index, high_points[-1].index)
            if upper is None:
                return False
            lower_index, upper_index = low_points[0].index, low_points[-1].index
            eligible = []
            for pivot in pressure:
                if not lower_index <= pivot.index <= upper_index:
                    continue
                known_atr = (self.atr_values[pivot.confirmed_at]
                             if pivot.confirmed_at < len(self.atr_values) else np.nan)
                tolerance = max(minimum_ticks, tolerance_atr * float(known_atr)
                                if np.isfinite(known_atr) else 0.0)
                if abs(float(pivot.price) - _at(upper, pivot.index)) <= max(tolerance, 2 * self.tick_size):
                    eligible.append(pivot)
            return (len(eligible) >= required_groups
                    and eligible[-1].index - eligible[0].index >= minimum_gap
                    and compatible_pair(eligible, fixed_line=upper))
        return len(pressure) >= required_groups

    def _pressure_pivot_can_change_candidate(self, candidate, pressure_pivot):
        """Ignore newly confirmed touches outside this shape's search interval."""
        self._ensure_bar_views()
        sequence = candidate["sequence"]
        min((p for p in sequence if p.kind == "low"), key=lambda p: p.index)
        index = int(pressure_pivot.index)
        family = candidate["family"]
        cached = candidate.get("pattern")
        low_points = sorted((p for p in sequence if p.kind == "low"), key=lambda p: p.index)
        test_rules = MAIN_RULES.get("neckline_tests", {})
        gap_key = ("minimum_separation_weekly_bars" if self.timeframe == "1w"
                   else "minimum_separation_daily_sessions")
        minimum_gap = int(test_rules.get(gap_key, 2 if self.timeframe == "1w" else 10))
        minimum_ticks = float(test_rules.get("minimum_tolerance_ticks", 2)) * self.tick_size
        tolerance_atr = float(test_rules.get("tolerance_atr", 0.5))
        has_independent_gap_partner = any(
            pivot.index != index and abs(pivot.index - index) >= minimum_gap
            for pivot in self.pressure["pivots"])
        if (cached is not None and cached.state == "forming"
                and family in {"w_bottom", "inverse_head_shoulders"}):
            w_interior = (family == "w_bottom" and len(low_points) >= 2
                          and low_points[0].index < index < low_points[-1].index)
            if not w_interior and not has_independent_gap_partner and cached.neckline:
                known_atr = (self.atr_values[pressure_pivot.confirmed_at]
                             if pressure_pivot.confirmed_at < len(self.atr_values) else np.nan)
                touch_tolerance = max(
                    float(test_rules.get("minimum_tolerance_ticks", 2)) * self.tick_size,
                    float(test_rules.get("tolerance_atr", 0.5)) * float(known_atr)
                    if np.isfinite(known_atr) else 0.0)
                if float(pressure_pivot.price) <= _at(cached.neckline, index) + touch_tolerance:
                    return False
        if family == "triangle_bottom":
            high_points = sorted((p for p in sequence if p.kind == "high"), key=lambda p: p.index)
            if (len(low_points) < 2 or len(high_points) < 2
                    or not low_points[0].index <= index <= low_points[-1].index):
                return False
            upper = _qualify_neckline_slope(
                _line((high_points[0].index, high_points[0].price),
                      (high_points[-1].index, high_points[-1].price)),
                high_points[0].index, high_points[-1].index)
            if upper is None:
                return False
            known_atr = (self.atr_values[pressure_pivot.confirmed_at]
                         if pressure_pivot.confirmed_at < len(self.atr_values) else np.nan)
            tolerance = max(minimum_ticks, tolerance_atr * float(known_atr)
                            if np.isfinite(known_atr) else 0.0)
            return abs(float(pressure_pivot.price) - _at(upper, index)) <= tolerance
        search_years = int(MAIN_RULES.get("timeframes", {}).get(self.timeframe, {}).get(
            "structure_window_calendar_years", 5 if self.timeframe == "1d" else 10))
        earliest_str = (_subtract_calendar_years_str(self.date_strings[-1], search_years)
                        if self.date_strings else "0001-01-01")
        search_start_index = bisect_left(self.date_strings, earliest_str)
        if family == "w_bottom":
            if pressure_pivot.date < earliest_str:
                return False
            low_points = sorted((p for p in sequence if p.kind == "low"), key=lambda p: p.index)
            middle_highs = [p for pivots in self.scale_pivots.values() for p in pivots
                            if p.kind == "high" and low_points[0].index < p.index < low_points[-1].index]
            middle_highs.extend(p for p in self.pressure["pivots"]
                                if low_points[0].index < p.index < low_points[-1].index)
            if not middle_highs:
                # The new interior touch may be the first known W rim.
                return True
            middle = max(middle_highs, key=lambda p: p.price)
            known_atr = (self.atr_values[middle.index]
                         if middle.index < len(self.atr_values) else np.nan)
            middle_tolerance = max(minimum_ticks,
                                   tolerance_atr * float(known_atr)
                                   if np.isfinite(known_atr) else 0.0)
            minimum_level = float(middle.price) - middle_tolerance
            maximum_level = float(middle.price) * (
                1.0 + float(test_rules.get(
                    "w_bottom_rim_association_ceiling_relative", 0.2)))
            price = float(pressure_pivot.price)
            if not minimum_level <= price <= maximum_level:
                return False
            if (cached is not None and cached.state == "forming" and cached.neckline
                    and has_independent_gap_partner):
                known_atr = (self.atr_values[pressure_pivot.confirmed_at]
                             if pressure_pivot.confirmed_at < len(self.atr_values) else np.nan)
                touch_tolerance = max(minimum_ticks,
                                      tolerance_atr * float(known_atr)
                                      if np.isfinite(known_atr) else 0.0)
                if abs(price - _at(cached.neckline, index)) <= touch_tolerance:
                    return True
            max_rise = float(MAIN_RULES.get("neckline_slope", {}).get(
                "maximum_cumulative_relative_rise", 0.05))
            for anchor in self.pressure["pivots"]:
                if anchor.index == index or abs(anchor.index - index) < minimum_gap:
                    continue
                if (anchor.date < earliest_str
                        or not minimum_level <= float(anchor.price) <= maximum_level):
                    continue
                left, right = ((anchor, pressure_pivot) if anchor.index < index
                               else (pressure_pivot, anchor))
                relative_rise = (float(right.price) - float(left.price)) / float(left.price)
                if relative_rise <= max_rise and max(anchor.index, index) > low_points[0].index:
                    return True
            return False
        if family == "inverse_head_shoulders":
            possible_anchors = [p for p in self.pressure["pivots"]
                                if p.index >= search_start_index and p.index != index]
            if (cached is not None and cached.state == "forming" and cached.neckline
                    and has_independent_gap_partner):
                known_atr = (self.atr_values[pressure_pivot.confirmed_at]
                             if pressure_pivot.confirmed_at < len(self.atr_values) else np.nan)
                touch_tolerance = max(minimum_ticks,
                                      tolerance_atr * float(known_atr)
                                      if np.isfinite(known_atr) else 0.0)
                if abs(float(pressure_pivot.price) - _at(cached.neckline, index)) <= touch_tolerance:
                    return True
            max_rise = float(MAIN_RULES.get("neckline_slope", {}).get(
                "maximum_cumulative_relative_rise", 0.05))
            for anchor in possible_anchors:
                if abs(anchor.index - index) < minimum_gap:
                    continue
                left, right = ((anchor, pressure_pivot) if anchor.index < index
                               else (pressure_pivot, anchor))
                relative_rise = (float(right.price) - float(left.price)) / float(left.price)
                if relative_rise <= max_rise:
                    return True
            if not possible_anchors:
                return cached is None or float(pressure_pivot.price) > (
                    _at(cached.neckline, index) + max(minimum_ticks,
                        tolerance_atr * float(self.atr_values[pressure_pivot.confirmed_at])
                        if pressure_pivot.confirmed_at < len(self.atr_values)
                        and np.isfinite(self.atr_values[pressure_pivot.confirmed_at]) else 0.0))
            # No prior pressure pivot can form an allowed line through this
            # new high. Slightly rising lines are flattened to horizontal, so
            # this point also cannot add a touch to an older qualified line.
            return False
        if family == "triangle_bottom":
            last_anchor_idx = max(p.index for p in candidate["sequence"])
            if not candidate.get("needs_initial_eval") and pressure_pivot.index > last_anchor_idx:
                return False
            return True
        return True

    def _evaluate(self, pressure_pivot=None):
        if not self.active:
            return []
        self._ensure_bar_views()
        # Some focused callers construct a stream from an already materialized
        # prefix. Keep the same date/index invariant as append_bar before the
        # candidate evaluator indexes the current date or builds cached frames.
        if len(self.date_strings) != len(self.bars):
            self.date_strings = [str(pd.Timestamp(bar["date"]).date())
                                 for bar in self.bars]
        if not self.date_strings:
            return []
        current_index = len(self.bars) - 1
        current_date = self.date_strings[current_index]
        instances_paired_before_evaluation = set(self.pattern_lifecycle_registry)
        scale_rank = {"2atr_5pct": 0, "3atr_8pct": 1, "5atr_12pct": 2}

        def geometry_key(candidate):
            return (candidate["family"], tuple(
                (p.index, p.kind, float(p.price), int(p.confirmed_at), p.confirmed_date)
                for p in candidate["sequence"]))

        dominant_candidate = {}
        for candidate_key, candidate in self.active.items():
            geometry = geometry_key(candidate)
            current = dominant_candidate.get(geometry)
            if (current is None or scale_rank.get(candidate["scale"], -1)
                    > scale_rank.get(self.active[current]["scale"], -1)):
                dominant_candidate[geometry] = candidate_key

        preeligible = []
        for key, candidate in self.active.items():
            geometry = geometry_key(candidate)
            if key != dominant_candidate.get(geometry):
                continue
            family = candidate["family"]
            if family in {"w_bottom", "inverse_head_shoulders", "triangle_bottom"}:
                if current_date < (self._candidate_maturity_date(candidate) or "9999-12-31"):
                    continue
            cached = candidate.get("pattern")
            if cached is not None and (cached.confirmation_date or cached.state in
                                       {"expired", "invalidated", "target_reached"}):
                continue
            if pressure_pivot is None and not candidate.get("needs_initial_eval"):
                continue
            if (pressure_pivot is not None
                    and not self._pressure_pivot_can_change_candidate(candidate, pressure_pivot)):
                continue
            if not self._has_pressure_test_pair(candidate):
                continue
            preeligible.append((key, candidate, geometry))
        if not preeligible:
            return []

        frame = self._prepare_neckline_frame(self._frame_for_current_prefix())
        frame.attrs["neckline_high_values"]
        frame.attrs["neckline_low_values"]
        frame.attrs["neckline_close_values"]
        atr_values = self._cached_float_array("_atr_arr_cache", self.atr_values)
        frame.attrs["neckline_atr_values"] = atr_values
        event_candidates = []
        all_neckline_pivots = []
        by_identity = {}
        for pivots in self.scale_pivots.values():
            for pivot in pivots:
                key = (pivot.index, pivot.kind)
                if key not in by_identity or float(pivot.scale.split("ATR")[0]) > float(by_identity[key].scale.split("ATR")[0]):
                    by_identity[key] = pivot
        all_neckline_pivots.extend(by_identity.values())
        cutoff_str = _subtract_calendar_years_str(
            self.date_strings[-1], 10 if self.timeframe == "1w" else 6)
        cutoff_index = bisect_left(self.date_strings, cutoff_str)
        for pivot in self.pressure["pivots"]:
            if pivot.index < cutoff_index:
                continue
            main = by_identity.get((pivot.index, pivot.kind))
            if main is None:
                all_neckline_pivots.append(pivot)
            else:
                all_neckline_pivots.append(Pivot(pivot.index, pivot.date, pivot.price, pivot.kind,
                                                 pivot.confirmed_at, pivot.confirmed_date,
                                                 main.scale + "|" + _neckline_candidate_scale()))
        all_neckline_pivots.sort(key=lambda p: (p.index, p.scale))
        evaluated_geometries = set()
        for key, candidate, geometry in preeligible:
            family, seq, scale = candidate["family"], candidate["sequence"], candidate["scale"]
            evaluated_geometries.add(geometry)
            self.performance["candidate_evaluations"] += 1
            patterns = []
            retried_boundary = False
            while True:
                batch = resolve_legacy_hook("caisen.pattern_engine.session", "_make_main_pattern", _make_main_pattern)(
                    frame, self.code, self.kind, self.timeframe, family, seq,
                    all_neckline_pivots, atr_values, self.tick_size, scale, "5y",
                    background_bars=frame, collect_diagnostics=False,
                    consumed_boundary_phases=self.consumed_neckline_phases.get(
                        self._candidate_geometry_key(candidate), ()))
                batch = batch if isinstance(batch, list) else [batch]
                rerank = False
                for proposed in batch:
                    rerank = self._audit_proposed_boundary(candidate, proposed) or rerank
                patterns.extend(batch)
                # Exclude each newly consumed line and try another qualified boundary.
                if not rerank or any(p and p.state in {"forming", "confirmed"} for p in batch):
                    break
                retried_boundary = True
            for pattern in patterns:
                if pattern is None:
                    continue
                if not any(item.get("code") == "recognition_context" for item in pattern.evidence):
                    pattern.evidence.append({"code": "recognition_context",
                                             "value": deepcopy(self.recognition_context)})
                details = {item.get("code"): item.get("value") for item in pattern.evidence}
                structure = details.get("main_structure")
                if isinstance(structure, dict):
                    structure.setdefault("instance_discovered_at", current_date)
                lifecycle = self._attach_session_lifecycle(pattern, discovered_at=current_date)
                if pattern.state == "forming" and lifecycle.get("paired_at") == current_date:
                    reason = self._triangle_window_reason(
                        pattern, details, current_index, float(self.bars[current_index]["close"]))
                    if reason:
                        self._remember_consumed_boundary(candidate, self._pattern_boundary_phase(pattern, current_index, reason))
                        self._retire_main_pattern(pattern, reason)
                if (pattern.confirmation_date == current_date
                        and lifecycle.get("paired_at") == current_date
                        and lifecycle.get("instance_id") not in instances_paired_before_evaluation):
                    pairing_index = pattern.confirmed_at
                    breakout = details.get("neckline_breakout")
                    if isinstance(breakout, dict):
                        breakout["consumed_on_pairing_day"] = True
                    structure = details.get("main_structure")
                    if isinstance(structure, dict):
                        structure.update({"terminal_state": "expired", "structure_end_date": current_date,
                                          "signal_eligible": False,
                                          "entry_eligible_at_confirmation": False,
                                          "eligibility_reason": "breakout_on_instance_pairing_date"})
                    pattern.state = "expired"
                    pattern.confirmation_date = None
                    pattern.confirmed_at = None
                    pattern.last_observed_date = current_date
                    pattern.evidence.append({"code": "pairing_day_cross_consumed", "value": {
                        "date": current_date, "occurred_at": current_date, "recorded_at": current_date,
                        "close": breakout.get("close") if isinstance(breakout, dict) else None,
                        "required_close": (breakout.get("required_close")
                                           if isinstance(breakout, dict) else None),
                        "reason": "breakout_on_instance_pairing_date"}})
                    prior_canonical = self.pattern_lifecycle_registry.get(lifecycle["instance_id"])
                    if prior_canonical is not None:
                        prior_canonical["events"] = [event for event in prior_canonical.get("events", [])
                                                      if event.get("kind") != "confirmed"]
                        prior_canonical["state_at"] = "forming"
                        prior_canonical["canonical_confirmation_date"] = None
                        prior_canonical["canonical_confirmed_at"] = None
                        prior_canonical["entry_eligible_at_confirmation"] = None
                        prior_canonical["entry_eligibility_at_confirmation_status"] = "not_confirmed"
                    pattern.evidence = [item for item in pattern.evidence
                                        if item.get("code") != "joint_lifecycle"]
                    lifecycle = self._attach_session_lifecycle(pattern)
                    self._remember_consumed_boundary(candidate, self._pattern_boundary_phase(
                        pattern, pairing_index, "pairing_day_cross_consumed"))
                    self.retired_patterns[lifecycle["instance_id"]] = deepcopy(pattern)
            replacement = next((p for p in batch if p is not None
                                and p.state not in {"invalidated", "target_reached", "expired"}),
                               next((p for p in batch if p is not None), None))
            if retried_boundary and replacement is not None and replacement.state in {
                    "invalidated", "target_reached", "expired"}:
                self._retire_main_pattern(replacement)
                replacement = None
            candidate["pattern"] = self._keep_frozen_boundary(candidate.get("pattern"), replacement)
            for pattern in patterns:
                if pattern is None:
                    continue
                detail = {item["code"]: item["value"] for item in pattern.evidence}
                selection = detail.get("neckline_selection", {})
                for early in selection.get("early_breakouts", []):
                    phase = {"line": early.get("line", pattern.neckline),
                             "tests": early.get("tests", detail.get("neckline_tests", [])),
                             "consumed_index": int(early["index"]),
                             "candidate_id": early.get("candidate_id"),
                             "reason": "breakout_before_minimum_structure_duration"}
                    self._remember_consumed_boundary(candidate, phase)
                if selection.get("early_breakouts"):
                    lifecycle = self._attach_session_lifecycle(pattern)
                    if lifecycle.get("state_at") == "expired":
                        self.retired_patterns[lifecycle["instance_id"]] = deepcopy(pattern)
                if pattern.confirmation_date and pattern.confirmed_at is not None:
                    self._remember_consumed_boundary(
                        candidate, self._pattern_boundary_phase(
                            pattern, pattern.confirmed_at, "buffered_breakout"))
            candidate["needs_initial_eval"] = False
            self._report_progress()
            for pattern in patterns:
                if pattern and pattern.confirmation_date == current_date:
                    detail = {item["code"]: item["value"] for item in pattern.evidence}
                    main = detail.get("main_structure", {})
                    if main.get("signal_eligible"):
                        event_candidates.append(pattern)
        if evaluated_geometries:
            for key, candidate in self.active.items():
                geometry = geometry_key(candidate)
                if geometry in evaluated_geometries and key != dominant_candidate.get(geometry):
                    cached = candidate.get("pattern")
                    if cached is not None and not cached.confirmation_date:
                        candidate["pattern"] = None
        if not event_candidates:
            return []
        pool = [item.get("pattern") for item in self.active.values() if item.get("pattern") is not None]
        eligible = self._independent_candidates(pool, event_candidates, current_date)
        if not eligible:
            return []
        eligible = [p for p in eligible if p.pattern_id not in self.emitted_ids]
        if not eligible:
            return []
        selected = max(eligible, key=self._main_rank)
        eligible.sort(key=lambda p: p.pattern_id != selected.pattern_id)
        selected_lifecycle = self._attach_session_lifecycle(selected)
        primary_instance_id = selected_lifecycle["instance_id"]
        for pattern in eligible:
            selected_instance = self._attach_session_lifecycle(pattern)["instance_id"] == primary_instance_id
            self._persist_main_selection(pattern, {
                "date": current_date, "selected": selected_instance,
                "primary_pattern_id": selected.pattern_id,
                "primary_instance_id": primary_instance_id,
                "reason": "latest_confirmation_then_pattern_family_then_coarsest_ihs_scale_then_structure_duration_then_pressure_evidence"})
        self._persist_main_selection(selected, {
            "date": current_date, "selected": True,
            "primary_pattern_id": selected.pattern_id,
            "primary_instance_id": primary_instance_id,
            "reason": "latest_confirmation_then_pattern_family_then_coarsest_ihs_scale_then_structure_duration_then_pressure_evidence"})
        snapshots = [self._selected_snapshot(pattern, current_date,
                                             selected=(self._attach_session_lifecycle(pattern)["instance_id"]
                                                       == primary_instance_id),
                                             primary_id=selected.pattern_id,
                                             primary_instance_id=primary_instance_id)
                     for pattern in eligible]
        self.emitted_ids.update(pattern.pattern_id for pattern in eligible)
        return [self._signal_many(snapshots, current_date)]

    def _check_cached_breakout(self):
        """Check a frozen, already-qualified boundary on bars without new pivots."""
        if len(self.bars) < 2:
            return []
        self._ensure_bar_views()
        i = len(self.bars) - 1
        if len(self.close_values) != len(self.bars):
            self.close_values = [float(bar["close"]) for bar in self.bars]
        current_date = self.date_strings[i] if len(self.date_strings) == len(self.bars) else str(pd.Timestamp(self.bars[i]["date"]).date())
        candidates = []
        rules = MAIN_RULES.get("breakout", {})
        buffer_multiple = float(rules.get("close_buffer_previous_atr_multiple", 1.0))
        minimum_ticks = float(rules.get("minimum_buffer_ticks", 2)) * self.tick_size
        for candidate in self.active.values():
            pattern = candidate.get("pattern")
            if (pattern is None or pattern.confirmation_date
                    or pattern.state in {"expired", "invalidated", "target_reached"}):
                continue
            detail = {item["code"]: item["value"] for item in pattern.evidence}
            structure = detail.get("main_structure", {})
            selection = detail.get("neckline_selection", {})
            if (structure.get("role") == "internal" or structure.get("eligibility_reason")
                    not in {"price_breakout_confirmed", "awaiting_fresh_neckline_breakout"}):
                continue
            frozen_date = selection.get("line_frozen_at")
            structure_known = selection.get("structure_known_at")
            if (not frozen_date or not structure_known or current_date <= frozen_date
                    or current_date <= structure_known):
                continue
            line = pattern.neckline or structure.get("neckline")
            if not line:
                continue
            phase = {"line": dict(line), "tests": detail.get("neckline_tests", [])}
            if self._boundary_is_consumed(candidate, phase):
                continue
            pressure_date = selection.get("effective_start_date", pattern.formed_at)
            pressure_start = self._index_for_date(pressure_date)
            frozen_index = self._index_for_date(frozen_date)
            structure_known_index = self._index_for_date(structure_known)
            if pressure_start is None or frozen_index is None or structure_known_index is None:
                continue
            decline = _neckline_decline_check(pattern.pattern_type, line, pressure_start, i)
            if not decline["passed"]:
                continue
            formation_start = pressure_start
            formation_end = max(frozen_index, structure_known_index)
            guard_key = (pattern.pattern_id, line["slope"], line["intercept"],
                         formation_start, formation_end)
            if candidate.get("formation_guard_key") != guard_key:
                high_arr = (np.asarray(self.high_values, dtype=float)
                            if len(self.high_values) == len(self.bars)
                            else np.asarray([b["high"] for b in self.bars], dtype=float))
                candidate["formation_guard"] = resolve_legacy_hook("caisen.pattern_engine.session", "_neckline_formation_coverage", _neckline_formation_coverage)(
                    high_arr, np.asarray(self.atr_values),
                    line, formation_start, formation_end, self.tick_size,
                    cache=self.neckline_coverage_cache)
                candidate["formation_guard_key"] = guard_key
            if not candidate["formation_guard"]["passed"]:
                continue
            if float(self.bars[i]["close"]) < float(structure.get("support_lower", -np.inf)):
                continue
            previous_atr = self.atr_values[i - 1]
            if not np.isfinite(previous_atr) or previous_atr <= 0:
                continue
            previous_level = _at(line, i - 1)
            previous_required = previous_level + max(minimum_ticks, buffer_multiple * self.atr_values[i - 2]
                                                     if i > 1 else minimum_ticks)
            if float(self.bars[i - 1]["close"]) > previous_required:
                continue
            required = _at(line, i) + max(minimum_ticks, buffer_multiple * previous_atr)
            if float(self.bars[i]["close"]) > required:
                from caisen.pattern_engine.structure_boundary import FrozenBoundary, first_buffered_crossing
                boundary = FrozenBoundary("audit", float(line["slope"]), float(line["intercept"]))
                ready = max(frozen_index, structure_known_index)
                first = first_buffered_crossing(
                    self.close_values, self.atr_values, boundary, ready + 1, i, self.tick_size,
                    self.boundary_crossing_cache, buffer_multiple=buffer_multiple,
                    minimum_ticks=float(rules.get("minimum_buffer_ticks", 2)))
                if first != i:
                    continue
                targets = next((item["value"] for item in pattern.evidence if item["code"] == "targets"), {})
                apex = targets.get("triangle_apex_index") if isinstance(targets, dict) else None
                if pattern.pattern_type == "triangle_bottom" and apex is not None:
                    trough_index = int(pattern.key_points["first_trough_index"])
                    position = (i - trough_index) / max(float(apex) - trough_index, 1.0)
                    if not 0.5 <= position <= 0.75:
                        continue
                if current_date < (self._candidate_maturity_date(candidate) or "9999-12-31"):
                    self._record_premature_boundary(candidate, pattern, i, _at(line, i),
                                                    required - _at(line, i), previous_atr)
                    self._retire_main_pattern(pattern)
                    candidate.update(pattern=None, needs_initial_eval=True)
                    continue
                snapshot = deepcopy(pattern)
                snapshot.state = "confirmed"
                snapshot.confirmation_date = current_date
                snapshot.confirmed_at = i
                snapshot.last_observed_date = current_date
                for item in snapshot.evidence:
                    if item["code"] == "neckline_selection":
                        item["value"].update({"formation_coverage": dict(candidate["formation_guard"]),
                                               "decline_check": decline})
                for item in snapshot.evidence:
                    if item["code"] == "main_structure":
                        item["value"].update({"signal_eligible": True,
                                              "eligibility_reason": "price_breakout_confirmed",
                                              "observed_date": current_date})
                    elif item["code"] == "neckline_breakout":
                        item["value"] = {"date": current_date, "index": i,
                                         "close": float(self.bars[i]["close"]),
                                         "frozen_neckline": float(_at(line, i)),
                                         "required_close": float(required),
                                         "atr14_previous": float(previous_atr),
                                         "tolerance": float(required - _at(line, i))}
                self._remember_consumed_boundary(
                    candidate, self._pattern_boundary_phase(snapshot, i, "buffered_breakout"))
                candidate["pattern"] = deepcopy(snapshot)
                candidates.append(snapshot)
        if not candidates:
            return []
        pool = [item.get("pattern") for item in self.active.values() if item.get("pattern") is not None]
        eligible = self._independent_candidates(pool, candidates, current_date)
        if not eligible:
            return []
        eligible = [p for p in eligible if p.pattern_id not in self.emitted_ids]
        if not eligible:
            return []
        selected = max(eligible, key=self._main_rank)
        eligible.sort(key=lambda p: p.pattern_id != selected.pattern_id)
        selected_lifecycle = self._attach_session_lifecycle(selected)
        primary_instance_id = selected_lifecycle["instance_id"]
        for pattern in eligible:
            selected_instance = self._attach_session_lifecycle(pattern)["instance_id"] == primary_instance_id
            self._persist_main_selection(pattern, {
                "date": current_date, "selected": selected_instance,
                "primary_pattern_id": selected.pattern_id,
                "primary_instance_id": primary_instance_id,
                "reason": "latest_confirmation_then_pattern_family_then_coarsest_ihs_scale_then_structure_duration_then_pressure_evidence"})
        self._persist_main_selection(selected, {
            "date": current_date, "selected": True,
            "primary_pattern_id": selected.pattern_id,
            "primary_instance_id": primary_instance_id,
            "reason": "latest_confirmation_then_pattern_family_then_coarsest_ihs_scale_then_structure_duration_then_pressure_evidence"})
        snapshots = [self._selected_snapshot(pattern, current_date,
                                             selected=(self._attach_session_lifecycle(pattern)["instance_id"]
                                                       == primary_instance_id),
                                             primary_id=selected.pattern_id,
                                             primary_instance_id=primary_instance_id)
                     for pattern in eligible]
        self.emitted_ids.update(pattern.pattern_id for pattern in eligible)
        return [self._signal_many(snapshots, current_date)]

    def _selected_snapshot(self, pattern, decided_at, selected=True, primary_id=None,
                           primary_instance_id=None):
        snapshot = deepcopy(pattern)
        lifecycle = next((item.get("value", {}) for item in snapshot.evidence
                          if item.get("code") == "joint_lifecycle"), {})
        self._write_main_selection_evidence(snapshot, {
            "date": decided_at, "selected": bool(selected),
            "primary_pattern_id": primary_id or pattern.pattern_id,
            "primary_instance_id": primary_instance_id or lifecycle.get("instance_id"),
            "reason": "latest_confirmation_then_pattern_family_then_coarsest_ihs_scale_then_structure_duration_then_pressure_evidence"})
        return snapshot

    def _remember(self, signals):
        self.emitted_events.extend(deepcopy(signals))
        return signals

    def _signal(self, pattern, signal_date):
        return self._signal_many([pattern], signal_date)

    def _signal_many(self, patterns, signal_date):
        for pattern in patterns:
            self._attach_session_lifecycle(pattern)
        labels = [PATTERN_LABELS.get(p.pattern_type, p.pattern_type) for p in patterns]
        tags = []
        for pattern in patterns:
            detail = {item["code"]: item["value"] for item in pattern.evidence}
            tag = {"pattern_id": pattern.pattern_id, "pattern_type": pattern.pattern_type}
            for key in ("neckline_selection", "main_structure", "execution_suppression"):
                if key in detail:
                    tag[key] = deepcopy(detail[key])
            if pattern.flags:
                tag["flags"] = list(pattern.flags)
            tags.append(tag)
        primary = patterns[0] if patterns else None
        primary_lifecycle = ({item.get("code"): item.get("value", {}) for item in primary.evidence}
                             .get("joint_lifecycle", {}) if primary else {})
        return {"code": self.code, "kind": self.kind, "signal_date": signal_date,
                "primary_pattern_id": primary.pattern_id if primary else None,
                "primary_instance_id": primary_lifecycle.get("instance_id"),
                "entry_date": None, "pattern_ids": [p.pattern_id for p in patterns],
                "pattern_types": [p.pattern_type for p in patterns],
                "pattern_labels": labels, "pattern_tags": tags,
                "labels": labels, "tags": tags, "pattern": patterns[0].to_dict(),
                "patterns": [p.to_dict() for p in patterns],
                "engine_version": ENGINE_VERSION, "source_rule_version": SOURCE_RULE_VERSION}

    @staticmethod
    def _main_rank(pattern):
        family_order = {
            "w_bottom": 3,
            "pure_neckline_bottom": 3,
            "inverse_head_shoulders": 2,
            "triangle_bottom": 1,
            "support_spring": 0,
            "bull_flag": -1,
            "triangle_top": -1,
        }
        detail = {item["code"]: item["value"] for item in pattern.evidence}
        tests = detail.get("neckline_tests", [])
        span = max((int(item.get("test_span_bars", 0)) for item in tests), default=0)
        rank = {
            "2atr_5pct": 0,
            "3atr_8pct": 1,
            "5atr_12pct": 2,
            "pure_neckline": 2,
            "support_spring_2ATR": 0,
        }
        scale = rank.get(pattern.key_points.get("pivot_scale"), -1)
        right_date = pattern.key_points.get("pivot_3_date", "") if pattern.pattern_type == "inverse_head_shoulders" else ""
        left_date = pattern.key_points.get("pivot_1_date", "") if pattern.pattern_type == "inverse_head_shoulders" else ""
        duration = (pd.Timestamp(pattern.last_observed_date) - pd.Timestamp(pattern.formed_at)).days
        return (pattern.confirmation_date or "", family_order.get(pattern.pattern_type, -1),
                scale if pattern.pattern_type == "inverse_head_shoulders" else -1,
                right_date, left_date, duration if pattern.pattern_type == "inverse_head_shoulders" else 0,
                len(tests), span, pattern.formed_at, scale, pattern.pattern_id)

    @staticmethod
    def _structure_anchor_signature(pattern):
        points = pattern.key_points or {}
        signature = []
        for number in range(1, 10):
            date = points.get(f"pivot_{number}_date")
            kind = points.get(f"pivot_{number}_kind")
            if date and kind:
                signature.append((str(date), str(kind)))
        return (pattern.pattern_type, tuple(signature)) if signature else None

    @staticmethod
    def _price_contains_structure(parent, child, parent_structure, child_structure):
        """Require a proposed parent bottom to contain the child's price envelope."""
        parent_floor = parent_structure.get("support_lower")
        child_floor = child_structure.get("support_lower")
        parent_line, child_line = parent.neckline, child.neckline
        _parent_points, child_points = parent.key_points or {}, child.key_points or {}
        child_start = child_points.get("first_trough_index", child_points.get("pivot_1_index"))
        child_end = child_points.get("latest_anchor_index", child_points.get("pivot_2_index"))
        if (parent_floor is None or child_floor is None or parent_line is None or child_line is None
                or child_start is None or child_end is None):
            return False
        if float(parent_floor) > float(child_floor):
            return False
        parent_slope = float(parent_line.get("slope", 0.0))
        parent_intercept = float(parent_line.get("intercept", 0.0))
        child_slope = float(child_line.get("slope", 0.0))
        child_intercept = float(child_line.get("intercept", 0.0))
        for index in (int(child_start), int(child_end)):
            if parent_slope * index + parent_intercept < child_slope * index + child_intercept:
                return False
        return True

    @staticmethod
    def _nested_ids(patterns, action_date):
        rank = {"2atr_5pct": 0, "3atr_8pct": 1, "5atr_12pct": 2, "pure_neckline": 2}
        main_families = {"w_bottom", "inverse_head_shoulders", "triangle_bottom", "pure_neckline_bottom"}
        as_of = pd.Timestamp(action_date)
        nested = set()
        # Terminal parents must release their nested-structure suppression.
        active = [p for p in patterns if p.state in {"forming", "confirmed"}]
        for child in active:
            if child.pattern_type in {"support_spring", "triangle_top"}:
                continue
            child_points = child.key_points
            child_dates: list[Any] = [pd.Timestamp(value) for key, value in child_points.items()
                                      if key.startswith("pivot_") and key.endswith("_date") and value]
            if not child_dates:
                continue
            child_detail = {item["code"]: item["value"] for item in child.evidence}
            child_structure = child_detail.get("main_structure", {})
            if child.pattern_type == "bull_flag":
                flag_geometry = child_detail.get("flag_geometry", {}) or {}
                anchors = flag_geometry.get("anchors", []) or []
                child_structure = {**child_structure,
                                   "first_trough_date": (anchors[0].get("date") if anchors else
                                                          child_points.get("pivot_1_date")),
                                   "structure_end_date": (anchors[-1].get("date") if anchors else
                                                           child_points.get("pivot_5_date")),
                                   "support_lower": child.invalidation}
            child_start: Any = pd.Timestamp(child_structure.get("first_trough_date") or min(child_dates))
            child_end: Any = pd.Timestamp(child_structure.get("structure_end_date") or max(child_dates))
            child_end = min(child_end, as_of)
            for parent in active:
                if (parent.pattern_type not in main_families
                        or parent.pattern_id == child.pattern_id):
                    continue
                if (parent.pattern_type in main_families
                        and child.pattern_type in main_families):
                    parent_signature = DailyRecognitionSession._structure_anchor_signature(parent)
                    child_signature = DailyRecognitionSession._structure_anchor_signature(child)
                    # The same confirmed pivots at another ATR scale are one
                    # structure with multiple measurements, not a parent and
                    # an internal child competing for a buy event.
                    suppression_rules = MAIN_RULES.get("main_structure_suppression", {})
                    if (suppression_rules.get("merge_identical_anchors_across_scales", True)
                            and parent_signature is not None
                            and parent_signature == child_signature):
                        continue
                points = parent.key_points
                if parent.pattern_type == "inverse_head_shoulders":
                    same_head_right = (
                        points.get("pivot_2_date") == child_points.get("pivot_2_date")
                        and points.get("pivot_3_date") == child_points.get("pivot_3_date"))
                    if same_head_right:
                        continue
                parent_detail = {item["code"]: item["value"] for item in parent.evidence}
                parent_structure = parent_detail.get("main_structure", {})
                parent_pivot_dates: list[Any] = [pd.Timestamp(value) for key, value in points.items()
                                                 if key.startswith("pivot_") and key.endswith("_date") and value]
                parent_start: Any = pd.Timestamp(parent_structure.get("first_trough_date") or
                    (min(parent_pivot_dates) if parent_pivot_dates else parent.formed_at))
                parent_end: Any = pd.Timestamp(parent_structure.get("structure_end_date") or
                    (max(parent_pivot_dates) if parent_pivot_dates
                     else parent.last_observed_date or parent_start))
                parent_end = min(parent_end, as_of)
                strictly_inside = parent_start <= child_start and child_end <= parent_end and (
                    parent_start < child_start or child_end < parent_end)
                selection = parent_detail.get("neckline_selection", {})
                known_at: Any = pd.Timestamp(selection.get("structure_known_at", parent_start))
                if (strictly_inside
                        and rank.get(parent_structure.get("pivot_scale", points.get("pivot_scale")), -1)
                        >= rank.get(child_points.get("pivot_scale"), -1)
                        and known_at <= as_of
                        and (child.pattern_type not in main_families
                             or not MAIN_RULES.get("main_structure_suppression", {}).get(
                                 "require_parent_price_envelope_containment", True)
                             or DailyRecognitionSession._price_contains_structure(
                                 parent, child, parent_structure, child_structure))):
                    nested.add(child.pattern_id)
                    break
        return nested

    def _independent_candidates(self, pool, candidates, action_date):
        nested = self._nested_ids(pool + candidates, action_date)
        unique = {p.pattern_id: p for p in candidates if p.pattern_id not in nested
                  and p.pattern_id not in self.emitted_ids}
        by_type = {}
        for pattern in unique.values():
            current = by_type.get(pattern.pattern_type)
            if current is None or self._main_rank(pattern) > self._main_rank(current):
                by_type[pattern.pattern_type] = pattern
        return sorted(by_type.values(), key=self._main_rank, reverse=True)

    def _merge_pure_neckline_signals(self, pure_patterns, signals, current_date):
        fresh = [p for p in pure_patterns if p.pattern_id not in self.emitted_ids]
        if not fresh:
            return signals
        existing_patterns = []
        for item in signals:
            for raw in item.get("patterns", [item["pattern"]]):
                existing_patterns.append(Pattern(**raw) if isinstance(raw, dict) else raw)
        combined = existing_patterns + fresh
        pool = [c.get("pattern") for c in self.active.values() if c.get("pattern") is not None]
        if self.pure_neckline_tracker is not None:
            pool.extend(self.pure_neckline_tracker.confirmed_patterns)
        nested = self._nested_ids(pool + combined, current_date)
        surviving = [p for p in combined if p.pattern_id not in nested] or combined
        by_type = {}
        for pattern in surviving:
            current = by_type.get(pattern.pattern_type)
            if current is None or self._main_rank(pattern) > self._main_rank(current):
                by_type[pattern.pattern_type] = pattern
        ranked = sorted(by_type.values(), key=self._main_rank, reverse=True)
        selected = ranked[0]
        sel_lifecycle = self._attach_session_lifecycle(selected, discovered_at=current_date)
        primary_id = selected.pattern_id
        primary_instance_id = sel_lifecycle["instance_id"]
        for pattern in ranked:
            inst_id = self._attach_session_lifecycle(pattern, discovered_at=current_date)["instance_id"]
            self._persist_main_selection(pattern, {
                "date": current_date,
                "selected": inst_id == primary_instance_id,
                "primary_pattern_id": primary_id,
                "primary_instance_id": primary_instance_id,
                "reason": "pure_neckline_mode_main_rank_v1",
            })
        snapshots = [
            self._selected_snapshot(
                pattern, current_date,
                selected=(self._attach_session_lifecycle(pattern)["instance_id"] == primary_instance_id),
                primary_id=primary_id, primary_instance_id=primary_instance_id,
            )
            for pattern in ranked
        ]
        self.emitted_ids.update(pattern.pattern_id for pattern in ranked)
        return [self._signal_many(snapshots, current_date)]

    def append_bar(self, bar: dict) -> List[dict]:
        from caisen.research_config import recognition_experiment
        with recognition_experiment(self.recognition_config):
            return self._append_bar(bar)

    def _append_bar(self, bar: dict) -> List[dict]:
        row = dict(bar)
        ts_date: Any = pd.Timestamp(row["date"])
        row["date"] = ts_date
        for name in ("open", "high", "low", "close"):
            row[name] = float(row[name])
        if self.bars and row["date"] <= self.bars[-1]["date"]:
            raise ValueError("daily bars must be appended in strictly increasing date order")
        self.bars.append(row)
        self.bar_dates.append(ts_date)  # type: ignore[arg-type]
        self.open_values.append(float(row["open"]))
        self.high_values.append(float(row["high"]))
        self.low_values.append(float(row["low"]))
        self.close_values.append(float(row["close"]))
        self.volume_values.append(float(row.get("volume", np.nan)))
        self._prefix_frame_cache = None
        self._prefix_frame_cache_length = -1
        date_text = str(row["date"].date())
        previous_date_count = len(self.date_strings)
        self.date_strings.append(date_text)
        if self._date_index_cache_length == previous_date_count:
            self._date_index_cache[date_text] = previous_date_count
            self._date_index_cache_length = previous_date_count + 1
        self.performance["bars_appended"] += 1
        i = len(self.bars) - 1
        if self.pure_neckline_tracker is not None:
            self.pure_neckline_tracker.on_bar(i, row["high"], row["low"])
        if self.support_spring_tracker is not None:
            self.support_spring_tracker.on_bar(i, row["high"], row["low"])
        if self.pole_pattern_tracker is not None:
            self.pole_pattern_tracker.on_bar(i, row["open"], row["high"], row["low"], row["close"])
        previous_close = float(self.bars[i - 1]["close"]) if i else row["close"]
        true_range = max(row["high"] - row["low"], abs(row["high"] - previous_close),
                         abs(row["low"] - previous_close))
        self.atr_values.append(true_range if i == 0 else self.atr_values[-1] +
                               (true_range - self.atr_values[-1]) / 14.0)
        self.performance["atr_updates"] += 1
        refreshed = self._append_scale_pivots(i) if i and self.include_main_structures else []
        pressure_pivot = self._append_pressure_pivot(i) if i and self.include_main_structures else None
        if pressure_pivot is not None:
            self._pressure_pivot_revision += 1
        changed_pressure_variant = False
        if self.boundary_first and refreshed:
            pressure_locations = {(item.index, item.kind) for item in self.pressure["pivots"]}
            changed_pressure_variant = any((pivot.index, pivot.kind) in pressure_locations
                                           for _, pivot in refreshed)
        if self.include_main_structures and self.boundary_first and not self.pure_neckline_mode and (pressure_pivot is not None or changed_pressure_variant):
            self._prepare_boundary_pairs()
        if self.include_main_structures and self.pure_neckline_tracker is not None and (pressure_pivot is not None or changed_pressure_variant):
            self.pure_neckline_tracker.refresh_candidates(self, i)
        support_pivot = self._append_support_pivot(i) if i and self.support_spring_tracker is not None else None
        if support_pivot is not None and self.support_spring_tracker is not None:
            self.support_spring_tracker.refresh_candidates(self, i)
        local_added = (
            self._append_local_pivot(i)
            if (i and self.scan_bull_flag and not self.only_support_spring and not self.only_pole_patterns
                and not self.bull_flag_v2_mode)
            else False
        )
        if self.include_main_structures and refreshed:
            changed_scales = ({name for name, _ in refreshed}
                              if (self.boundary_first and pressure_pivot is None
                                  and self._pressure_pivot_revision == self._topology_pressure_revision)
                              else None)
            if changed_scales is None:
                self._refresh_structures()
            else:
                self._refresh_structures(changed_scales)
            self._topology_pressure_revision = self._pressure_pivot_revision
        if self.include_main_structures:
            self._maintain_candidates()
        current_date = self.date_strings[-1]
        maturity_due = self.include_main_structures and any(
            candidate.get("needs_initial_eval")
            and candidate.get("family") in {"w_bottom", "inverse_head_shoulders", "triangle_bottom"}
            and current_date >= (self._candidate_maturity_date(candidate) or "9999-12-31")
            for candidate in self.active.values())
        if self.include_main_structures and (refreshed or pressure_pivot is not None or maturity_due):
            signals = self._evaluate(pressure_pivot)
        else:
            signals = []
        if not signals and not self.only_support_spring and not self.only_pole_patterns:
            signals = self._check_cached_breakout()
        if self.include_main_structures and self.pure_neckline_tracker is not None:
            pure_patterns = self.pure_neckline_tracker.check_breakout(self, i)
            if pure_patterns:
                signals = self._merge_pure_neckline_signals(pure_patterns, signals, current_date)
        if (self.scan_bull_flag and not self.only_support_spring and not self.only_pole_patterns
                and not self.bull_flag_v2_mode and (local_added or i >= 1)):
            signals += self._check_bull_flag()
        if self.pole_pattern_tracker is not None:
            pole_patterns = self.pole_pattern_tracker.step_bar(self, i)
            for pp in pole_patterns:
                if pp.pattern_id in self.emitted_ids:
                    continue
                self.emitted_ids.add(pp.pattern_id)
                if pp.pattern_type == "bull_flag":
                    geom = next((item["value"] for item in pp.evidence if item.get("code") == "flag_geometry"), {})
                    self._finalize_confirmed_bull_flag(pp, current_date, geom.get("known_at") or current_date, signals)
                else:
                    signals.append(self._signal(pp, current_date))
        if self.support_spring_tracker is not None:
            spring_patterns = self.support_spring_tracker.step_bar(self, i)
            for sp in spring_patterns:
                if sp.pattern_id not in self.emitted_ids:
                    self.emitted_ids.add(sp.pattern_id)
                    signals.append(self._signal(sp, current_date))
        if not self.only_support_spring:
            self._advance_flag_lifecycles(i)
        if len(signals) > 1:
            merged = []
            today_str = self.date_strings[-1]
            for item in signals:
                if item["signal_date"] == today_str:
                    merged.extend(item.get("patterns", [item["pattern"]]))
            if merged:
                by_id = {}
                for item in merged:
                    pat = Pattern(**item) if isinstance(item, dict) else item
                    by_id[pat.pattern_id] = pat
                patterns = sorted(by_id.values(), key=self._main_rank, reverse=True)
                primary = patterns[0]
                primary_instance_id = self._attach_session_lifecycle(
                    primary, discovered_at=today_str
                )["instance_id"]
                for idx_p, pat in enumerate(patterns):
                    self._write_main_selection_evidence(
                        pat,
                        {
                            "date": today_str,
                            "selected": idx_p == 0,
                            "primary_pattern_id": primary.pattern_id,
                            "primary_instance_id": primary_instance_id,
                            "reason": "same_day_signal_priority_v1",
                        },
                    )
                signals = [self._signal_many(patterns, today_str)]
        self._report_progress()
        return self._remember(signals)


def recognize_daily_history(bars, code, kind, trade_start=None, progress_callback=None,
                            recognizer="boundary_first", performance=None, tick_size=None,
                            timeframe="1d", scan_pattern_types=None):
    """Return patterns and append-only events from the shared OHLCV session.

    The scanner and backtest use this same causal event stream. In particular,
    later pivots or a rolling search window cannot remove an event already
    emitted by an earlier prefix. ``recognizer`` remains a compatibility
    switch for the pair-precomputation optimization; it does not select a
    different recognition algorithm. Weekly callers must pass completed week
    bars and ``timeframe='1w'``.
    """
    replay = resolve_legacy_hook("caisen.pattern_engine.session", "_daily_history_replay", _daily_history_replay)(
        bars, code, kind, trade_start, progress_callback, recognizer, performance,
        tick_size, timeframe, scan_pattern_types)
    try:
        next(replay)
    except StopIteration as finished:
        return finished.value
    raise RuntimeError("unexpected streamed recognition bar")


def _daily_history_replay(bars, code, kind, trade_start=None, progress_callback=None,
                          recognizer="boundary_first", performance=None, tick_size=None,
                          timeframe="1d", scan_pattern_types=None, *, flag_pole_accounts=None,
                          include_pattern_history=True, flag_broker_events=None):
    if recognizer not in {"v7", "boundary_first"}:
        raise ValueError("recognizer must be 'v7' or 'boundary_first'")
    if timeframe not in {"1d", "1w"}:
        raise ValueError("timeframe must be '1d' or '1w'")
    started = time.perf_counter()
    frame = pd.DataFrame(bars).copy()
    frame["date"] = pd.to_datetime(frame.date, errors="coerce")
    frame = frame.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    if frame.empty:
        empty = {"patterns": [], "signals": [], "performance": {}}
        if performance is not None:
            performance.update(empty["performance"])
        return empty
    input_attrs = getattr(bars, "attrs", {})
    frame.attrs.update(input_attrs)
    metadata_tick = tick_size if tick_size is not None else input_attrs.get("quality", {}).get("tick_size")
    tick_size_source = ("explicit_argument" if tick_size is not None else
                        "input_quality" if input_attrs.get("quality", {}).get("tick_size") is not None
                        else "kind_default")
    tick = float(metadata_tick if metadata_tick is not None else (0.001 if kind == "etf" else 0.01))
    provenance = deepcopy(input_attrs.get("provenance", {}) or {})
    provenance.setdefault("data_version", "unknown")
    provenance["tick_size_source"] = tick_size_source
    provenance["tick_size"] = tick
    provided_context = input_attrs.get("recognition_context")
    if provided_context is None:
        provided_context = provenance.get("recognition_context")
    recognition_context: dict[str, Any] = deepcopy(
        provided_context if provided_context is not None else recognition_context_snapshot()
    )
    recognition_context.setdefault("recognition_experiment", None)
    recognition_context.setdefault("data_version", provenance["data_version"])
    recognition_context.setdefault("engine_version", ENGINE_VERSION)
    recognition_context.setdefault("source_rule_version", SOURCE_RULE_VERSION)
    recognition_context.setdefault("tick_size", tick)
    recognition_context.setdefault("tick_size_source", tick_size_source)
    if "online_history_scope" in input_attrs:
        recognition_context["online_history_scope"] = deepcopy(input_attrs["online_history_scope"])
    provenance["recognition_context"] = recognition_context
    if progress_callback is not None:
        progress_callback({"phase": "recognition", "bars_completed": 0,
                           "bars_total": len(frame), "current_date": None})
    first = pd.Timestamp(trade_start).date().isoformat() if trade_start is not None else None  # type: ignore[union-attr]
    dates = [str(pd.Timestamp(value).date()) for value in frame.date]
    session_started = time.perf_counter()
    session = DailyRecognitionSession(
        code, kind, tick_size=tick, total_bars=len(frame), progress_callback=progress_callback,
        boundary_first=(recognizer == "boundary_first"), timeframe=timeframe,
        provenance=provenance, prior_price_context=input_attrs.get("prior_price_context"),
        coordinate_offset=input_attrs.get("chart_offset", 0), scan_pattern_types=scan_pattern_types)
    if session.pole_pattern_tracker is not None:
        session.pole_pattern_tracker.flag_pole_accounts = flag_pole_accounts
    signals = []
    broker_seconds = 0.0
    records = frame.to_dict("records")
    for index, row in enumerate(records):
        current_signals = []
        for signal in session.append_bar(row):
            if first is None or signal["signal_date"] >= first:
                signal["entry_date"] = dates[index + 1] if index + 1 < len(dates) else None
                current_signals.append(signal)
        signals.extend(current_signals)
        if flag_pole_accounts is not None and (first is None or dates[index] >= first):
            yielded_at = time.perf_counter()
            yield dates[index], current_signals
            broker_seconds += time.perf_counter() - yielded_at
            # Broker fills arrive before the next close is observed, including
            # the same-date liquidation fill after the last market bar.
            if flag_broker_events:
                session._record_flag_broker_events(flag_broker_events)
    session_seconds = time.perf_counter() - session_started - broker_seconds

    patterns_by_instance = {}

    def remember_pattern(pattern):
        if not include_pattern_history or pattern is None:
            return
        lifecycle = session._attach_session_lifecycle(pattern)
        identity = lifecycle.get("instance_id", pattern.pattern_id)
        current = patterns_by_instance.get(identity)
        if current is None:
            patterns_by_instance[identity] = pattern
            return
        state_rank = {"forming": 0, "confirmed": 1, "expired": 2,
                      "target_reached": 3, "invalidated": 4}
        if (state_rank.get(pattern.state, -1), pattern.last_observed_date or "") > (
                state_rank.get(current.state, -1), current.last_observed_date or ""):
            patterns_by_instance[identity] = pattern

    for candidate in session.active.values():
        pattern = candidate.get("pattern")
        if pattern is not None:
            if pattern.state not in {"invalidated", "expired", "target_reached"}:
                pattern.last_observed_date = dates[-1]
            remember_pattern(deepcopy(pattern))
    for pattern in session.flag_formations.values():
        if pattern.pattern_id not in session.flag_instances:
            if pattern.state not in {"invalidated", "expired", "target_reached"}:
                pattern.last_observed_date = dates[-1]
            remember_pattern(deepcopy(pattern))
    for pattern in session.flag_instances.values():
        remember_pattern(deepcopy(pattern))
    for pattern in session.retired_patterns.values():
        remember_pattern(deepcopy(pattern))
    if session.pure_neckline_tracker is not None:
        for pattern in session.pure_neckline_tracker.confirmed_patterns:
            remember_pattern(deepcopy(pattern))
        for pattern in session.pure_neckline_tracker.export_forming_patterns(session):
            remember_pattern(deepcopy(pattern))
    if session.support_spring_tracker is not None:
        for pattern in session.support_spring_tracker.confirmed_patterns:
            remember_pattern(deepcopy(pattern))
        for pattern in session.support_spring_tracker.invalidated_patterns:
            remember_pattern(deepcopy(pattern))
        for pattern in session.support_spring_tracker.export_forming_patterns(session):
            remember_pattern(deepcopy(pattern))
    if session.pole_pattern_tracker is not None:
        for pattern in session.pole_pattern_tracker.confirmed_patterns:
            remember_pattern(deepcopy(pattern))
        for pattern in session.pole_pattern_tracker.confirmed_triangle_patterns:
            remember_pattern(deepcopy(pattern))
        for pattern in session.pole_pattern_tracker.invalidated_patterns:
            remember_pattern(deepcopy(pattern))
        for pattern in session.pole_pattern_tracker.export_forming_patterns(session):
            remember_pattern(deepcopy(pattern))
    for event in session.emitted_events:
        for payload in event.get("patterns", [event.get("pattern")]):
            if payload:
                remember_pattern(Pattern(**payload))
    patterns = sorted(patterns_by_instance.values(),
                      key=lambda pattern: (pattern.formed_at, pattern.pattern_type, pattern.pattern_id),
                      reverse=True)
    elapsed = time.perf_counter() - started - broker_seconds
    final_performance = {**session.performance,
                         "confirmed_instances": sum(len(item.get("pattern_ids", []))
                                                     for item in signals),
                         "flag_signals": sum("bull_flag" in item.get("pattern_types", [])
                                             for item in signals),
                         "session_seconds": session_seconds,
                         "recognition_seconds": elapsed,
                         "requested_recognizer": recognizer,
                         "effective_recognizer": ENGINE_VERSION,
                         "timeframe": timeframe,
                         "engine_version": ENGINE_VERSION,
                         "source_rule_version": SOURCE_RULE_VERSION,
                         "data_version": provenance["data_version"],
                         "tick_size": tick,
                         "tick_size_source": tick_size_source}
    if session.neckline_potential_pair_cache is not None:
        final_performance.update(session.neckline_potential_pair_cache.stats)
    if performance is not None:
        performance.update(final_performance)
    if progress_callback is not None:
        progress_callback({"phase": "recognition_complete", "bars_completed": len(frame),
                           "bars_total": len(frame), "current_date": dates[-1],
                           "elapsed_seconds": elapsed})
    previous_atr = float(session.atr_values[-2]) if len(frame) > 1 else np.nan
    return {"patterns": patterns, "signals": signals, "performance": final_performance,
            "latest_bar": {"date": dates[-1], "index": len(frame) - 1,
                           "coordinate_offset": int(session.coordinate_offset),
                           "previous_atr": previous_atr if np.isfinite(previous_atr) else None}}


def recognize_weekly_history(bars, code, kind, progress_callback=None, performance=None,
                             tick_size=None, scan_pattern_types=None):
    """Recognize complete weekly bars with the same instance/event engine."""
    return recognize_daily_history(bars, code, kind, progress_callback=progress_callback,
                                   performance=performance, tick_size=tick_size, timeframe="1w",
                                   scan_pattern_types=scan_pattern_types)


def generate_daily_signals(bars, code, kind, trade_start=None, progress_callback=None,
                           recognizer="boundary_first", performance=None):
    """Compatibility wrapper returning daily confirmation events only."""
    result = resolve_legacy_hook("caisen.pattern_engine.session", "recognize_daily_history", recognize_daily_history)(bars, code, kind, trade_start=trade_start,
                                     progress_callback=progress_callback,
                                     recognizer=recognizer, performance=performance)
    return result["signals"]


def generate_daily_signals_boundary_first(bars, code, kind, trade_start=None,
                                          progress_callback=None, performance=None):
    """Causal pair-first recognizer used by the production default path."""
    return resolve_legacy_hook("caisen.pattern_engine.session", "generate_daily_signals", generate_daily_signals)(bars, code, kind, trade_start=trade_start,
                                  progress_callback=progress_callback,
                                  recognizer="boundary_first", performance=performance)
