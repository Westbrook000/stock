
import numpy as np
import pandas as pd
from caisen.pattern_engine import main_bottoms as bottoms


def test_relative_height_filters_each_boundary_before_formation_checks(monkeypatch):
    family = "triangle_bottom"
    dates = pd.bdate_range("2018-01-01", periods=240)
    frame = pd.DataFrame({"date": dates, "close": 3.5, "low": 3.0, "high": 4.0})
    frame.loc[0, ["low", "high"]] = [1.0, 40.0]
    frame.loc[100, "high"] = 30.0  # Historical highs do not affect this height gate.
    atr = np.full(len(frame), 2.0)

    def pivot(index, kind, price):
        return bottoms.Pivot(index, dates[index].strftime("%Y-%m-%d"), price, kind,
                             index+1, dates[index+1].strftime("%Y-%m-%d"), "2ATR")

    left = pivot(50, "low", 3.0)
    middle = pivot(110, "high", 4.2)
    sequence = [left, middle, pivot(125, "low", 3.2), pivot(155, "high", 4.1), pivot(190, "low", 3.4)]
    candidates = [{"line":{"slope":0, "intercept":4.6}, "frozen_index":161,
                   "tests":[{"pair_id":"4.6", "pivot_index":index, "level":4.6,
                             "known_index":index+1, "known_date":dates[index+1].strftime("%Y-%m-%d"),
                             "tolerance":1.0, "coverage_start_index":110} for index in (110, 155)]}]
    monkeypatch.setattr(bottoms, "_independent_neckline_tests", lambda *args, **kw: candidates)
    seen = []
    def coverage(highs, atr, line, *args, **kwargs):
        seen.append(line["intercept"])
        return {"passed":False}
    monkeypatch.setattr(bottoms, "_neckline_formation_coverage", coverage)
    # Isolate this gate from upper-edge coverage and the 1 ATR support departure rule.
    frame.loc[110:156, "high"] = 4.0
    atr[126] = 0.5
    bottoms._make_main_pattern(frame, "test", "stock", "1d", family, sequence,
                              sequence, atr, .01, "2atr_5pct", "5y")
    assert len(seen) == 1
