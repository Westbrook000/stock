"""Tests for Ticket 02: Bull Flag Prior-High Confirmation in market scan decisions and UI."""

from __future__ import annotations

from pathlib import Path

from caisen.decision import synthesize_decision
from tests.flag_bars import _make_bull_flag_v2_bars


def test_residual_suppression_evidence_does_not_hide_bull_flag_progress_reason():
    suppressed_flag = {
        "pattern_id": "000001-1d-bull_flag-suppressed",
        "code": "000001",
        "kind": "stock",
        "timeframe": "1d",
        "pattern_type": "bull_flag",
        "direction": "bullish",
        "state": "confirmed",
        "formed_at": "2025-01-03",
        "confirmation_date": "2025-02-01",
        "parent_id": "000001-1d-w_bottom-main",
        "evidence": [
            {
                "code": "flag_breakout",
                "value": {"flag_breakout_stage": "prior_high_cleared", "measured_target_locked": False},
            },
            {
                "code": "execution_suppression",
                "value": {"suppressed": True, "reason": "nested_in_main_bottom"},
            },
        ],
    }
    decision = synthesize_decision(
        "000001",
        "stock",
        {"1d": [suppressed_flag], "1w": []},
        {"1d": 12.0},
        {"1d": "usable", "1w": "unavailable"},
        bars_by_timeframe={"1d": _make_bull_flag_v2_bars(total_days=45).iloc[:1]},
    )
    assert decision["action"] == "WAIT"
    assert "bull_flag_prior_high_cleared" in decision["reason_codes"]
    assert "bull_flag_target_locked" not in decision["reason_codes"]


def test_reason_labels_maps_bull_flag_prior_high_cleared():
    catalog = (Path(__file__).parents[1] / "frontend" / "src" / "lib" / "patternCatalog.ts").read_text(encoding="utf-8")
    assert "bull_flag_prior_high_cleared: '旗形已有效站上前高，等幅目标已确认'" in catalog
