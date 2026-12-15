import json
import subprocess

import pandas as pd
import pytest

from caisen import backtest as daily_research
from caisen.market_data import snapshot as research_snapshot
from caisen.market_data import InstrumentFile


def test_source_identity_reads_the_source_worktree_commit_and_dirty_state(tmp_path, monkeypatch):
    from caisen.runtime_identity import capture_source_identity

    def git(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args], text=True).strip()

    git("init", "-q")
    source = tmp_path / "strategy.py"
    source.write_text("answer = 1\n")
    git("add", "strategy.py")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "fixture")
    expected = {"commit": git("rev-parse", "HEAD"), "dirty": False}
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "unrelated.git"))
    assert capture_source_identity(tmp_path) == expected
    source.write_text("answer = 2\n")
    assert capture_source_identity(tmp_path) == {**expected, "dirty": True}


@pytest.mark.parametrize(("checks_ok", "source_unchanged"),
                         [(True, True), (False, True), (True, False)])
def test_run_manifest_certifies_accounts_and_times_only_after_snapshot_verification(
    tmp_path, monkeypatch, checks_ok, source_unchanged
):
    snapshot = {"id": "fixture", "date_to": "2026-12-07", "manifest_sha256": "abc"}
    identity = {"commit": "a" * 40, "dirty": False}
    clock = [0.0]
    bars = pd.DataFrame([("2026-12-07", 10, 10, 10, 10, 100)],
                        columns=pd.Index(["date", "open", "high", "low", "close", "volume"]))
    (tmp_path / "universe.json").write_text(json.dumps({"stocks": ["600001"], "etfs": []}))
    instrument = InstrumentFile("600001", "stock", str(tmp_path / "600001.csv"))

    def verify(_root):
        clock[0] += 1000
        return snapshot

    def prepare(*args, **kwargs):
        clock[0] += 50
        return {
            "status": "ready", "bars": bars, "signals": [], "provenance": {},
            "load_seconds": 0.0, "recognition_seconds": 0.0,
            "backtrader_seconds": 0.0,
            "causal_replay": {
                "trades": [], "rejections": [], "daily_equity": [], "order_events": [],
                "ending_equity": daily_research.STARTING_CASH,
                "accounting_checks": {
                    "cash_plus_position_equals_equity": checks_ok,
                    "realized_pnl_matches_ending_equity": True,
                },
            },
        }

    write = daily_research._atomic_write

    def timed_write(path, content):
        if path.name in {"daily-research.html", "daily-research.json"}:
            clock[0] += 25
        write(path, content)

    monkeypatch.setattr(research_snapshot, "verify_snapshot", verify)
    monkeypatch.setattr(daily_research, "discover_instruments", lambda _root: [instrument])
    monkeypatch.setattr(daily_research, "_prepare_account", prepare)
    monkeypatch.setattr(daily_research, "_atomic_write", timed_write)
    monkeypatch.setattr(daily_research.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(daily_research, "LOADED_SOURCE_IDENTITY", identity, raising=False)
    final_identity = identity if source_unchanged else {**identity, "commit": "b" * 40}
    monkeypatch.setattr(daily_research, "capture_source_identity", lambda: final_identity, raising=False)

    out = tmp_path / "out"
    daily_research.run_daily_research(None, out, workers=1, allow_test_universe=True, snapshot_root=tmp_path)
    manifest = json.loads((out / "run-manifest.json").read_text())

    assert manifest["source_identity"] == identity
    assert manifest["input_snapshot"] == snapshot
    assert manifest["release_evidence"] == {
        "schema_version": 1,
        "account_count": 1,
        "successful_account_count": int(checks_ok),
        "failed_account_count": int(not checks_ok),
        "error_count": int(not checks_ok),
        "accounting_checks": {
            "cash_plus_position_equals_equity": checks_ok,
            "realized_pnl_matches_ending_equity": True,
        },
        "wall_seconds": 100.0,
        "source_unchanged": source_unchanged,
    }
