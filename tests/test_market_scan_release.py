import json
import subprocess
from types import SimpleNamespace

import pytest


from scripts import release_market_scan as release


SHA = "a" * 40
PROFILE = {"experiment_id": "unified", "cache_key": ["unified", True]}
SNAPSHOT = {"id": "frozen", "date_to": "2026-12-07", "manifest_sha256": "b" * 64}
ACCOUNTS = {"cash_plus_position_equals_equity": True, "realized_pnl_matches_ending_equity": True}


def manifest(tmp_path):
    report = tmp_path / "daily-research.json"
    report.write_text("{}")
    return {
        "status": "complete",
        "run_id": "run",
        "source_identity": {"commit": SHA, "dirty": False},
        "recognition_experiment": PROFILE.copy(),
        "input_snapshot": SNAPSHOT.copy(),
        "parameters": {"date_to": SNAPSHOT["date_to"], "trade_start": None},
        "artifacts": {"json_path": str(report)},
        "release_evidence": {
            "schema_version": 1, "account_count": 1000, "successful_account_count": 1000,
            "failed_account_count": 0, "error_count": 0, "accounting_checks": ACCOUNTS.copy(),
            "wall_seconds": 900, "source_unchanged": True,
        },
    }


def test_release_threshold_is_inclusive_and_checks_exact_identity(tmp_path):
    doc = manifest(tmp_path)
    path = tmp_path / "run-manifest.json"
    assert release.verify_manifest(doc, path, SHA, SNAPSHOT, PROFILE)["wall_seconds"] == 900
    for what in ("different_checkout", "different_snapshot", "different_profile", "dirty", "late",
                 "missing_account", "failed_account", "bad_accounting", "not_full_history", "source_changed"):
        bad = manifest(tmp_path)
        if what == "different_checkout":
            bad["source_identity"]["commit"] = "c" * 40
        elif what == "different_snapshot":
            bad["input_snapshot"]["manifest_sha256"] = "c" * 64
        elif what == "different_profile":
            bad["recognition_experiment"]["cache_key"] = ["unified", False]
        elif what == "dirty":
            bad["source_identity"]["dirty"] = True
        elif what == "late":
            bad["release_evidence"]["wall_seconds"] = 900.01
        elif what == "missing_account":
            bad["release_evidence"]["successful_account_count"] = 999
        elif what == "failed_account":
            bad["release_evidence"]["error_count"] = 1
        elif what == "bad_accounting":
            bad["release_evidence"]["accounting_checks"]["cash_plus_position_equals_equity"] = False
        elif what == "source_changed":
            bad["release_evidence"]["source_unchanged"] = False
        else:
            bad["parameters"]["trade_start"] = "2026-01-01"
        with pytest.raises(release.ReleaseError):
            release.verify_manifest(bad, path, SHA, SNAPSHOT, PROFILE)


def test_release_rejects_old_process_or_wrong_scan_identity():
    expected = {"commit": SHA, "dirty": False}
    health = {"pid": 123, "status": "ok", "source_identity": expected.copy(),
              "recognition_experiment": "unified", "recognition_config": ["unified", True]}
    release.check_health(health, 123, SHA, PROFILE)
    health["source_identity"]["commit"] = "c" * 40
    with pytest.raises(release.ReleaseError):
        release.check_health(health, 123, SHA, PROFILE)
    versions = {"source_identity": expected, "recognition_experiment": "unified",
                "recognition_config": ["unified", True]}
    scan = {"status": "completed", "total": 1, "scanned": 1, "result_count": 1,
            "versions": versions}
    result = {"total": 1, "items": [{"code": "000001", "action": "WAIT"}]}
    release.check_scan(scan, result, SHA, PROFILE)
    scan["versions"]["recognition_config"] = ["unified", False]
    with pytest.raises(release.ReleaseError):
        release.check_scan(scan, result, SHA, PROFILE)


def test_failed_scan_restores_previous_service(tmp_path):
    old = {"commit": "c" * 40, "pid": 101}
    candidate = {"commit": SHA}
    operations = []

    class Controller:
        def stop(self, service):
            operations.append(("stop", service["commit"]))

        def start(self, service, *, recovery=False):
            operations.append(("start", service["commit"]))
            return {**service, "pid": 103 if recovery else 102}

        def health(self, service):
            operations.append(("health", service["commit"]))
            return {"pid": service["pid"]}

        def small_scan(self, service):
            raise release.ReleaseError("small scan failed")

    receipt = {}
    state = tmp_path / "active.json"
    with pytest.raises(release.ReleaseError, match="small scan failed"):
        release.switch_service(Controller(), old, old, candidate, state, receipt)
    assert operations == [
        ("stop", old["commit"]), ("start", SHA), ("health", SHA), ("stop", SHA),
        ("start", old["commit"]), ("health", old["commit"]),
    ]
    assert receipt["recovery"]["status"] == "restored"
    assert json.loads(state.read_text())["pid"] == 103


def test_unstarted_candidate_records_no_recoverable_service(tmp_path):
    candidate = {"commit": SHA}
    def fail(service, *, recovery=False):
        raise release.ReleaseError("could not start")
    receipt = {}
    with pytest.raises(release.ReleaseError, match="could not start"):
        release.switch_service(SimpleNamespace(start=fail), None, None, candidate,
                               tmp_path / "active.json", receipt)
    assert receipt["recovery"]["status"] == "no_previous_version"


def test_release_worktree_shares_runtime_data_without_touching_dev_edits(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    git("init", "-q")
    (repo / ".gitignore").write_text("data/\n/state/\n/research/\n")
    (repo / "source.py").write_text("print('approved')\n")
    experiments = repo / "research" / "experiments"
    experiments.mkdir(parents=True)
    (experiments / "README.md").write_text("tracked experiment")
    (repo / "research" / "universes").mkdir()
    git("add", ".")
    git("add", "-f", "research/experiments/README.md")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "commit", "-qm", "initial")
    commit = git("rev-parse", "HEAD")
    (repo / "source.py").write_text("print('still editing')\n")
    (repo / "data" / "stocks").mkdir(parents=True)
    calendar = repo / "caisen" / "data" / "xshg-official-closures.json"
    calendar.parent.mkdir(parents=True)
    calendar.write_text('{"old": "ignored"}')
    reports = repo / "state" / "releases"
    checkout = release.prepare_worktree(repo, reports, commit)
    assert release.git_identity(checkout) == (commit, False)
    assert (checkout / "data" / "stocks").resolve() == repo / "data" / "stocks"
    assert not (checkout / "research" / "experiments").is_symlink()
    assert (checkout / "research" / "experiments" / "README.md").read_text() == "tracked experiment"
    assert (checkout / "research" / "universes").resolve() == repo / "research" / "universes"
    assert (checkout / "caisen" / "data" / calendar.name).resolve() == calendar
    git("add", "-f", str(calendar.relative_to(repo)))
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "commit", "-qm", "track calendar")
    new_commit = git("rev-parse", "HEAD")
    newer_checkout = release.prepare_worktree(repo, reports, new_commit)
    assert (newer_checkout / "caisen" / "data" / calendar.name).is_file()
    assert not (newer_checkout / "caisen" / "data" / calendar.name).is_symlink()
    assert (checkout / "state" / "daily_backtests").resolve() == repo / "state" / "daily_backtests"
    assert (repo / "source.py").read_text() == "print('still editing')\n"


def test_overlong_reused_result_never_queries_or_restarts_service(tmp_path, monkeypatch):
    doc = manifest(tmp_path)
    doc["release_evidence"]["wall_seconds"] = 901
    path = tmp_path / "run-manifest.json"
    path.write_text(json.dumps(doc))
    args = SimpleNamespace(ref=SHA, snapshot_root=tmp_path, manifest=path)
    monkeypatch.setattr(release, "command", lambda *args, **kwargs: SHA)
    monkeypatch.setattr(release, "prepare_worktree", lambda *args: tmp_path)
    monkeypatch.setattr(release, "read_candidate", lambda *args, **kwargs: {
        "profile": PROFILE, "snapshot": SNAPSHOT,
    })

    def unexpected_listener():
        pytest.fail("service was inspected before the backtest gate passed")

    monkeypatch.setattr(release, "listener_pid", unexpected_listener)
    with pytest.raises(release.ReleaseError, match="exceeding 900s"):
        release.perform_release(args, tmp_path, tmp_path, {})
    assert (tmp_path / "daily-research.json").is_file()
