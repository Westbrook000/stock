import hashlib
import io
import json
import os
import subprocess
from email.message import Message
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest


from scripts import release_market_scan as release

REPO_ROOT = Path(__file__).resolve().parents[1]


SHA = "a" * 40
PROFILE = {"experiment_id": "unified", "cache_key": ["unified", True]}
SNAPSHOT = {"id": "frozen", "date_to": "2026-12-07", "manifest_sha256": "b" * 64}
ACCOUNTS = {"cash_plus_position_equals_equity": True, "realized_pnl_matches_ending_equity": True}


def manifest(tmp_path):
    report = tmp_path / "daily-research.json"
    universe = {"stocks": [f"{i:06d}" for i in range(800)],
                "etfs": [f"{i + 500000:06d}" for i in range(200)]}
    universe_bytes = json.dumps(universe).encode()
    (tmp_path / "universe.json").write_bytes(universe_bytes)
    snapshot_manifest = json.dumps({"files": {"universe.json": hashlib.sha256(universe_bytes).hexdigest()}}).encode()
    (tmp_path / "snapshot-manifest.json").write_bytes(snapshot_manifest)
    document = {
        "status": "complete",
        "run_id": "run",
        "source_identity": {"commit": SHA, "dirty": False},
        "recognition_experiment": PROFILE.copy(),
        "input_snapshot": {**SNAPSHOT, "manifest_sha256": hashlib.sha256(snapshot_manifest).hexdigest()},
        "parameters": {"date_to": SNAPSHOT["date_to"], "trade_start": None},
        "artifacts": {"json_path": str(report)},
        "release_evidence": {
            "schema_version": 1, "account_count": 1000, "successful_account_count": 1000,
            "failed_account_count": 0, "error_count": 0, "accounting_checks": ACCOUNTS.copy(),
            "wall_seconds": 900, "source_unchanged": True,
        },
    }
    report.write_text(json.dumps({
        **document,
        "account_summaries": [
            {"kind": kind, "code": code, "status": "complete", "accounting_checks": ACCOUNTS.copy()}
            for kind, key in (("stock", "stocks"), ("etf", "etfs")) for code in universe[key]
        ],
    }))
    return document


def test_release_threshold_is_inclusive_and_checks_exact_identity(tmp_path):
    doc = manifest(tmp_path)
    path = tmp_path / "run-manifest.json"
    expected_snapshot = doc["input_snapshot"].copy()
    assert release.verify_manifest(doc, path, SHA, expected_snapshot, PROFILE, tmp_path)["wall_seconds"] == 900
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
            release.verify_manifest(bad, path, SHA, expected_snapshot, PROFILE, tmp_path)


@pytest.mark.parametrize(("mismatch", "message"), [
    ("duplicate_account", "repeats account"),
    ("outside_universe", "non-frozen account"),
    ("missing_account", "incomplete account summaries"),
    ("failed_account", "did not complete and reconcile"),
    ("other_run", "differs from manifest: run_id"),
    ("other_commit", "differs from manifest: source_identity"),
    ("changed_universe", "does not match the snapshot manifest"),
])
def test_release_checks_companion_report_and_frozen_account_cohort(tmp_path, mismatch, message):
    doc = manifest(tmp_path)
    path = tmp_path / "run-manifest.json"
    report_path = tmp_path / "daily-research.json"
    report = json.loads(report_path.read_text())
    accounts = report["account_summaries"]
    if mismatch == "duplicate_account":
        accounts[0] = accounts[1]
    elif mismatch == "outside_universe":
        accounts[0]["code"] = "999999"
    elif mismatch == "missing_account":
        del accounts[0]
    elif mismatch == "failed_account":
        accounts[0]["accounting_checks"]["cash_plus_position_equals_equity"] = False
    elif mismatch == "other_run":
        report["run_id"] = "other"
    elif mismatch == "other_commit":
        report["source_identity"]["commit"] = "c" * 40
    else:
        (tmp_path / "universe.json").write_text("{}")
    report_path.write_text(json.dumps(report))
    with pytest.raises(release.ReleaseError, match=message):
        release.verify_manifest(doc, path, SHA, doc["input_snapshot"], PROFILE, tmp_path)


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


@pytest.mark.parametrize("malformed", [None, b"[]", b"null"])
def test_failed_scan_restores_previous_service(tmp_path, monkeypatch, malformed):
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

        def frontend(self, service):
            return {"index_status": 200, "asset": "/assets/app.js"}

        def small_scan(self, service):
            if malformed:
                return release.request_json("/api/v1/scans")
            raise release.ReleaseError("small scan failed")

    receipt = {}
    state = tmp_path / "active.json"
    if malformed:
        monkeypatch.setattr(release, "urlopen", lambda *args, **kwargs: io.BytesIO(malformed))
    with pytest.raises(release.ReleaseError, match="expected a JSON object" if malformed else "small scan failed"):
        release.switch_service(Controller(), old, old, candidate, state, receipt)
    assert operations == [
        ("stop", old["commit"]), ("start", SHA), ("health", SHA), ("stop", SHA),
        ("start", old["commit"]), ("health", old["commit"]),
    ]
    assert receipt["recovery"]["status"] == "restored"
    assert json.loads(state.read_text())["pid"] == 103


@pytest.mark.parametrize("still_listening", [True, False])
def test_interrupted_stop_preserves_or_restores_previous_service(tmp_path, monkeypatch, still_listening):
    old = {"commit": "c" * 40, "pid": 101}
    state = tmp_path / "active.json"
    state.write_text(json.dumps(old))
    receipt = {}
    monkeypatch.setattr(release, "listener_pid", lambda: old["pid"] if still_listening else None)

    def stop(service):
        assert service == old
        raise KeyboardInterrupt

    def start(service, *, recovery=False):
        assert not still_listening and recovery and service == old
        return {**old, "pid": 103}

    controller = SimpleNamespace(stop=stop, start=start, validate_owner=lambda service: service == old,
                                 health=lambda service: {"pid": service["pid"]})
    with pytest.raises(release.ReleaseError, match="KeyboardInterrupt"):
        release.switch_service(controller, old, old, {"commit": SHA}, state, receipt)
    assert receipt["recovery"]["status"] == ("previous_service_retained" if still_listening else "restored")
    assert json.loads(state.read_text())["pid"] == (101 if still_listening else 103)


def test_failed_recovery_preserves_previous_active_service_record(tmp_path):
    old = {"commit": "c" * 40, "pid": 101}
    candidate = {"commit": SHA}
    active_path = tmp_path / "active.json"
    active_path.write_text(json.dumps(old))
    receipt = {}
    operations = []

    class Controller:
        def stop(self, service):
            operations.append(("stop", service["commit"]))

        def start(self, service, *, recovery=False):
            operations.append(("start", service["commit"], recovery))
            if recovery:
                raise release.ReleaseError("service checkout is no longer the approved commit")
            return {**service, "pid": 102}

        def health(self, service):
            return {"pid": service["pid"]}

        def frontend(self, service):
            return {"index_status": 200, "asset": "/assets/app.js"}

        def small_scan(self, service):
            raise release.ReleaseError("small scan failed")

    with pytest.raises(release.ReleaseError, match="small scan failed"):
        release.switch_service(Controller(), old, old, candidate, active_path, receipt)
    assert active_path.is_file()
    assert json.loads(active_path.read_text()) == old
    assert receipt["recovery"]["status"] == "failed"


def test_switch_service_uses_restore_fallback_from_dirty_previous_checkout(tmp_path):
    old = {"commit": "c" * 40, "pid": 101, "checkout": "/stale/checkout"}
    candidate = {"commit": SHA}
    operations = []
    active_path = tmp_path / "active.json"

    class Controller:
        def stop(self, service):
            operations.append(("stop", service["commit"]))

        def start(self, service, *, recovery=False):
            operations.append(("start", service["commit"], recovery))
            if recovery:
                raise release.ReleaseError("service checkout is no longer the approved commit")
            return {**service, "pid": 102}

        def restore(self, service):
            operations.append(("restore", service["commit"]))
            return {**service, "pid": 104, "checkout": "/clean/recovery-checkout"}

        def health(self, service):
            return {"pid": service["pid"]}

        def frontend(self, service):
            return {"index_status": 200, "asset": "/assets/app.js"}

        def small_scan(self, service):
            raise release.ReleaseError("small scan failed")

    receipt = {}
    with pytest.raises(release.ReleaseError, match="small scan failed"):
        release.switch_service(Controller(), old, old, candidate, active_path, receipt)
    assert ("restore", old["commit"]) in operations
    assert json.loads(active_path.read_text())["pid"] == 104
    assert receipt["recovery"]["status"] == "restored"


def test_local_service_restore_recreates_clean_checkout_after_identity_failure(tmp_path, monkeypatch):
    service = {
        "commit": SHA, "checkout": "/dirty/checkout", "python": "python",
        "snapshot_root": "/snapshot", "database": "/db",
    }
    controller = release.LocalService(
        tmp_path / "artifacts", 5, {}, repo=tmp_path / "repo", release_root=tmp_path / "releases"
    )
    prepared = []

    def fake_prepare_checkout(repo, checkout, commit):
        prepared.append((repo, checkout, commit))
        checkout.mkdir(parents=True)
        return checkout

    def fake_start(candidate, *, recovery=False):
        if candidate["checkout"] == service["checkout"]:
            raise release.ReleaseError("service checkout is no longer the approved commit")
        return {**candidate, "pid": 105, "started": "now"}

    monkeypatch.setattr(release, "prepare_checkout", fake_prepare_checkout)
    monkeypatch.setattr(controller, "start", fake_start)
    restored = controller.restore(service)
    assert restored["pid"] == 105
    assert restored["checkout"] != service["checkout"]
    assert len(prepared) == 1
    assert prepared[0][0] == tmp_path / "repo"
    assert prepared[0][2] == SHA
    assert release.RECOVERY_CHECKOUT_NAME in str(prepared[0][1])


def test_unstarted_candidate_records_no_recoverable_service(tmp_path):
    candidate = {"commit": SHA}
    def fail(service, *, recovery=False):
        raise release.ReleaseError("could not start")
    receipt = {}
    with pytest.raises(release.ReleaseError, match="could not start"):
        release.switch_service(SimpleNamespace(start=fail), None, None, candidate,
                               tmp_path / "active.json", receipt)
    assert receipt["recovery"]["status"] == "no_previous_version"


def test_release_worktree_from_linked_worktree_shares_primary_repo_data(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args, cwd=repo):
        return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()

    git("init", "-q")
    (repo / ".gitignore").write_text("data/\n/state/\n/research/\n")
    (repo / "source.py").write_text("print('approved')\n")
    (repo / "research" / "universes").mkdir(parents=True)
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "commit", "-qm", "initial")
    commit = git("rev-parse", "HEAD")
    (repo / "data" / "stocks").mkdir(parents=True)
    (repo / "data" / "stocks" / "000001.csv").write_text("close\n10\n")
    linked = repo / ".worktrees" / "feature"
    linked.parent.mkdir()
    git("worktree", "add", "-q", "-b", "feature", str(linked), commit)
    assert not (linked / "data").exists()
    reports = repo / "state" / "releases"
    checkout = release.prepare_worktree(linked, reports, commit)
    assert release.git_identity(checkout) == (commit, False)
    assert (checkout / "data" / "stocks").resolve() == (repo / "data" / "stocks").resolve()
    assert (checkout / "state" / "daily_backtests").resolve() == (repo / "state" / "daily_backtests").resolve()
    assert (checkout / "research" / "universes").resolve() == (repo / "research" / "universes").resolve()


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


def test_release_worktree_uses_bootstrap_and_builds_frontend_without_dirtying_checkout(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".gitignore").write_text((REPO_ROOT / ".gitignore").read_text(encoding="utf-8"), encoding="utf-8")
    (repo / "scripts").mkdir()
    (repo / "scripts" / "bootstrap_worktree.sh").write_bytes(
        (REPO_ROOT / "scripts" / "bootstrap_worktree.sh").read_bytes())
    (repo / "frontend").mkdir()
    (repo / "frontend" / "package.json").write_text('{"scripts": {"build": "fake"}}\n', encoding="utf-8")
    (repo / "caisen").mkdir()
    (repo / "caisen" / "placeholder.py").write_text("VALUE = 1\n", encoding="utf-8")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "commit", "-qm", "initial")
    commit = git("rev-parse", "HEAD")

    (repo / ".venv" / "bin").mkdir(parents=True)
    (repo / "frontend" / "node_modules").mkdir()
    (repo / "caisen" / "_accel_native.so").write_bytes(b"native")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    npm_log = tmp_path / "npm.log"
    npm = fake_bin / "npm"
    npm.write_text(
        "#!/bin/sh\nset -eu\n"
        "echo \"$@\" >> \"$FAKE_NPM_LOG\"\n"
        "prefix=\"\"\n"
        "while [ $# -gt 0 ]; do\n"
        "  case \"$1\" in --prefix) prefix=\"$2\"; shift 2 ;; *) shift ;; esac\n"
        "done\n"
        "mkdir -p \"$prefix/dist/assets\"\n"
        "printf '<div id=\"root\"></div><script type=\"module\" src=\"/assets/app.js\"></script>' > \"$prefix/dist/index.html\"\n"
        "printf 'console.log(1)' > \"$prefix/dist/assets/app.js\"\n",
        encoding="utf-8",
    )
    npm.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_NPM_LOG", str(npm_log))

    reports = repo / "state" / "releases"
    checkout = release.prepare_worktree(repo, reports, commit)

    assert release.git_identity(checkout) == (commit, False)
    assert (checkout / "frontend" / "node_modules").is_symlink()
    assert (checkout / "frontend" / "node_modules").resolve() == (repo / "frontend" / "node_modules").resolve()
    assert (checkout / ".venv").is_symlink()
    assert (checkout / ".venv").resolve() == (repo / ".venv").resolve()
    assert (checkout / "caisen" / "_accel_native.so").is_file()
    assert not (checkout / "caisen" / "_accel_native.so").is_symlink()
    assert (checkout / "caisen" / "_accel_native.so").read_bytes() == b"native"
    assert npm_log.read_text(encoding="utf-8").strip() == f"--prefix {checkout / 'frontend'} run build"
    assert (checkout / "frontend" / "dist" / "index.html").is_file()
    assert (checkout / "frontend" / "dist" / "assets" / "app.js").is_file()


class _HttpResponse:
    def __init__(self, status: int, body: bytes):
        self.status = status
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def test_local_service_frontend_smoke_requires_built_spa_and_accessible_asset(tmp_path, monkeypatch):
    controller = release.LocalService(tmp_path, 5, {})
    requests = []

    def built(request, timeout=6):
        del timeout
        url = request.full_url if hasattr(request, "full_url") else str(request)
        requests.append(url)
        if url.endswith("/"):
            return _HttpResponse(
                200,
                b'<div id="root"></div><script type="module" src="/assets/app.js"></script>',
            )
        if url.endswith("/assets/app.js"):
            return _HttpResponse(200, b"console.log(1)")
        raise AssertionError(url)

    monkeypatch.setattr(release, "urlopen", built)
    smoke = controller.frontend({})

    assert smoke == {"index_status": 200, "asset": "/assets/app.js"}
    assert requests == [release.ORIGIN + "/", release.ORIGIN + "/assets/app.js"]

    def missing(request, timeout=6):
        del timeout
        url = request.full_url if hasattr(request, "full_url") else str(request)
        raise HTTPError(url, 503, "Service Unavailable", Message(), io.BytesIO(
            b'{"detail":"Frontend build not found; run \'npm --prefix frontend run build\'."}'))

    monkeypatch.setattr(release, "urlopen", missing)
    with pytest.raises(release.ReleaseError, match="frontend"):
        controller.frontend({})

    def invalid_html(request, timeout=6):
        del timeout
        return _HttpResponse(200, b"<html><body>not a built SPA</body></html>")

    monkeypatch.setattr(release, "urlopen", invalid_html)
    with pytest.raises(release.ReleaseError, match="frontend"):
        controller.frontend({})


def test_failed_frontend_smoke_restores_previous_service(tmp_path):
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

        def frontend(self, service):
            operations.append(("frontend", service["commit"]))
            raise release.ReleaseError("frontend build missing")

        def small_scan(self, service):
            operations.append(("small_scan", service["commit"]))
            return {}

    receipt = {}
    state = tmp_path / "active.json"
    with pytest.raises(release.ReleaseError, match="frontend build missing"):
        release.switch_service(Controller(), old, old, candidate, state, receipt)
    assert operations == [
        ("stop", old["commit"]), ("start", SHA), ("health", SHA), ("frontend", SHA),
        ("stop", SHA), ("start", old["commit"]), ("health", old["commit"]),
    ]
    assert receipt["recovery"]["status"] == "restored"
    assert json.loads(state.read_text())["pid"] == 103


def test_release_cli_prints_concise_summary_and_keeps_full_receipt(tmp_path, monkeypatch, capsys):
    def fake_perform(args, release_root, artifact_dir, receipt):
        del args, release_root, artifact_dir
        receipt.update(
            commit=SHA,
            stage="complete",
            strategy={"experiment_id": "unified", "cache_key": ["unified", True]},
            service={"pid": 4321, "checkout": "/very/long/checkout/path"},
            scan_job_id="a" * 32,
            scan_job={"status": "completed", "versions": {"recognition_config": ["unified", True]}},
        )

    monkeypatch.setattr(release, "perform_release", fake_perform)
    code = release.main([
        "--ref", "HEAD",
        "--snapshot-root", str(tmp_path),
        "--state-dir", str(tmp_path / "releases"),
    ])

    assert code == 0
    output_lines = capsys.readouterr().out.strip().splitlines()
    assert len(output_lines) == 1
    summary = json.loads(output_lines[0])
    receipt_path = Path(summary["receipt"])
    assert receipt_path.is_file()
    assert summary == {
        "status": "passed",
        "commit": SHA,
        "service_pid": 4321,
        "scan_job_id": "a" * 32,
        "receipt": str(receipt_path),
    }
    full_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert full_receipt["status"] == "passed"
    assert full_receipt["service"]["checkout"] == "/very/long/checkout/path"
    assert full_receipt["scan_job"]["versions"]["recognition_config"] == ["unified", True]


def test_overlong_reused_result_never_queries_or_restarts_service(tmp_path, monkeypatch):
    doc = manifest(tmp_path)
    doc["release_evidence"]["wall_seconds"] = 901
    path = tmp_path / "run-manifest.json"
    path.write_text(json.dumps(doc))
    args = SimpleNamespace(ref=SHA, snapshot_root=tmp_path, manifest=path)
    monkeypatch.setattr(release, "command", lambda *args, **kwargs: SHA)
    monkeypatch.setattr(release, "prepare_worktree", lambda *args: tmp_path)
    monkeypatch.setattr(release, "read_candidate", lambda *args, **kwargs: {
        "profile": PROFILE, "snapshot": doc["input_snapshot"],
    })

    def unexpected_listener():
        pytest.fail("service was inspected before the backtest gate passed")

    monkeypatch.setattr(release, "listener_pid", unexpected_listener)
    with pytest.raises(release.ReleaseError, match="exceeding 900s"):
        release.perform_release(args, tmp_path, tmp_path, {})
    assert (tmp_path / "daily-research.json").is_file()


def test_backend_tree_identity_changes_only_for_backend_paths(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "caisen").mkdir()
    (repo / "scripts").mkdir()
    (repo / "frontend").mkdir()
    (repo / "caisen" / "a.py").write_text("VALUE = 1\n")
    (repo / "scripts" / "b.py").write_text("VALUE = 1\n")
    (repo / "frontend" / "a.ts").write_text("export const value = 1;\n")
    (repo / "pyproject.toml").write_text("[project]\nname = 'x'\n")
    (repo / "uv.lock").write_text("version = 1\n")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "initial")
    first = git("rev-parse", "HEAD")
    (repo / "frontend" / "a.ts").write_text("export const value = 2;\n")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "frontend")
    second = git("rev-parse", "HEAD")
    (repo / "caisen" / "a.py").write_text("VALUE = 2\n")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "backend")
    third = git("rev-parse", "HEAD")

    assert release.backend_tree_identity(repo, first) == release.backend_tree_identity(repo, second)
    assert release.backend_tree_identity(repo, first) != release.backend_tree_identity(repo, third)


def test_find_reusable_backtest_requires_matching_backend_snapshot_profile_and_pass(tmp_path, monkeypatch):
    doc = manifest(tmp_path)
    manifest_path = tmp_path / "run-manifest.json"
    manifest_path.write_text(json.dumps(doc))
    release_root = tmp_path / "releases"
    receipt_dir = release_root / "runs" / "r1"
    receipt_dir.mkdir(parents=True)
    receipt_path = receipt_dir / "release-receipt.json"
    receipt = {
        "status": "passed",
        "commit": SHA,
        "strategy": PROFILE.copy(),
        "snapshot": doc["input_snapshot"],
        "backtest_manifest": str(manifest_path),
    }
    receipt_path.write_text(json.dumps(receipt))
    monkeypatch.setattr(release, "backend_tree_identity", lambda repo, commit: {"caisen": "same"})

    reused = release.find_reusable_backtest(
        tmp_path, release_root, "f" * 40, doc["input_snapshot"], PROFILE, tmp_path)
    assert reused is not None
    assert reused["commit"] == SHA
    assert reused["evidence"]["account_count"] == 1000

    for change in ("failed", "snapshot", "profile", "backend", "missing_manifest"):
        receipt_path.write_text(json.dumps(receipt))
        candidate_snapshot = doc["input_snapshot"]
        candidate_profile = PROFILE
        if change == "failed":
            receipt_bad = {**receipt, "status": "failed"}
            receipt_path.write_text(json.dumps(receipt_bad))
        elif change == "snapshot":
            candidate_snapshot = {**candidate_snapshot, "manifest_sha256": "c" * 64}
        elif change == "profile":
            candidate_profile = {**PROFILE, "cache_key": ["unified", False]}
        elif change == "backend":
            monkeypatch.setattr(release, "backend_tree_identity",
                                lambda repo, commit: {"caisen": commit})
        else:
            receipt_bad = {**receipt, "backtest_manifest": str(tmp_path / "missing.json")}
            receipt_path.write_text(json.dumps(receipt_bad))
        assert release.find_reusable_backtest(
            tmp_path, release_root, "f" * 40, candidate_snapshot, candidate_profile, tmp_path) is None
        monkeypatch.setattr(release, "backend_tree_identity", lambda repo, commit: {"caisen": "same"})


def test_release_ref_drift_is_rejected(monkeypatch):
    current = {"value": SHA}
    monkeypatch.setattr(release, "resolve_ref", lambda ref: current["value"])
    release.verify_ref_unchanged("HEAD", SHA)
    current["value"] = "c" * 40
    with pytest.raises(release.ReleaseError, match="moved during release"):
        release.verify_ref_unchanged("HEAD", SHA)


def test_perform_release_reuses_backend_backtest_when_available(tmp_path, monkeypatch):
    doc = manifest(tmp_path)
    manifest_path = tmp_path / "run-manifest.json"
    manifest_path.write_text(json.dumps(doc))
    release_root = tmp_path / "releases"
    receipt_dir = release_root / "runs" / "r1"
    receipt_dir.mkdir(parents=True)
    prior = {
        "status": "passed",
        "commit": SHA,
        "strategy": PROFILE.copy(),
        "snapshot": doc["input_snapshot"],
        "backtest_manifest": str(manifest_path),
    }
    (receipt_dir / "release-receipt.json").write_text(json.dumps(prior))
    monkeypatch.setattr(release, "REPO", tmp_path)
    monkeypatch.setattr(release, "resolve_ref", lambda ref: SHA)
    monkeypatch.setattr(release, "backend_tree_identity", lambda repo, commit: {"caisen": "same"})
    monkeypatch.setattr(release, "prepare_worktree", lambda repo, root, commit: tmp_path)
    candidate_verify = []

    def fake_candidate(python, checkout, snapshot, verify=False):
        candidate_verify.append(verify)
        return {"profile": PROFILE, "snapshot": doc["input_snapshot"]}

    monkeypatch.setattr(release, "read_candidate", fake_candidate)
    monkeypatch.setattr(release, "git_identity", lambda checkout: (SHA, False))
    monkeypatch.setattr(release, "verify_ref_unchanged", lambda ref, expected: None)
    monkeypatch.setattr(release, "listener_pid", lambda: None)
    monkeypatch.setattr(release, "switch_service",
                        lambda controller, running, previous, candidate, active_path, receipt: (
                            receipt.update(service={"pid": 123}) or candidate))
    args = SimpleNamespace(
        ref="HEAD", snapshot_root=tmp_path, manifest=None, force_backtest=False,
        workers=2, timeout=5, adopt_legacy_pid=None, legacy_commit=None,
    )
    receipt = {}
    release.perform_release(args, release_root, tmp_path / "artifact", receipt)
    assert receipt["backtest_reused_from"]["commit"] == SHA
    assert receipt["backtest_evidence"]["account_count"] == 1000
    assert candidate_verify == [False, True]


def test_release_already_published_requires_active_commit_and_passed_receipt(tmp_path):
    state = tmp_path / "releases"
    runs = state / "runs" / "r1"
    runs.mkdir(parents=True)
    (state / "active-service.json").write_text(json.dumps({"commit": SHA}))
    receipt_path = runs / "release-receipt.json"
    receipt_path.write_text(json.dumps({"status": "passed", "commit": SHA}))
    assert release.release_already_published(state, SHA)
    assert not release.release_already_published(state, "c" * 40)
    receipt_path.write_text(json.dumps({"status": "failed", "commit": SHA}))
    assert not release.release_already_published(state, SHA)
    (state / "active-service.json").write_text(json.dumps({"commit": "c" * 40}))
    receipt_path.write_text(json.dumps({"status": "passed", "commit": SHA}))
    assert not release.release_already_published(state, SHA)


def test_force_backtest_and_manifest_are_mutually_exclusive(tmp_path):
    with pytest.raises(SystemExit) as error:
        release.main([
            "--ref", "HEAD",
            "--snapshot-root", str(tmp_path),
            "--manifest", str(tmp_path / "run-manifest.json"),
            "--force-backtest",
        ])
    assert error.value.code == 2


def test_perform_release_ref_drift_fails_before_switching_service(tmp_path, monkeypatch):
    doc = manifest(tmp_path)
    manifest_path = tmp_path / "run-manifest.json"
    manifest_path.write_text(json.dumps(doc))
    monkeypatch.setattr(release, "REPO", tmp_path)
    monkeypatch.setattr(release, "resolve_ref", lambda ref: SHA)
    monkeypatch.setattr(release, "prepare_worktree", lambda repo, root, commit: tmp_path)
    monkeypatch.setattr(release, "read_candidate", lambda python, checkout, snapshot, verify=False: {
        "profile": PROFILE, "snapshot": doc["input_snapshot"],
    })
    monkeypatch.setattr(release, "git_identity", lambda checkout: (SHA, False))
    monkeypatch.setattr(release, "listener_pid", lambda: None)
    switched = []
    monkeypatch.setattr(release, "switch_service",
                        lambda *args, **kwargs: switched.append(True))

    def moved(ref, expected):
        raise release.ReleaseError(f"release ref {ref!r} moved during release")

    monkeypatch.setattr(release, "verify_ref_unchanged", moved)
    args = SimpleNamespace(
        ref="HEAD", snapshot_root=tmp_path, manifest=manifest_path, force_backtest=False,
        workers=2, timeout=5, adopt_legacy_pid=None, legacy_commit=None,
    )
    with pytest.raises(release.ReleaseError, match="moved during release"):
        release.perform_release(args, tmp_path / "releases", tmp_path / "artifact", {})
    assert switched == []


def test_process_description_forces_c_locale_for_lstart(monkeypatch, tmp_path):
    monkeypatch.setenv("LC_ALL", "zh_CN.UTF-8")
    captured_envs = []

    def fake_command(args, *, cwd=None, env=None):
        if "-o" in args and "lstart=" in args:
            captured_envs.append(env)
            return "Thu Dec 31 20:47:58 2026"
        if "-o" in args and "command=" in args:
            return "python scripts/serve.py"
        if args[0] == "lsof":
            return f"n{tmp_path}"
        raise AssertionError(f"unexpected command: {args}")

    monkeypatch.setattr(release, "command", fake_command)
    started, cwd, argv = release.process_description(12345)
    assert started == "Thu Dec 31 20:47:58 2026"
    assert cwd == tmp_path.resolve()
    assert argv == ["python", "scripts/serve.py"]
    assert captured_envs and captured_envs[0] is not None
    assert captured_envs[0].get("LC_ALL") == "C"


def test_validate_owner_accepts_c_and_legacy_localized_started(monkeypatch, tmp_path):
    checkout = tmp_path / "checkout"
    (checkout / "scripts").mkdir(parents=True)
    serve = checkout / "scripts" / "serve.py"
    serve.write_text("# stub\n", encoding="utf-8")

    monkeypatch.setattr(
        release,
        "process_description",
        lambda pid: ("Thu Dec 31 20:47:58 2026", checkout.resolve(), ["python", "scripts/serve.py"]),
    )
    monkeypatch.setattr(release, "listener_pid", lambda: 99)

    def fake_ps_lstart(pid, *, env=None):
        if env and env.get("LC_ALL") == "zh_CN.UTF-8":
            return "四 12月/31 20:47:58 2026"
        return "Thu Dec 31 20:47:58 2026"

    monkeypatch.setattr(release, "_ps_lstart", fake_ps_lstart)
    controller = release.LocalService(tmp_path, 5, {})

    controller.validate_owner({"pid": 99, "started": "Thu Dec 31 20:47:58 2026", "checkout": str(checkout)})
    controller.validate_owner({"pid": 99, "started": "四 12月/31 20:47:58 2026", "checkout": str(checkout)})
    with pytest.raises(release.ReleaseError, match="process identity differs"):
        controller.validate_owner({"pid": 99, "started": "Wed Dec 30 01:02:03 2026", "checkout": str(checkout)})


def test_resolve_ref_uses_script_repo_for_linked_worktree(monkeypatch, tmp_path):
    primary = tmp_path / "primary"
    worktree = tmp_path / "worktree"
    seen_cwds = []

    def fake_command(args, *, cwd=None, env=None):
        seen_cwds.append(cwd)
        return "deadbeef" * 5

    monkeypatch.setattr(release, "REPO", primary)
    monkeypatch.setattr(release, "SCRIPT_REPO", worktree)
    monkeypatch.setattr(release, "command", fake_command)
    assert release.resolve_ref("HEAD") == "deadbeef" * 5
    assert seen_cwds == [worktree]
