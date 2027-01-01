#!/usr/bin/env python3
"""Gate the local market-scan release on a completed frozen 1,000-account backtest."""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4


RECOVERY_CHECKOUT_NAME = "recovery-checkouts"


def canonical_repo_root(path):
    """Resolve a linked git worktree to the primary repository root."""
    repo = Path(path).resolve()
    result = subprocess.run(
        ["git", "rev-parse", "--git-common-dir"],
        cwd=repo, capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        return repo
    common = Path(result.stdout.strip())
    if not common.is_absolute():
        common = repo / common
    common = common.resolve()
    return common.parent if common.name == ".git" else repo


SCRIPT_REPO = Path(
    os.environ.get("CAISEN_RELEASE_REPO") or Path(__file__).resolve().parents[1]
).resolve()
REPO = canonical_repo_root(SCRIPT_REPO)
ORIGIN = "http://127.0.0.1:8301"
ACCOUNT_COUNT = 1000
MAX_SECONDS = 900
ACCOUNT_CHECKS = {"cash_plus_position_equals_equity", "realized_pnl_matches_ending_equity"}
BACKEND_PATHS = ("caisen", "scripts", "pyproject.toml", "uv.lock")


class ReleaseError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise ReleaseError(message)


def read_json(path):
    document = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(document, dict), f"expected a JSON object in {path}")
    return document


def write_json(path, payload):
    temporary = path.with_name("." + path.name + "." + uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def command(args, *, cwd=None, env=None):
    result = subprocess.run(args, cwd=cwd, env=env, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def resolve_ref(ref):
    return command(["git", "rev-parse", "--verify", "--end-of-options", ref + "^{commit}"], cwd=SCRIPT_REPO)


def verify_ref_unchanged(ref, expected):
    current = resolve_ref(ref)
    require(current == expected, f"release ref {ref!r} moved during release: {expected} -> {current}")


def backend_tree_identity(repo, commit):
    identity = {}
    for path in BACKEND_PATHS:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", f"{commit}:{path}"],
            cwd=repo, capture_output=True, text=True, check=False,
        )
        identity[path] = result.stdout.strip() if result.returncode == 0 else None
    return identity


def release_already_published(release_root, commit):
    release_root = Path(release_root)
    active_path = release_root / "active-service.json"
    if not active_path.is_file():
        return False
    try:
        active = read_json(active_path)
    except (OSError, ValueError):
        return False
    if active.get("commit") != commit:
        return False
    runs = release_root / "runs"
    if not runs.is_dir():
        return False
    receipts = sorted(runs.glob("*/release-receipt.json"),
                      key=lambda path: path.stat().st_mtime, reverse=True)
    for receipt_path in receipts:
        try:
            receipt = read_json(receipt_path)
        except (OSError, ValueError):
            continue
        if receipt.get("status") == "passed" and receipt.get("commit") == commit:
            return True
    return False


def find_reusable_backtest(repo, release_root, candidate_commit, snapshot, profile, snapshot_root):
    runs = release_root / "runs"
    if not runs.is_dir():
        return None
    candidate_identity = backend_tree_identity(repo, candidate_commit)
    receipts = sorted(runs.glob("*/release-receipt.json"),
                      key=lambda path: path.stat().st_mtime, reverse=True)
    for receipt_path in receipts:
        try:
            receipt = read_json(receipt_path)
        except (OSError, ValueError):
            continue
        if receipt.get("status") != "passed":
            continue
        if receipt.get("strategy") != profile or receipt.get("snapshot") != snapshot:
            continue
        source_commit = receipt.get("commit")
        if not isinstance(source_commit, str) or not re.fullmatch(r"[0-9a-f]{40}", source_commit):
            continue
        if backend_tree_identity(repo, source_commit) != candidate_identity:
            continue
        manifest_path = Path(str(receipt.get("backtest_manifest") or ""))
        if not manifest_path.is_file():
            continue
        try:
            evidence = verify_manifest(read_json(manifest_path), manifest_path, source_commit,
                                       snapshot, profile, snapshot_root)
        except (OSError, ValueError, KeyError, ReleaseError):
            continue
        return {"receipt": str(receipt_path), "commit": source_commit,
                "manifest": str(manifest_path), "evidence": evidence}
    return None


def child_env(snapshot=None):
    env = os.environ.copy()
    # The isolated worktree, rather than an inherited Python search path, supplies code.
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    if snapshot is not None:
        env["CAISEN_RESEARCH_SNAPSHOT"] = str(snapshot)
    return env


def frozen_accounts(snapshot_root, snapshot):
    snapshot_manifest = (snapshot_root / "snapshot-manifest.json").read_bytes()
    require(hashlib.sha256(snapshot_manifest).hexdigest() == snapshot["manifest_sha256"],
            "frozen snapshot manifest changed")
    files = json.loads(snapshot_manifest).get("files", {})
    universe_bytes = (snapshot_root / "universe.json").read_bytes()
    require(hashlib.sha256(universe_bytes).hexdigest() == files.get("universe.json"),
            "frozen account universe does not match the snapshot manifest")
    universe = json.loads(universe_bytes)
    require(isinstance(universe, dict), "frozen account universe is not an object")
    accounts = set()
    for key, kind, count in (("stocks", "stock", 800), ("etfs", "etf", 200)):
        codes = universe.get(key)
        require(isinstance(codes, list) and len(codes) == count
                and all(isinstance(code, str) and re.fullmatch(r"[0-9]{6}", code) for code in codes)
                and len(set(codes)) == count, f"invalid frozen account universe for {key}")
        accounts.update((kind, code) for code in codes)
    return accounts


def verify_report_accounts(report, manifest, expected_accounts):
    for key in ("run_id", "status", "source_identity", "input_snapshot", "recognition_experiment"):
        require(report.get(key) == manifest.get(key), f"backtest report differs from manifest: {key}")
    accounts = report.get("account_summaries")
    require(isinstance(accounts, list) and len(accounts) == len(expected_accounts),
            "backtest report has incomplete account summaries")
    observed = set()
    for account in accounts:
        require(isinstance(account, dict) and isinstance(account.get("kind"), str)
                and isinstance(account.get("code"), str), "backtest report has invalid account identity")
        key = account["kind"], account["code"]
        require(key not in observed, f"backtest report repeats account {key}")
        require(key in expected_accounts, f"backtest report includes a non-frozen account: {key}")
        checks = account.get("accounting_checks")
        require(account.get("status") == "complete" and isinstance(checks, dict)
                and all(checks.get(name) is True for name in ACCOUNT_CHECKS),
                f"backtest report account did not complete and reconcile: {key}")
        observed.add(key)
    require(observed == expected_accounts, "backtest report does not match the frozen account universe")


def verify_manifest(manifest, path, commit, snapshot, profile, snapshot_root):
    require(manifest.get("status") == "complete" and isinstance(manifest.get("run_id"), str),
            "backtest manifest is not completed")
    require(manifest.get("source_identity") == {"commit": commit, "dirty": False},
            "backtest did not use the expected clean commit")
    require(manifest.get("input_snapshot") == snapshot, "backtest snapshot identity differs")
    actual = manifest.get("recognition_experiment") or {}
    require(all(actual.get(key) == profile[key] for key in ("experiment_id", "cache_key")),
            "backtest did not use the candidate's default strategy")
    parameters = manifest.get("parameters") or {}
    require("trade_start" in parameters and parameters["trade_start"] is None
            and parameters.get("date_to") == snapshot["date_to"], "backtest is not full history")
    evidence = manifest.get("release_evidence")
    require(isinstance(evidence, dict) and evidence.get("schema_version") == 1,
            "backtest lacks auditable release evidence")
    require(evidence.get("source_unchanged") is True, "backtest source changed during execution")
    for key, value in (("account_count", ACCOUNT_COUNT), ("successful_account_count", ACCOUNT_COUNT),
                       ("failed_account_count", 0), ("error_count", 0)):
        require(type(evidence.get(key)) is int and evidence[key] == value, "backtest failed " + key)
    checks = evidence.get("accounting_checks") or {}
    require(all(checks.get(name) is True for name in ACCOUNT_CHECKS), "backtest account reconciliation failed")
    elapsed = evidence.get("wall_seconds")
    require(type(elapsed) in (int, float) and math.isfinite(elapsed) and 0 <= elapsed,
            "backtest lacks valid measured wall time")
    require(elapsed <= MAX_SECONDS, f"completed backtest took {elapsed:.2f}s, exceeding {MAX_SECONDS}s")
    report_path = Path((manifest.get("artifacts") or {}).get("json_path") or "")
    require(report_path.resolve() == (path.parent / "daily-research.json").resolve()
            and report_path.is_file(), "backtest report corresponding to the manifest is missing")
    verify_report_accounts(read_json(report_path), manifest, frozen_accounts(snapshot_root, snapshot))
    return evidence


def check_profile(payload, profile):
    require(payload.get("recognition_experiment") == profile["experiment_id"]
            and payload.get("recognition_config") == profile["cache_key"],
            "running strategy differs from the accepted backtest")


def check_health(payload, pid, commit, profile):
    require(payload.get("status") == "ok" and payload.get("pid") == pid, "health check reports an unexpected process")
    require(payload.get("source_identity") == {"commit": commit, "dirty": False},
            "health check reports an unexpected or dirty commit")
    check_profile(payload, profile)


def check_scan(job, result, commit, profile):
    require(job.get("status") == "completed" and job.get("total") == 1
            and job.get("scanned") == 1 and job.get("result_count") == 1 and not job.get("error"),
            "the one-instrument market scan did not complete successfully")
    versions = job.get("versions")
    require(isinstance(versions, dict), "saved scan job has invalid versions")
    require(versions.get("source_identity") == {"commit": commit, "dirty": False},
            "saved scan job did not record the expected commit")
    check_profile(versions, profile)
    items = result.get("items")
    require(result.get("total") == 1 and isinstance(items, list) and len(items) == 1
            and isinstance(items[0], dict) and items[0].get("code")
            and items[0].get("action") != "INSUFFICIENT_DATA", "the scan did not save one usable instrument result")


def listener_pid():
    result = subprocess.run(["lsof", "-nP", "-iTCP:8301", "-sTCP:LISTEN", "-t"],
                            capture_output=True, text=True)
    require(result.returncode in (0, 1) and not result.stderr.strip(),
            "unable to identify listeners on port 8301: " + result.stderr.strip())
    occupants = set(result.stdout.split())
    require(len(occupants) <= 1 and all(value.isdigit() for value in occupants),
            "multiple or unknown listeners on port 8301")
    return int(next(iter(occupants))) if occupants else None


def _ps_lstart(pid, *, env=None):
    return command(["ps", "-p", str(pid), "-o", "lstart="], env=env)


def _started_matches(pid, expected_started, c_started):
    if c_started == expected_started:
        return True
    candidate_envs = [os.environ.copy()]
    if any(ord(ch) > 127 for ch in str(expected_started)):
        candidate_envs.append({**os.environ, "LC_ALL": "zh_CN.UTF-8"})
    for env in candidate_envs:
        try:
            if _ps_lstart(pid, env=env) == expected_started:
                return True
        except (OSError, subprocess.SubprocessError):
            continue
    return False


def process_description(pid):
    started = _ps_lstart(pid, env={**os.environ, "LC_ALL": "C"})
    argv = shlex.split(command(["ps", "-p", str(pid), "-o", "command="]))
    locations = command(["lsof", "-a", "-p", str(pid), "-d", "cwd", "-Fn"]).splitlines()
    cwd = next((Path(value[1:]).resolve() for value in locations if value.startswith("n")), None)
    require(started and cwd is not None and argv, f"cannot establish identity of PID {pid}")
    return started, cwd, argv


def git_identity(worktree):
    return command(["git", "rev-parse", "HEAD"], cwd=worktree), bool(command(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"], cwd=worktree))


def checkout_identity_error(checkout, commit):
    """Return a diagnostic when a checkout is missing, dirty, or at another commit."""
    try:
        actual, dirty = git_identity(checkout)
    except (OSError, subprocess.SubprocessError) as error:
        return f"service checkout cannot be verified at {checkout}: {error}"
    if actual == commit and not dirty:
        return None
    try:
        status = command(["git", "status", "--porcelain=v1", "--untracked-files=all"], cwd=checkout)
    except (OSError, subprocess.SubprocessError):
        status = ""
    detail = f"; dirty files: {status[:500]}" if status else ""
    return (
        f"service checkout is no longer the approved commit: expected {commit}, "
        f"actual {actual}, dirty={dirty}, path={checkout}{detail}"
    )


def shared_directory(checkout, name, shared_children):
    local = checkout / name
    require(not local.is_symlink(), f"release checkout {name} must be an ignored directory")
    local.mkdir(parents=True, exist_ok=True)
    for shared in shared_children:
        target = local / shared.name
        if not target.exists() and not target.is_symlink():
            target.symlink_to(shared, target_is_directory=shared.is_dir())
        require(target.is_symlink() and target.resolve() == shared.resolve(),
                f"release checkout does not share expected data: {target}")


def bootstrap_worktree(repo, checkout):
    script = repo / "scripts" / "bootstrap_worktree.sh"
    if not script.is_file():
        return
    subprocess.run(
        ["sh", str(script), str(checkout)],
        cwd=repo,
        env={**os.environ, "CAISEN_SOURCE_REPO": str(repo)},
        check=True,
        capture_output=True,
        text=True,
    )


def build_frontend(checkout):
    package = checkout / "frontend" / "package.json"
    if not package.is_file():
        return
    node_modules = checkout / "frontend" / "node_modules"
    require(node_modules.exists() or node_modules.is_symlink(),
            "frontend dependencies are unavailable; link frontend/node_modules via scripts/bootstrap_worktree.sh")
    command(["npm", "--prefix", str(checkout / "frontend"), "run", "build"], cwd=checkout)
    require((checkout / "frontend" / "dist" / "index.html").is_file(),
            "frontend build did not produce frontend/dist/index.html")


def prepare_worktree(repo, release_root, commit):
    return prepare_checkout(repo, Path(release_root) / "checkouts" / commit, commit)


def prepare_checkout(repo, checkout, commit):
    repo = canonical_repo_root(repo)
    checkout = Path(checkout)
    checkout.parent.mkdir(parents=True, exist_ok=True)
    if not checkout.exists():
        command(["git", "worktree", "add", "--detach", str(checkout), commit], cwd=repo)
    require(git_identity(checkout) == (commit, False), f"release checkout is dirty or at another commit: {checkout}")
    # The root names are real ignored directories. Git's directory-only
    # ignore patterns do not ignore a symlink standing in for a directory.
    market_data = repo / "data"
    if market_data.is_dir():
        shared_directory(checkout, "data", market_data.iterdir())
    # Research experiment sources belong to the checked-out commit. Only
    # bridge the locally generated universe used by the research entry point.
    universe = repo / "research" / "universes"
    if universe.is_dir():
        shared_directory(checkout, "research", [universe])
    shared_state = [repo / "state" / name for name in ("daily_backtests", "signal_cache")]
    for directory in shared_state:
        directory.mkdir(parents=True, exist_ok=True)
    shared_directory(checkout, "state", shared_state)
    # Historical revisions treated the exchange calendar as a local data file.
    # Current revisions track it, so only bridge it in older clean checkouts.
    calendar_relative = Path("caisen/data/xshg-official-closures.json")
    live_calendar, pinned_calendar = repo / calendar_relative, checkout / calendar_relative
    if live_calendar.is_file() and not pinned_calendar.is_file():
        ignored = subprocess.run(["git", "check-ignore", "--no-index", "--quiet", str(calendar_relative)],
                                 cwd=checkout, check=False).returncode
        require(ignored == 0, "cannot share an untracked calendar outside the checkout's ignore rules")
        shared_directory(checkout, "caisen/data", [live_calendar])
    bootstrap_worktree(repo, checkout)
    build_frontend(checkout)
    require(git_identity(checkout) == (commit, False), "shared local data made release checkout dirty")
    return checkout


def read_candidate(python, checkout, snapshot, *, verify):
    probe = """
import json, sys
from caisen.research_config import MARKET_RECOGNITION_EXPERIMENT, resolve_named_experiment
profile = resolve_named_experiment(MARKET_RECOGNITION_EXPERIMENT)
result = {"profile": {"experiment_id": profile.experiment_id, "cache_key": list(profile.cache_key())}}
if sys.argv[1] == "verify":
    from caisen.market_data.snapshot import verify_snapshot
    result["snapshot"] = verify_snapshot(sys.argv[2])
print(json.dumps(result))
"""
    observed = json.loads(command([python, "-c", probe, "verify" if verify else "profile", str(snapshot)],
                                  cwd=checkout, env=child_env(snapshot)))
    if verify:
        return observed
    raw = (snapshot / "snapshot-manifest.json").read_bytes()
    contents = json.loads(raw)
    observed["snapshot"] = {"id": contents["id"], "date_to": contents["date_to"],
                            "manifest_sha256": hashlib.sha256(raw).hexdigest()}
    return observed


def request_json(endpoint, data=None):
    serialized = json.dumps(data).encode() if data is not None else None
    request = Request(ORIGIN + endpoint, data=serialized, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=6) as response:
        payload = json.load(response)
    require(isinstance(payload, dict), f"expected a JSON object from {endpoint}")
    return payload


def request_text(endpoint):
    with urlopen(Request(ORIGIN + endpoint), timeout=6) as response:
        status = getattr(response, "status", None)
        if status is None:
            status = response.getcode()
        body = response.read().decode("utf-8", errors="replace")
    return int(status), body


class LocalService:
    def __init__(self, artifacts, timeout, receipt, *, repo=None, release_root=None):
        self.artifacts = artifacts
        self.timeout = timeout
        self.receipt = receipt
        self.repo = Path(repo) if repo is not None else None
        self.release_root = Path(release_root) if release_root is not None else None
        self.children = {}

    def validate_owner(self, service):
        pid = service["pid"]
        started, cwd, args = process_description(pid)
        expected = Path(service["checkout"]).resolve()
        require(_started_matches(pid, service["started"], started) and cwd == expected
                and len(args) == 2 and (cwd / args[-1]).resolve() == expected / "scripts/serve.py",
                f"refusing to stop PID {pid}: process identity differs")
        require(listener_pid() == pid, f"refusing to stop PID {pid}: listener differs")

    def start(self, service, *, recovery=False):
        require(listener_pid() is None, "port 8301 is already occupied")
        checkout = Path(service["checkout"])
        identity_error = checkout_identity_error(checkout, service["commit"])
        require(identity_error is None, identity_error or "")
        log = self.artifacts / ("rollback.service.log" if recovery else "candidate.service.log")
        child = None
        try:
            with log.open("ab") as stream:
                child = subprocess.Popen([service["python"], "scripts/serve.py"], cwd=checkout,
                                         env={**child_env(service["snapshot_root"]), "CAISEN_DB": service["database"]},
                                         stdin=subprocess.DEVNULL,
                                         stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            self.children[child.pid] = child
            started, _, _ = process_description(child.pid)
            return {**service, "pid": child.pid, "started": started, "log": str(log)}
        except (OSError, subprocess.SubprocessError, ReleaseError, KeyboardInterrupt):
            if child is not None and child.poll() is None:
                child.terminate()
                child.wait(timeout=10)
            raise

    def restore(self, service):
        """Restore a previous service, rebuilding a clean checkout when it is unavailable."""
        checkout = Path(service["checkout"])
        if (
            self.repo is not None
            and self.release_root is not None
            and checkout_identity_error(checkout, service["commit"]) is not None
        ):
            recovery_path = (
                self.release_root / RECOVERY_CHECKOUT_NAME
                / f"{service['commit']}-{uuid4().hex[:8]}"
            )
            checkout = prepare_checkout(self.repo, recovery_path, service["commit"])
            service = {**service, "checkout": str(checkout)}
            self.receipt["recovery_checkout"] = str(checkout)
        return self.start(service, recovery=True)

    def stop(self, service):
        pid = service["pid"]
        child = self.children.get(pid)
        if child is not None:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=20)
            return
        self.validate_owner(service)
        os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if listener_pid() != pid:
                return
            time.sleep(0.2)
        raise ReleaseError("previous service did not stop")

    def health(self, service):
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            child = self.children.get(service["pid"])
            if child is not None and child.poll() is not None:
                raise ReleaseError("service exited before health check; see " + service["log"])
            try:
                payload = request_json("/api/v1/health")
            except (URLError, TimeoutError, ValueError):
                time.sleep(0.25)
                continue
            self.validate_owner(service)
            if service.get("legacy"):
                # A one-time operator-authorized fallback may predate the health SHA.
                require(payload.get("status") == "ok"
                        and payload.get("recognition_experiment") == service["profile"]["experiment_id"],
                        "legacy fallback did not restore its previous strategy")
            else:
                check_health(payload, service["pid"], service["commit"], service["profile"])
            return payload
        raise ReleaseError("service startup exceeded the health-check timeout")

    def frontend(self, service):
        del service
        try:
            status, html = request_text("/")
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise ReleaseError(
                f"frontend build unavailable at /: HTTP {error.code}: {detail}"
            ) from error
        except (URLError, TimeoutError, ValueError) as error:
            raise ReleaseError(f"frontend build unavailable at /: {error}") from error
        require(status == 200, f"frontend index returned HTTP {status}")
        require(
            '<div id="root">' in html or "<div id='root'>" in html,
            "frontend index does not contain the application root",
        )
        match = re.search(r'src="(/assets/[^"]+\.js)"', html)
        require(match is not None, "frontend index does not reference a built script asset")
        asset = match.group(1)
        try:
            asset_status, _body = request_text(asset)
        except HTTPError as error:
            raise ReleaseError(
                f"frontend asset unavailable at {asset}: HTTP {error.code}"
            ) from error
        except (URLError, TimeoutError, ValueError) as error:
            raise ReleaseError(f"frontend asset unavailable at {asset}: {error}") from error
        require(asset_status == 200, f"frontend asset {asset} returned HTTP {asset_status}")
        return {"index_status": status, "asset": asset}

    def small_scan(self, service):
        response = request_json("/api/v1/scans", {"kinds": ["stock"], "timeframes": ["1d"], "limit": 1})
        job_id = response.get("job_id")
        require(isinstance(job_id, str) and re.fullmatch(r"[0-9a-f]{32}", job_id), "scan did not return a job ID")
        self.receipt["scan_job_id"] = job_id
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            job = request_json("/api/v1/jobs/" + job_id)
            self.receipt["scan_job"] = job
            if job.get("status") in {"queued", "running"}:
                time.sleep(0.5)
                continue
            result = request_json(f"/api/v1/scans/{job_id}/results")
            check_scan(job, result, service["commit"], service["profile"])
            check_health(request_json("/api/v1/health"), service["pid"], service["commit"], service["profile"])
            return {"job": job, "result": result}
        raise ReleaseError("small scan timed out")


def switch_service(controller, running, previous, candidate, active_path, receipt):
    started = None
    previous_stopped = running is None
    try:
        if running is not None:
            controller.stop(running)
            previous_stopped = True
        started = controller.start(candidate)
        receipt["candidate_health"] = controller.health(started)
        receipt["frontend_smoke"] = controller.frontend(started)
        receipt["small_scan"] = controller.small_scan(started)
        write_json(active_path, started)
    except (OSError, ValueError, subprocess.SubprocessError, ReleaseError, KeyboardInterrupt) as error:
        detail = str(error) or type(error).__name__
        receipt["candidate_error"] = detail
        restored = None
        keep_active_record = not previous_stopped
        try:
            if not previous_stopped and listener_pid() == running["pid"]:
                # A failed stop may have left the original listener untouched.
                # Do not signal it again or overwrite its active record.
                controller.validate_owner(running)
                receipt["recovery"] = {"status": "previous_service_retained", "pid": running["pid"]}
            else:
                keep_active_record = False
                if started is not None:
                    controller.stop(started)
                if previous is None:
                    receipt["recovery"] = {"status": "no_previous_version"}
                else:
                    restore = getattr(controller, "restore", None)
                    if callable(restore):
                        restored = restore(previous)
                    else:
                        restored = controller.start(previous, recovery=True)
                    health = controller.health(restored)
                    write_json(active_path, restored)
                    receipt["recovery"] = {"status": "restored", "service": restored, "health": health}
        except (OSError, ValueError, subprocess.SubprocessError, ReleaseError, KeyboardInterrupt) as recovery_error:
            receipt["recovery"] = {"status": "failed", "error": str(recovery_error) or type(recovery_error).__name__}
            if restored is not None:
                try:
                    controller.stop(restored)
                except (OSError, ValueError, subprocess.SubprocessError, ReleaseError) as cleanup_error:
                    receipt["recovery"]["cleanup_error"] = str(cleanup_error)
        if previous is None and not keep_active_record and receipt["recovery"]["status"] in {"failed", "no_previous_version"}:
            try:
                active_path.unlink(missing_ok=True)
            except OSError as cleanup_error:
                receipt["recovery"]["record_cleanup_error"] = str(cleanup_error)
        raise ReleaseError(detail) from error
    return started


def perform_release(args, release_root, artifact_dir, receipt):
    python = sys.executable
    snapshot = args.snapshot_root.resolve()
    ref = resolve_ref(args.ref)
    checkout = prepare_worktree(REPO, release_root, ref)
    target = read_candidate(python, checkout, snapshot, verify=args.manifest is not None)
    database = Path(os.environ.get("CAISEN_DB", str(REPO / "state" / "caisen.sqlite3"))).resolve()
    candidate = {"commit": ref, "checkout": str(checkout), "profile": target["profile"],
                 "snapshot_root": str(snapshot), "python": python, "database": str(database)}
    receipt.update(commit=ref, strategy=target["profile"], snapshot=target["snapshot"])
    force_backtest = bool(getattr(args, "force_backtest", False))
    reused = None
    if args.manifest is None and not force_backtest:
        reused = find_reusable_backtest(REPO, release_root, ref, target["snapshot"],
                                        target["profile"], snapshot)
    if reused is not None:
        verified = read_candidate(python, checkout, snapshot, verify=True)
        require(verified.get("profile") == target["profile"]
                and verified.get("snapshot") == target["snapshot"],
                "snapshot or recognition profile changed while checking reused backtest")
        manifest_path = Path(reused["manifest"])
        receipt["backtest_reused_from"] = {
            "receipt": reused["receipt"], "commit": reused["commit"], "manifest": reused["manifest"],
        }
        evidence = reused["evidence"]
    else:
        if args.manifest is None:
            output = artifact_dir / "backtest"
            cli = [python, "scripts/run_daily_research.py", "--snapshot-root", str(snapshot),
                   "--date-to", target["snapshot"]["date_to"], "--output", str(output),
                   "--workers", str(args.workers), "--recognizer", "boundary_first"]
            with (artifact_dir / "backtest.log").open("w", encoding="utf-8") as log:
                subprocess.run(cli, cwd=checkout, env=child_env(snapshot), stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            manifest_path = output / "run-manifest.json"
        else:
            manifest_path = args.manifest.resolve()
        evidence = verify_manifest(read_json(manifest_path), manifest_path, ref, target["snapshot"],
                                   target["profile"], snapshot)
    receipt["backtest_manifest"] = str(manifest_path)
    receipt["backtest_evidence"] = evidence
    require(git_identity(checkout) == (ref, False), "candidate checkout changed during backtest")
    verify_ref_unchanged(args.ref, ref)
    active_path = release_root / "active-service.json"
    previous = read_json(active_path) if active_path.is_file() else None
    controller = LocalService(
        artifact_dir, args.timeout, receipt, repo=REPO, release_root=release_root
    )
    listening = listener_pid()
    running = None
    if listening is not None:
        if previous is not None:
            require(args.adopt_legacy_pid is None, "an approved service already exists; legacy adoption is unnecessary")
            require(previous["pid"] == listening, "port 8301 is occupied by an unrecognized process")
            controller.validate_owner(previous)
            running = previous
        else:
            require(args.adopt_legacy_pid == listening, "port 8301 has an unmanaged listener; confirm legacy adoption explicitly")
            started, cwd, argv = process_description(listening)
            require(cwd == REPO and len(argv) == 2 and (cwd / argv[-1]).resolve() == REPO / "scripts/serve.py",
                    "legacy listener is not this repository's serve.py")
            legacy_commit = command(["git", "rev-parse", "--verify", "--end-of-options",
                                     args.legacy_commit + "^{commit}"], cwd=REPO)
            old_checkout = prepare_worktree(REPO, release_root, legacy_commit)
            health = request_json("/api/v1/health")
            require(health.get("status") == "ok" and isinstance(health.get("recognition_experiment"), str),
                    "the unmanaged service failed health checks")
            if health.get("source_identity"):
                require(health["source_identity"] == {"commit": legacy_commit, "dirty": False}
                        and health.get("pid") == listening,
                        "the old service health identity disagrees with the supplied commit or listener")
            running = {"pid": listening, "started": started, "checkout": str(REPO)}
            previous = {"commit": legacy_commit, "checkout": str(old_checkout), "legacy": True,
                        "profile": {"experiment_id": health["recognition_experiment"]},
                        "snapshot_root": str(snapshot), "python": python, "database": str(database)}
            receipt["legacy_migration"] = {"backup": previous, "previous_health": health,
                                          "source": "operator-confirmed prior service; migration fallback only"}
    require(args.adopt_legacy_pid is None or listening is not None,
            "the supplied legacy PID is no longer listening")
    receipt["stage"] = "service_verification"
    receipt["service"] = switch_service(controller, running, previous, candidate, active_path, receipt)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="HEAD", help="commit or ref to release")
    parser.add_argument("--snapshot-root", type=Path, required=True, help="frozen backtest snapshot")
    parser.add_argument("--workers", type=int, choices=(1, 2, 4, 6, 8, 10), default=8)
    parser.add_argument("--manifest", type=Path, help="reuse matching successful run-manifest.json")
    parser.add_argument("--force-backtest", action="store_true",
                        help="run a fresh 1,000-account backtest even when the backend is unchanged")
    parser.add_argument("--state-dir", type=Path, default=REPO / "state" / "market-releases")
    parser.add_argument("--timeout", type=int, default=60, help="per-operation health or small scan timeout in seconds")
    parser.add_argument("--adopt-legacy-pid", type=int, help="explicitly replace the initial unmanaged serve.py listener")
    parser.add_argument("--legacy-commit", help="exact old service commit for an initial rollback fallback")
    args = parser.parse_args(argv)
    if (args.adopt_legacy_pid is None) != (args.legacy_commit is None):
        parser.error("--adopt-legacy-pid and --legacy-commit must be supplied together")
    if args.force_backtest and args.manifest is not None:
        parser.error("--force-backtest cannot be combined with --manifest")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    release_root = args.state_dir.resolve()
    release_root.mkdir(parents=True, exist_ok=True)
    with (release_root / "release.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("another local release is already running", file=sys.stderr)
            return 1
        artifact_dir = release_root / "runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:8])
        artifact_dir.mkdir(parents=True)
        receipt_path = artifact_dir / "release-receipt.json"
        receipt = {"status": "running", "stage": "backtest_gate", "receipt": str(receipt_path)}
        write_json(receipt_path, receipt)
        try:
            perform_release(args, release_root, artifact_dir, receipt)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError, ReleaseError, KeyboardInterrupt) as error:
            receipt.update(status="failed", error=str(error))
        else:
            receipt.update(status="passed", stage="complete")
        write_json(receipt_path, receipt)
        summary = {
            "status": receipt["status"],
            "commit": receipt.get("commit"),
            "service_pid": (receipt.get("service") or {}).get("pid"),
            "scan_job_id": receipt.get("scan_job_id"),
            "receipt": str(receipt_path),
        }
        if receipt.get("error"):
            summary["error"] = receipt["error"]
        print(json.dumps(summary, ensure_ascii=False))
        return 0 if receipt["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
