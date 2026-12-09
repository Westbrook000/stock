from caisen.store import create_scan_run, query_scan_results, save_scan_result, connect


def test_scan_storage_only_keeps_visible_patterns(monkeypatch, tmp_path):
    monkeypatch.setenv("CAISEN_DB", str(tmp_path / "state.sqlite3"))
    create_scan_run("scan", {}, total=1)
    daily = {"pattern_id":"signal","pattern_type":"w_bottom","timeframe":"1d","state":"confirmed"}
    weekly = {"pattern_id":"weekly","pattern_type":"triangle_bottom","timeframe":"1w","state":"forming"}
    save_scan_result("scan", 0, {"code":"000123","kind":"stock","action":"CONSIDER_BUY",
        "selected_plan":{"pattern_id":"signal","timeframe":"1d"},
        "patterns":[daily,weekly,dict(daily,state="invalidated",pattern_type="bull_flag")],
        "main_structure_events":[{"evidence":"x"*100000}],
        "mini_bars":[{"open":1,"close":2,"low":1,"high":2}]*48})
    rows, total = query_scan_results("scan", pattern_types=["w_bottom"],timeframes=["1d"])
    assert total == 1 and len(rows[0]["patterns"]) == 2
    assert query_scan_results("scan",pattern_types=["bull_flag"])[1] == 0
    assert query_scan_results("scan",pattern_types=["w_bottom"], timeframes=["1w"])[1] == 0
    with connect() as db:
        pats, payload = db.execute("SELECT patterns_json,payload_json FROM scan_results").fetchone()
    assert len(payload) < 1000 and "patterns" not in payload and "mini_bars" not in payload
    assert "evidence" not in pats and "pattern_id" not in pats


def test_scan_summary_keeps_compact_breakout_lifecycle_for_each_shape_and_period():
    from caisen.scan_summary import representative_patterns

    daily_flag = {"pattern_id": "flag-d", "pattern_type": "bull_flag", "timeframe": "1d",
        "state": "forming", "formed_at": "2026-12-01", "evidence": [
            {"code": "flag_lifecycle", "value": {"state": "waiting_confirmation",
                "attempt_started_at": "2026-12-08", "frozen_boundary": 10.2,
                "atr14_previous": 0.3, "required_close": 10.5,
                "events": [{"kind": "attempt_started", "date": "2026-12-08",
                    "boundary": 10.2, "required_close": 10.5},
                    {"kind": "confirmed", "date": "2026-12-09", "close": 10.7}]}}]}
    weekly_triangle = {"pattern_id": "triangle-w", "pattern_type": "triangle_top", "timeframe": "1w",
        "state": "forming", "formed_at": "2026-11-01", "evidence": [
            {"code": "triangle_breakout_attempt", "value": {"state": "waiting", "events": [
                {"kind": "attempt_started", "date": "2026-12-07", "boundary": 20.0,
                    "atr14_previous": 0.6, "required_close": 20.6}]}}]}
    representatives = list(representative_patterns({"patterns": [daily_flag, weekly_triangle]}, by_type=True))

    assert [(p["pattern_type"], p["timeframe"]) for p in representatives] == [
        ("bull_flag", "1d"), ("triangle_top", "1w")]
    assert [(p["pattern_id"], p["decision_pattern"]) for p in representatives] == [
        ("flag-d", False), ("triangle-w", False)]
    legacy = list(representative_patterns({"patterns": [daily_flag]}))
    assert "pattern_id" not in legacy[0] and "decision_pattern" not in legacy[0]
    flag = representatives[0]["breakout_attempt"]
    assert flag == {"state": "waiting_confirmation", "started_at": "2026-12-08",
        "boundary": 10.2, "atr14_previous": 0.3, "required_close": 10.5,
        "confirmed_at": "2026-12-09",
        "events": [{"kind": "attempt_started", "date": "2026-12-08", "boundary": 10.2,
            "required_close": 10.5}, {"kind": "confirmed", "date": "2026-12-09", "close": 10.7}]}
    assert representatives[1]["breakout_attempt"]["required_close"] == 20.6
    assert all("evidence" not in pattern for pattern in representatives)


def test_offline_migration_preserves_rank_and_is_repeatable(tmp_path, monkeypatch):
    import json
    import sqlite3

    from scripts.migrate_scan_summaries import migrate
    from caisen.store import update_scan_run

    source, target, second = (tmp_path / name for name in ("old.db", "new.db", "second.db"))
    monkeypatch.setenv("CAISEN_DB", str(source))
    create_scan_run("scan", {"timeframes": ["1d", "1w"]}, total=2)
    update_scan_run("scan", status="completed", scanned=2)
    old = {"code": "100002", "name": "样本", "kind": "etf", "category": "equity",
           "action": "WATCH", "latest_date": "2026-11-20", "latest_close": 1.23,
           "patterns": [{"pattern_type": "w_bottom", "state": "forming", "timeframe": "1d",
                         "pattern_id": "p", "formed_at": "2026-10-01"}],
           "watch": [{"timeframe": "1d", "pattern_id": "p", "distance_atr": 2.1}],
           "main_structure_events": [{"evidence": "x" * 10000}]}
    with connect() as db:
        db.execute("""INSERT INTO scan_results(run_id,ordinal,code,kind,name,category,action,payload_json)
                      VALUES(?,?,?,?,?,?,?,?)""",
                   ("scan", 0, old["code"], old["kind"], old["name"], old["category"],
                    old["action"], json.dumps(old)))
        db.execute("INSERT INTO backtests(backtest_id,payload) VALUES('b','{}')")
    save_scan_result("scan", 1, dict(old, code="100001", action="WAIT"))
    original = source.read_bytes()
    first = migrate(source, target)
    assert migrate(target, second)["scan"] == first["scan"]
    assert source.read_bytes() == original
    monkeypatch.setenv("CAISEN_DB", str(target))
    rows, total = query_scan_results("scan")
    assert total == 2
    assert [row["code"] for row in rows] == ["100002", "100001"]
    assert query_scan_results("scan", action="WATCH", kind="etf", pattern_types=["w_bottom"],
                              timeframes=["1d"])[1] == 1
    assert "main_structure_events" not in rows[0]
    with sqlite3.connect(target) as db:
        assert db.execute("SELECT backtest_id FROM backtests").fetchall() == [("b",)]


def test_offline_migration_refuses_active_source_and_existing_target(tmp_path, monkeypatch):
    import pytest

    from scripts.migrate_scan_summaries import migrate

    source, target = tmp_path / "old.db", tmp_path / "new.db"
    monkeypatch.setenv("CAISEN_DB", str(source))
    create_scan_run("active", {}, total=2)
    before = source.read_bytes()
    with pytest.raises(RuntimeError, match="active task"):
        migrate(source, target)
    assert source.read_bytes() == before
    with pytest.raises(FileExistsError):
        migrate(source, target)


def test_store_uses_beijing_time_and_migrates_legacy_utc_once(tmp_path, monkeypatch):
    import json
    import sqlite3
    from datetime import datetime
    from caisen.store import BEIJING_TZ, get_scan_run, update_scan_run

    db_file = tmp_path / "tz.sqlite3"
    monkeypatch.setenv("CAISEN_DB", str(db_file))

    # 1) New scan_runs store Beijing Time (not UTC)
    create_scan_run("bj_run", {}, total=1)
    update_scan_run("bj_run", status="completed", scanned=1)
    run = get_scan_run("bj_run")
    bj_now = datetime.now(BEIJING_TZ).replace(tzinfo=None)
    created_dt = datetime.strptime(run["created_at"], "%Y-%m-%d %H:%M:%S")
    assert abs((bj_now - created_dt).total_seconds()) < 10

    # 2) Legacy user_version=1 DB with UTC timestamps migrates +8h exactly once
    legacy_db = tmp_path / "legacy_utc.sqlite3"
    with sqlite3.connect(legacy_db) as raw:
        raw.executescript("""
            CREATE TABLE scan_runs(
                run_id TEXT PRIMARY KEY, status TEXT NOT NULL, params_json TEXT NOT NULL,
                progress REAL NOT NULL DEFAULT 0, scanned INTEGER NOT NULL DEFAULT 0,
                total INTEGER NOT NULL DEFAULT 0, inventory_json TEXT NOT NULL DEFAULT '{}',
                rule_version TEXT, app_version TEXT, error TEXT,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE jobs(job_id TEXT PRIMARY KEY, status TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT);
            PRAGMA user_version=1;
        """)
        raw.execute(
            "INSERT INTO scan_runs(run_id,status,params_json,progress,scanned,total,inventory_json,created_at,updated_at) "
            "VALUES('r1','completed','{}',1.0,1,1,?,'2026-12-06 15:07:36','2026-12-06 15:15:00')",
            (json.dumps({"inventory_at": "2026-12-06T15:15:00+00:00"}),),
        )
        raw.execute(
            "INSERT INTO jobs(job_id,status,payload,created_at) VALUES('j1','completed',?,'2026-12-06 15:07:36')",
            (json.dumps({"created_at": "2026-12-06T15:07:36+00:00", "inventory": {"inventory_at": "2026-12-06T15:15:00+00:00"}}),),
        )

    monkeypatch.setenv("CAISEN_DB", str(legacy_db))
    migrated = get_scan_run("r1")
    assert migrated["created_at"] == "2026-12-06 23:07:36"
    assert migrated["updated_at"] == "2026-12-06 23:15:00"
    assert migrated["inventory"]["inventory_at"] == "2026-12-06T23:15:00+08:00"

    # Reconnecting must NOT shift a second time
    again = get_scan_run("r1")
    assert again["created_at"] == "2026-12-06 23:07:36"
    with connect() as db:
        j_row = db.execute("SELECT created_at, payload FROM jobs WHERE job_id='j1'").fetchone()
        assert j_row["created_at"] == "2026-12-06 23:07:36"
        j_payload = json.loads(j_row["payload"])
        assert j_payload["created_at"] == "2026-12-06 23:07:36"
        assert j_payload["inventory"]["inventory_at"] == "2026-12-06T23:15:00+08:00"

