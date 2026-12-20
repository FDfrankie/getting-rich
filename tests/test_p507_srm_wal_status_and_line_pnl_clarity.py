from __future__ import annotations

import sqlite3
from pathlib import Path

from quant_core.srm_maintenance import run_srm_maintenance


def test_srm_maintenance_reports_ok_on_clean_dbs(tmp_path: Path) -> None:
    sdir = tmp_path / "state"
    rdir = tmp_path / "runtime"
    sdir.mkdir(parents=True)
    rdir.mkdir(parents=True)
    for name in ("system_state.db", "ev_priority_queue.db"):
        conn = sqlite3.connect(str(sdir / name))
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
        conn.commit()
        conn.close()
    res = run_srm_maintenance(sdir, rdir, wal_warn_mb=32.0)
    assert res["ok"] is True
    assert res["alerts"] == []
    assert res["databases"]["system_state.db"]["checkpoint_status"] == "TRUNCATED"


def test_srm_maintenance_busy_deferred_ok_when_wal_small(tmp_path: Path) -> None:
    sdir = tmp_path / "state"
    rdir = tmp_path / "runtime"
    sdir.mkdir(parents=True)
    rdir.mkdir(parents=True)
    dbp = sdir / "system_state.db"
    conn = sqlite3.connect(str(dbp))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, val TEXT)")
    conn.execute("INSERT INTO t (val) VALUES ('hello')")
    conn.commit()
    conn.execute("BEGIN")
    conn.execute("SELECT * FROM t").fetchall()
    res = run_srm_maintenance(sdir, rdir, wal_warn_mb=32.0)
    conn.close()
    assert res["databases"]["system_state.db"]["wal_after_mb"] < 32.0
    assert res["ok"] is True
    assert res["alerts"] == []
