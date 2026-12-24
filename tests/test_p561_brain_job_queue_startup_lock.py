from __future__ import annotations

import sqlite3
from pathlib import Path

from worldquant_brain.brain_job_queue import BrainJobQueue


class _DummyClient:
    pass


def test_brain_job_queue_init_skips_write_lock_when_schema_current(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SQLITE_JOURNAL_MODE", "WAL")
    db_file = tmp_path / "vault.db"
    BrainJobQueue(_DummyClient(), db_path=str(db_file))

    with sqlite3.connect(str(db_file)) as conn:
        conn.execute(
            "INSERT INTO brain_jobs (job_id, simulation_key, expression, settings_json, status, created_at, queued_at) "
            "VALUES ('j1', 'k1', 'rank(close)', '{}', 'COMPLETED', '2026-12-23T00:00:00Z', '2026-12-23T00:00:00Z')"
        )
        conn.commit()

    executed_sql: list[str] = []
    orig_connect = sqlite3.connect

    def _tracing_connect(*args, **kwargs):
        c = orig_connect(*args, **kwargs)
        c.set_trace_callback(lambda s: executed_sql.append(str(s).strip()))
        return c

    monkeypatch.setattr(sqlite3, "connect", _tracing_connect)
    q2 = BrainJobQueue(_DummyClient(), db_path=str(db_file))
    assert q2 is not None
    write_prefixes = ("CREATE ", "ALTER ", "UPDATE ", "INSERT ", "DELETE ", "DROP ")
    write_sqls = [s for s in executed_sql if s.upper().startswith(write_prefixes)]
    assert write_sqls == [], f"Unexpected write SQL during steady-state init: {write_sqls}"


def test_brain_job_queue_backfills_only_null_queued_at(tmp_path: Path) -> None:
    db_file = tmp_path / "vault_null.db"
    BrainJobQueue(_DummyClient(), db_path=str(db_file))

    with sqlite3.connect(str(db_file)) as conn:
        conn.execute(
            "INSERT INTO brain_jobs (job_id, simulation_key, expression, settings_json, status, created_at, queued_at) "
            "VALUES ('j_null', 'k_null', 'rank(close)', '{}', 'QUEUED', '2026-12-23T01:00:00Z', NULL)"
        )
        conn.execute(
            "INSERT INTO brain_jobs (job_id, simulation_key, expression, settings_json, status, created_at, queued_at) "
            "VALUES ('j_set', 'k_set', 'rank(open)', '{}', 'QUEUED', '2026-12-23T01:00:00Z', '2026-12-23T02:00:00Z')"
        )
        conn.commit()

    BrainJobQueue(_DummyClient(), db_path=str(db_file))
    with sqlite3.connect(str(db_file)) as conn:
        rows = dict(conn.execute("SELECT job_id, queued_at FROM brain_jobs").fetchall())
    assert rows["j_null"] == "2026-12-23T01:00:00Z"
    assert rows["j_set"] == "2026-12-23T02:00:00Z"
