from __future__ import annotations

from pathlib import Path
import sqlite3
from unittest.mock import patch

from worldquant_brain.alpha_vault import AlphaVault
from worldquant_brain.sqlite_resilience import managed_connection, open_sqlite_wal


def test_open_sqlite_wal_retries_on_locked_then_succeeds(tmp_path: Path) -> None:
    db_file = tmp_path / "vault_wal.db"
    real_connect = sqlite3.connect
    calls = {"n": 0}

    def flaky_connect(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] < 3:
            raise sqlite3.OperationalError("database is locked")
        return real_connect(*args, **kwargs)

    with patch("worldquant_brain.sqlite_resilience.sqlite3.connect", side_effect=flaky_connect):
        with patch("worldquant_brain.sqlite_resilience.time.sleep", return_value=None):
            conn = open_sqlite_wal(db_file, timeout=1.0, max_retries=4, base_delay=0.001)
    try:
        assert calls["n"] == 3
        assert conn.execute("SELECT 1").fetchone()[0] == 1
    finally:
        conn.close()


def test_managed_connection_retries_commit_and_begin_on_locked(tmp_path: Path) -> None:
    db_file = tmp_path / "managed_retry.db"
    with managed_connection(str(db_file), immediate_write=True) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS items (id INTEGER PRIMARY KEY, val TEXT)")

    real_connect = sqlite3.connect
    calls = {"n": 0}

    def flaky_connect(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise sqlite3.OperationalError("database is locked")
        return real_connect(*args, **kwargs)

    with patch("worldquant_brain.sqlite_resilience.sqlite3.connect", side_effect=flaky_connect):
        with patch("worldquant_brain.sqlite_resilience.time.sleep", return_value=None):
            with managed_connection(str(db_file), immediate_write=True, max_retries=3, base_delay=0.001) as conn:
                conn.execute("INSERT INTO items (val) VALUES (?)", ("ok",))
    assert calls["n"] == 2
    with managed_connection(str(db_file)) as conn:
        rows = conn.execute("SELECT val FROM items").fetchall()
    assert rows == [("ok",)]


def test_alpha_vault_managed_conn_retries_locked_and_persists_alpha(tmp_path: Path) -> None:
    db_file = tmp_path / "alpha_vault.db"
    vault = AlphaVault(db_path=str(db_file))
    real_open = open_sqlite_wal
    calls = {"n": 0}

    def flaky_open(path, *, timeout=30.0, max_retries=5, base_delay=0.08):
        calls["n"] += 1
        if calls["n"] < 3:
            raise sqlite3.OperationalError("database is locked")
        return real_open(path, timeout=timeout, max_retries=max_retries, base_delay=base_delay)

    with patch("worldquant_brain.sqlite_resilience.open_sqlite_wal", side_effect=flaky_open):
        with patch("time.sleep", return_value=None):
            with vault._managed_conn(immediate_write=True) as conn:
                row = conn.execute("SELECT COUNT(*) FROM alphas").fetchone()
                assert row is not None
    assert calls["n"] == 3
