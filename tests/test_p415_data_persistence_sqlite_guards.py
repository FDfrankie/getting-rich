from __future__ import annotations

import sqlite3
import sys
import types
from pathlib import Path

import pytest

from data_persistence import repositories, state_paths


def test_state_paths_overflow_guards(tmp_path: Path) -> None:
    assert state_paths._P415_STATE_PATHS_OVERFLOW_GUARD is True
    src = tmp_path / "src.txt"
    dst = tmp_path / "dst.txt"
    src.write_text("ok", encoding="utf-8")
    state_paths._replace_with_retry(src, dst, attempts=10**400, base_delay=10**400)
    assert dst.read_text(encoding="utf-8") == "ok"
    db_src = tmp_path / "a.db"
    db_dst = tmp_path / "b.db"
    conn = sqlite3.connect(str(db_src))
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
    conn.commit()
    conn.close()
    state_paths._atomic_sqlite_backup(db_src, db_dst, timeout=10**400)
    assert db_dst.is_file()


def test_repositories_overflow_and_owner_validation(tmp_path: Path) -> None:
    assert repositories._P415_REPOSITORIES_GUARD is True
    assert repositories._safe_db_float(10**400) is None
    assert repositories._safe_db_float("3.25") == pytest.approx(3.25)
    repo = repositories.SQLiteRepository(tmp_path / "repo.db")
    with pytest.raises(ValueError, match="owner must not be empty"):
        repo.acquire_advisory_lock("ns", "k", "   ")
    with pytest.raises(ValueError, match="owner must not be empty"):
        repo.acquire_advisory_lock("ns", "k", None)
    assert repo.acquire_advisory_lock("ns", "k", " worker_1 ") is True
    assert repo.acquire_advisory_lock("ns", "k", "worker_2") is False
    repo.release_advisory_lock("ns", "k", "worker_1")
    assert repo.acquire_advisory_lock("ns", "k", "worker_2") is True


def test_database_migration_path_and_self_restore_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if "data_persistence.gdrive_sync" not in sys.modules:
        stub_sync = types.ModuleType("data_persistence.gdrive_sync")
        import threading
        stub_sync._DB_LOCK = threading.Lock()
        stub_sync.DATA_DIR = str(tmp_path)
        stub_sync.BACKUP_DIR = str(tmp_path / "backups")
        stub_sync.STATE_DB_PATH = str(tmp_path / "system_state.db")
        monkeypatch.setitem(sys.modules, "data_persistence.gdrive_sync", stub_sync)
    if "worldquant_brain.sqlite_resilience" not in sys.modules:
        stub_res = types.ModuleType("worldquant_brain.sqlite_resilience")
        stub_res.ensure_schema_from_ddl = lambda conn, ddl: None
        monkeypatch.setitem(sys.modules, "worldquant_brain.sqlite_resilience", stub_res)
    from data_persistence import database_migration
    assert database_migration._P415_DB_MIGRATION_GUARD is True
    src = tmp_path / "m_src.txt"
    dst = tmp_path / "m_dst.txt"
    src.write_text("m", encoding="utf-8")
    database_migration._replace_with_retry(str(src), str(dst), attempts=10**400, base_delay=10**400)
    assert dst.read_text(encoding="utf-8") == "m"
    db_path = tmp_path / "state.db"
    backup_dir = tmp_path / "backups"
    with pytest.raises(ValueError, match="db_path must not be empty"):
        database_migration.DatabaseMigrationManager(db_path="   ", backup_dir=str(backup_dir))
    mgr = database_migration.DatabaseMigrationManager(db_path=db_path, backup_dir=backup_dir)
    assert mgr.db_path == str(db_path)
    conn = mgr.get_connection()
    conn.execute("CREATE TABLE demo (id INTEGER PRIMARY KEY)")
    conn.commit()
    conn.close()
    backup_file = mgr.backup_database(prefix="p415")
    assert backup_file != ""
    assert Path(backup_file).is_file()
    assert mgr.restore_database(Path(backup_file)) is True
    assert mgr.restore_database(db_path) is True
    assert mgr.restore_database("") is False
