from __future__ import annotations

import gc
import math
import os
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

from data_persistence.database_migration import DatabaseMigrationManager, _replace_with_retry
from data_persistence.state_paths import backup_sqlite_to_drive, resolve_sqlite_path
from web_ui.auth import AuthManager, Role


class TestP323AuthAndStatePersistenceHardening(unittest.TestCase):
    def test_auth_manager_rejects_empty_username_and_nan_expiry(self) -> None:
        mgr = AuthManager(secret_key="   ")
        self.assertGreaterEqual(len(mgr.secret_key), 32)
        with self.assertRaises(ValueError):
            mgr.create_session("   ", role=Role.OPERATOR)
        sid = mgr.create_session("  alice  ", role=Role.OPERATOR, ttl=3600)
        sess = mgr.get_session(sid)
        self.assertIsNotNone(sess)
        self.assertEqual(sess["username"], "alice")
        mgr.sessions[sid]["expires_at"] = math.nan
        self.assertIsNone(mgr.get_session(sid))

    def test_state_paths_ignores_empty_local_dir_and_nonfile_backup(self) -> None:
        td = tempfile.mkdtemp(prefix="p323_sp_")
        old_state_dir = os.environ.pop("QUANT_LOCAL_STATE_DIR", None)
        old_db_env = os.environ.pop("UNSET_P323_DB_ENV", None)
        try:
            root = Path(td)
            legacy = root / "legacy.db"
            res = resolve_sqlite_path("UNSET_P323_DB_ENV", "app.db", legacy, local_state_dir="   ")
            self.assertEqual(Path(res), legacy)

            env_dir = root / "env_state"
            os.environ["QUANT_LOCAL_STATE_DIR"] = str(env_dir)
            res_env = resolve_sqlite_path("UNSET_P323_DB_ENV", "app.db", legacy, local_state_dir="   ")
            self.assertEqual(Path(res_env), env_dir / "app.db")

            self.assertIsNone(backup_sqlite_to_drive("", root))
            self.assertIsNone(backup_sqlite_to_drive(root, root))
        finally:
            if old_state_dir is None:
                os.environ.pop("QUANT_LOCAL_STATE_DIR", None)
            else:
                os.environ["QUANT_LOCAL_STATE_DIR"] = old_state_dir
            if old_db_env is None:
                os.environ.pop("UNSET_P323_DB_ENV", None)
            else:
                os.environ["UNSET_P323_DB_ENV"] = old_db_env
            gc.collect()
            shutil.rmtree(td, ignore_errors=True)

    def test_database_migration_backup_restore_and_retry_guards(self) -> None:
        td = tempfile.mkdtemp(prefix="p323_dm_")
        try:
            root = Path(td)
            src = root / "a.txt"
            dst = root / "b.txt"
            src.write_text("ok", encoding="utf-8")
            _replace_with_retry(str(src), str(dst), attempts=True, base_delay=-1.0)
            self.assertEqual(dst.read_text(encoding="utf-8"), "ok")

            db_path = root / "main.db"
            conn = sqlite3.connect(str(db_path))
            conn.execute("CREATE TABLE t (x INT)")
            conn.execute("INSERT INTO t VALUES (42)")
            conn.commit()
            conn.close()

            mgr = DatabaseMigrationManager(db_path=str(db_path), backup_dir=str(root / "bkp"))
            bkp_file = mgr.backup_database(prefix="p323")
            self.assertTrue(Path(bkp_file).is_file())
            with self.assertRaises(FileNotFoundError):
                mgr.restore_database(str(root / "bkp"))
        finally:
            gc.collect()
            shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
