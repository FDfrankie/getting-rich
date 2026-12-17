"""Unit tests for P394 state_paths and repositories defensive guards."""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from data_persistence.repositories import SQLiteRepository, _sanitize_json_payload
from data_persistence.state_paths import (
    backup_sqlite_to_drive,
    is_cloud_synced_path,
    resolve_sqlite_path,
)


class TestP394StatePathsAndRepositoriesGuard(unittest.TestCase):
    def test_is_cloud_synced_path_handles_none_and_blank(self) -> None:
        self.assertFalse(is_cloud_synced_path(None))
        self.assertFalse(is_cloud_synced_path(""))
        self.assertFalse(is_cloud_synced_path("   "))
        self.assertTrue(is_cloud_synced_path(Path("My Drive") / "quant" / "state.db"))

    def test_resolve_sqlite_path_guards_dot_filename_and_blank_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            local_dir = base / "local_state"
            legacy = base / "legacy_state.db"
            resolved = resolve_sqlite_path("", "..", legacy, local_state_dir=local_dir)
            self.assertEqual(Path(resolved), local_dir / "legacy_state.db")

    def test_backup_sqlite_to_drive_guards_empty_backup_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_db = Path(tmp) / "src.db"
            conn = sqlite3.connect(str(src_db))
            conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
            conn.commit()
            conn.close()
            self.assertIsNone(backup_sqlite_to_drive(src_db, ""))
            self.assertIsNone(backup_sqlite_to_drive(src_db, "   "))
            self.assertIsNone(backup_sqlite_to_drive(src_db, None))

    def test_sanitize_json_payload_handles_bytes_path_datetime_and_nan(self) -> None:
        dt = datetime(2026, 12, 17, 6, 0, 0, tzinfo=timezone.utc)
        out = _sanitize_json_payload(
            {
                "raw": b"abc\xff",
                "path": Path("alpha") / "state.db",
                "ts": dt,
                "bad": float("nan"),
            }
        )
        self.assertEqual(out["raw"], "abc\ufffd")
        self.assertEqual(Path(out["path"]), Path("alpha") / "state.db")
        self.assertEqual(out["ts"], dt.isoformat())
        self.assertIsNone(out["bad"])

    def test_sqlite_repository_guards_empty_path_and_non_mapping_payloads(self) -> None:
        with self.assertRaises(ValueError):
            SQLiteRepository("")
        with self.assertRaises(ValueError):
            SQLiteRepository("   ")
        with self.assertRaises(ValueError):
            SQLiteRepository(None)

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "repo.db"
            repo = SQLiteRepository(db_path)

            with self.assertRaises(ValueError):
                repo.upsert_alpha(["not-a-mapping"])

            row = repo.upsert_alpha(
                {
                    "expression": "rank(close / open)",
                    "utility_components": ["invalid", "list"],
                    "sharpe": 2.1,
                }
            )
            self.assertEqual(row["utility_components_json"], "{}")
            self.assertFalse(row["idempotent_duplicate"])

            event_id = repo.record_audit_event(
                "TEST_EVENT",
                "unit_test",
                "entity_1",
                None,
                "ACTIVE",
                "non-mapping payload guard",
                payload="raw-string-payload",
            )
            self.assertTrue(bool(event_id))
            with closing(sqlite3.connect(str(db_path))) as conn:
                saved = conn.execute(
                    "SELECT payload_json FROM audit_events WHERE event_id = ?",
                    (event_id,),
                ).fetchone()
            self.assertIsNotNone(saved)
            self.assertEqual(json.loads(saved[0]), {"raw": "raw-string-payload"})


if __name__ == "__main__":
    unittest.main()
