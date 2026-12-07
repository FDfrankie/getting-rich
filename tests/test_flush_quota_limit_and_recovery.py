"""Tests for IS-check limit= vs quota detection in flush_daily_candidates and cookie-safe recovery."""

from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from worldquant_brain.alpha_vault import AlphaVault
from worldquant_brain.brain_client import BrainClient


def _make_offline_client(db_path: Path) -> BrainClient:
    c = BrainClient(email="", password="")
    c._quota_db = lambda: str(db_path)  # type: ignore[method-assign]
    c._sync_vault_exports = lambda: None  # type: ignore[method-assign]
    return c


def _seed_pending(db_path: Path, rows: list[tuple[str, str, float, float, float]]) -> None:
    AlphaVault(str(db_path))
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS brain_candidate_pool ("
            "alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, sharpe REAL NOT NULL, "
            "fitness REAL NOT NULL, turnover REAL NOT NULL, margin REAL NOT NULL, "
            "score REAL NOT NULL, candidate_date TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'PENDING', "
            "created_at TEXT NOT NULL)"
        )
        for aid, expr, sh, fit, sc in rows:
            conn.execute(
                "INSERT INTO brain_candidate_pool "
                "(alpha_id, expression, sharpe, fitness, turnover, margin, score, candidate_date, status, created_at) "
                "VALUES (?, ?, ?, ?, 0.12, 0.002, ?, '2026-12-07', 'PENDING', '2026-12-07T00:00:00+00:00')",
                (aid, expr, sh, fit, sc),
            )
        conn.commit()
    finally:
        conn.close()


class FlushQuotaLimitAndRecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._env_patch = patch.dict(
            os.environ,
            {
                "BRAIN_AUTO_SUBMIT_ENABLED": "true",
                "BRAIN_RESERVE_PROTECT_ENABLED": "false",
                "BRAIN_MAX_DAILY_SUBMISSIONS": "4",
                "BRAIN_ROLLOUT_DAILY_CAP": "4",
            },
        )
        self._env_patch.start()

    def tearDown(self) -> None:
        self._env_patch.stop()

    def test_is_check_limit_string_prunes_bad_alpha_and_continues_to_good_alpha(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_path = Path(tmp) / "vault.db"
            _seed_pending(
                db_path,
                [
                    ("BAD_IS", "rank(close)", 4.5, 20.0, 99.0),
                    ("GOOD_OK", "rank(ts_delta(volume, 5))", 2.1, 2.3, 80.0),
                ],
            )
            c = _make_offline_client(db_path)
            calls: list[str] = []

            def fake_submit(aid: str, **kwargs):
                calls.append(aid)
                if aid == "BAD_IS":
                    return {
                        "success": False,
                        "status": "SUBMISSION_CHECK_FAILED",
                        "alpha_id": aid,
                        "error": (
                            "未通過 WorldQuant BRAIN 提交前檢核: "
                            "Official IS-Check failed: CONCENTRATED_WEIGHT=FAIL (value=0.5, limit=0.1), "
                            "LOW_2Y_SHARPE=FAIL (value=0.0, limit=1.58)"
                        ),
                    }
                return {"success": True, "status": "SUBMITTED", "alpha_id": aid, "region": "USA"}

            c.submit_alpha = fake_submit  # type: ignore[method-assign]
            res = c.flush_daily_candidates(day_str="2026-12-08", max_daily_submissions=2)

            self.assertEqual(calls, ["BAD_IS", "GOOD_OK"])
            self.assertEqual(len(res), 2)
            self.assertTrue(res[1]["success"])

            conn = sqlite3.connect(str(db_path))
            try:
                statuses = dict(
                    conn.execute("SELECT alpha_id, status FROM brain_candidate_pool").fetchall()
                )
            finally:
                conn.close()
            self.assertEqual(statuses["BAD_IS"], "FAILED_CHECKS")
            self.assertEqual(statuses["GOOD_OK"], "SUBMITTED")

    def test_real_regular_submission_quota_keeps_pending_and_breaks(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_path = Path(tmp) / "vault.db"
            _seed_pending(
                db_path,
                [
                    ("FIRST", "rank(close)", 2.2, 2.5, 90.0),
                    ("SECOND", "rank(ts_delta(volume, 5))", 2.1, 2.3, 80.0),
                ],
            )
            c = _make_offline_client(db_path)
            calls: list[str] = []

            def fake_submit(aid: str, **kwargs):
                calls.append(aid)
                return {
                    "success": False,
                    "status": "SUBMISSION_CHECK_FAILED",
                    "alpha_id": aid,
                    "error": "未通過 WorldQuant BRAIN 提交前檢核: Official IS-Check failed: REGULAR_SUBMISSION=FAIL (value=4, limit=4)",
                }

            c.submit_alpha = fake_submit  # type: ignore[method-assign]
            res = c.flush_daily_candidates(day_str="2026-12-08", max_daily_submissions=4)

            self.assertEqual(calls, ["FIRST"])
            self.assertTrue(res[0].get("retryable"))

            conn = sqlite3.connect(str(db_path))
            try:
                statuses = dict(
                    conn.execute("SELECT alpha_id, status FROM brain_candidate_pool").fetchall()
                )
            finally:
                conn.close()
            self.assertEqual(statuses["FIRST"], "PENDING")
            self.assertEqual(statuses["SECOND"], "PENDING")

    def test_already_submitted_rejection_marks_submitted_and_continues(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_path = Path(tmp) / "vault.db"
            _seed_pending(
                db_path,
                [
                    ("ALREADY1", "rank(close)", 2.5, 2.6, 95.0),
                    ("NEXT1", "rank(ts_delta(volume, 5))", 2.1, 2.3, 80.0),
                ],
            )
            c = _make_offline_client(db_path)
            calls: list[str] = []

            def fake_submit(aid: str, **kwargs):
                calls.append(aid)
                if aid == "ALREADY1":
                    return {
                        "success": False,
                        "status": "SUBMISSION_CHECK_FAILED",
                        "alpha_id": aid,
                        "error": "Official IS-Check failed: ALREADY_SUBMITTED=FAIL",
                    }
                return {"success": True, "status": "SUBMITTED", "alpha_id": aid, "region": "USA"}

            c.submit_alpha = fake_submit  # type: ignore[method-assign]
            c.flush_daily_candidates(day_str="2026-12-08", max_daily_submissions=2)

            self.assertEqual(calls, ["ALREADY1", "NEXT1"])
            conn = sqlite3.connect(str(db_path))
            try:
                statuses = dict(
                    conn.execute("SELECT alpha_id, status FROM brain_candidate_pool").fetchall()
                )
            finally:
                conn.close()
            self.assertEqual(statuses["ALREADY1"], "SUBMITTED")
            self.assertEqual(statuses["NEXT1"], "SUBMITTED")

    def test_consec_fail_recovery_preserves_live_session_cookie_check(self) -> None:
        src = Path("worldquant_brain/miner_service.py").read_text(encoding="utf-8")
        self.assertIn("non_auth_recoveries", src)
        self.assertIn("/users/self", src)
        self.assertIn("keeping persisted cookies", src)


if __name__ == "__main__":
    unittest.main()
