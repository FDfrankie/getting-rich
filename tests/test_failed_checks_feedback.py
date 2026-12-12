"""Unit tests for failed_checks_exporter."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from worldquant_brain.failed_checks_exporter import (
    export_failed_checks_feedback,
    triage_stale_pending,
)


def _make_mock_db(db_path: Path) -> None:
    now = datetime.now(timezone.utc)
    old_ts = (now - timedelta(hours=120)).isoformat()
    fresh_ts = (now - timedelta(hours=2)).isoformat()
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE brain_candidate_pool (
                alpha_id TEXT PRIMARY KEY,
                status TEXT,
                region TEXT,
                expression TEXT,
                sharpe REAL,
                fitness REAL,
                turnover REAL,
                margin REAL,
                fail_reason TEXT,
                created_at TEXT,
                updated_at TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO brain_candidate_pool VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("FAIL001", "FAILED_CHECKS", "ASI", "rank(close)", 1.78, 1.03, 0.20, 0.00067, "CONCENTRATED_WEIGHT; LOW_2Y_SHARPE", fresh_ts, fresh_ts),
        )
        conn.execute(
            "INSERT INTO brain_candidate_pool VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("FAIL002", "FAILED_CORR", "EUR", "rank(open)", 2.10, 1.25, 0.15, 0.00090, "PROD_CORRELATION=0.81", fresh_ts, fresh_ts),
        )
        conn.execute(
            "INSERT INTO brain_candidate_pool VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("STALE01", "PENDING", "USA", "rank(cap)", 2.82, 2.40, 0.14, 0.00144, "CONCENTRATED_WEIGHT", old_ts, old_ts),
        )
        conn.execute(
            "INSERT INTO brain_candidate_pool VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("FRESH01", "PENDING", "JPN", "rank(volume)", 1.52, 2.45, 0.03, 0.01899, "", fresh_ts, fresh_ts),
        )
        conn.commit()


def test_export_and_triage(tmp_path: Path) -> None:
    db_path = tmp_path / "alpha_vault.db"
    out_json = tmp_path / "failed_checks_feedback.json"
    _make_mock_db(db_path)

    rep = export_failed_checks_feedback(db_path, out_json, stale_hours=48.0)
    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["failure_code_counts"]["CONCENTRATED_WEIGHT"] == 1
    assert loaded["failure_code_counts"]["LOW_2Y_SHARPE"] == 1
    assert loaded["failure_code_counts"]["PROD_CORRELATION"] == 1
    assert len(loaded["stale_pending_alphas"]) == 1
    assert loaded["stale_pending_alphas"][0]["alpha_id"] == "STALE01"

    moved = triage_stale_pending(db_path, max_age_hours=48.0, dry_run=False)
    assert [m["alpha_id"] for m in moved] == ["STALE01"]

    with sqlite3.connect(str(db_path)) as conn:
        pending_ids = [r[0] for r in conn.execute("SELECT alpha_id FROM brain_candidate_pool WHERE status='PENDING'").fetchall()]
        stale_ids = [r[0] for r in conn.execute("SELECT alpha_id FROM brain_candidate_pool WHERE status='STALE_PENDING_REVIEW'").fetchall()]
    assert pending_ids == ["FRESH01"]
    assert stale_ids == ["STALE01"]
