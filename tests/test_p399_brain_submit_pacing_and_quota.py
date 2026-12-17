from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from worldquant_brain.brain_client import BrainClient


def test_daily_submission_count_excludes_power_pool_pure_and_superalpha(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "quota_test.db"
    client = BrainClient(email="", password="")
    client._quota_db_override = str(db_path)
    day = "2026-12-17"
    now_iso = datetime.now(timezone.utc).isoformat()
    client._record_daily_submission("REG_1", day_str=day, submission_type="REGULAR", region="USA", delay=1, pyramid_category="pv")
    client._record_daily_submission("CMB_1", day_str=day, submission_type="POWER_POOL_COMBINED", region="IND", delay=1, pyramid_category="fundamental")
    client._record_daily_submission("PURE_1", day_str=day, submission_type="POWER_POOL_PURE", region="EUR", delay=1, pyramid_category="analyst")
    client._record_daily_submission("SUP_1", day_str=day, submission_type="SUPERALPHA", region="USA", delay=1, pyramid_category="pv")
    assert client.get_daily_submission_count(day) == 2


def test_flush_unlocks_four_per_day_and_spaces_submits(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "spacing_test.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE brain_candidate_pool (alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, sharpe REAL NOT NULL, fitness REAL NOT NULL, turnover REAL NOT NULL, margin REAL NOT NULL, score REAL NOT NULL, candidate_date TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'PENDING', created_at TEXT NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE brain_daily_submissions (alpha_id TEXT PRIMARY KEY, submitted_date TEXT NOT NULL, created_at TEXT NOT NULL, submission_type TEXT, region TEXT, delay INTEGER, pyramid_category TEXT, universe TEXT)"
        )
        conn.execute(
            "CREATE TABLE qualified_alpha_archive (alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, sharpe REAL, fitness REAL, turnover REAL, margin REAL, submit_status TEXT, source TEXT, settings_json TEXT, sub_universe_sharpe REAL, archived_at TEXT, updated_at TEXT)"
        )
        old_iso = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
        conn.execute(
            "INSERT INTO brain_daily_submissions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("DONE_0", "2026-12-17", old_iso, "POWER_POOL_COMBINED", "GBR", 1, "pv", "TOP700"),
        )
        for idx, (aid, reg) in enumerate((("ELITE_1", "IND"), ("ELITE_2", "EUR"), ("ELITE_3", "JPN"))):
            sett = json.dumps({"region": reg, "delay": 1, "universe": "TOP1200"})
            conn.execute(
                "INSERT INTO brain_candidate_pool VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (aid, f"rank(ts_zscore(close / vwap, {10 + idx}))", 2.4 - idx * 0.1, 1.7, 0.18, 0.002, 85.0 - idx, "2026-12-17", "PENDING", old_iso),
            )
            conn.execute(
                "INSERT INTO qualified_alpha_archive VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (aid, f"rank(ts_zscore(close / vwap, {10 + idx}))", 2.4 - idx * 0.1, 1.7, 0.18, 0.002, "PENDING", "MINER", sett, 1.3, old_iso, old_iso),
            )
        conn.commit()

    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_SUBMIT_ORDER", "best_first")
    monkeypatch.setenv("BRAIN_MAX_DAILY_SUBMISSIONS", "4")
    monkeypatch.setenv("BRAIN_ROLLOUT_DAILY_CAP", "4")
    monkeypatch.setenv("BRAIN_SLOT2_MIN_BUFFER", "0")
    monkeypatch.delenv("BRAIN_ELITE_DAILY_MAX", raising=False)
    monkeypatch.setenv("BRAIN_MIN_SUBMIT_INTERVAL_SEC", "180")

    client = BrainClient(email="", password="")
    client._quota_db_override = str(db_path)
    calls: list[str] = []

    def _fake_submit(aid: str, **kwargs):
        calls.append(aid)
        client._record_daily_submission(aid, day_str="2026-12-17", submission_type="REGULAR", region="IND", delay=1, pyramid_category="pv")
        return {"success": True, "status": "SUBMITTED", "alpha_id": aid, "region": "IND", "delay": 1}

    client.submit_alpha = _fake_submit

    first = client.flush_daily_candidates(day_str="2026-12-17", max_daily_submissions=4)
    assert len(first) == 1
    assert calls == ["ELITE_1"]

    second = client.flush_daily_candidates(day_str="2026-12-17", max_daily_submissions=4)
    assert second == []
    assert client._last_flush_debug.get("stage") == "SUBMIT_PACING_COOLDOWN"
