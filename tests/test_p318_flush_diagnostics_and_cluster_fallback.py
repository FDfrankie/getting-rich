from __future__ import annotations

import gc
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest

from worldquant_brain.submit_api import BrainSubmitAPIMixin


class _DiagClient(BrainSubmitAPIMixin):
    def __init__(self, db_path: Path) -> None:
        self._db_path = str(db_path)
        self.offline_mode = True
        self.submit_calls: list[str] = []

    def _quota_db(self) -> str:
        return self._db_path

    def archive_qualified_alpha(self, *args, **kwargs) -> None:
        return None

    def _sync_vault_exports(self) -> None:
        return None

    def submit_alpha(self, alpha_id: str, **kwargs):
        self.submit_calls.append(alpha_id)
        return {"success": True, "status": "SUBMITTED", "alpha_id": alpha_id}


def _seed_db(db_path: Path, *, exhausted: bool = False) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS brain_candidate_pool ("
            "alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, sharpe REAL NOT NULL, "
            "fitness REAL NOT NULL, turnover REAL NOT NULL, margin REAL NOT NULL, score REAL NOT NULL, "
            "candidate_date TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'PENDING', created_at TEXT NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS brain_daily_submissions ("
            "alpha_id TEXT PRIMARY KEY, submitted_date TEXT NOT NULL, created_at TEXT NOT NULL, "
            "submission_type TEXT DEFAULT 'REGULAR', region TEXT DEFAULT 'USA', delay INTEGER DEFAULT 1, pyramid_category TEXT DEFAULT '')"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS qualified_alpha_archive ("
            "alpha_id TEXT PRIMARY KEY, expression TEXT, sharpe REAL, fitness REAL, turnover REAL, margin REAL, "
            "submit_status TEXT, source TEXT, settings_json TEXT, sub_universe_sharpe REAL, archived_at TEXT, updated_at TEXT)"
        )
        conn.execute(
            "INSERT INTO brain_candidate_pool VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)",
            ("A1", "rank(close / open)", 2.2, 1.8, 0.12, 0.002, 75.0, "2026-12-15", "2026-12-15T00:00:00Z"),
        )
        conn.execute(
            "INSERT INTO qualified_alpha_archive VALUES (?, ?, ?, ?, ?, ?, 'PENDING', 'MINER', ?, 1.2, '2026-12-15T00:00:00Z', '2026-12-15T00:00:00Z')",
            ("A1", "rank(close / open)", 2.2, 1.8, 0.12, 0.002, '{"region":"IND","delay":1}'),
        )
        if exhausted:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS brain_daily_quota_state ("
                "quota_day TEXT PRIMARY KEY, exhausted_regular INTEGER NOT NULL DEFAULT 0, updated_at TEXT NOT NULL)"
            )
            conn.execute(
                "INSERT INTO brain_daily_quota_state VALUES (?, 1, '2026-12-15T00:00:00Z')",
                ("2026-12-15",),
            )
        conn.commit()
    finally:
        conn.close()


def test_p318_cluster_ladder_exception_falls_back_instead_of_empty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "p318_fallback.db"
    _seed_db(db_path, exhausted=False)
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_SUBMIT_ORDER", "cluster_ladder")
    client = _DiagClient(db_path)
    try:
        with patch("worldquant_brain.consultant_rules.order_candidates_cluster_ladder", side_effect=RuntimeError("boom")):
            res = client.flush_daily_candidates(day_str="2026-12-15", max_daily_submissions=1)
        assert len(res) == 1
        assert client.submit_calls == ["A1"]
        assert client._last_flush_debug["stage"] == "CLUSTER_LADDER_FALLBACK"
        assert "RuntimeError:boom" in client._last_flush_debug["error"]
    finally:
        del client
        gc.collect()


def test_p318_server_quota_exhausted_sets_debug_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "p318_quota.db"
    _seed_db(db_path, exhausted=True)
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_POWER_POOL_DAILY_QUOTA", "0")
    client = _DiagClient(db_path)
    try:
        res = client.flush_daily_candidates(day_str="2026-12-15", max_daily_submissions=2)
        assert res == []
        assert client._last_flush_debug["stage"] == "SERVER_QUOTA_EXHAUSTED"
    finally:
        del client
        gc.collect()


def test_p318_miner_service_surfaces_last_flush_debug() -> None:
    miner_path = Path(__file__).resolve().parents[1] / "worldquant_brain" / "miner_service.py"
    src = miner_path.read_text(encoding="utf-8")
    assert "_p318_flush_dbg" in src
    assert '"debug": _p318_flush_dbg' in src
