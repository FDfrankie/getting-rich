from __future__ import annotations

import gc
import os
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from worldquant_brain.submit_api import BrainSubmitAPIMixin


class _DummySubmitClient(BrainSubmitAPIMixin):
    BASE_URL = "https://api.worldquantbrain.com"

    def __init__(self, db_path: Path) -> None:
        self._db_path = str(db_path)
        self.offline_mode = False
        self.authenticated = True
        self.timeout = 10.0
        self.poll_interval = 0.01
        self._auth_generation = 1
        self.session = MagicMock()
        self.prefetch_events: list[tuple[str, int]] = []
        self.submit_calls: list[str] = []
        self.reauth_calls: list[int] = []

    @property
    def is_authenticated(self) -> bool:
        return self.authenticated

    def _quota_db(self) -> str:
        return self._db_path

    def archive_qualified_alpha(self, *args, **kwargs) -> None:
        return None

    def _sync_vault_exports(self) -> None:
        return None

    @staticmethod
    def _number(block, key):
        val = block.get(key) if isinstance(block, dict) else None
        try:
            return float(val) if val is not None else None
        except Exception:
            return None

    def reauthenticate_if_stale(self, observed_generation: int) -> bool:
        self.reauth_calls.append(observed_generation)
        self._auth_generation += 1
        self.authenticated = True
        return True

    def prefetch_top_candidates_prod_corr_async(self, candidates, *, max_items: int = 8) -> bool:
        self.prefetch_events.append(("prefetch", len(self.submit_calls)))
        return True


def _seed_pool(db_path: Path, rows: list[tuple]) -> None:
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
        for row in rows:
            aid, expr, sh, fit, to, mg, sc, cdate, st, src, sett = row
            conn.execute(
                "INSERT INTO brain_candidate_pool VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (aid, expr, sh, fit, to, mg, sc, cdate, st, "2026-12-15T00:00:00+00:00"),
            )
            conn.execute(
                "INSERT INTO qualified_alpha_archive VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (aid, expr, sh, fit, to, mg, st, src, sett, 1.2, "2026-12-15T00:00:00+00:00", "2026-12-15T00:00:00+00:00"),
            )
        conn.commit()
    finally:
        conn.close()


def test_p315_single_transient_error_does_not_abort_flush(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "p315_transient.db"
    _seed_pool(
        db_path,
        [
            ("A_TRANSIENT", "rank(close / open)", 2.3, 1.9, 0.12, 0.002, 80.0, "2026-12-15", "PENDING", "MINER", '{"region":"USA","delay":1}'),
            ("B_SUCCESS", "group_rank(ts_zscore(volume, 20), industry)", 2.2, 1.8, 0.15, 0.002, 75.0, "2026-12-15", "PENDING", "MINER", '{"region":"IND","delay":1}'),
        ],
    )
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_SUBMIT_ORDER", "best_first")
    monkeypatch.setenv("BRAIN_ELITE_DAILY_BASE", "2")
    monkeypatch.setenv("BRAIN_ELITE_DAILY_MAX", "2")
    monkeypatch.setenv("BRAIN_SLOT2_MIN_BUFFER", "0")

    client = _DummySubmitClient(db_path)

    def _fake_submit(aid: str, **kwargs):
        client.submit_calls.append(aid)
        if aid == "A_TRANSIENT":
            return {"success": False, "status": "SUBMIT_TRANSIENT_ERROR", "alpha_id": aid, "error": "HTTP 429"}
        return {"success": True, "status": "SUBMITTED", "alpha_id": aid}

    client.submit_alpha = _fake_submit
    try:
        res = client.flush_daily_candidates(day_str="2026-12-15", max_daily_submissions=2)
        assert client.submit_calls == ["A_TRANSIENT", "B_SUCCESS"]
        assert any(r.get("alpha_id") == "B_SUCCESS" and r.get("success") for r in res)
    finally:
        del client
        gc.collect()


def test_p315_three_consec_transient_errors_stop_flush(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "p315_3tr.db"
    _seed_pool(
        db_path,
        [
            (f"T_{i}", f"rank(ts_mean(close, {10 + i}))", 2.4 - i * 0.05, 1.8, 0.12, 0.002, 80.0 - i, "2026-12-15", "PENDING", "MINER", '{"region":"USA","delay":1}')
            for i in range(5)
        ],
    )
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_SUBMIT_ORDER", "best_first")
    monkeypatch.setenv("BRAIN_MAX_CONSEC_SUBMIT_TRANSIENT", "3")

    client = _DummySubmitClient(db_path)

    def _fake_submit(aid: str, **kwargs):
        client.submit_calls.append(aid)
        return {"success": False, "status": "SUBMIT_TRANSIENT_ERROR", "alpha_id": aid, "error": "HTTP 429"}

    client.submit_alpha = _fake_submit
    try:
        client.flush_daily_candidates(day_str="2026-12-15", max_daily_submissions=2)
        assert len(client.submit_calls) == 3
    finally:
        del client
        gc.collect()


def test_p315_reserve_4gate_skip_does_not_starve_pending(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "p315_reserve.db"
    rows = [
        (f"RES_{i}", f"rank(ts_rank(close, {5 + i}))", 2.9 - i * 0.01, 2.0, 0.12, 0.002, 95.0 - i, "2026-12-15", "CONSULTANT_RESERVE", "CONSULTANT_RESERVE_LADDER", '{"region":"USA","delay":1}')
        for i in range(16)
    ]
    rows.append(
        ("PEND_IND", "group_rank(ts_delta(close, 5), industry)", 2.1, 1.7, 0.14, 0.002, 60.0, "2026-12-15", "PENDING", "MINER", '{"region":"IND","delay":1}')
    )
    _seed_pool(db_path, rows)
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_SUBMIT_ORDER", "best_first")
    monkeypatch.setenv("BRAIN_MAX_SUBMIT_ATTEMPTS_PER_FLUSH", "12")

    client = _DummySubmitClient(db_path)

    def _fake_submit(aid: str, **kwargs):
        client.submit_calls.append(aid)
        if kwargs.get("is_consultant_reserve"):
            return {"success": False, "status": "CONSULTANT_POOL_QUOTA_BLOCKED", "alpha_id": aid, "error": "RESERVE_4GATE_NOT_PASSED:missing"}
        return {"success": True, "status": "SUBMITTED", "alpha_id": aid}

    client.submit_alpha = _fake_submit
    try:
        res = client.flush_daily_candidates(day_str="2026-12-15", max_daily_submissions=1)
        assert client.submit_calls == ["RES_0", "PEND_IND"]
        assert any(r.get("alpha_id") == "PEND_IND" and r.get("success") for r in res)
    finally:
        del client
        gc.collect()


def test_p315_verify_401_uses_generation_guarded_reauth(tmp_path: Path) -> None:
    db_path = tmp_path / "p315_reauth.db"
    client = _DummySubmitClient(db_path)
    r401 = MagicMock(status_code=401, content=b"", headers={})
    r200 = MagicMock(
        status_code=200,
        content=b"{}",
        headers={},
        json=lambda: {
            "is": {"sharpe": 2.1, "fitness": 1.6, "turnover": 0.15, "margin": 0.0015, "checks": []},
            "settings": {"region": "USA", "delay": 1, "neutralization": "SUBINDUSTRY"},
            "regular": {"code": "rank(close)"},
        },
    )
    client.session.get.side_effect = [r401, r200]
    try:
        out = client.verify_alpha_for_submission("ALPHA1", _skip_verify=True)
        assert out["passed"] is True
        assert client.reauth_calls == [1]
    finally:
        del client
        gc.collect()


def test_p315_miner_service_contains_flush_summary_and_fast_retry() -> None:
    miner_path = Path(__file__).resolve().parents[1] / "worldquant_brain" / "miner_service.py"
    src = miner_path.read_text(encoding="utf-8")
    assert "last_flush_summary" in src
    assert "BRAIN_FLUSH_RETRY_SEC" in src
