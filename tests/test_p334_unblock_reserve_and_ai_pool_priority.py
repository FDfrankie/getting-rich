from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldquant_brain.ai_tuned_pool_loader import load_ai_tuned_pool_batch
from worldquant_brain.submit_api import BrainSubmitAPIMixin

class _DummySubmitClient(BrainSubmitAPIMixin):
    offline_mode = True


def test_p334_consultant_reserve_not_polluted_and_not_false_blocked(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "alpha_vault.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE brain_candidate_pool ("
        "alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, sharpe REAL NOT NULL, "
        "fitness REAL NOT NULL, turnover REAL NOT NULL, margin REAL NOT NULL, "
        "score REAL NOT NULL, candidate_date TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE qualified_alpha_archive ("
        "alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, settings_json TEXT NOT NULL, "
        "sharpe REAL NOT NULL, fitness REAL NOT NULL, turnover REAL NOT NULL, margin REAL NOT NULL, "
        "returns REAL NOT NULL, drawdown REAL NOT NULL, sub_universe_sharpe REAL, "
        "tier TEXT NOT NULL, submit_status TEXT NOT NULL, source TEXT NOT NULL, "
        "archived_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT INTO brain_candidate_pool VALUES "
        "('ELITE1', 'rank(close)', 2.10, 1.45, 0.12, 0.002, 4.275, '2026-12-15', 'CONSULTANT_RESERVE', '2026-12-15T10:00:00Z'),"
        "('WEAK1', 'rank(open + close + high + low)', 1.30, 0.72, 0.18, 0.001, 2.38, '2026-12-15', 'PENDING', '2026-12-15T10:00:00Z')"
    )
    sett_json = json.dumps({"region": "USA", "delay": 1})
    conn.execute(
        "INSERT INTO qualified_alpha_archive VALUES "
        "(?, ?, ?, 2.10, 1.45, 0.12, 0.002, 0.12, 0.04, 1.20, 'CONSULTANT_RESERVE', 'CONSULTANT_RESERVE', 'MINER', datetime('now'), datetime('now'))",
        ("ELITE1", "rank(close)", sett_json),
    )
    conn.execute(
        "INSERT INTO qualified_alpha_archive VALUES "
        "(?, ?, ?, 1.30, 0.72, 0.18, 0.001, 0.08, 0.05, 0.80, 'BRONZE_SUBMITTABLE', 'ARCHIVED', 'MINER', datetime('now'), datetime('now'))",
        ("WEAK1", "rank(open + close + high + low)", sett_json),
    )
    conn.commit()
    conn.close()

    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_RESERVE_PROTECT", "true")
    monkeypatch.setenv("BRAIN_SUBMIT_ORDER", "cluster_ladder")

    client = _DummySubmitClient()
    monkeypatch.setattr(client, "_quota_db", lambda: str(db_path))
    monkeypatch.setattr(client, "_is_server_quota_exhausted", lambda day: False)
    monkeypatch.setattr(client, "get_daily_submission_count", lambda day: 0)

    submitted_calls = []

    def _fake_submit(aid, **kwargs):
        submitted_calls.append((aid, kwargs.get("is_consultant_reserve"), kwargs.get("overfit_probes")))
        return {"success": True, "status": "SUBMITTED", "alpha_id": aid}

    monkeypatch.setattr(client, "submit_alpha", _fake_submit)
    res = client.flush_daily_candidates(day_str="2026-12-15", max_daily_submissions=2)
    assert len(res) == 1
    assert submitted_calls[0][0] == "ELITE1"
    assert submitted_calls[0][1] is False

    conn = sqlite3.connect(str(db_path))
    weak_status = conn.execute("SELECT status FROM brain_candidate_pool WHERE alpha_id='WEAK1'").fetchone()[0]
    conn.close()
    assert weak_status == "LOW_VF_STANDBY"


def test_p334_ai_tuned_pool_prioritizes_newest_batches(tmp_path: Path) -> None:
    pool_dir = tmp_path / "ai_tuned_alphas"
    pool_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "alpha_vault.db"

    for idx in range(26):
        f = pool_dir / f"ai_tuned_batch_20261210_{idx:04d}.json"
        f.write_text(
            json.dumps([
                {
                    "expression": f"ts_rank(close, {10 + idx})",
                    "settings": {"region": "USA", "universe": "TOP3000", "delay": 1},
                    "priority": 9,
                    "orthogonal_score": 9.9,
                }
            ]),
            encoding="utf-8",
        )
    new_file = pool_dir / "ai_tuned_batch_20261215_2230.json"
    new_file.write_text(
        json.dumps([
            {
                "expression": "vector_neut(rank(close), rank(volume))",
                "settings": {"region": "USA", "universe": "TOP3000", "delay": 0},
                "priority": 1,
                "orthogonal_score": 1.0,
            }
        ]),
        encoding="utf-8",
    )

    batch = load_ai_tuned_pool_batch(db_path, pool_dir=pool_dir, limit=1)
    assert len(batch) == 1
    assert batch[0]["ai_tuned_batch_id"] == "ai_tuned_batch_20261215_2230"
    assert batch[0]["settings"]["delay"] == 0
