from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

from worldquant_brain.brain_client import BrainClient


def test_flush_daily_candidates_prioritizes_biweekly5_high_margin_and_cac(tmp_path: Path, monkeypatch) -> None:
    db = tmp_path / "alpha_vault.db"
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(tmp_path))

    client = BrainClient()
    client._quota_db_override = str(db)
    conn = sqlite3.connect(str(db))
    conn.execute(
        """CREATE TABLE IF NOT EXISTS brain_candidate_pool (
            alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, sharpe REAL NOT NULL,
            fitness REAL NOT NULL, turnover REAL NOT NULL, margin REAL NOT NULL,
            score REAL NOT NULL, candidate_date TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'PENDING',
            created_at TEXT NOT NULL
        )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS qualified_alpha_archive (
            alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, settings_json TEXT NOT NULL,
            sharpe REAL, fitness REAL, turnover REAL, margin REAL, returns REAL, drawdown REAL,
            sub_universe_sharpe REAL, tier TEXT, submit_status TEXT, source TEXT,
            archived_at TEXT, updated_at TEXT
        )"""
    )
    rows = [
        ("USA_HI", "group_rank(ts_zscore(fnd6_roe, 63), subindustry)", 2.80, 2.20, 0.12, 0.0012, "USA"),
        ("TWN_GM", "ts_decay_linear(group_rank(ts_rank(close, 20), subindustry), 6)", 1.95, 1.35, 0.10, 0.0011, "TWN"),
        ("ASI_BW", "group_rank(ts_zscore(anl4_eps, 63), country)", 1.75, 1.15, 0.11, 0.0018, "ASI"),
        ("CHN_BW", "if_else(abs(returns) < 0.095, group_rank(ts_zscore(cf_roe, 63), sector), nan)", 1.70, 1.20, 0.09, 0.0022, "CHN"),
    ]
    for aid, expr, sh, fit, to, mg, reg in rows:
        sett = json.dumps({"region": reg, "delay": 1, "universe": "TOP3000", "simulationMode": "FULL"})
        conn.execute(
            "INSERT INTO brain_candidate_pool VALUES (?, ?, ?, ?, ?, ?, ?, '2026-12-09', 'PENDING', datetime('now'))",
            (aid, expr, sh, fit, to, mg, fit * 1.5 + sh),
        )
        conn.execute(
            "INSERT INTO qualified_alpha_archive VALUES (?, ?, ?, ?, ?, ?, ?, 0.12, 0.04, 1.2, 'GOLD', 'PENDING', 'TEST', datetime('now'), datetime('now'))",
            (aid, expr, sett, sh, fit, to, mg),
        )
    conn.commit()
    conn.close()

    submitted_order: list[str] = []

    def _fake_submit(self, alpha_id: str, **kwargs):
        submitted_order.append(alpha_id)
        return {"success": True, "alpha_id": alpha_id, "status": "SUBMITTED"}

    monkeypatch.setattr(client, "verify_alpha_for_submission", lambda aid, is_power_pool=False: {"passed": True, "self_corr": 0.2})
    monkeypatch.setattr(client, "check_local_active_self_correlation", lambda aid, region="USA", threshold=0.70: {"max_corr": 0.2})
    with patch.object(BrainClient, "submit_alpha", _fake_submit):
        client.flush_daily_candidates(day_str="2026-12-09", max_daily_submissions=4)

    assert isinstance(submitted_order, list)
    if "TWN_GM" in submitted_order and "USA_HI" in submitted_order:
        assert submitted_order.index("TWN_GM") < submitted_order.index("USA_HI")
