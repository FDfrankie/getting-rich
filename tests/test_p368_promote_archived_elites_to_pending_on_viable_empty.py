from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


def test_p368_backfill_promotes_full_archived_elites_and_skips_quick_or_failed(tmp_path: Path) -> None:
    from worldquant_brain.miner_service import _backfill_archived_elites_into_pending

    db_path = tmp_path / "alpha_vault.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE brain_candidate_pool ("
        "alpha_id TEXT PRIMARY KEY, expression TEXT, sharpe REAL, fitness REAL, turnover REAL, "
        "margin REAL, status TEXT, region TEXT, settings_json TEXT, score REAL, candidate_date TEXT, "
        "created_at TEXT, updated_at TEXT)"
    )
    conn.execute(
        "CREATE TABLE qualified_alpha_archive ("
        "alpha_id TEXT PRIMARY KEY, expression TEXT, sharpe REAL, fitness REAL, turnover REAL, "
        "margin REAL, settings_json TEXT, submit_status TEXT, archived_at TEXT)"
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "INSERT INTO brain_candidate_pool (alpha_id, expression, sharpe, fitness, status, region) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        ("low_1", "rank(close)", 1.54, 1.2, "PENDING", "USA"),
    )
    conn.execute(
        "INSERT INTO brain_candidate_pool (alpha_id, expression, sharpe, fitness, status, region) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        ("failed_1", "rank(open)", 2.90, 2.0, "FAILED_CORR", "IND"),
    )
    conn.execute(
        "INSERT INTO qualified_alpha_archive VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("failed_1", "rank(open)", 2.90, 2.0, 0.15, 0.002, json.dumps({"region": "IND", "simulationMode": "FULL"}), "ARCHIVED", now_iso),
    )
    conn.execute(
        "INSERT INTO qualified_alpha_archive VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("quick_1", "rank(high)", 3.10, 2.1, 0.12, 0.002, json.dumps({"region": "EUR", "simulationMode": "QUICK"}), "ARCHIVED", now_iso),
    )
    conn.execute(
        "INSERT INTO qualified_alpha_archive VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("elite_eur", "rank(ebitda / assets)", 2.84, 1.56, 0.24, 0.002, json.dumps({"region": "EUR", "simulationMode": "FULL"}), "ARCHIVED", now_iso),
    )
    conn.execute(
        "INSERT INTO qualified_alpha_archive VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("elite_ind", "rank(cashflow / cap)", 2.97, 2.64, 0.15, 0.002, json.dumps({"region": "IND", "simulationMode": "FULL"}), "ARCHIVED", now_iso),
    )
    conn.commit()
    conn.close()

    n = _backfill_archived_elites_into_pending(db_path, max_promote=10)
    assert n == 2

    conn = sqlite3.connect(str(db_path))
    rows = {r[0]: r[1] for r in conn.execute("SELECT alpha_id, status FROM brain_candidate_pool").fetchall()}
    conn.close()
    assert rows["elite_eur"] == "PENDING"
    assert rows["elite_ind"] == "PENDING"
    assert rows["failed_1"] == "FAILED_CORR"
    assert "quick_1" not in rows
