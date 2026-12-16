from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


def test_p370_backfill_excludes_quick_without_module_json(tmp_path: Path) -> None:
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
        "INSERT INTO qualified_alpha_archive VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("quick_only", "rank(close)", 3.20, 2.1, 0.12, 0.002, json.dumps({"region": "EUR", "simulationMode": "QUICK"}), "ARCHIVED", now_iso),
    )
    conn.execute(
        "INSERT INTO qualified_alpha_archive VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("full_ok", "rank(ebitda / assets)", 2.84, 1.56, 0.24, 0.002, json.dumps({"region": "EUR", "simulationMode": "FULL"}), "ARCHIVED", now_iso),
    )
    conn.commit()
    conn.close()

    assert _backfill_archived_elites_into_pending(db_path, max_promote=10) == 1
