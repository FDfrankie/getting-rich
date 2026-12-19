from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldquant_brain.miner_service import _load_submitted_vault_alphas


def test_p456_load_submitted_vault_alphas_reads_only_submitted_rows(tmp_path: Path) -> None:
    db_path = tmp_path / "alpha_vault.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE brain_candidate_pool (
            alpha_id TEXT PRIMARY KEY,
            dataset_id TEXT,
            settings_json TEXT,
            status TEXT
        )
        """
    )
    conn.execute(
        "INSERT INTO brain_candidate_pool VALUES (?, ?, ?, ?)",
        ("a1", "fundamental6", json.dumps({"region": "EUR", "delay": 1}), "SUBMITTED"),
    )
    conn.execute(
        "INSERT INTO brain_candidate_pool VALUES (?, ?, ?, ?)",
        ("a2", "pv1", json.dumps({"region": "USA", "delay": 0}), "CONSULTANT_RESERVE"),
    )
    conn.execute(
        "INSERT INTO brain_candidate_pool VALUES (?, ?, ?, ?)",
        ("a3", "analyst4", json.dumps({"region": "JPN", "delay": 1}), "PENDING"),
    )
    conn.commit()
    conn.close()

    rows = _load_submitted_vault_alphas(db_path, ttl_sec=0.0)
    assert len(rows) == 1
    assert rows[0]["region"] == "EUR"
    assert rows[0]["delay"] == 1
    assert rows[0]["dataset_id"] == "fundamental6"


def test_p456_live_dispatch_loop_uses_submitted_vault_alphas_ssot() -> None:
    src = (ROOT / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert "_submitted_rows = _load_submitted_vault_alphas(Path(vault.db_path), ttl_sec=60.0)" in src
    assert "compute_dynamic_slot_allocation(_vault_rows[:50]" not in src
