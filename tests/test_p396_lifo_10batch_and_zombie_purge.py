from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest


def test_p396_ai_tuned_pool_loader_lifo_early_exit() -> None:
    root = Path(__file__).resolve().parents[1]
    src = (root / "worldquant_brain" / "ai_tuned_pool_loader.py").read_text(encoding="utf-8")
    assert "if _max_grp >= eff_limit and len(pending) >= max(eff_limit * 3, 30):" in src
    assert "fresh_tier = (_eff_date_key, max(0, 10000 - bf_idx))" in src
    assert "group_counts[_gkey] = group_counts.get(_gkey, 0) + 1" in src


def test_p396_miner_service_full_10_batch_no_6_cap() -> None:
    root = Path(__file__).resolve().parents[1]
    src = (root / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert "min(eff_batch, 6)" not in src
    assert 'and (_producer_rr["ai_streak"] < _p420_ai_streak_cap)' in src


def test_p396_submit_api_atomic_zombie_purge_sql() -> None:
    root = Path(__file__).resolve().parents[1]
    src = (root / "worldquant_brain" / "submit_api.py").read_text(encoding="utf-8")
    assert "AND (COALESCE(sharpe, 0.0) < 1.58 OR COALESCE(fitness, 0.0) < 1.00)" in src

    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE brain_candidate_pool (alpha_id TEXT PRIMARY KEY, sharpe REAL, fitness REAL, status TEXT, created_at TEXT)"
    )
    for i in range(42):
        conn.execute(
            "INSERT INTO brain_candidate_pool VALUES (?, ?, ?, 'PENDING', datetime('now', '-4 days'))",
            (f"stale_{i}", 1.52, 1.25),
        )
    conn.execute(
        "INSERT INTO brain_candidate_pool VALUES ('fresh_elite', 1.92, 1.35, 'PENDING', datetime('now'))"
    )
    conn.execute(
        """
        UPDATE brain_candidate_pool
        SET status = 'LOW_VF_STANDBY'
        WHERE status = 'PENDING'
          AND (COALESCE(sharpe, 0.0) < 1.58 OR COALESCE(fitness, 0.0) < 1.00)
          AND created_at < datetime('now', '-2 days')
        """
    )
    pending_cnt = conn.execute("SELECT COUNT(*) FROM brain_candidate_pool WHERE status = 'PENDING'").fetchone()[0]
    parked_cnt = conn.execute("SELECT COUNT(*) FROM brain_candidate_pool WHERE status = 'LOW_VF_STANDBY'").fetchone()[0]
    assert pending_cnt == 1
    assert parked_cnt == 42
    conn.close()


def test_p396_patch_registry_updated() -> None:
    root = Path(__file__).resolve().parents[1]
    reg_path = root / "PATCH_REGISTRY.json"
    if not reg_path.is_file():
        pytest.skip("PATCH_REGISTRY.json not present in isolated root")
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    head_num = int(str(reg.get("head_applied_patch") or "").lstrip("Pp") or 0)
    assert head_num >= 396
    assert int(reg.get("next_patch_id", 0)) >= 397
