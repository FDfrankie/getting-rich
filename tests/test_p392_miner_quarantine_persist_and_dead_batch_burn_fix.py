from __future__ import annotations

import ast
import sqlite3
from pathlib import Path


def test_p392_miner_service_no_dead_batch_burn_before_reset() -> None:
    target = Path(__file__).resolve().parents[1] / "worldquant_brain" / "miner_service.py"
    src = target.read_text(encoding="utf-8")
    ast.parse(src, filename=str(target))
    assert "P392_PERSISTENT_FIELD_QUARANTINE" in src
    assert "P392_POST_FILTER_AFV2_TOPUP" in src

    lines = src.splitlines()
    reset_idx = next(
        i for i, line in enumerate(lines)
        if line.strip() == "batch: list[dict[str, Any]] = []"
    )
    window_before = "\n".join(lines[max(0, reset_idx - 60) : reset_idx])
    assert "_af_fb_b = _afv2_holder[\"engine\"].next_batch(" not in window_before


def test_p392_bonus_share_rate_quarantined_and_sqlite_reload_present() -> None:
    target = Path(__file__).resolve().parents[1] / "worldquant_brain" / "miner_service.py"
    src = target.read_text(encoding="utf-8")
    assert '"bonus_share_rate"' in src
    assert "SELECT field_name FROM afv2_quarantine WHERE field_name LIKE 'fld:%'" in src
    assert "CREATE TABLE IF NOT EXISTS afv2_quarantine" in src


def test_p392_sqlite_quarantine_roundtrip(tmp_path: Path) -> None:
    db = tmp_path / "vault.db"
    conn = sqlite3.connect(str(db))
    conn.execute(
        "CREATE TABLE IF NOT EXISTS afv2_quarantine (key TEXT PRIMARY KEY, reason TEXT, created_at TEXT)"
    )
    conn.execute(
        "INSERT OR IGNORE INTO afv2_quarantine VALUES (?, ?, ?)",
        ("fld:USA:bonus_share_rate", "unknown_variable", "2026-12-17T06:00:00Z"),
    )
    conn.commit()
    rows = conn.execute("SELECT key FROM afv2_quarantine WHERE key LIKE 'fld:%'").fetchall()
    conn.close()
    parsed = set()
    for (k,) in rows:
        parts = str(k).split(":", 2)
        if len(parts) == 3:
            parsed.add((parts[1].upper(), parts[2].lower()))
    assert ("USA", "bonus_share_rate") in parsed
