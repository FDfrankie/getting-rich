from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path

from notifications import line_bot_handler
from scripts import export_crypto_pnl_to_drive as exporter


def test_p556_read_sqlite_pnl_includes_reconciliation_adjustments(tmp_path: Path) -> None:
    db_path = tmp_path / "system_state.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "CREATE TABLE trade_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, symbol TEXT, action TEXT, price REAL, amount REAL, pnl REAL, exchange_order_id TEXT, reason TEXT)"
        )
        conn.execute(
            "INSERT INTO trade_logs (timestamp, symbol, action, price, amount, pnl, exchange_order_id, reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("2026-12-21 21:03:07", "SOL/USDT", "CLOSE", 57.2, 39.85, -184.1124, "4269005429", "ORPHAN_SWEEP"),
        )
        conn.execute(
            "CREATE TABLE reconciliation_adjustments (adjustment_id TEXT PRIMARY KEY, pnl_adjustment_usdt REAL, reason TEXT)"
        )
        conn.execute(
            "INSERT INTO reconciliation_adjustments (adjustment_id, pnl_adjustment_usdt, reason) VALUES (?, ?, ?)",
            ("ADJ_20261215_XRPUSDT_90101201278914", 230.7972, "XRPUSDT partial fill gap"),
        )
        conn.commit()
    finally:
        conn.close()

    summary = exporter.read_sqlite_pnl_summary(db_path=db_path)
    assert summary["realized_pnl_usdt"] == -184.1124
    assert summary["reconciliation_adjustment_usdt"] == 230.7972
    assert summary["reconciliation_adjustments_count"] == 1
    assert summary["adjusted_realized_pnl_usdt"] == 46.6848


def test_p556_freshest_heartbeat_and_snapshot_selection(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "repo"
    data_dir = root / "data_persistence"
    state_dir = tmp_path / "state"
    data_dir.mkdir(parents=True)
    state_dir.mkdir(parents=True)

    stale_hb = state_dir / "crypto_bot_heartbeat.json"
    fresh_hb = data_dir / "crypto_bot_heartbeat.json"
    stale_hb.write_text(json.dumps({"cycle": 174, "pid": 18504}), encoding="utf-8")
    fresh_hb.write_text(json.dumps({"cycle": 220, "pid": 20288}), encoding="utf-8")
    now = time.time()
    os.utime(stale_hb, (now - 3600, now - 3600))
    os.utime(fresh_hb, (now, now))

    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setattr(exporter, "resolve_local_state_dir", lambda: state_dir)
    picked = exporter._resolve_freshest_heartbeat_path(None)
    assert picked.resolve() == fresh_hb.resolve()

    snap = line_bot_handler._load_status_snapshot(root, state_dir, "crypto_bot_heartbeat.json")
    assert snap["cycle"] == 220
    assert snap["pid"] == 20288


def test_p556_statarb_hard_gate_and_heartbeat_mirror_in_source() -> None:
    src = (Path(__file__).resolve().parent.parent / "scripts" / "headless_crypto_bot.py").read_text(encoding="utf-8")
    assert "[STATARB_BLOCKED_BY_APPROVED_PROFILES]" in src
    assert "CROSS_SECTIONAL_STATARB_FORCE_OVERRIDE" in src
    assert "_mirror_state_env = os.getenv(\"QUANT_LOCAL_STATE_DIR\"" in src
