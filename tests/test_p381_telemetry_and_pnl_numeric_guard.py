from __future__ import annotations

import sqlite3
from pathlib import Path

from scripts.export_crypto_pnl_to_drive import read_sqlite_pnl_summary
from web_ui.telemetry_reader import _safe_finite_decimal, _safe_finite_float


def test_p381_exporter_handles_nan_and_corrupt_trade_logs(tmp_path: Path) -> None:
    db_file = tmp_path / "state.db"
    conn = sqlite3.connect(str(db_file))
    conn.execute(
        "CREATE TABLE trade_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, symbol TEXT, action TEXT, price TEXT, amount TEXT, pnl TEXT, exchange_order_id TEXT, reason TEXT)"
    )
    conn.execute(
        "INSERT INTO trade_logs (timestamp, symbol, action, price, amount, pnl, exchange_order_id, reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("2026-12-16T18:00:00Z", "BTC/USDT", "CLOSE", "NaN", "bad", "NaN", "EX1", "tp"),
    )
    conn.execute(
        "INSERT INTO trade_logs (timestamp, symbol, action, price, amount, pnl, exchange_order_id, reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("2026-12-16T18:05:00Z", "SOL/USDT", "CLOSE", "55.5", "10.0", "12.5", "EX2", "tp"),
    )
    conn.commit()
    conn.close()
    res = read_sqlite_pnl_summary(db_file)
    assert res["db_exists"] is True
    assert res["total_closes"] == 2
    assert res["realized_pnl_usdt"] == 12.5


def test_p381_telemetry_safe_numeric_parsers() -> None:
    assert _safe_finite_float("123.45") == 123.45
    assert _safe_finite_float("NaN") is None
    assert _safe_finite_float(True) is None
    assert _safe_finite_decimal("99.5") is not None
    assert _safe_finite_decimal("NaN") is None
    assert _safe_finite_decimal("bad-dec") is None
