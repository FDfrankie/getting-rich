from __future__ import annotations

import sqlite3
from pathlib import Path

from scripts.export_crypto_pnl_to_drive import export_crypto_pnl_to_drive, read_sqlite_pnl_summary


def test_p447_crypto_ledger_dedup_and_reconciliation(tmp_path: Path) -> None:
    db_path = tmp_path / "system_state.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE trade_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT,
            action TEXT,
            side TEXT,
            price REAL,
            amount REAL,
            pnl REAL,
            pnl_pct REAL,
            reason TEXT,
            timestamp TEXT,
            exchange_order_id TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            exchange_order_id TEXT,
            symbol TEXT,
            side TEXT,
            order_type TEXT,
            price REAL,
            amount REAL,
            cost REAL,
            fee REAL,
            status TEXT,
            reason TEXT,
            timestamp TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE idempotent_orders (
            client_order_id TEXT PRIMARY KEY,
            exchange_order_id TEXT,
            symbol TEXT,
            amount REAL
        )
        """
    )
    conn.execute(
        """
        INSERT INTO trade_logs (symbol, action, side, price, amount, pnl, pnl_pct, reason, timestamp, exchange_order_id)
        VALUES ('LINK/USDT', 'CLOSE', 'SELL', 7.695, 101.44, 14.3498, 1.89, 'timeout', '2026-12-18 21:33:42', 'OID_LINK_1')
        """
    )
    conn.execute(
        """
        INSERT INTO trade_logs (symbol, action, side, price, amount, pnl, pnl_pct, reason, timestamp, exchange_order_id)
        VALUES ('LINK/USDT', 'CLOSE', 'SELL', 7.695, 101.44, 14.3498, 1.89, 'timeout', '2026-12-18 21:33:42', 'OID_LINK_1')
        """
    )
    conn.execute(
        """
        INSERT INTO orders (exchange_order_id, symbol, side, order_type, price, amount, cost, fee, status, reason, timestamp)
        VALUES ('OID_LINK_1', 'LINK/USDT', 'SELL', 'LIMIT', 7.695, 101.44, 780.58, 0.1561, 'FILLED', 'timeout', '2026-12-18 21:33:42')
        """
    )
    conn.execute(
        """
        INSERT INTO orders (exchange_order_id, symbol, side, order_type, price, amount, cost, fee, status, reason, timestamp)
        VALUES ('OID_LINK_1', 'LINK/USDT', 'SELL', 'LIMIT', 7.695, 101.44, 780.58, 0.1561, 'FILLED', 'timeout', '2026-12-18 21:33:42')
        """
    )
    conn.execute(
        "INSERT INTO idempotent_orders (client_order_id, exchange_order_id, symbol, amount) VALUES ('c1', 'OID_LINK_1', 'LINK/USDT', 275.88)"
    )
    conn.commit()
    conn.close()

    summary = read_sqlite_pnl_summary(db_path=db_path)
    assert summary["total_closes"] == 1
    assert summary["deduped_close_rows_count"] == 1
    assert summary["deduped_fee_rows_count"] == 1
    assert summary["partial_fill_qty_mismatches"] == 1
    assert round(summary["total_fees_usdt"], 4) == 0.1561

    out_json = tmp_path / "pnl.json"
    out_md = tmp_path / "pnl.md"
    payload = export_crypto_pnl_to_drive(
        json_path=out_json,
        md_path=out_md,
        db_path=db_path,
        exchange_override={
            "trading_mode": "BINANCE_TESTNET",
            "connected": True,
            "total_equity_usdt": 4950.4,
            "free_balance_usdt": 4950.4,
            "unrealized_pnl_usdt": 0.0,
            "exchange_income": {
                "realized_pnl_usdt": 8.1782,
                "commission_usdt": -0.088,
                "funding_fee_usdt": 0.0,
                "net_income_usdt": 8.0902,
                "records_count": 100,
            },
        },
        heartbeat_path=tmp_path / "no_hb.json",
    )
    rec = payload["reconciliation"]
    assert rec["sqlite_clean_closes"] == 1
    assert rec["deduped_close_rows_count"] == 1
    assert rec["deduped_fee_rows_count"] == 1
    assert rec["partial_fill_qty_mismatches"] == 1
    assert rec["exchange_records_window"] == 100
    assert "rolling last 100" in rec["window_scope_note"]
