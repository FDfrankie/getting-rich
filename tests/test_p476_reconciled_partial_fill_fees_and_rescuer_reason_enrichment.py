from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from crypto_trading.reconciliation_service import reconcile_sqlite_ledger
from scripts.export_crypto_pnl_to_drive import export_crypto_pnl_to_drive, read_sqlite_pnl_summary
from worldquant_brain.near_miss_rescuer import load_near_miss_rescue_batch


def test_p476_reconciled_partial_fill_clears_mismatch_and_keeps_fee(tmp_path: Path) -> None:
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
            amount REAL,
            state TEXT,
            updated_at TEXT
        )
        """
    )
    conn.execute(
        """
        INSERT INTO trade_logs (symbol, action, side, price, amount, pnl, pnl_pct, reason, timestamp, exchange_order_id)
        VALUES ('LINK/USDT', 'CLOSE', 'SELL', 7.695, 101.44, 14.3498, 1.89, 'timeout', '2026-12-18 21:33:42', '1086608323')
        """
    )
    conn.execute(
        """
        INSERT INTO orders (exchange_order_id, symbol, side, order_type, price, amount, cost, fee, status, reason, timestamp)
        VALUES ('1086608323', 'LINK/USDT', 'SELL', 'LIMIT', 7.695, 101.44, 780.58, 0.3122, 'FILLED', 'timeout', '2026-12-18 21:33:42')
        """
    )
    conn.execute(
        """
        INSERT INTO idempotent_orders (client_order_id, exchange_order_id, symbol, amount, state, updated_at)
        VALUES ('cid_link_1', '1086608323', 'LINK/USDT', 275.88, 'FILLED', '2026-12-18 21:33:42')
        """
    )
    conn.commit()
    conn.close()

    before = read_sqlite_pnl_summary(db_path=db_path)
    assert before["partial_fill_qty_mismatches"] == 1
    assert before["reconciled_partial_fills_count"] == 0
    assert round(before["total_fees_usdt"], 4) == 0.3122

    res = reconcile_sqlite_ledger(db_path, apply=True)
    assert res["ok"] is True

    after = read_sqlite_pnl_summary(db_path=db_path)
    assert after["partial_fill_qty_mismatches"] == 0
    assert after["reconciled_partial_fills_count"] == 1
    assert round(after["total_fees_usdt"], 4) == 0.3122

    payload = export_crypto_pnl_to_drive(
        json_path=tmp_path / "pnl.json",
        md_path=tmp_path / "pnl.md",
        db_path=db_path,
        exchange_override={
            "trading_mode": "BINANCE_TESTNET",
            "connected": True,
            "total_equity_usdt": 4950.5,
            "free_balance_usdt": 4500.0,
            "unrealized_pnl_usdt": 0.0,
            "exchange_income": {
                "realized_pnl_usdt": 14.3498,
                "commission_usdt": -0.3122,
                "funding_fee_usdt": 0.0,
                "net_income_usdt": 14.0376,
                "records_count": 50,
            },
        },
        heartbeat_path=tmp_path / "no_hb.json",
    )
    assert payload["reconciliation"]["partial_fill_qty_mismatches"] == 0
    assert payload["reconciliation"]["reconciled_partial_fills_count"] == 1
    assert round(payload["reconciliation"]["sqlite_clean_fees_usdt"], 4) == 0.3122


def test_p476_near_miss_rescuer_preserves_corr_and_enriches_granular_reasons(tmp_path: Path) -> None:
    db_path = tmp_path / "alpha_vault.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE brain_candidate_pool (
            alpha_id TEXT PRIMARY KEY,
            expression TEXT NOT NULL,
            sharpe REAL NOT NULL,
            fitness REAL NOT NULL,
            turnover REAL NOT NULL,
            status TEXT NOT NULL,
            is_check_status TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE funnel_reference_db (
            expression TEXT,
            sharpe REAL,
            fitness REAL,
            turnover REAL,
            settings_json TEXT,
            outcome TEXT,
            reason TEXT,
            updated_at TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE alphas (
            alpha_id TEXT PRIMARY KEY,
            expression TEXT,
            region TEXT,
            sharpe REAL,
            fitness REAL,
            turnover REAL,
            status TEXT,
            rejection_reason TEXT,
            rejection_code TEXT
        )
        """
    )
    jpn_settings = json.dumps({"region": "JPN", "universe": "TOP1600", "delay": 1, "neutralization": "SUBINDUSTRY"})
    ind_settings = json.dumps({"region": "IND", "universe": "TOP500", "delay": 1, "neutralization": "SUBINDUSTRY"})
    conn.execute(
        """
        INSERT INTO brain_candidate_pool (alpha_id, expression, sharpe, fitness, turnover, status, is_check_status)
        VALUES ('a_corr_1', 'group_rank(ts_zscore(close, 20), industry)', 2.45, 1.90, 0.15, 'FAILED_CORR', 'FAIL')
        """
    )
    conn.execute(
        """
        INSERT INTO funnel_reference_db (expression, sharpe, fitness, turnover, settings_json, outcome, reason, updated_at)
        VALUES ('group_rank(ts_zscore(close, 20), industry)', 2.45, 1.90, 0.15, ?, 'FAILED_CORR', 'PROD_CORRELATION=FAIL;CLUSTER_TEST=FAIL', '2026-12-19T10:00:00Z')
        """,
        (ind_settings,),
    )
    conn.execute(
        """
        INSERT INTO brain_candidate_pool (alpha_id, expression, sharpe, fitness, turnover, status, is_check_status)
        VALUES ('a_chk_1', 'rank(ts_delta(close, 5))', 3.10, 2.80, 0.16, 'FAILED_CHECKS', 'FAIL')
        """
    )
    conn.execute(
        """
        INSERT INTO alphas (alpha_id, expression, region, sharpe, fitness, turnover, status, rejection_reason, rejection_code)
        VALUES ('a_chk_1', 'rank(ts_delta(close, 5))', 'JPN', 3.10, 2.80, 0.16, 'FAILED_CHECKS', 'CONCENTRATED_WEIGHT=FAIL;LOW_DURATION=FAIL;IS_LADDER_SHARPE=FAIL', 'CONCENTRATED_WEIGHT')
        """
    )
    conn.execute(
        """
        INSERT INTO funnel_reference_db (expression, sharpe, fitness, turnover, settings_json, outcome, reason, updated_at)
        VALUES ('rank(ts_delta(close, 5))', 3.10, 2.80, 0.16, ?, 'FAILED_CHECKS', '', '2026-12-19T10:05:00Z')
        """,
        (jpn_settings,),
    )
    conn.commit()
    conn.close()

    jobs = load_near_miss_rescue_batch(db_path, limit=30, min_sharpe=1.20, min_fitness=0.75)
    strategies = {str(j.get("dataset_id") or "") for j in jobs}
    assert "near_miss_rescue_corr_neut_ortho" in strategies
    assert "near_miss_rescue_corr_cluster_stat_decay8" in strategies
    assert "near_miss_rescue_conc_weight_rank_trunc03" in strategies
    assert "near_miss_rescue_low_duration_decay12" in strategies
    assert "near_miss_rescue_is_ladder_stabilize_decay10" in strategies
