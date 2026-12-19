from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from web_ui.telemetry_reader import TelemetryReader
from worldquant_brain.corr_immune import CorrImmuneTracker


def test_p477_corr_immune_ingests_cluster_and_corr_from_failed_checks(tmp_path: Path) -> None:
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
            status TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE funnel_reference_db (
            alpha_id TEXT,
            expression TEXT,
            outcome TEXT,
            settings_json TEXT,
            reason TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE alphas (
            alpha_id TEXT PRIMARY KEY,
            region TEXT,
            rejection_reason TEXT,
            rejection_code TEXT
        )
        """
    )
    ind_sett = json.dumps({"region": "IND", "neutralization": "STATISTICAL"})
    jpn_sett = json.dumps({"region": "JPN", "neutralization": "SUBINDUSTRY"})
    conn.execute(
        "INSERT INTO brain_candidate_pool VALUES ('a_cl_1', 'rank(ts_zscore(fnd90_timeliness, 20))', 2.6, 2.1, 0.14, 'FAILED_CHECKS')"
    )
    conn.execute(
        "INSERT INTO alphas VALUES ('a_cl_1', 'IND', 'CLUSTER_TEST=FAIL;PROD_CORRELATION=FAIL', 'CLUSTER_TEST')"
    )
    conn.execute(
        "INSERT INTO funnel_reference_db VALUES ('a_cl_1', 'rank(ts_zscore(fnd90_timeliness, 20))', 'FAILED_CHECKS', ?, 'CLUSTER_TEST=FAIL')",
        (ind_sett,),
    )
    conn.execute(
        "INSERT INTO funnel_reference_db VALUES ('a_nc_1', 'rank(ts_zscore(fnd109_score, 20))', 'FAILED_CHECKS', ?, 'LOW_DURATION=FAIL')",
        (jpn_sett,),
    )
    conn.commit()
    conn.close()

    tracker = CorrImmuneTracker(db_path)
    fails_ind, _, neuts_ind = tracker.corr_counts_for("IND", "rank(ts_zscore(fnd90_timeliness, 20))")
    assert fails_ind >= 1
    assert "STATISTICAL" in neuts_ind
    blocked, reason = tracker.should_block_candidate("IND", "rank(ts_zscore(fnd90_timeliness, 20))", neutralization="STATISTICAL")
    assert blocked is True
    assert "CORR" in reason

    fails_jpn, _, _ = tracker.corr_counts_for("JPN", "rank(ts_zscore(fnd109_score, 20))")
    assert fails_jpn == 0


def test_p477_webui_forensics_missing_snapshot_not_100pct_and_portfolio_recon_sync(tmp_path: Path, monkeypatch) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(state_dir))

    reader = TelemetryReader()
    reader.base_dir = tmp_path

    forensics = reader.get_brain_forensics()
    assert forensics["success"] is True
    assert forensics["pyramid_filled"] == 0
    assert all(not row["filled"] for row in forensics["pyramid_matrix"])

    db_p = state_dir / "system_state.db"
    conn = sqlite3.connect(str(db_p))
    conn.execute("CREATE TABLE orders (exchange_order_id TEXT, amount REAL, status TEXT)")
    conn.execute("CREATE TABLE idempotent_orders (exchange_order_id TEXT, amount REAL, state TEXT)")
    conn.execute("CREATE TABLE ledger_reconciliation_log (reconcile_key TEXT, action TEXT, exchange_order_id TEXT, details_json TEXT)")
    conn.execute("INSERT INTO orders VALUES ('1086608323', 101.44, 'PARTIALLY_FILLED')")
    conn.execute("INSERT INTO idempotent_orders VALUES ('1086608323', 275.88, 'PARTIALLY_FILLED')")
    conn.execute("INSERT INTO ledger_reconciliation_log VALUES ('partial_fill:1086608323', 'MARK_PARTIALLY_FILLED', '1086608323', '{}')")
    conn.commit()
    conn.close()

    overview = reader.get_crypto_portfolio_overview()
    assert overview["success"] is True
    assert overview["reconciliation"]["in_sync"] is True
    assert overview["reconciliation"]["partial_fill_qty_mismatches"] == 0
    assert overview["reconciliation"]["reconciled_partial_fills_count"] == 1
