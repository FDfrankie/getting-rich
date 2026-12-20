from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from crypto_trading.strategies.vol_target_tsmom_strategy import VolTargetTSMOMStrategy
from quant_core.multiple_testing import cauchy_combination_pvalue, stepwise_cauchy_fwer
from quant_core.srm_maintenance import ensure_alpha_vault_perf_indexes, run_srm_maintenance
from worldquant_brain.alpha_vault import AlphaVault
from worldquant_brain.d0_and_ast_engine import build_superalpha_basket_candidates
from worldquant_brain.miner_service import apply_stepwise_cauchy_fwer_gate


def test_cauchy_fwer_zero_sharpe_sibling_does_not_annihilate_batch() -> None:
    results = [
        {"success": True, "sharpe": 2.20, "fitness": 1.74, "alpha_id": "P0YOxmjM"},
        {"success": True, "sharpe": 2.15, "fitness": 1.80, "alpha_id": "9qd78OP9"},
        {"success": True, "sharpe": 0.0, "fitness": 0.0, "alpha_id": "ZERO"},
    ]
    out = apply_stepwise_cauchy_fwer_gate(results, alpha=0.05, n_obs=1260)
    by_id = {r["alpha_id"]: r for r in out}
    assert by_id["P0YOxmjM"]["fwer_passed"] is True
    assert by_id["9qd78OP9"]["fwer_passed"] is True
    assert by_id["ZERO"]["fwer_pvalue"] == 0.5
    assert by_id["ZERO"]["fwer_passed"] is False
    assert cauchy_combination_pvalue([1e-6, 1.0]) < 0.01
    assert 0 in stepwise_cauchy_fwer([1e-6, 1.0], alpha=0.05)


def test_alpha_vault_export_does_not_clobber_qualified_formula_vault() -> None:
    assert Path(AlphaVault.DEFAULT_EXPORT_JSON).name == "alpha_vault_table_export.json"
    assert Path(AlphaVault._REPO_DEFAULT_EXPORT_JSON).name == "alpha_vault_table_export.json"


def test_vol_target_tsmom_emits_real_wilder_atr() -> None:
    idx = pd.date_range("2026-01-01", periods=120, freq="4h", tz="UTC")
    close = np.linspace(1500.0, 1800.0, 120)
    df = pd.DataFrame(
        {
            "Open": close - 5.0,
            "High": close + 25.0,
            "Low": close - 25.0,
            "Close": close,
            "Volume": np.full(120, 1000.0),
        },
        index=idx,
    )
    strat = VolTargetTSMOMStrategy(timeframe="4h", lookback_bars=20, vol_window_bars=20)
    sig = strat.generate_signals(df)
    assert "ATR" in sig.columns and "ATR_PCT" in sig.columns
    assert float(sig["ATR"].iloc[-1]) > 40.0
    assert float(sig["ATR_PCT"].iloc[-1]) > 0.02


def test_superalpha_basket_builder_strictly_submitted_same_cohort(tmp_path: Path) -> None:
    submitted = [
        {
            "alpha_id": f"USA_{i}",
            "expression": f"rank(ts_delta(close, {i + 2}))",
            "sharpe": 2.0 + i * 0.05,
            "fitness": 1.3,
            "turnover": 0.15,
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1},
        }
        for i in range(12)
    ]
    submitted.append(
        {
            "alpha_id": "IND_0",
            "expression": "rank(close)",
            "sharpe": 2.5,
            "fitness": 1.8,
            "turnover": 0.12,
            "settings": {"region": "IND", "universe": "TOP500", "delay": 1},
        }
    )
    reserve = [
        {
            "alpha_id": f"RES_{i}",
            "expression": "rank(open)",
            "sharpe": 3.0,
            "fitness": 2.0,
            "turnover": 0.10,
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1},
        }
        for i in range(5)
    ]
    vp = tmp_path / "vault.json"
    vp.write_text(
        json.dumps({"submitted": submitted, "consultant_reserve": reserve}),
        encoding="utf-8",
    )
    out = build_superalpha_basket_candidates(vp, out_path=tmp_path / "sa.json")
    assert out["schema_version"] == 2
    assert out["ready_cohort_count"] == 1
    assert len(out["baskets"]) == 1
    b = out["baskets"][0]
    assert b["cohort"] == "USA|TOP3000|D1"
    assert len(b["members"]) >= 10
    assert all(m["alpha_id"].startswith("USA_") for m in b["members"])
    assert "in(id," in b["selection"]
    assert out["cohort_readiness"]["IND|TOP500|D1"]["deficit_to_10"] == 9


def test_orphan_sweeper_fail_closed_on_zero_overlap(monkeypatch) -> None:
    from scripts.headless_crypto_bot import _reap_unmanaged_orphan_positions

    fake_adapter = MagicMock()
    fake_adapter.mock_mode = False
    fake_adapter.is_connected = True
    fake_adapter.fetch_positions.return_value = [
        {"symbol": "ETH/USDT", "contracts": 0.5, "side": "SHORT", "entryPrice": 1500.0, "markPrice": 1500.0}
    ]
    monkeypatch.setattr(
        "scripts.headless_crypto_bot.load_approved_crypto_profiles",
        lambda: [{"symbol": "ETH/USDT"}, {"symbol": "XRP/USDT"}],
    )
    res = _reap_unmanaged_orphan_positions(
        fake_adapter,
        {"BTC/USDT", "SOL/USDT"},
        "BINANCE_TESTNET",
        MagicMock(),
    )
    assert res and res[0]["action"] == "FAIL_CLOSED_ABORT"
    fake_adapter.place_order.assert_not_called()


def test_srm_maintenance_reports_ok_and_creates_indexes(tmp_path: Path) -> None:
    dbp = tmp_path / "alpha_vault.db"
    conn = sqlite3.connect(str(dbp))
    conn.execute("CREATE TABLE ai_tuned_ingest_history (ingested_at TEXT)")
    conn.execute("CREATE TABLE brain_candidate_pool (status TEXT, score REAL, sharpe REAL, fitness REAL, created_at TEXT)")
    conn.execute("CREATE TABLE qualified_alpha_archive (sharpe REAL, fitness REAL, submit_status TEXT)")
    conn.execute("CREATE TABLE local_prescreened_alphas (status TEXT, local_fitness REAL, local_sharpe REAL, leased_until TEXT)")
    conn.execute("CREATE TABLE afv2_bandit_arms (region TEXT, dataset_id TEXT, pulls INT, hits INT, usable INT, reward_sum REAL, pruned_until TEXT)")
    conn.execute("CREATE TABLE alphas (alpha_id TEXT, brain_alpha_id TEXT, name TEXT)")
    conn.execute("CREATE TABLE funnel_reference_db (outcome TEXT, sharpe REAL, stage TEXT, updated_at TEXT, fitness REAL)")
    conn.execute("CREATE TABLE brain_daily_submissions (submitted_date TEXT, submission_type TEXT, region TEXT, delay INT)")
    conn.execute("CREATE TABLE public_expression_denylist (normalized_hash TEXT)")
    info = ensure_alpha_vault_perf_indexes(conn)
    assert info["created_or_verified"] == 17
    conn.close()
    res = run_srm_maintenance(tmp_path, tmp_path / "rt", out_path=tmp_path / "srm.json")
    assert res["ok"] is True
    assert res["databases"]["alpha_vault.db"]["busy"] == 0


def test_crypto_lgbm_manifest_is_archived_and_srm_telemetry_exposed() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "data_persistence" / "models" / "crypto_lgbm_manifest.json").read_text(encoding="utf-8"))
    assert manifest["deployment_stage"] == "ARCHIVED"
    assert manifest["approved_for_inference"] is False
    assert manifest["approved_for_order_entry"] is False
    from scripts.brain_alpha_elite_diagnostics import build_diagnostics_report
    rep = build_diagnostics_report(root)
    assert rep["ok"] is True


def test_round1_red_team_fixes(tmp_path: Path, monkeypatch) -> None:
    from data_persistence.gdrive_sync import LocalPersistenceService
    from scripts.headless_crypto_bot import _book_orphan_fill_idempotent, _reap_unmanaged_orphan_positions

    dbp = tmp_path / "sys.db"
    svc = LocalPersistenceService(db_path=str(dbp))
    assert svc.has_order("OID_123") is False
    svc.record_order("ETH/USDT", "BUY", "LIMIT", 1500.0, 0.5, "FILLED", exchange_order_id="OID_123", cost=750.0, fee=0.15, reason="test")
    assert svc.has_order("OID_123") is True
    assert svc.has_order("OID_MISSING") is False

    wrote = _book_orphan_fill_idempotent(
        dbp,
        symbol="ETH/USDT",
        side="BUY",
        pos_side="SHORT",
        exchange_order_id="OID_123",
        fill_qty=0.5,
        fill_px=1500.0,
        entry_px=1550.0,
        status="FILLED",
        reason="ORPHAN_SWEEP_TEST",
        fill_ts="2026-12-20T00:00:00+00:00",
    )
    assert wrote is True
    conn = sqlite3.connect(str(dbp))
    assert conn.execute("SELECT COUNT(*) FROM trade_logs WHERE exchange_order_id='OID_123'").fetchone()[0] == 1
    conn.close()

    fake_adapter = MagicMock()
    fake_adapter.mock_mode = False
    fake_adapter.is_connected = True
    fake_adapter.fetch_positions.return_value = [{"symbol": "ETH/USDT", "contracts": 0.5, "side": "SHORT", "markPrice": 1500.0}]
    monkeypatch.setattr("scripts.headless_crypto_bot.load_approved_crypto_profiles", lambda: [])
    res_empty = _reap_unmanaged_orphan_positions(fake_adapter, {"ETH/USDT"}, "BINANCE_TESTNET", MagicMock())
    assert res_empty[0]["action"] == "FAIL_CLOSED_ABORT"
    fake_adapter.place_order.assert_not_called()

    def _boom():
        raise RuntimeError("corrupt")

    monkeypatch.setattr("scripts.headless_crypto_bot.load_approved_crypto_profiles", _boom)
    res_err = _reap_unmanaged_orphan_positions(fake_adapter, {"ETH/USDT"}, "BINANCE_TESTNET", MagicMock())
    assert res_err[0]["action"] == "FAIL_CLOSED_ABORT"
    fake_adapter.place_order.assert_not_called()

