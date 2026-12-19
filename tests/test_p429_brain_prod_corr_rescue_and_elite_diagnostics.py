from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldquant_brain.near_miss_rescuer import (
    _P429_PROD_CORR_RESCUE_AND_ELITE_PRIORITY,
    build_near_miss_rescue_mutations,
    load_near_miss_rescue_batch,
)


def _load_diag_module():
    script_path = ROOT / "scripts" / "brain_alpha_elite_diagnostics.py"
    spec = importlib.util.spec_from_file_location("brain_alpha_elite_diagnostics", str(script_path))
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_p429_prod_corr_ind_emits_structural_decorrelation_and_risk_theme(monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_UNLOCK_EXPERT", "true")
    assert _P429_PROD_CORR_RESCUE_AND_ELITE_PRIORITY is True
    muts = build_near_miss_rescue_mutations(
        "rank(fnd2_ebitda / assets)",
        sharpe=2.83,
        fitness=2.29,
        turnover=0.20,
        fail_reason="PROD_CORRELATION",
        region="IND",
    )
    by_strat = {m["strategy"]: m for m in muts}
    assert "corr_neut_risk_theme" in by_strat
    assert by_strat["corr_neut_risk_theme"]["neutralization"] == "REVERSION_AND_MOMENTUM"
    assert "corr_regneut_adv20" in by_strat
    assert "regression_neut(" in by_strat["corr_regneut_adv20"]["expression"]
    assert "adv20" in by_strat["corr_regneut_adv20"]["expression"]
    assert "corr_tsreg_5d_decay6" in by_strat
    assert "ts_regression(" in by_strat["corr_tsreg_5d_decay6"]["expression"]


def test_p429_old_simulation_with_prod_corr_uses_decorr_resim_instead_of_bare() -> None:
    muts_both = build_near_miss_rescue_mutations(
        "rank(sales / assets)",
        sharpe=2.10,
        fitness=1.60,
        turnover=0.18,
        fail_reason="OLD_SIMULATION;PROD_CORRELATION",
        region="USA",
    )
    strats_both = {m["strategy"] for m in muts_both}
    assert "old_sim_fresh_resim" not in strats_both
    assert "old_sim_fresh_decorr_resim" in strats_both

    muts_old_only = build_near_miss_rescue_mutations(
        "rank(sales / assets)",
        sharpe=2.10,
        fitness=1.60,
        turnover=0.18,
        fail_reason="OLD_SIMULATION",
        region="USA",
    )
    strats_old = {m["strategy"] for m in muts_old_only}
    assert "old_sim_fresh_resim" in strats_old


def test_p429_load_batch_prioritizes_elite_non_usa_corr_gems(tmp_path: Path) -> None:
    db = tmp_path / "alpha_vault.db"
    conn = sqlite3.connect(str(db))
    conn.execute(
        """
        CREATE TABLE brain_candidate_pool (
            alpha_id TEXT,
            expression TEXT,
            sharpe REAL,
            fitness REAL,
            turnover REAL,
            status TEXT,
            is_check_status TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE alphas (
            alpha_id TEXT,
            expression TEXT,
            region TEXT
        )
        """
    )
    conn.execute(
        "INSERT INTO brain_candidate_pool VALUES ('usa1', 'rank(close)', 1.75, 1.15, 0.18, 'FAILED_CORR', 'PROD_CORRELATION')"
    )
    conn.execute(
        "INSERT INTO brain_candidate_pool VALUES ('ind1', 'rank(ebitda/assets)', 2.83, 2.29, 0.20, 'FAILED_CORR', 'PROD_CORRELATION')"
    )
    conn.execute("INSERT INTO alphas VALUES ('usa1', 'rank(close)', 'USA')")
    conn.execute("INSERT INTO alphas VALUES ('ind1', 'rank(ebitda/assets)', 'IND')")
    conn.commit()
    conn.close()

    batch = load_near_miss_rescue_batch(db, limit=10, min_sharpe=1.2, min_fitness=0.6)
    assert len(batch) >= 2
    assert batch[0]["region"] == "IND"
    assert "sh2.83" in batch[0]["probe"]


def test_p429_elite_diagnostics_script_computes_metrics(tmp_path: Path) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    (dp / "brain_pending_status.json").write_text(
        json.dumps(
            {
                "miner_stats": {"completed": 1000, "seeds_promoted": 100, "accepted": 20, "submitted": 2},
                "pending_alphas": [
                    {"alpha_id": "A1", "sharpe": 3.1, "fitness": 2.4},
                    {"alpha_id": "A2", "sharpe": 1.7, "fitness": 1.1},
                ],
            }
        ),
        encoding="utf-8",
    )
    (dp / "failed_checks_feedback.json").write_text(
        json.dumps(
            {
                "failure_code_counts": {"PROD_CORRELATION": 4, "CLUSTER_TEST": 1},
                "recent_failures": [
                    {"region": "USA"},
                    {"region": "USA"},
                    {"region": "USA"},
                    {"region": "IND"},
                ],
            }
        ),
        encoding="utf-8",
    )
    (dp / "crypto_pnl_status.json").write_text(
        json.dumps(
            {
                "trading_mode": "BINANCE_TESTNET",
                "exchange": {"total_equity_usdt": 4965.5, "unrealized_pnl_usdt": 5.8},
                "sqlite": {"realized_pnl_usdt": -102.8, "win_rate_pct": 33.33, "total_closes": 18, "total_fees_usdt": 15.5},
                "models": {"crypto_lgbm": {"trained_at": "2026-12-13T20:18:19+00:00"}},
            }
        ),
        encoding="utf-8",
    )
    mod = _load_diag_module()
    report = mod.build_diagnostics_report(tmp_path)
    assert report["ok"] is True
    assert report["brain"]["acceptance_rate_pct"] == 2.0
    assert report["brain"]["elite_pending_count"] == 1
    assert report["brain"]["elite_pending_rate_pct"] == 50.0
    assert report["brain"]["prod_corr_failure_share"] == 1.0
    assert report["brain"]["usa_failure_share"] == 0.75
    assert report["crypto"]["lgbm_stale_over_3d"] is True
