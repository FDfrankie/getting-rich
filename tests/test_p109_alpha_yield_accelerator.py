"""P109 Alpha Yield & 24/7 Uptime Accelerator Offline Unit Tests."""
from __future__ import annotations

import sqlite3
from pathlib import Path


def test_p109_gold_operators_and_datasets_registered():
    from worldquant_brain.near_miss_rescuer import (
        P109_CROSS_REGION_DATASETS,
        P109_GOLD_IDLE_OPERATORS,
        P109_GOLD_OPERATOR_TEMPLATES,
    )

    assert len(P109_GOLD_IDLE_OPERATORS) == 12
    assert "vec_stddev" in P109_GOLD_IDLE_OPERATORS
    assert "inst_pnl" in P109_GOLD_IDLE_OPERATORS
    assert len(P109_CROSS_REGION_DATASETS) == 20
    assert "analyst69" in P109_CROSS_REGION_DATASETS
    assert len(P109_GOLD_OPERATOR_TEMPLATES) >= 7


def test_p109_near_miss_rescue_mutations_and_db_loader(tmp_path: Path):
    from worldquant_brain.near_miss_rescuer import (
        build_near_miss_rescue_mutations,
        load_near_miss_rescue_batch,
    )

    muts = build_near_miss_rescue_mutations(
        "rank(close/open)", sharpe=1.52, fitness=0.92, turnover=0.32, fail_reason="FAILED_CORR"
    )
    strategies = {m["strategy"] for m in muts}
    assert {"tvr_decay6", "tvr_hump01", "vol_regime_gate", "corr_breaker_vneut"}.issubset(strategies)

    db = tmp_path / "vault.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE alphas (expression TEXT, sharpe REAL, fitness REAL, turnover REAL, region TEXT, status TEXT)")
    conn.execute("INSERT INTO alphas VALUES ('rank(vwap/close)', 1.48, 0.91, 0.28, 'EUR', 'NEAR_MISS')")
    conn.commit()
    conn.close()

    jobs = load_near_miss_rescue_batch(db, limit=10)
    assert len(jobs) >= 3
    assert all(j["region"] == "EUR" for j in jobs)
    assert all(j["stage"] == "STAGE2_FULL_NEAR_MISS" for j in jobs)


def test_p109_unbuffered_local_runtime_log_config():
    import ast
    from pathlib import Path

    src = Path("scripts/headless_brain_miner.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "configure_brain_miner_runtime_log" in fn_names
    assert 'PYTHONUNBUFFERED' in src
    assert 'line_buffering=True' in src
    assert 'headless_miner.log' in src
