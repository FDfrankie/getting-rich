from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_trading.continuous_rebalance_engine import (
    compute_hrp_penalized_weights,
    compute_vol_regime_scale,
)
from worldquant_brain.d0_and_ast_engine import SQLiteEVPriorityQueue
from worldquant_brain.whitespace_discovery import (
    compute_vault_coverage,
    run_whitespace_discovery,
)


def test_hrp_penalized_weights_and_causal_vol_regime_scale():
    rng = np.random.default_rng(42)
    idx = pd.date_range("2025-01-01", periods=120, freq="1D", tz="UTC")
    a = rng.normal(0.001, 0.01, size=120)
    b = 0.85 * a + rng.normal(0.0005, 0.008, size=120)
    c = rng.normal(0.001, 0.015, size=120)
    df = pd.DataFrame({"A": a, "B": b, "C": c}, index=idx)

    w = compute_hrp_penalized_weights(df, max_single_weight=0.60, min_single_weight=0.05)
    assert set(w.keys()) == {"A", "B", "C"}
    assert abs(sum(w.values()) - 1.0) < 1e-4
    assert all(0.05 <= v <= 0.60 + 1e-6 for v in w.values())

    pr = (df * pd.Series(w)).sum(axis=1)
    scale = compute_vol_regime_scale(pr, window=20, min_scale=0.65, max_scale=1.05)
    assert len(scale) == len(pr)
    assert float(scale.min()) >= 0.65 - 1e-9
    assert float(scale.max()) <= 1.05 + 1e-9


def test_whitespace_discovery_detects_deficits_and_enqueues_valid_candidates(tmp_path):
    vault_p = tmp_path / "vault.json"
    vault_p.write_text(
        json.dumps({
            "submitted": [
                {"alpha_id": "u1", "expression": "rank(close)", "settings": {"region": "USA", "delay": 1}}
                for _ in range(6)
            ],
            "consultant_reserve": [],
        }),
        encoding="utf-8",
    )
    cov = compute_vault_coverage(vault_p)
    assert cov["submitted"] == 6
    deficit_keys = {(d["region"], d["delay"]) for d in cov["deficits"]}
    assert ("USA", 0) in deficit_keys
    assert ("GLB", 1) in deficit_keys
    assert ("USA", 1) not in deficit_keys

    seeds_p = tmp_path / "seeds.json"
    seeds_p.write_text(
        json.dumps({
            "seeds": [
                {
                    "expression": "winsorize(zscore(ts_rank(divide(volume, add(adv20, 1.0)), 20)), std=3.0)",
                    "settings": {"region": "GLB", "delay": 1, "universe": "TOP3000", "neutralization": "SUBINDUSTRY", "decay": 4},
                    "dataset_id": "pv1",
                },
                {
                    "expression": "winsorize(zscore(ts_delta(divide(cashflow_op, add(assets, 1.0)), 60)), std=3.0)",
                    "settings": {"region": "JPN", "delay": 1, "universe": "TOP1600", "neutralization": "SUBINDUSTRY", "decay": 6},
                    "dataset_id": "fundamental6",
                },
            ]
        }),
        encoding="utf-8",
    )
    qdb = tmp_path / "evq.db"
    rep = run_whitespace_discovery(
        vault_json=vault_p,
        seeds_json=seeds_p,
        ev_queue_db=qdb,
        model_dir=tmp_path / "no_model",
        max_per_deficit=4,
        max_total_enqueue=20,
        dry_run=False,
    )
    assert rep["ok"] is True
    assert rep["enqueued"] >= 2
    assert "USA_D0" in rep["by_target"]
    q = SQLiteEVPriorityQueue(qdb)
    try:
        st = q.stats()
        assert int((st.get("queue_by_status") or {}).get("PENDING") or 0) >= 2
    finally:
        q.close()
