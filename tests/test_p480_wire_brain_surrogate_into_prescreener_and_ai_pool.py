from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from worldquant_brain.ai_tuned_pool_loader import load_ai_tuned_pool_batch
from worldquant_brain.local_alpha_prescreener import (
    extract_alpha_surrogate_features,
    prescreen_candidates,
)


class _DummySurrogateModel:
    def __init__(self, target_col_idx: int, high_val: float, low_val: float) -> None:
        self.target_col_idx = target_col_idx
        self.high_val = high_val
        self.low_val = low_val

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        out = []
        for row in X:
            p = self.high_val if float(row[self.target_col_idx]) > 0.5 else self.low_val
            out.append([1.0 - p, p])
        return np.asarray(out, dtype=np.float64)


def _write_fake_surrogate(model_dir: Path) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    cols = list(extract_alpha_surrogate_features("rank(close)", "USA", "pv1", 1).keys())
    reg_usa_idx = cols.index("reg_USA")
    op_vneut_idx = cols.index("op_vector_neut")
    artifact = {
        "feature_columns": cols,
        "pass_model": _DummySurrogateModel(op_vneut_idx, high_val=0.48, low_val=0.10),
        "corr_model": _DummySurrogateModel(reg_usa_idx, high_val=0.92, low_val=0.15),
    }
    mp = model_dir / "brain_surrogate_prescreener.pkl"
    with mp.open("wb") as fh:
        pickle.dump(artifact, fh)
    return mp


def test_p480_prescreen_candidates_blocks_high_surrogate_corr_risk_non_pv(tmp_path: Path) -> None:
    model_dir = tmp_path / "models"
    _write_fake_surrogate(model_dir)
    idx = pd.date_range("2025-01-01", periods=30, freq="D")
    panel = {"close": pd.DataFrame({"A": np.linspace(10.0, 12.0, 30), "B": np.linspace(20.0, 18.0, 30)}, index=idx)}

    res_usa = prescreen_candidates(
        ["group_rank(ts_backfill(fnd6_ebit, 60), industry)"],
        panel,
        region="USA",
        dataset_id="fundamental6",
        surrogate_model_dir=model_dir,
        max_surrogate_corr_risk=0.85,
    )
    assert len(res_usa) == 1
    assert res_usa[0].passed is False
    assert "SURROGATE_CORR_RISK" in res_usa[0].reason

    res_ind = prescreen_candidates(
        ["group_rank(ts_backfill(fnd6_ebit, 60), industry)"],
        panel,
        region="IND",
        dataset_id="fundamental6",
        surrogate_model_dir=model_dir,
        max_surrogate_corr_risk=0.85,
    )
    assert len(res_ind) == 1
    assert res_ind[0].passed is True
    assert res_ind[0].reason == "BYPASS_NON_PV_TO_BRAIN"

    res_fallback = prescreen_candidates(
        ["group_rank(ts_backfill(fnd6_ebit, 60), industry)"],
        panel,
        region="USA",
        dataset_id="fundamental6",
        surrogate_model_dir=tmp_path / "no_model",
    )
    assert len(res_fallback) == 1
    assert res_fallback[0].passed is True


def test_p480_ai_tuned_pool_loader_filters_surrogate_corr_and_boosts_pass_prob(tmp_path: Path) -> None:
    model_dir = tmp_path / "models"
    _write_fake_surrogate(model_dir)
    pool_dir = tmp_path / "pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "vault.db"

    items = []
    for i in range(60):
        items.append(
            {
                "expression": f"group_rank(ts_zscore(close, {20 + (i % 10)}), industry)",
                "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "decay": 4, "neutralization": "SUBINDUSTRY", "truncation": 0.05},
                "dataset_id": "pv1",
                "priority": 95,
            }
        )
    items.append(
        {
            "expression": "group_rank(ts_zscore(close, 21), industry)",
            "settings": {"region": "IND", "universe": "TOP500", "delay": 1, "decay": 4, "neutralization": "SUBINDUSTRY", "truncation": 0.05},
            "dataset_id": "pv1",
            "priority": 90,
        }
    )
    items.append(
        {
            "expression": "vector_neut(group_rank(ts_zscore(close, 22), industry), rank(returns))",
            "settings": {"region": "IND", "universe": "TOP500", "delay": 1, "decay": 4, "neutralization": "SUBINDUSTRY", "truncation": 0.05},
            "dataset_id": "pv1",
            "priority": 90,
        }
    )
    master = {"batch_id": "master_test", "candidates": items}
    (pool_dir / "ai_tuned_batch_master.json").write_text(json.dumps(master), encoding="utf-8")

    batch = load_ai_tuned_pool_batch(
        db_path,
        limit=10,
        pool_dir=pool_dir,
        max_surrogate_corr_risk=0.88,
        surrogate_model_dir=model_dir,
    )
    assert len(batch) == 2
    assert all(j["settings"]["region"] == "IND" for j in batch)
    assert "vector_neut(" in batch[0]["expression"]
    assert batch[0]["surrogate_pass_prob"] > batch[1]["surrogate_pass_prob"]
