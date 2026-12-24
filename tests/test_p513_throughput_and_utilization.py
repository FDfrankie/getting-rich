from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.research_vt_tsmom_sleeve_ablation import combine_trend_sleeve, compute_cscv_pbo
from worldquant_brain.local_alpha_prescreener import _calibrate_corr_threshold


def test_p513_alpha_factory_safe_batch_size_aligned_to_10_with_full_cap_6() -> None:
    root = Path(__file__).resolve().parents[1]
    src = (root / "worldquant_brain" / "alpha_factory_v2.py").read_text(encoding="utf-8")
    ast.parse(src)
    assert 'os.getenv("BRAIN_MULTI_SIM_SAFE_BATCH_SIZE", "10")' in src
    assert 'os.getenv("BRAIN_FULL_SIM_SAFE_BATCH_SIZE", "6")' in src


def test_p513_corr_threshold_unlocks_sub_050_under_fp_budget() -> None:
    root = Path(__file__).resolve().parents[1]
    src = (root / "worldquant_brain" / "local_alpha_prescreener.py").read_text(encoding="utf-8")
    ast.parse(src)
    assert ("min_thr=0.32" in src) or ("min_thr=0.20" in src)

    rng = np.random.default_rng(42)
    pass_probs = rng.uniform(0.28, 0.43, size=100)
    corr_probs = rng.uniform(0.40, 0.54, size=100)
    probs = np.concatenate([pass_probs, corr_probs])
    y_pass = np.array([1] * 100 + [0] * 100, dtype=np.int32)
    y_corr = np.array([0] * 100 + [1] * 100, dtype=np.int32)

    old_cal = _calibrate_corr_threshold(y_pass, y_corr, probs, max_pass_fp_rate=0.08, min_thr=0.50, max_thr=0.90)
    new_cal = _calibrate_corr_threshold(y_pass, y_corr, probs, max_pass_fp_rate=0.08, min_thr=0.32, max_thr=0.90)
    assert new_cal["val_pass_fp_rate"] <= 0.08
    assert new_cal["recommended_corr_threshold"] < 0.50
    assert new_cal["val_corr_recall"] > old_cal["val_corr_recall"] + 0.30


def test_p513_vt_tsmom_sleeve_ablation_math_and_pbo() -> None:
    idx = pd.date_range("2025-01-01", periods=120, freq="1D", tz="UTC")
    rng = np.random.default_rng(7)
    eth = pd.Series(rng.normal(0.002, 0.015, size=120), index=idx)
    sui = pd.Series(rng.normal(0.002, 0.018, size=120), index=idx)
    link = pd.Series(rng.normal(0.002, 0.016, size=120), index=idx)
    xrp = pd.Series(rng.normal(0.001, 0.012, size=120), index=idx)
    comb = combine_trend_sleeve({"ETHUSDT": eth, "SUIUSDT": sui, "LINKUSDT": link}, xrp_daily=xrp, xrp_weight=0.50)
    assert comb["ok"] is True
    assert abs(sum(comb["sleeve_weights"].values()) - 1.0) < 1e-3
    assert "corr_sleeve_vs_xrp" in comb
    assert "portfolio_metrics" in comb
    mat = np.column_stack([eth.to_numpy(), sui.to_numpy(), link.to_numpy()])
    pbo = compute_cscv_pbo(mat, n_blocks=8)
    assert 0.0 <= pbo <= 1.0
