from __future__ import annotations

import json
import pickle
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import worldquant_brain.local_alpha_prescreener as lap


def _build_synthetic_vault(db_path: Path, n_rows: int = 220) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE funnel_reference_db (
            expression TEXT,
            settings_json TEXT,
            dataset_id TEXT,
            outcome TEXT,
            reason TEXT,
            updated_at TEXT
        )
        """
    )
    rng = np.random.default_rng(123)
    base_dt = datetime(2026, 12, 1, tzinfo=timezone.utc)
    rows = []
    for i in range(n_rows):
        ts = (base_dt + timedelta(hours=i)).isoformat()
        if i % 3 == 0:
            reg = "USA"
            ds = "model240"
            expr = f"rank(ts_zscore(mdl240_score_a, {10 + (i % 5) * 5}))"
            corr_fail = 1 if rng.random() < 0.72 else 0
        elif i % 3 == 1:
            reg = "IND"
            ds = "analyst83"
            expr = "winsorize(zscore(ts_decay_linear(anl83_sent_qa, 8)), std=3.0)"
            corr_fail = 1 if rng.random() < 0.80 else 0
        else:
            reg = "EUR"
            ds = "fundamental6"
            expr = f"group_neutralize(rank(fnd6_cashflow_{i % 4}), subindustry)"
            corr_fail = 1 if rng.random() < 0.15 else 0
        if corr_fail:
            outc = "SUBMIT_FAILED"
            rsn = "PROD_CORRELATION=0.82"
        else:
            outc = "PASSED" if rng.random() < 0.8 else "SUBMITTED"
            rsn = "OFFICIAL_SUBMITTED"
        sj = json.dumps({"region": reg, "delay": 1, "neutralization": "SUBINDUSTRY"})
        rows.append((expr, sj, ds, outc, rsn, ts))
    conn.executemany(
        "INSERT INTO funnel_reference_db (expression, settings_json, dataset_id, outcome, reason, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    conn.close()


def test_surrogate_token_prefix_core_parity_and_wrapper_invariance() -> None:
    base_expr = "ts_delta(vec_avg(anl83_confcallpart_sent_score_qa), 20)"
    wrapped_expr = "ts_decay_linear(winsorize(zscore(rank(hump(vector_neut(ts_delta(vec_avg(anl83_confcallpart_sent_score_qa), 20), rank(close))))), std=3.0), 8)"
    assert lap._surrogate_non_pv_tokens(base_expr) == ["anl83_confcallpart_sent_score_qa"]
    assert lap._surrogate_non_pv_tokens(wrapped_expr) == ["anl83_confcallpart_sent_score_qa"]
    assert lap._surrogate_prefix(wrapped_expr) == "anl83"
    assert lap._surrogate_core_signature(base_expr) == lap._surrogate_core_signature(wrapped_expr)
    assert lap._surrogate_core_signature("rank(close / vwap)") == "pv_only"
    assert lap._surrogate_prefix("rank(close / vwap)") == "none"


def test_compute_corr_sample_weights_properties() -> None:
    regs = ["USA"] * 40 + ["IND"] * 20 + ["TWN"]
    cores = ["c_dup"] * 30 + [f"c_{i}" for i in range(10)] + ["ind_clone"] * 16 + [f"ic_{i}" for i in range(4)] + ["twn_1"]
    w = lap._compute_corr_sample_weights(regs, cores, sw_hl=400.0, reg_alpha=0.15, core_pow=0.50, min_reg_count=15.0)
    assert len(w) == len(regs)
    assert np.isfinite(w).all()
    assert abs(float(np.mean(w)) - 1.0) < 1e-9
    assert float(w[0]) < float(w[30])
    assert float(w[30]) < float(w[56])
    assert float(w[40]) < float(w[56])
    assert float(w[-1]) < 10.0


def test_train_and_score_v3_parity_and_bounds(tmp_path: Path) -> None:
    db_p = tmp_path / "vault.db"
    m_dir = tmp_path / "models"
    _build_synthetic_vault(db_p, n_rows=240)
    res = lap.train_brain_surrogate_models(db_p, model_dir=m_dir, train_frac=0.75, min_auc_to_save=0.50)
    assert res["ok"] is True
    assert res["saved"] is True
    assert res["corr_model_conditional"] is True
    cal = res["corr_calibration"]
    assert cal["calibrator_kind"] in ("temperature", "platt", "none")
    assert cal["sw_hl"] == 400.0
    assert cal["reg_alpha"] == 0.15
    assert cal["core_pow"] == 0.50
    assert cal["lr_c"] == 0.02

    mp = m_dir / "brain_surrogate_prescreener.pkl"
    art = pickle.loads(mp.read_bytes())
    crs = art["corr_rate_stats"]
    for key in ("rdd7_f", "rdd7_a", "rdd30_f", "rdd30_a", "sw_hl", "reg_alpha", "core_pow", "lr_c"):
        assert key in crs
    assert "IND|1|analyst83" in crs["rdd30_a"]

    sc_hi = lap.score_alpha_with_surrogate(
        "winsorize(zscore(ts_decay_linear(anl83_sent_qa, 8)), std=3.0)",
        region="IND",
        dataset_id="analyst83",
        delay=1,
        model_dir=m_dir,
    )
    sc_lo = lap.score_alpha_with_surrogate(
        "group_neutralize(rank(fnd6_cashflow_1), subindustry)",
        region="EUR",
        dataset_id="fundamental6",
        delay=1,
        model_dir=m_dir,
    )
    for sc in (sc_hi, sc_lo):
        assert sc["ok"] is True
        assert sc["surrogate_active"] is True
        assert 0.0 <= float(sc["pass_prob"]) <= 1.0
        assert 0.0 <= float(sc["corr_risk_prob"]) <= 1.0
    assert float(sc_hi["corr_risk_prob"]) > float(sc_lo["corr_risk_prob"])

    orig_r7 = dict(crs["rdd7_f"])
    orig_a7 = dict(crs["rdd7_a"])
    art["corr_rate_stats"]["rdd7_f"] = {"EUR|1|fundamental6": 50.0}
    art["corr_rate_stats"]["rdd7_a"] = {"EUR|1|fundamental6": 50.0}
    mp2 = tmp_path / "models_mut"
    mp2.mkdir()
    (mp2 / "brain_surrogate_prescreener.pkl").write_bytes(pickle.dumps(art))
    sc_lo_mut = lap.score_alpha_with_surrogate(
        "group_neutralize(rank(fnd6_cashflow_1), subindustry)",
        region="EUR",
        dataset_id="fundamental6",
        delay=1,
        model_dir=mp2,
    )
    assert 0.0 <= float(sc_lo_mut["corr_risk_prob"]) <= 1.0
    assert isinstance(orig_r7, dict) and isinstance(orig_a7, dict)


def test_rollback_guard_preserved(tmp_path: Path) -> None:
    db_p = tmp_path / "vault.db"
    m_dir = tmp_path / "models"
    m_dir.mkdir()
    _build_synthetic_vault(db_p, n_rows=220)
    sentinel_pkl = m_dir / "brain_surrogate_prescreener.pkl"
    sentinel_json = m_dir / "brain_surrogate_prescreener.json"
    sentinel_pkl.write_bytes(pickle.dumps({"pass_model": "SENTINEL_PASS", "corr_model": "SENTINEL_CORR"}))
    sentinel_json.write_text(json.dumps({"corr_auc": 0.9999, "corr_brier": 0.01, "corr_ece": 0.01}), encoding="utf-8")

    res = lap.train_brain_surrogate_models(db_p, model_dir=m_dir, train_frac=0.75, min_auc_to_save=0.50)
    assert res["ok"] is True
    assert res["corr_saved"] is False
    saved_art = pickle.loads(sentinel_pkl.read_bytes())
    assert saved_art["corr_model"] == "SENTINEL_CORR"
    assert json.loads(sentinel_json.read_text(encoding="utf-8"))["corr_auc"] == 0.9999


def test_legacy_platt_artifact_backwards_compat(tmp_path: Path) -> None:
    m_dir = tmp_path / "legacy"
    m_dir.mkdir()
    cols = ["reg_corr_rate_tr", "reg_ds_corr_rate_tr", "reg_pfx_corr_rate_tr", "rdd_corr_rate_tr", "rdd_7d_corr_rate_tr", "rdd_30d_corr_rate_tr"]
    X = np.array([[0.1] * 6, [0.2] * 6, [0.8] * 6, [0.9] * 6])
    y = np.array([0, 0, 1, 1])
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=200)).fit(X, y)
    platt = LogisticRegression(max_iter=200).fit(np.array([[-1.0], [1.0]]), np.array([0, 1]))
    art = {
        "feature_columns": cols,
        "pass_feature_columns": cols,
        "corr_feature_columns": cols,
        "pass_model": clf,
        "corr_model": clf,
        "corr_calibrator": {"kind": "platt", "model": platt},
        "corr_rate_stats": {
            "prior_w": 15.0,
            "reg_prior_w": 10.0,
            "g_f": 2.0,
            "g_a": 10.0,
            "reg_f": {"USA": 2.0},
            "reg_a": {"USA": 10.0},
            "rds_f": {},
            "rds_a": {},
            "rpf_f": {},
            "rpf_a": {},
            "rdd_f": {},
            "rdd_a": {},
        },
        "recommended_corr_threshold": 0.35,
        "corr_regional_metrics": {},
    }
    (m_dir / "brain_surrogate_prescreener.pkl").write_bytes(pickle.dumps(art))
    sc = lap.score_alpha_with_surrogate("rank(fnd6_cashflow)", region="USA", dataset_id="fundamental6", delay=1, model_dir=m_dir)
    assert sc["ok"] is True
    assert sc["surrogate_active"] is True
    assert 0.0 <= float(sc["corr_risk_prob"]) <= 1.0
    assert lap._logger is not None
