from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_trading.meta_labeling import (
    CausalMetaFilter,
    build_causal_meta_features,
    compute_directional_triple_barrier_labels,
    purged_embargoed_walk_forward_splits,
    train_calibrated_meta_ensemble,
)
from crypto_trading.prejudge_gate import compute_risk_parity_portfolio
from crypto_trading.rl_env import PositionOverlayRLEnv
from crypto_trading.strategies.rl_strategy import RLPositionOverlayWrapper
from crypto_trading.strategies.vol_squeeze_funding_strategy import VolSqueezeFundingStrategy
from worldquant_brain.local_alpha_prescreener import (
    extract_alpha_surrogate_features,
    score_alpha_with_surrogate,
    train_brain_surrogate_models,
)


def _synth_ohlcv(n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    idx = pd.date_range("2026-01-01", periods=n, freq="4h", tz="UTC")
    px = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, n)))
    return pd.DataFrame(
        {
            "Open": px * (1.0 - 0.002),
            "High": px * (1.0 + 0.008),
            "Low": px * (1.0 - 0.008),
            "Close": px,
            "Volume": rng.uniform(500.0, 2500.0, n),
            "FUNDING_RATE": rng.normal(0.0001, 0.0002, n),
            "OPEN_INTEREST": np.linspace(1000.0, 1400.0, n),
        },
        index=idx,
    )


def test_p479_meta_features_are_causal_and_purged_cv_blocks_overlap() -> None:
    df_a = _synth_ohlcv(200)
    sig_a = np.where(np.arange(200) % 10 == 0, 0.5, 0.0)
    df_b = df_a.copy()
    df_b.iloc[120:, df_b.columns.get_loc("Close")] *= 3.0
    df_b.iloc[120:, df_b.columns.get_loc("High")] *= 3.0
    f_a = build_causal_meta_features(df_a, sig_a)
    f_b = build_causal_meta_features(df_b, sig_a)
    pd.testing.assert_frame_equal(f_a.iloc[:120], f_b.iloc[:120])

    labels = compute_directional_triple_barrier_labels(df_a, sig_a, max_hold_bars=8)
    assert set(labels["meta_label"].unique()).issubset({0, 1})

    ends = np.minimum(np.arange(120) + 10, 119)
    splits = purged_embargoed_walk_forward_splits(120, ends, n_splits=3, embargo_bars=4, min_train_samples=10)
    assert len(splits) >= 2
    for tr_idx, te_idx in splits:
        assert int(te_idx.min()) > int(tr_idx.max()) + 3
        assert int(ends[tr_idx].max()) < int(te_idx.min())

    nz = np.where(sig_a != 0.0)[0]
    ev_df = f_a.iloc[nz].reset_index(drop=True)
    y_ev = np.array([1 if i % 2 == 0 else 0 for i in range(len(nz))], dtype=np.int32)
    mapped_end = np.minimum(np.arange(len(nz)) + 1, len(nz) - 1)
    tr_out = train_calibrated_meta_ensemble(ev_df, y_ev, mapped_end, n_splits=2, embargo_bars=1, min_train_samples=5)
    assert "oof_auc" in tr_out and 0.0 <= tr_out["oof_auc"] <= 1.0


def test_p479_causal_meta_filter_and_rl_overlay_graceful_fallback(tmp_path: Path) -> None:
    df = _synth_ohlcv(120)
    base = VolSqueezeFundingStrategy(timeframe="4h")
    mf = CausalMetaFilter(base, profile="vol_squeeze_funding_4h", symbol="XRPUSDT", timeframe="4h", model_dir=tmp_path)
    assert mf.enabled is False
    out = mf.generate_signals(df)
    assert "signal" in out.columns

    feats = build_causal_meta_features(df, np.where(np.arange(len(df)) % 5 == 0, 1.0, 0.0))
    fcols = list(feats.columns)
    feats["Close"] = df["Close"].to_numpy()
    env = PositionOverlayRLEnv(feats, fcols, np.where(np.arange(len(df)) % 5 == 0, 0.5, 0.0))
    obs = env.reset()
    assert obs.shape == (env.state_dim,)
    nobs, rew, done, info = env.step(0.2)
    assert nobs.shape == (env.state_dim,)
    assert np.isfinite(rew)
    assert info["scale"] in (0.0, 0.5, 1.0, 1.25)

    wrap = RLPositionOverlayWrapper(base, weights_path=str(tmp_path / "missing.pt"), enabled=True)
    assert wrap.enabled is False
    assert wrap.scale_signal(obs, 0.5) == 0.5


def test_p479_risk_parity_portfolio_and_solusdt_window_drift_contract() -> None:
    idx = pd.date_range("2026-01-01", periods=90, freq="1D", tz="UTC")
    rng = np.random.default_rng(11)
    r1 = pd.Series(rng.normal(0.002, 0.01, 90), index=idx)
    r2 = pd.Series(rng.normal(0.001, 0.02, 90), index=idx)
    rep = compute_risk_parity_portfolio({"A": r1, "B": r2}, periods_per_year=365.0)
    assert rep["ok"] is True
    assert abs(sum(rep["weights"].values()) - 1.0) < 1e-3
    assert rep["weights"]["A"] > rep["weights"]["B"]
    assert -1.0 <= rep["correlation_matrix"]["A"]["B"] <= 1.0
    assert rep["worst_month_dd_pct"] <= 0.0


def test_p479_brain_surrogate_chronological_split_and_fallback(tmp_path: Path) -> None:
    fb = score_alpha_with_surrogate("rank(close)", "USA", "pv1", 1, model_dir=tmp_path / "empty")
    assert fb["surrogate_active"] is False
    assert fb["pass_prob"] == 0.5

    f_map = extract_alpha_surrogate_features("vector_neut(rank(fnd6_ebit), rank(returns))", "IND", "fundamental6", 1)
    assert f_map["has_neut"] == 1.0
    assert f_map["reg_IND"] == 1.0
    assert f_map["ds_is_fnd"] == 1.0

    db = tmp_path / "alpha_vault.db"
    conn = sqlite3.connect(str(db))
    conn.execute(
        """
        CREATE TABLE funnel_reference_db (
            expression TEXT, settings_json TEXT, dataset_id TEXT,
            outcome TEXT, reason TEXT, updated_at TEXT
        )
        """
    )
    rows = []
    for i in range(180):
        is_good = (i % 3 == 0)
        expr = "group_rank(ts_decay_linear(fnd6_ebit, 6), industry)" if is_good else "rank(close)"
        reg = "IND" if is_good else "USA"
        ds = "fundamental6" if is_good else "ai_tuned_pool"
        outc = "PASSED" if is_good else "REJECTED"
        rsn = "QUALIFIED" if is_good else ("PROD_CORRELATION" if i % 2 == 0 else "LOW_SHARPE")
        ts = f"2026-12-{(i // 24) + 1:02d}T{i % 24:02d}:00:00Z"
        rows.append((expr, json.dumps({"region": reg, "delay": 1}), ds, outc, rsn, ts))
    conn.executemany("INSERT INTO funnel_reference_db VALUES (?,?,?,?,?,?)", rows)
    conn.commit()
    conn.close()

    res = train_brain_surrogate_models(db, model_dir=tmp_path / "models", train_frac=0.75, min_auc_to_save=0.55)
    assert res["ok"] is True
    assert res["saved"] is True
    assert res["pass_auc"] >= 0.85
    sc = score_alpha_with_surrogate("group_rank(ts_decay_linear(fnd6_ebit, 6), industry)", "IND", "fundamental6", 1, model_dir=tmp_path / "models")
    assert sc["surrogate_active"] is True
    assert 0.0 <= sc["pass_prob"] <= 1.0
    assert 0.0 <= sc["corr_risk_prob"] <= 1.0
