from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import crypto_trading.ml_trainer as ml_trainer_mod
from crypto_trading.ml_trainer import CryptoMLTrainer


def test_p428_init_model_uses_huber_regularization_and_subsample_freq() -> None:
    captured = {}

    class _FakeLGBMRegressor:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def get_params(self):
            return dict(captured)

    orig_lgb = ml_trainer_mod.lgb
    try:
        if orig_lgb is None:
            fake_mod = types.SimpleNamespace(LGBMRegressor=_FakeLGBMRegressor, LGBMClassifier=_FakeLGBMRegressor)
            ml_trainer_mod.lgb = fake_mod
        trainer = CryptoMLTrainer(model_type="lightgbm", task="regression")
        model = trainer._init_model()
        params = model.get_params()
        assert params.get("objective") == "huber"
        assert params.get("subsample_freq") == 1
        assert params.get("min_child_samples") == 50
        assert params.get("num_leaves") == 15
        assert params.get("max_depth") == 4
        assert float(params.get("reg_alpha")) == 0.5
        assert float(params.get("reg_lambda")) == 5.0
    finally:
        ml_trainer_mod.lgb = orig_lgb


def test_p428_recency_weights_monotonic_and_bounded() -> None:
    w = CryptoMLTrainer._compute_recency_weights(120, halflife_ratio=0.35, min_weight=0.25)
    assert len(w) == 120
    assert np.all(np.diff(w) > 0)
    assert abs(float(np.mean(w)) - 1.0) < 1e-6
    assert float(w[0] / w[-1]) >= 0.25 - 1e-6


def test_p428_cost_aware_oos_computes_real_turnover_and_net_sharpe() -> None:
    preds = np.array([0.0002, -0.0003, 0.005, 0.004, -0.006, 0.007, -0.008, 0.009], dtype=float)
    y_test = np.array([0.001, -0.001, 0.010, -0.004, -0.012, 0.011, 0.003, 0.012], dtype=float)
    res = CryptoMLTrainer._evaluate_cost_aware_oos(
        preds=preds,
        y_test=y_test,
        test_ret=y_test,
        annual_multiplier=10.0,
        task="regression",
        fee_one_way=0.0005,
        signal_deadzone=0.0010,
    )
    assert res["turnover"] > 0.5
    assert abs(res["turnover"] - 0.05) > 0.1
    assert res["active_ratio"] == 0.75
    assert res["gross_sharpe"] > res["annualized_sharpe"]
    assert res["profit_factor"] > 1.0


def test_p428_walk_forward_enforces_purge_and_embargo_gap() -> None:
    n = 360
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    rng = np.random.default_rng(7)
    f1 = rng.normal(0.0, 1.0, size=n)
    f2 = rng.normal(0.0, 1.0, size=n)
    fwd = 0.004 * f1 + rng.normal(0.0, 0.005, size=n)
    df = pd.DataFrame({"f1": f1, "f2": f2, "target_fwd_ret_3": fwd}, index=idx)

    fit_calls = []

    class _DummyFE:
        feature_columns = ["f1", "f2"]

        def compute_features(self, df_in: pd.DataFrame, timeframe: str = "1h") -> pd.DataFrame:
            return df_in.copy()

        @staticmethod
        def get_annualization_factor(timeframe: str = "1h") -> float:
            return 8760.0

    class _LinearStub:
        def __init__(self):
            self.coef = np.zeros(2)
            self.feature_importances_ = np.array([0.8, 0.2])

        def fit(self, X, y, sample_weight=None):
            fit_calls.append({"n": len(X), "has_weight": sample_weight is not None})
            self.coef = np.array([0.004, 0.0])
            return self

        def predict(self, X):
            return X @ self.coef

    trainer = CryptoMLTrainer(model_type="lightgbm", task="regression", horizon=3, timeframe="1h")
    trainer.feature_engineer = _DummyFE()
    trainer._init_model = lambda: _LinearStub()

    orig_fe = ml_trainer_mod.CryptoFeatureEngineer
    try:
        ml_trainer_mod.CryptoFeatureEngineer = _DummyFE
        summary = trainer.walk_forward_train(df, n_splits=4, purge_bars=12, embargo_bars=2)
    finally:
        ml_trainer_mod.CryptoFeatureEngineer = orig_fe

    assert summary["folds"], "Expected at least one walk-forward fold"
    assert all(c["has_weight"] for c in fit_calls)
    first_fold = summary["folds"][0]
    assert first_fold["purge_embargo_gap"] == 14
    assert first_fold["test_start"] == first_fold["train_size"] + 14
    assert "turnover" in first_fold
    assert "gross_sharpe" in first_fold
    assert "profit_factor" in first_fold
    assert abs(summary["mean_turnover"] - 0.05) > 1e-4


def test_p428_retrain_script_defaults_to_three_days() -> None:
    script_path = ROOT / "scripts" / "retrain_crypto_lgbm.py"
    src = script_path.read_text(encoding="utf-8")
    assert "_P428_RETRAIN_CADENCE_3D = True" in src
    assert "default=3.0" in src
    ml_src = (ROOT / "crypto_trading" / "ml_trainer.py").read_text(encoding="utf-8")
    assert '"approved_for_order_entry": False' in ml_src
    assert '"deployment_stage": "SHADOW"' in ml_src
