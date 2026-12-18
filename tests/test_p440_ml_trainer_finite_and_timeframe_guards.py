from __future__ import annotations

import json
import math
import pickle
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import crypto_trading.ml_trainer as ml_mod
from crypto_trading.ml_trainer import CryptoMLTrainer, crypto_lgbm_is_stale


class _PickleJoblibShim:
    @staticmethod
    def dump(obj, path):
        with open(path, "wb") as fh:
            pickle.dump(obj, fh)

    @staticmethod
    def load(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)


class _DummyRegressor:
    def predict(self, X):
        return np.zeros(len(X), dtype=float)


class TestP440MlTrainerFiniteAndTimeframeGuards(unittest.TestCase):
    def test_evaluate_cost_aware_oos_handles_nan_inf_and_empty(self) -> None:
        preds = np.array([0.01, float("nan"), -0.02, float("inf"), 0.005], dtype=float)
        y_test = np.array([0.01, 0.02, -0.01, 0.03, 0.004], dtype=float)
        rets = np.array([0.01, 0.02, -0.01, float("nan"), 0.004], dtype=float)
        stats = CryptoMLTrainer._evaluate_cost_aware_oos(
            preds=preds,
            y_test=y_test,
            test_ret=rets,
            annual_multiplier=10.0,
            task="regression",
            fee_one_way=0.0005,
            signal_deadzone=0.001,
        )
        for k, v in stats.items():
            self.assertTrue(math.isfinite(v), f"{k} not finite: {v}")
        self.assertGreater(stats["annualized_sharpe"], 0.0)

        empty_stats = CryptoMLTrainer._evaluate_cost_aware_oos(
            preds=np.array([float("nan")]),
            y_test=np.array([0.01]),
            test_ret=np.array([0.01]),
            annual_multiplier=10.0,
            task="regression",
        )
        self.assertEqual(empty_stats["annualized_sharpe"], 0.0)
        self.assertEqual(empty_stats["profit_factor"], 0.0)

    def test_recency_weights_and_stale_guard_reject_non_finite(self) -> None:
        w = CryptoMLTrainer._compute_recency_weights(
            20, halflife_ratio=float("nan"), min_weight=float("inf")
        )
        self.assertEqual(len(w), 20)
        self.assertTrue(np.all(np.isfinite(w)))
        self.assertAlmostEqual(float(np.mean(w)), 1.0, places=6)

        with tempfile.TemporaryDirectory() as tmp:
            mf = Path(tmp) / "crypto_lgbm_manifest.json"
            mf.write_text(
                json.dumps({"trained_at": datetime.now(timezone.utc).isoformat()}),
                encoding="utf-8",
            )
            self.assertFalse(crypto_lgbm_is_stale(mf, max_age_days=7.0))
            self.assertTrue(crypto_lgbm_is_stale(mf, max_age_days=float("nan")))
            self.assertTrue(crypto_lgbm_is_stale(mf, max_age_days=-1.0))

    def test_save_load_preserves_timeframe_and_predict_forwards_timeframe(self) -> None:
        orig_joblib = ml_mod.joblib
        if ml_mod.joblib is None:
            ml_mod.joblib = _PickleJoblibShim
        try:
            trainer = CryptoMLTrainer(model_type="lightgbm", task="regression", horizon=5, timeframe="15m")
            trainer.model = _DummyRegressor()
            trainer.feature_names = ["f1"]
            with tempfile.TemporaryDirectory() as tmp:
                wpath = Path(tmp) / "model.joblib"
                trainer.save_weights(str(wpath))
                loaded = CryptoMLTrainer.load_weights(str(wpath))
            self.assertEqual(loaded.timeframe, "15m")
            self.assertEqual(loaded.horizon, 5)

            seen_tf = {}

            def _capture_features(df_raw, timeframe="1h"):
                seen_tf["timeframe"] = timeframe
                return pd.DataFrame({"f1": [1.0, 2.0]})

            loaded.feature_engineer.compute_features = _capture_features
            preds = loaded.predict(pd.DataFrame({"close": [100.0, 101.0]}))
            self.assertEqual(seen_tf.get("timeframe"), "15m")
            self.assertEqual(len(preds), 2)
        finally:
            ml_mod.joblib = orig_joblib


if __name__ == "__main__":
    unittest.main()
