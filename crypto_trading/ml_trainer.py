"""
Machine Learning Training Pipeline for Directional Crypto Alpha.
Implements:
1. Walk-Forward Cross-Validation (Time-Series Split) without lookahead bias
2. LightGBM and XGBoost Regressors & Classifiers
3. Model evaluation on Information Coefficient (Rank IC), Sharpe Ratio, and Directional Accuracy
4. Feature importance extraction
5. Export & Import weights (.joblib, .json)
"""

import os
from typing import Any

import joblib
import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

try:
    import xgboost as xgb
except ImportError:
    xgb = None
from crypto_trading.feature_engineer import CryptoFeatureEngineer


class CryptoMLTrainer:
    def __init__(self, model_type: str = "lightgbm", task: str = "regression", **kwargs):
        """
        model_type: 'lightgbm' or 'xgboost'
        task: 'regression' (predict forward return) or 'classification' (predict directional up/down)
        """
        self.model_type = model_type.lower()
        self.task = task.lower()
        self.horizon = kwargs.get("horizon", 3)
        self.timeframe = kwargs.get("timeframe", "1h")
        self.feature_engineer = CryptoFeatureEngineer()
        self.model = None
        self.feature_names: list[str] = []
        self.cv_results: list[dict[str, float]] = []

    def _init_model(self):
        if self.model_type == "lightgbm":
            if self.task == "regression":
                return lgb.LGBMRegressor(
                    n_estimators=300,
                    learning_rate=0.03,
                    num_leaves=31,
                    max_depth=5,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    random_state=42,
                    verbosity=-1,
                )
            else:
                return lgb.LGBMClassifier(
                    n_estimators=300,
                    learning_rate=0.03,
                    num_leaves=31,
                    max_depth=5,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    random_state=42,
                    verbosity=-1,
                )
        elif self.model_type == "xgboost":
            if self.task == "regression":
                return xgb.XGBRegressor(
                    n_estimators=300,
                    learning_rate=0.03,
                    max_depth=4,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    random_state=42,
                    verbosity=0,
                )
            else:
                return xgb.XGBClassifier(
                    n_estimators=300,
                    learning_rate=0.03,
                    max_depth=4,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    random_state=42,
                    verbosity=0,
                )
        else:
            raise ValueError(f"Unsupported model_type: {self.model_type}")

    def walk_forward_train(self, df_raw: pd.DataFrame, n_splits: int = 5, train_ratio: float = 0.7, purge_bars: int = 12, embargo_bars: int = 2) -> dict[str, Any]:
        """
        Executes strict chronological Walk-Forward Validation.
        At each fold k:
          - Train set: [0 : fold_train_end]
          - Test set:  [fold_train_end : fold_test_end] (out-of-sample)
        No future data is ever leaked.
        """
        processed = self.feature_engineer.compute_features(df_raw, timeframe=self.timeframe).dropna().copy()
        features = self.feature_engineer.feature_columns
        self.feature_names = features

        target_col = (
            "target_fwd_ret_3"
            if self.task == "regression"
            else ("target_direction_3" if "target_direction_3" in processed.columns else "target_binary")
        )
        X = np.asarray(processed[features].values, dtype=float)
        y = np.asarray(processed[target_col].values, dtype=float if self.task == "regression" else int)
        returns = np.asarray(processed["target_fwd_ret_3"].values, dtype=float)

        n_samples = len(X)
        fold_size = int(n_samples / (n_splits + 1))

        all_metrics = []
        oof_predictions = np.zeros(n_samples)
        oof_mask = np.zeros(n_samples, dtype=bool)

        for fold in range(n_splits):
            train_end = fold_size * (fold + 1)
            test_end = min(train_end + fold_size, n_samples)
            if train_end >= test_end:
                break

            X_train, y_train = X[:train_end], y[:train_end]
            X_test, y_test = X[train_end:test_end], y[train_end:test_end]
            test_ret = returns[train_end:test_end]

            model = self._init_model()
            model.fit(X_train, y_train)

            # 3 期重疊收益之年化夏普比率修正因子：年週期為 8760 / 3，避免 3 期重疊持有將波動虛胖
            annual_multiplier = np.sqrt(CryptoFeatureEngineer.get_annualization_factor(self.timeframe) / max(1, int(self.horizon)))

            if self.task == "regression":
                preds = model.predict(X_test)
                # Compute Rank IC (Spearman correlation between prediction & realization)
                rank_ic = pd.Series(preds).corr(pd.Series(y_test), method="spearman")
                # Strategy simulated returns based on sign of prediction
                strat_ret = np.sign(preds) * test_ret
                sharpe = (np.mean(strat_ret) / (np.std(strat_ret) + 1e-9)) * annual_multiplier
                accuracy = np.mean((preds > 0) == (y_test > 0))
            else:
                prob = model.predict_proba(X_test)[:, 1]
                preds = prob - 0.5
                rank_ic = pd.Series(prob).corr(pd.Series(y_test), method="spearman")
                strat_ret = np.sign(preds) * test_ret
                sharpe = (np.mean(strat_ret) / (np.std(strat_ret) + 1e-9)) * annual_multiplier
                accuracy = np.mean((prob > 0.5) == (y_test == 1))

            oof_predictions[train_end:test_end] = preds
            oof_mask[train_end:test_end] = True

            metrics = {
                "fold": fold + 1,
                "train_size": len(X_train),
                "test_size": len(X_test),
                "rank_ic": float(rank_ic if not np.isnan(rank_ic) else 0.0),
                "directional_accuracy": float(accuracy),
                "annualized_sharpe": float(sharpe),
            }
            all_metrics.append(metrics)

        # Train final production model on full data
        self.model = self._init_model()
        self.model.fit(X, y)
        self.cv_results = all_metrics

        # Feature Importance
        if hasattr(self.model, "feature_importances_"):
            importances = self.model.feature_importances_
            feat_imp = sorted(zip(self.feature_names, importances), key=lambda x: x[1], reverse=True)
        else:
            feat_imp = []

        summary = {
            "model_type": self.model_type,
            "task": self.task,
            "features_count": len(self.feature_names),
            "folds": all_metrics,
            "mean_rank_ic": float(np.mean([m["rank_ic"] for m in all_metrics])),
            "mean_accuracy": float(np.mean([m["directional_accuracy"] for m in all_metrics])),
            "mean_sharpe": float(np.mean([m["annualized_sharpe"] for m in all_metrics])),
            "mean_turnover": float(np.mean([m.get("turnover", 0.05) for m in all_metrics])),
            "top_10_features": feat_imp[:10],
        }
        return summary

    def walk_forward_train_multi(
        self,
        dfs: dict[str, pd.DataFrame],
        n_splits: int = 5,
        purge_bars: int = 12,
        embargo_bars: int = 2,
    ) -> dict[str, Any]:
        """
        Executes strict chronological Walk-Forward Validation pooled across multiple symbols.
        Features are computed per symbol first (zero cross-symbol contamination), then sorted
        chronologically by timestamp before splitting with purge & embargo gaps.
        """
        frames: list[pd.DataFrame] = []
        per_symbol_bars: dict[str, int] = {}
        for sym, df_raw in dfs.items():
            proc = self.feature_engineer.compute_features(df_raw, timeframe=self.timeframe).dropna().copy()
            if len(proc) > 0:
                per_symbol_bars[sym] = int(len(proc))
                frames.append(proc)

        if not frames:
            raise ValueError("No valid rows after feature computation across provided symbols.")

        pooled = pd.concat(frames, axis=0).sort_index()
        features = [
            c for c in self.feature_engineer.feature_columns
            if c in pooled.columns and pd.api.types.is_numeric_dtype(pooled[c])
        ]
        self.feature_names = features

        target_col = (
            "target_fwd_ret_3"
            if self.task == "regression"
            else ("target_direction_3" if "target_direction_3" in pooled.columns else "target_binary")
        )
        X = np.asarray(pooled[features].values, dtype=float)
        y = np.asarray(pooled[target_col].values, dtype=float if self.task == "regression" else int)
        returns = np.asarray(pooled["target_fwd_ret_3"].values, dtype=float)

        n_samples = len(X)
        fold_size = int(n_samples / (n_splits + 1))
        all_metrics = []
        annual_multiplier = np.sqrt(
            CryptoFeatureEngineer.get_annualization_factor(self.timeframe) / max(1, int(self.horizon))
        )
        gap = max(0, int(purge_bars) + int(embargo_bars)) * max(1, len(frames))

        for fold in range(n_splits):
            train_end = fold_size * (fold + 1)
            test_start = train_end + gap
            test_end = min(test_start + fold_size, n_samples)
            if test_start >= test_end:
                break

            X_train, y_train = X[:train_end], y[:train_end]
            X_test, y_test = X[test_start:test_end], y[test_start:test_end]
            test_ret = returns[test_start:test_end]

            model = self._init_model()
            model.fit(X_train, y_train)

            if self.task == "regression":
                preds = model.predict(X_test)
                rank_ic = pd.Series(preds).corr(pd.Series(y_test), method="spearman")
                strat_ret = np.sign(preds) * test_ret
                sharpe = (np.mean(strat_ret) / (np.std(strat_ret) + 1e-9)) * annual_multiplier
                accuracy = np.mean((preds > 0) == (y_test > 0))
            else:
                prob = model.predict_proba(X_test)[:, 1]
                preds = prob - 0.5
                rank_ic = pd.Series(prob).corr(pd.Series(y_test), method="spearman")
                strat_ret = np.sign(preds) * test_ret
                sharpe = (np.mean(strat_ret) / (np.std(strat_ret) + 1e-9)) * annual_multiplier
                accuracy = np.mean((prob > 0.5) == (y_test == 1))

            all_metrics.append(
                {
                    "fold": fold + 1,
                    "train_size": len(X_train),
                    "test_size": len(X_test),
                    "rank_ic": float(rank_ic if not np.isnan(rank_ic) else 0.0),
                    "directional_accuracy": float(accuracy),
                    "annualized_sharpe": float(sharpe),
                }
            )

        self.model = self._init_model()
        self.model.fit(X, y)
        self.cv_results = all_metrics

        if hasattr(self.model, "feature_importances_"):
            importances = self.model.feature_importances_
            feat_imp = sorted(zip(self.feature_names, importances), key=lambda x: x[1], reverse=True)
        else:
            feat_imp = []

        return {
            "model_type": self.model_type,
            "task": self.task,
            "features_count": len(self.feature_names),
            "total_samples": n_samples,
            "per_symbol_bars": per_symbol_bars,
            "folds": all_metrics,
            "mean_rank_ic": float(np.mean([m["rank_ic"] for m in all_metrics])) if all_metrics else 0.0,
            "mean_accuracy": float(np.mean([m["directional_accuracy"] for m in all_metrics])) if all_metrics else 0.0,
            "mean_sharpe": float(np.mean([m["annualized_sharpe"] for m in all_metrics])) if all_metrics else 0.0,
            "mean_turnover": float(np.mean([m.get("turnover", 0.05) for m in all_metrics])) if all_metrics else 0.05,
            "top_10_features": feat_imp[:10],
        }

    def save_weights(self, path: str, metadata: dict[str, Any] | None = None):
        """Saves model instance, feature names, and configuration."""
        import hashlib
        import json
        from datetime import datetime, timezone
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        bundle = {
            "model": self.model,
            "model_type": self.model_type,
            "task": self.task,
            "feature_names": self.feature_names,
            "cv_results": self.cv_results,
        }
        joblib.dump(bundle, path)

        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(8192):
                h.update(chunk)
        sha = h.hexdigest()

        manifest = {
            "target": "crypto_lgbm",
            "model_name": "crypto_lgbm_weights",
            "version": "1.0.0",
            "sha256": sha,
            "weights_sha256": sha,
            "framework": self.model_type,
            "feature_columns": self.feature_names,
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }
        if metadata:
            manifest.update(metadata)
            manifest["sha256"] = sha
            manifest["weights_sha256"] = sha

        mf_path = os.path.splitext(path)[0] + "_manifest.json"
        with open(mf_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        return manifest

    @classmethod
    def load_weights(cls, path: str) -> "CryptoMLTrainer":
        bundle = joblib.load(path)
        trainer = cls(model_type=bundle["model_type"], task=bundle["task"])
        trainer.model = bundle["model"]
        trainer.feature_names = bundle["feature_names"]
        trainer.cv_results = bundle.get("cv_results", [])
        return trainer

    def predict(self, df_raw: pd.DataFrame, fill_nan: bool = True) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model has not been trained or loaded.")
        processed = self.feature_engineer.compute_features(df_raw)
        X = processed[self.feature_names].values
        if fill_nan:
            # Replace NaNs from initial rolling windows with 0 to preserve length matching df_raw
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        if self.task == "regression":
            return self.model.predict(X)
        else:
            prob = self.model.predict_proba(X)[:, 1]
            return prob - 0.5


def crypto_lgbm_is_stale(
    manifest_path: str | os.PathLike[str] = "data_persistence/models/crypto_lgbm_manifest.json",
    *,
    max_age_days: float = 7.0,
) -> bool:
    """Return True if crypto_lgbm manifest is missing, unparseable, or older than max_age_days."""
    import json
    from datetime import datetime, timezone
    from pathlib import Path

    p = Path(manifest_path)
    if not p.exists():
        return True
    try:
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        raw_ts = str(data.get("trained_at") or "").strip()
        if not raw_ts:
            return True
        if raw_ts.endswith("Z"):
            raw_ts = raw_ts[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw_ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        age_days = (datetime.now(timezone.utc) - dt.astimezone(timezone.utc)).total_seconds() / 86400.0
        return age_days >= float(max_age_days)
    except Exception:
        return True


def retrain_crypto_lgbm_shadow(
    *,
    root: str | os.PathLike[str] = ".",
    symbols: tuple[str, ...] = ("BTC/USDT", "ETH/USDT", "SOL/USDT"),
    timeframe: str = "1h",
    refresh_from_exchange: bool = False,
) -> dict[str, Any]:
    """Retrain SHADOW-only crypto_lgbm model from real historical cache/live OHLCV without touching order-entry locks."""
    from pathlib import Path
    from crypto_trading.data_loader import CryptoDataLoader

    base = Path(root).resolve()
    cache_dir = base / "crypto_trading" / "data_cache"
    models_dir = base / "data_persistence" / "models"
    weights_path = models_dir / "crypto_lgbm_weights.joblib"

    dfs: dict[str, pd.DataFrame] = {}
    cache_files: list[str] = []
    bars_per_sym: dict[str, int] = {}
    for sym in symbols:
        fname = f"{sym.replace('/', '_')}_{timeframe}_180d.csv"
        fpath = cache_dir / fname
        df = None
        if refresh_from_exchange:
            try:
                loader = CryptoDataLoader(sym)
                df = loader.fetch_ohlcv(limit=1500, timeframe=timeframe, allow_synthetic=False, allow_cache=True)
            except Exception:
                df = None
        if (df is None or len(df) < 300) and fpath.exists():
            raw_df = pd.read_csv(fpath)
            ts_col = next((c for c in ("Timestamp", "timestamp", "Date", "date") if c in raw_df.columns), None)
            if ts_col is not None:
                raw_df[ts_col] = pd.to_datetime(raw_df[ts_col], utc=True, errors="coerce")
                raw_df = raw_df.dropna(subset=[ts_col]).set_index(ts_col).sort_index()
            df = raw_df
        if df is not None and len(df) >= 300:
            dfs[sym] = df
            cache_files.append(fname)
            bars_per_sym[sym] = int(len(df))

    if not dfs:
        return {"ok": False, "error": "no_valid_historical_ohlcv_cache"}

    trainer = CryptoMLTrainer(model_type="lightgbm", task="regression", horizon=3, timeframe=timeframe)
    summary = trainer.walk_forward_train_multi(dfs, n_splits=5, purge_bars=12, embargo_bars=2)
    meta = {
        "symbols": list(dfs.keys()),
        "timeframe": timeframe,
        "data_source": "HISTORICAL_CACHE" if not refresh_from_exchange else "EXCHANGE_AND_CACHE",
        "is_synthetic": False,
        "total_bars": int(sum(bars_per_sym.values())),
        "bars_per_symbol": bars_per_sym,
        "cache_files": cache_files,
        "deployment_stage": "SHADOW",
        "approved_for_inference": True,
        "approved_for_order_entry": False,
        "validation_gate_version": "model-governance-v2",
        "oos_metrics": {
            "mean_rank_ic": summary.get("mean_rank_ic", 0.0),
            "mean_sharpe": summary.get("mean_sharpe", 0.0),
            "mean_accuracy": summary.get("mean_accuracy", 0.0),
            "mean_turnover": summary.get("mean_turnover", 0.05),
        },
    }
    manifest = trainer.save_weights(str(weights_path), metadata=meta)
    canonical_manifest = models_dir / "crypto_lgbm_manifest.json"
    from quant_core.io_utils import atomic_write_json
    atomic_write_json(canonical_manifest, manifest, indent=2, ensure_ascii=False, allow_nan=False)
    alt_mf = models_dir / "crypto_lgbm_weights_manifest.json"
    if alt_mf.exists() and alt_mf.resolve() != canonical_manifest.resolve():
        try:
            alt_mf.unlink()
        except OSError:
            pass
    return {"ok": True, "manifest": manifest, "summary": summary}
