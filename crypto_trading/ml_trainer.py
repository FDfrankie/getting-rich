"""
Machine Learning Training Pipeline for Directional Crypto Alpha.
Implements:
1. Walk-Forward Cross-Validation (Time-Series Split) without lookahead bias
2. LightGBM and XGBoost Regressors & Classifiers
3. Model evaluation on Information Coefficient (Rank IC), Sharpe Ratio, and Directional Accuracy
4. Feature importance extraction
5. Export & Import weights (.joblib, .json)
"""
import logging
_logger = logging.getLogger(__name__)

import math
import os
from typing import Any

try:
    import joblib
except ImportError:
    joblib = None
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

_P428_LGBM_PURGED_COST_AWARE_TRAINER = True
_P440_ML_TRAINER_FINITE_AND_TIMEFRAME_GUARDS = True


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

    @staticmethod
    def _compute_recency_weights(
        n_samples: int,
        halflife_ratio: float = 0.35,
        min_weight: float = 0.25,
    ) -> np.ndarray:
        if n_samples <= 1:
            return np.ones(max(0, int(n_samples)), dtype=float)
        try:
            hr_raw = float(halflife_ratio)
        except (TypeError, ValueError):
            hr_raw = 0.35
        hr = hr_raw if (not isinstance(halflife_ratio, bool) and math.isfinite(hr_raw) and hr_raw > 0.0) else 0.35
        try:
            mw_raw = float(min_weight)
        except (TypeError, ValueError):
            mw_raw = 0.25
        mw = mw_raw if (not isinstance(min_weight, bool) and math.isfinite(mw_raw)) else 0.25
        halflife = max(1.0, float(n_samples) * hr)
        ages = np.arange(n_samples - 1, -1, -1, dtype=float)
        decay = np.power(0.5, ages / halflife)
        floor = max(0.05, min(0.95, mw))
        weights = floor + (1.0 - floor) * decay
        mean_w = float(np.mean(weights))
        return weights / mean_w if (math.isfinite(mean_w) and mean_w > 0.0) else np.ones(n_samples, dtype=float)

    @staticmethod
    def _fit_with_weights(
        model: Any,
        X_fit: np.ndarray,
        y_fit: np.ndarray,
        sample_weight: np.ndarray | None,
    ) -> None:
        if sample_weight is not None:
            try:
                model.fit(X_fit, y_fit, sample_weight=sample_weight)
                return
            except TypeError as _exc_l89:
                _logger.debug("Suppressed %s at ml_trainer.py:89: %s", type(_exc_l89).__name__, _exc_l89)
        model.fit(X_fit, y_fit)

    @staticmethod
    def _evaluate_cost_aware_oos(
        preds: np.ndarray,
        y_test: np.ndarray,
        test_ret: np.ndarray,
        annual_multiplier: float,
        task: str,
        fee_one_way: float = 0.0005,
        signal_deadzone: float = 0.0010,
        prob: np.ndarray | None = None,
    ) -> dict[str, float]:
        preds_arr = np.asarray(preds, dtype=float)
        ret_arr = np.asarray(test_ret, dtype=float)
        y_arr = np.asarray(y_test, dtype=float)
        valid = np.isfinite(preds_arr) & np.isfinite(ret_arr) & np.isfinite(y_arr)
        if task != "regression":
            prob_arr_full = np.asarray(prob if prob is not None else (preds_arr + 0.5), dtype=float)
            valid = valid & np.isfinite(prob_arr_full)
        else:
            prob_arr_full = None
        if not np.any(valid):
            return {
                "rank_ic": 0.0,
                "directional_accuracy": 0.0,
                "annualized_sharpe": 0.0,
                "gross_sharpe": 0.0,
                "turnover": 0.0,
                "profit_factor": 0.0,
                "active_ratio": 0.0,
            }
        preds_arr = preds_arr[valid]
        ret_arr = ret_arr[valid]
        y_arr = y_arr[valid]
        dz_in = float(signal_deadzone) if math.isfinite(float(signal_deadzone)) else 0.0010
        fee_in = max(0.0, float(fee_one_way)) if math.isfinite(float(fee_one_way)) else 0.0005
        ann_in = float(annual_multiplier) if math.isfinite(float(annual_multiplier)) else 1.0
        if task == "regression":
            deadzone = max(0.0, dz_in)
            positions = np.where(np.abs(preds_arr) >= deadzone, np.sign(preds_arr), 0.0)
            rank_ic = pd.Series(preds_arr).corr(pd.Series(y_arr), method="spearman")
            accuracy = float(np.mean((preds_arr > 0) == (y_arr > 0)))
        else:
            prob_arr = prob_arr_full[valid]
            deadzone = max(0.02, dz_in)
            positions = np.where(np.abs(preds_arr) >= deadzone, np.sign(preds_arr), 0.0)
            rank_ic = pd.Series(prob_arr).corr(pd.Series(y_arr), method="spearman")
            accuracy = float(np.mean((prob_arr > 0.5) == (y_arr == 1)))

        pos_changes = np.abs(np.diff(positions, prepend=0.0))
        turnover = float(np.mean(pos_changes)) if len(pos_changes) > 0 else 0.0
        gross_ret = positions * ret_arr
        net_ret = gross_ret - pos_changes * fee_in
        gross_sharpe = float((np.mean(gross_ret) / (np.std(gross_ret) + 1e-9)) * ann_in)
        net_sharpe = float((np.mean(net_ret) / (np.std(net_ret) + 1e-9)) * ann_in)
        wins = float(np.sum(net_ret[net_ret > 0.0]))
        losses = float(np.abs(np.sum(net_ret[net_ret < 0.0])))
        profit_factor = float(wins / (losses + 1e-9)) if wins > 0.0 else 0.0
        active_ratio = float(np.mean(positions != 0.0)) if len(positions) > 0 else 0.0
        return {
            "rank_ic": float(rank_ic) if (rank_ic is not None and math.isfinite(float(rank_ic))) else 0.0,
            "directional_accuracy": accuracy if math.isfinite(accuracy) else 0.0,
            "annualized_sharpe": net_sharpe if math.isfinite(net_sharpe) else 0.0,
            "gross_sharpe": gross_sharpe if math.isfinite(gross_sharpe) else 0.0,
            "turnover": turnover if math.isfinite(turnover) else 0.0,
            "profit_factor": profit_factor if math.isfinite(profit_factor) else 0.0,
            "active_ratio": active_ratio if math.isfinite(active_ratio) else 0.0,
        }

    def _init_model(self):
        if self.model_type == "lightgbm":
            if self.task == "regression":
                return lgb.LGBMRegressor(
                    objective="huber",
                    n_estimators=350,
                    learning_rate=0.025,
                    num_leaves=15,
                    max_depth=4,
                    min_child_samples=50,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.75,
                    reg_alpha=0.5,
                    reg_lambda=5.0,
                    random_state=42,
                    verbosity=-1,
                )
            else:
                return lgb.LGBMClassifier(
                    n_estimators=350,
                    learning_rate=0.025,
                    num_leaves=15,
                    max_depth=4,
                    min_child_samples=50,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.75,
                    reg_alpha=0.5,
                    reg_lambda=5.0,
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

        gap = max(0, int(purge_bars) + int(embargo_bars))
        annual_multiplier = np.sqrt(
            CryptoFeatureEngineer.get_annualization_factor(self.timeframe) / max(1, int(self.horizon))
        )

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
            train_weights = self._compute_recency_weights(len(X_train))
            self._fit_with_weights(model, X_train, y_train, train_weights)

            if self.task == "regression":
                preds = model.predict(X_test)
                prob = None
            else:
                prob = model.predict_proba(X_test)[:, 1]
                preds = prob - 0.5

            eval_stats = self._evaluate_cost_aware_oos(
                preds=preds,
                y_test=y_test,
                test_ret=test_ret,
                annual_multiplier=annual_multiplier,
                task=self.task,
                prob=prob,
            )

            oof_predictions[test_start:test_end] = preds
            oof_mask[test_start:test_end] = True

            metrics = {
                "fold": fold + 1,
                "train_size": len(X_train),
                "test_start": int(test_start),
                "test_size": len(X_test),
                "purge_embargo_gap": int(gap),
                **eval_stats,
            }
            all_metrics.append(metrics)

        self.model = self._init_model()
        full_weights = self._compute_recency_weights(len(X))
        self._fit_with_weights(self.model, X, y, full_weights)
        self.cv_results = all_metrics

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
            "mean_rank_ic": float(np.mean([m["rank_ic"] for m in all_metrics])) if all_metrics else 0.0,
            "mean_accuracy": float(np.mean([m["directional_accuracy"] for m in all_metrics])) if all_metrics else 0.0,
            "mean_sharpe": float(np.mean([m["annualized_sharpe"] for m in all_metrics])) if all_metrics else 0.0,
            "mean_gross_sharpe": float(np.mean([m["gross_sharpe"] for m in all_metrics])) if all_metrics else 0.0,
            "mean_profit_factor": float(np.mean([m["profit_factor"] for m in all_metrics])) if all_metrics else 0.0,
            "mean_turnover": float(np.mean([m["turnover"] for m in all_metrics])) if all_metrics else 0.0,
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
            train_weights = self._compute_recency_weights(len(X_train))
            self._fit_with_weights(model, X_train, y_train, train_weights)

            if self.task == "regression":
                preds = model.predict(X_test)
                prob = None
            else:
                prob = model.predict_proba(X_test)[:, 1]
                preds = prob - 0.5

            eval_stats = self._evaluate_cost_aware_oos(
                preds=preds,
                y_test=y_test,
                test_ret=test_ret,
                annual_multiplier=annual_multiplier,
                task=self.task,
                prob=prob,
            )

            all_metrics.append(
                {
                    "fold": fold + 1,
                    "train_size": len(X_train),
                    "test_start": int(test_start),
                    "test_size": len(X_test),
                    "purge_embargo_gap": int(gap),
                    **eval_stats,
                }
            )

        self.model = self._init_model()
        full_weights = self._compute_recency_weights(len(X))
        self._fit_with_weights(self.model, X, y, full_weights)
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
            "mean_gross_sharpe": float(np.mean([m["gross_sharpe"] for m in all_metrics])) if all_metrics else 0.0,
            "mean_profit_factor": float(np.mean([m["profit_factor"] for m in all_metrics])) if all_metrics else 0.0,
            "mean_turnover": float(np.mean([m["turnover"] for m in all_metrics])) if all_metrics else 0.0,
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
            "timeframe": self.timeframe,
            "horizon": self.horizon,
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
        trainer = cls(
            model_type=bundle["model_type"],
            task=bundle["task"],
            timeframe=bundle.get("timeframe", "1h"),
            horizon=bundle.get("horizon", 3),
        )
        trainer.model = bundle["model"]
        trainer.feature_names = bundle["feature_names"]
        trainer.cv_results = bundle.get("cv_results", [])
        return trainer

    def predict(self, df_raw: pd.DataFrame, fill_nan: bool = True) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model has not been trained or loaded.")
        processed = self.feature_engineer.compute_features(df_raw, timeframe=self.timeframe)
        X = processed[self.feature_names].values
        if fill_nan:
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
        if isinstance(max_age_days, bool):
            return True
        max_age_f = float(max_age_days)
        if not math.isfinite(max_age_f) or max_age_f < 0.0:
            return True
        return age_days >= max_age_f
    except Exception:
        return True


def retrain_crypto_lgbm_shadow(
    *,
    root: str | os.PathLike[str] = ".",
    symbols: tuple[str, ...] = ("BTC/USDT", "ETH/USDT", "SOL/USDT", "LINK/USDT", "DOGE/USDT", "XRP/USDT"),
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
            "mean_gross_sharpe": summary.get("mean_gross_sharpe", 0.0),
            "mean_profit_factor": summary.get("mean_profit_factor", 0.0),
            "mean_accuracy": summary.get("mean_accuracy", 0.0),
            "mean_turnover": summary.get("mean_turnover", 0.0),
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
        except OSError as _exc_l621:
            _logger.debug("Suppressed %s at ml_trainer.py:621: %s", type(_exc_l621).__name__, _exc_l621)
    return {"ok": True, "manifest": manifest, "summary": summary}
