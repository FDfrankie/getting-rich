"""Strict Triple-Barrier Labeling, OOF Meta-Labeling, Cross-Sectional LambdaRank Group Builder,
and Overfitting Gates (DSR / PBO / CPCV / Trial Registry) — Gates M1–M10.

References:
- Lopez de Prado (2018), Advances in Financial Machine Learning (Triple-Barrier, Meta-Labeling, Purging).
- Bailey, Borwein, Lopez de Prado & Zhu (2014/2017), Deflated Sharpe Ratio (DSR) & Probability of Backtest Overfitting (PBO).
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
from contextlib import closing
import sqlite3
from statistics import NormalDist
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import pandas as pd
from worldquant_brain.sqlite_resilience import ensure_schema_from_ddl

_logger = logging.getLogger(__name__)
_P431_META_LABELING_DIRECTIONAL_OI_AND_FINITE_GUARD = True


def compute_triple_barrier_labels(
    df_or_close: pd.DataFrame | pd.Series,
    *,
    pt_mult: float = 2.0,
    sl_mult: float = 1.5,
    max_hold_bars: int = 12,
    vol_window: int = 24,
    roundtrip_cost_bps: float = 6.0,
    intrabar_tie_rule: str = "AMBIGUOUS_LOSS_FIRST",
) -> pd.DataFrame:
    """Gate M1, M3 & M5: Event-driven Triple-Barrier labels using strictly trailing volatility sigma_t (:t),
    recording event_start, event_end, first_touch_type, first_touch_price, and net-of-cost return.
    """
    if isinstance(df_or_close, pd.Series):
        c = pd.to_numeric(df_or_close, errors="coerce").to_numpy(dtype=float)
        h = c.copy()
        l = c.copy()
        o = c.copy()
        idx = df_or_close.index
    else:
        c = pd.to_numeric(df_or_close["Close"], errors="coerce").to_numpy(dtype=float)
        h = pd.to_numeric(df_or_close.get("High", df_or_close["Close"]), errors="coerce").to_numpy(dtype=float)
        l = pd.to_numeric(df_or_close.get("Low", df_or_close["Close"]), errors="coerce").to_numpy(dtype=float)
        o = pd.to_numeric(df_or_close.get("Open", df_or_close["Close"]), errors="coerce").to_numpy(dtype=float)
        idx = df_or_close.index

    log_ret = pd.Series(np.log(np.maximum(c, 1e-12))).diff().fillna(0.0)
    sigma_t = (
        log_ret.rolling(vol_window, min_periods=max(5, vol_window // 2))
        .std(ddof=1)
        .fillna(0.005)
        .clip(lower=0.001)
        .to_numpy()
    )

    n = len(c)
    cost_rate = float(roundtrip_cost_bps) / 10000.0
    labels = np.zeros(n, dtype=int)
    tb_gross_rets = np.zeros(n, dtype=float)
    tb_net_rets = np.zeros(n, dtype=float)
    hold_bars = np.zeros(n, dtype=int)
    event_end_idx = np.arange(n, dtype=int)
    first_touch_types: list[str] = ["VERTICAL_TIME"] * n
    first_touch_prices = c.copy()

    for i in range(n - 1):
        entry = c[i]
        if not np.isfinite(entry) or entry <= 0:
            continue
        sig_i = sigma_t[i]
        upper = entry * math.exp(pt_mult * sig_i)
        lower = entry * math.exp(-sl_mult * sig_i)
        end_j = min(n - 1, i + max_hold_bars)

        hit = 0
        exit_j = end_j
        touch_type = "VERTICAL_TIME"
        touch_price = c[end_j]

        for j in range(i + 1, end_j + 1):
            hit_pt = h[j] >= upper
            hit_sl = l[j] <= lower
            if hit_pt and hit_sl:
                exit_j = j
                touch_type = "AMBIGUOUS_INTRABAR"
                if intrabar_tie_rule == "AMBIGUOUS_NEUTRAL":
                    hit = 0
                    touch_price = c[j]
                else:
                    hit = -1
                    touch_price = min(o[j], lower) if o[j] < lower else lower
                break
            elif hit_sl:
                hit = -1
                exit_j = j
                touch_type = "STOP_LOSS"
                touch_price = o[j] if o[j] < lower else lower
                break
            elif hit_pt:
                hit = 1
                exit_j = j
                touch_type = "PROFIT_TAKE"
                touch_price = o[j] if o[j] > upper else upper
                break

        gross_r = (touch_price - entry) / entry
        net_r = gross_r - cost_rate
        labels[i] = hit
        tb_gross_rets[i] = gross_r
        tb_net_rets[i] = net_r
        hold_bars[i] = exit_j - i
        event_end_idx[i] = exit_j
        first_touch_types[i] = touch_type
        first_touch_prices[i] = touch_price

    return pd.DataFrame(
        {
            "event_start_idx": np.arange(n, dtype=int),
            "event_end_idx": event_end_idx,
            "sigma_t": sigma_t,
            "tb_label": labels,
            "tb_return": tb_gross_rets,
            "tb_net_return": tb_net_rets,
            "tb_hold_bars": hold_bars,
            "first_touch_type": first_touch_types,
            "first_touch_price": first_touch_prices,
        },
        index=idx,
    )


def purge_overlapping_events(
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    event_start_idx: np.ndarray,
    event_end_idx: np.ndarray,
    *,
    embargo_bars: int = 5,
) -> np.ndarray:
    """Gate M3: Purge any training event whose [event_start, event_end] overlaps with any test event window + embargo."""
    if len(train_indices) == 0 or len(test_indices) == 0:
        return train_indices
    t_min_start = int(np.min(event_start_idx[test_indices]))
    t_max_end = int(np.max(event_end_idx[test_indices])) + max(0, int(embargo_bars))

    keep_mask = np.ones(len(train_indices), dtype=bool)
    for k, tr_i in enumerate(train_indices):
        s_i = int(event_start_idx[tr_i])
        e_i = int(event_end_idx[tr_i])
        if s_i <= t_max_end and e_i >= t_min_start:
            keep_mask[k] = False
    return train_indices[keep_mask]


def generate_oof_meta_labels(
    X: np.ndarray,
    primary_targets: np.ndarray,
    realized_fwd_returns: np.ndarray,
    event_start_idx: np.ndarray,
    event_end_idx: np.ndarray,
    primary_model_factory: Callable[[], Any],
    *,
    n_splits: int = 4,
    roundtrip_cost: float = 0.0006,
    embargo_bars: int = 5,
) -> dict[str, Any]:
    """Gate M2 & M5: Build strictly Out-Of-Fold (OOF) primary predictions with event-interval purging,
    then define cost-adjusted Meta-Labels (1 iff side * realized_return - cost > 0).
    """
    n = len(X)
    oof_pred = np.zeros(n, dtype=float)
    oof_side = np.zeros(n, dtype=float)
    oof_valid = np.zeros(n, dtype=bool)
    fold_size = n // (n_splits + 1)

    for fold in range(1, n_splits + 1):
        test_start = fold * fold_size
        test_end = min(n, (fold + 1) * fold_size)
        test_idx = np.arange(test_start, test_end, dtype=int)
        raw_train_idx = np.arange(0, test_start, dtype=int)
        purged_train_idx = purge_overlapping_events(
            raw_train_idx, test_idx, event_start_idx, event_end_idx, embargo_bars=embargo_bars
        )
        if len(purged_train_idx) < 15:
            continue
        m = primary_model_factory()
        m.fit(X[purged_train_idx], primary_targets[purged_train_idx])
        preds = np.asarray(m.predict(X[test_idx]), dtype=float)
        oof_pred[test_idx] = preds
        oof_side[test_idx] = np.sign(preds)
        oof_valid[test_idx] = True

    net_edge = oof_side * realized_fwd_returns - np.abs(oof_side) * float(roundtrip_cost)
    meta_labels = (net_edge > 0.0).astype(int)
    return {
        "oof_predictions": oof_pred,
        "oof_side": oof_side,
        "oof_valid_mask": oof_valid,
        "meta_labels": meta_labels,
        "oof_net_returns": net_edge,
    }


def apply_meta_label_filter(
    primary_signals: np.ndarray,
    features: pd.DataFrame,
    *,
    min_adx: float = 18.0,
    max_vol_z: float = 3.0,
    target_ann_vol: float = 0.35,
    bars_per_year: float = 24.0 * 365.0,
    roundtrip_cost: float = 0.0006,
) -> dict[str, Any]:
    """Gate M4: Secondary Meta-Labeling & Volatility-Targeting filter with 4-way baseline comparison."""
    sig = np.asarray(primary_signals, dtype=float)
    n = len(sig)
    close = pd.to_numeric(features["Close"], errors="coerce") if "Close" in features.columns else pd.Series(np.ones(n))
    ret1 = close.pct_change().fillna(0.0)
    fwd1 = close.pct_change().shift(-1).fillna(0.0).to_numpy()
    realized_ann_vol = (ret1.rolling(24, min_periods=6).std(ddof=1).fillna(0.01) * np.sqrt(bars_per_year)).clip(lower=0.05).to_numpy()
    vol_scalar = np.clip(target_ann_vol / realized_ann_vol, 0.25, 1.5)

    adx_ok = np.ones(n, dtype=bool)
    if "adx_14" in features.columns:
        adx_ok = features["adx_14"].fillna(20.0).to_numpy() >= min_adx

    vol_ok = np.ones(n, dtype=bool)
    if "volume_zscore_24" in features.columns:
        vol_ok = features["volume_zscore_24"].fillna(0.0).abs().to_numpy() <= max_vol_z

    meta_prob = np.where(adx_ok & vol_ok, 0.65, 0.35)
    filtered_weights = np.clip(np.where(meta_prob >= 0.5, sig * vol_scalar, 0.0), -1.0, 1.0)

    def _eval_net(w: np.ndarray) -> dict[str, float]:
        turn = np.abs(np.diff(np.concatenate([[0.0], w])))
        net = w * fwd1 - turn * (roundtrip_cost * 0.5)
        sh = float((np.mean(net) / (np.std(net, ddof=1) + 1e-12)) * np.sqrt(bars_per_year)) if len(net) > 5 else 0.0
        gains = float(np.sum(net[net > 0]))
        losses = float(abs(np.sum(net[net < 0]))) + 1e-12
        return {"net_sharpe": round(sh, 4), "profit_factor": round(gains / losses, 4), "trades": int(np.sum(turn > 0))}

    rng = np.random.default_rng(42)
    rand_mask = rng.uniform(0, 1, size=n) >= 0.3
    abs_sig = np.abs(sig)
    causal_med = pd.Series(abs_sig).expanding(min_periods=1).median().to_numpy()
    conf_mask = abs_sig >= causal_med

    comparison = {
        "primary_only": _eval_net(np.sign(sig)),
        "primary_plus_meta": _eval_net(filtered_weights),
        "primary_plus_random": _eval_net(np.where(rand_mask, np.sign(sig), 0.0)),
        "primary_plus_confidence": _eval_net(np.where(conf_mask, np.sign(sig), 0.0)),
    }

    return {
        "filtered_weights": filtered_weights,
        "meta_probability": meta_prob,
        "vol_scalar": vol_scalar,
        "pass_rate": round(float(np.mean(meta_prob >= 0.5)), 4) if n > 0 else 0.0,
        "ablation_comparison": comparison,
    }


def build_cross_sectional_ranking_groups(
    panel_df: pd.DataFrame,
    *,
    date_col: str = "timestamp",
    symbol_col: str = "symbol",
    net_return_col: str = "fwd_net_ret",
    n_bins: int = 5,
) -> tuple[pd.DataFrame, list[int]]:
    """Gate M6 & M7: Sort contiguously by (date, symbol), compute within-date cross-sectional quantile labels (0..n_bins-1),
    and return contiguous group sizes for LGBMRanker(objective='lambdarank').
    """
    df = panel_df.sort_values([date_col, symbol_col]).reset_index(drop=True).copy()

    def _within_date_qcut(s: pd.Series) -> pd.Series:
        if len(s) < n_bins or s.nunique() < 2:
            return pd.Series(np.zeros(len(s), dtype=int), index=s.index)
        ranks = s.rank(method="first")
        return pd.qcut(ranks, q=n_bins, labels=False, duplicates="drop").fillna(0).astype(int)

    df["cs_rank_label"] = df.groupby(date_col, sort=False)[net_return_col].transform(_within_date_qcut)
    group_sizes = [int(sz) for sz in df.groupby(date_col, sort=False).size().tolist()]
    if sum(group_sizes) != len(df):
        raise ValueError(f"Group size sum mismatch: {sum(group_sizes)} != {len(df)}")
    return df, group_sizes


def risk_adjusted_momentum_rank(panel_df: pd.DataFrame, *, lookback: int = 24) -> pd.Series:
    """Compute cross-sectional Sharpe-adjusted momentum score (return / realized_vol) per symbol."""
    close = pd.to_numeric(panel_df["Close"], errors="coerce")
    ret = close.pct_change(lookback)
    vol = close.pct_change(1).rolling(lookback, min_periods=max(5, lookback // 2)).std(ddof=1).replace(0, np.nan)
    return (ret / (vol * np.sqrt(lookback))).fillna(0.0)


def compute_deflated_sharpe_and_pbo(
    trial_returns_matrix: np.ndarray,
    *,
    annualization_factor: float = 252.0,
) -> dict[str, Any]:
    """Gate M9 & M10: Compute Deflated Sharpe Ratio (DSR) and CSCV Probability of Backtest Overfitting (PBO)."""
    mat = np.asarray(trial_returns_matrix, dtype=float)
    if mat.ndim == 1:
        mat = mat[:, None]
    n_obs, n_trials = mat.shape
    if n_obs < 10:
        return {"dsr_prob": 0.0, "pbo": 1.0, "promotion_passed": False}

    means = np.mean(mat, axis=0)
    stds = np.std(mat, axis=0, ddof=1) + 1e-12
    sharpes = (means / stds) * np.sqrt(annualization_factor)
    best_idx = int(np.argmax(sharpes))
    best_sr = float(sharpes[best_idx])
    best_r = mat[:, best_idx]

    nd = NormalDist()
    euler_gamma = 0.5772156649015329
    if n_trials <= 1:
        sr_benchmark = 0.0
        n_eff = 1.0
    else:
        with np.errstate(all="ignore"):
            corr_mat = np.corrcoef(mat, rowvar=False)
        if np.ndim(corr_mat) == 2 and corr_mat.shape[0] == n_trials:
            off_diag = corr_mat[~np.eye(n_trials, dtype=bool)]
            finite_corr = off_diag[np.isfinite(off_diag)]
            avg_corr = float(np.clip(np.mean(finite_corr), 0.0, 1.0)) if finite_corr.size else 0.0
        else:
            avg_corr = 0.0
        n_eff = max(1.0, avg_corr + (1.0 - avg_corr) * float(n_trials))
        if n_eff <= 1.0 + 1e-9:
            sr_benchmark = 0.0
        else:
            null_sr_std = math.sqrt(annualization_factor / max(1.0, float(n_obs)))
            emp_sr_std = float(np.std(sharpes, ddof=1)) if n_trials >= 2 else 0.0
            sr_std = emp_sr_std if np.isfinite(emp_sr_std) and emp_sr_std > 1e-9 else null_sr_std
            p1 = min(1.0 - 1e-12, max(1e-12, 1.0 - 1.0 / n_eff))
            p2 = min(1.0 - 1e-12, max(1e-12, 1.0 - 1.0 / (n_eff * math.e)))
            sr_benchmark = max(0.0, float(sr_std * ((1.0 - euler_gamma) * nd.inv_cdf(p1) + euler_gamma * nd.inv_cdf(p2))))

    r_centered = (best_r - np.mean(best_r)) / (np.std(best_r, ddof=1) + 1e-12)
    skew = float(np.mean(r_centered ** 3))
    kurt = float(np.mean(r_centered ** 4))
    sr_non_ann = best_sr / np.sqrt(annualization_factor)
    sr_bench_non_ann = sr_benchmark / np.sqrt(annualization_factor)
    denom = math.sqrt(max(1e-9, 1.0 - skew * sr_non_ann + ((kurt - 1.0) / 4.0) * (sr_non_ann ** 2)))
    z_dsr = ((sr_non_ann - sr_bench_non_ann) * math.sqrt(max(1, n_obs - 1))) / denom
    dsr_prob = 0.5 * (1.0 + math.erf(z_dsr / math.sqrt(2.0)))

    if n_trials >= 2 and n_obs >= 40:
        from itertools import combinations
        blocks = np.array_split(mat, 4, axis=0)
        underperformed = 0
        total_splits = 0
        for is_idx in combinations(range(4), 2):
            oos_idx = [k for k in range(4) if k not in is_idx]
            is_mat = np.vstack([blocks[k] for k in is_idx])
            oos_mat = np.vstack([blocks[k] for k in oos_idx])
            is_sr = np.mean(is_mat, axis=0) / (np.std(is_mat, axis=0, ddof=1) + 1e-12)
            oos_sr = np.mean(oos_mat, axis=0) / (np.std(oos_mat, axis=0, ddof=1) + 1e-12)
            w_star = int(np.argmax(is_sr))
            if oos_sr[w_star] < float(np.median(oos_sr)):
                underperformed += 1
            total_splits += 1
        pbo = round(float(underperformed) / max(1, total_splits), 4)
    else:
        pbo = 1.0

    q_size = max(1, n_obs // 4)
    fold_pnls = [float(np.sum(best_r[i * q_size : (i + 1) * q_size])) for i in range(4)]
    tot_pos_pnl = sum(max(0.0, p) for p in fold_pnls) + 1e-12
    max_fold_share = max(max(0.0, p) / tot_pos_pnl for p in fold_pnls)

    passed = (
        dsr_prob >= 0.95
        and pbo <= 0.20
        and best_sr > 0.0
        and max_fold_share <= 0.60
    )
    return {
        "best_trial_idx": best_idx,
        "best_sharpe": round(best_sr, 4),
        "sr_benchmark": round(sr_benchmark, 4),
        "dsr_prob": round(dsr_prob, 4),
        "pbo": round(pbo, 4),
        "max_fold_pnl_share": round(max_fold_share, 4),
        "n_trials": n_trials,
        "n_observations": n_obs,
        "promotion_passed": bool(passed),
    }


class ResearchTrialRegistry:
    """Gate M9: Persist every strategy/parameter trial (not just winners) so DSR/PBO accounts for all attempts."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        from quant_core.db import managed_connection

        with managed_connection(self.db_path, immediate_write=True) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS research_trials (
                    trial_id TEXT PRIMARY KEY,
                    parent_trial_id TEXT,
                    config_hash TEXT NOT NULL,
                    data_hash TEXT NOT NULL,
                    universe_hash TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    oos_metrics_json TEXT NOT NULL,
                    accepted INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            ensure_schema_from_ddl(conn, '\n                CREATE TABLE IF NOT EXISTS research_trials (\n                    trial_id TEXT PRIMARY KEY,\n                    parent_trial_id TEXT,\n                    config_hash TEXT NOT NULL,\n                    data_hash TEXT NOT NULL,\n                    universe_hash TEXT NOT NULL,\n                    started_at TEXT NOT NULL,\n                    oos_metrics_json TEXT NOT NULL,\n                    accepted INTEGER NOT NULL DEFAULT 0\n                )\n                ')

    def record_trial(
        self,
        *,
        config: Mapping[str, Any],
        data_hash: str,
        universe_hash: str,
        oos_metrics: Mapping[str, Any],
        accepted: bool,
        parent_trial_id: str | None = None,
    ) -> str:
        trial_id = uuid.uuid4().hex
        cfg_hash = hashlib.sha256(json.dumps(dict(config), sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
        now = datetime.now(timezone.utc).isoformat()
        from quant_core.db import managed_connection

        with managed_connection(self.db_path, immediate_write=True) as conn:
            conn.execute(
                """
                INSERT INTO research_trials (
                    trial_id, parent_trial_id, config_hash, data_hash, universe_hash,
                    started_at, oos_metrics_json, accepted
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trial_id,
                    parent_trial_id,
                    cfg_hash,
                    data_hash,
                    universe_hash,
                    now,
                    json.dumps(dict(oos_metrics), sort_keys=True),
                    1 if accepted else 0,
                ),
            )
        return trial_id

    def count_trials(self) -> int:
        from quant_core.db import managed_connection

        with managed_connection(self.db_path) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM research_trials").fetchone()[0])


def compute_4h_meta_label_probability(
    features_df: pd.DataFrame,
    *,
    model_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
) -> pd.Series:
    """P81: Causal 4h breakout Meta-Labeling probability scaler in [0.0, 1.0].

    Uses `(OI_QUADRANT, FUNDING_RATE_8H, TOP_LS_ZSCORE, efficiency_ratio, btc_trend_align)` and
    optionally loads an approved `crypto_lgbm` model; falls back gracefully to deterministic
    causal probability in `[0.50, 1.00]` when no approved LightGBM artifact is active.
    """
    n = len(features_df)
    if n == 0:
        return pd.Series(dtype=float)

    root = Path(__file__).resolve().parent.parent
    m_path = Path(manifest_path) if manifest_path else (root / "data_persistence" / "models" / "crypto_lgbm_manifest.json")
    w_path = Path(model_path) if model_path else (root / "data_persistence" / "models" / "crypto_lgbm_weights.joblib")
    if m_path.exists() and w_path.exists():
        try:
            m_info = json.loads(m_path.read_text(encoding="utf-8"))
            req_cols = list(m_info.get("feature_columns") or [])
            if (
                bool(m_info.get("approved_for_inference"))
                and not bool(m_info.get("is_synthetic"))
                and req_cols
                and all(c in features_df.columns for c in req_cols)
            ):
                expected_sha = str(m_info.get("weights_sha256") or m_info.get("sha256") or "").strip().lower()
                if expected_sha:
                    actual_sha = hashlib.sha256(w_path.read_bytes()).hexdigest().lower()
                    if actual_sha != expected_sha:
                        raise ValueError(f"meta_labeling weights SHA-256 mismatch: {actual_sha} != {expected_sha}")
                import joblib
                model = joblib.load(w_path)
                if hasattr(model, "predict_proba"):
                    clean_x = features_df[req_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
                    raw_probs = np.asarray(model.predict_proba(clean_x)[:, 1], dtype=float)
                    probs = np.nan_to_num(raw_probs, nan=0.5, posinf=1.0, neginf=0.0)
                    return pd.Series(np.clip(probs, 0.0, 1.0), index=features_df.index, dtype=float)
        except Exception as _ml_exc:
            _logger.warning("Meta-labeling model inference fallback to Bayesian filter: %s", _ml_exc)

    er = pd.to_numeric(features_df.get("efficiency_ratio", pd.Series(0.25, index=features_df.index)), errors="coerce").fillna(0.25)
    fr = pd.to_numeric(features_df.get("FUNDING_RATE_8H", pd.Series(0.0, index=features_df.index)), errors="coerce").fillna(0.0)
    ls_z = pd.to_numeric(features_df.get("TOP_LS_ZSCORE", pd.Series(0.0, index=features_df.index)), errors="coerce").fillna(0.0)
    btc_align = pd.to_numeric(features_df.get("btc_trend_align", pd.Series(0, index=features_df.index)), errors="coerce").fillna(0.0)
    oi_q = features_df.get("OI_QUADRANT", pd.Series("NEUTRAL", index=features_df.index)).astype(str).str.upper()

    _sig_dir = pd.to_numeric(features_df["signal"], errors="coerce").fillna(0.0) if "signal" in features_df.columns else pd.Series(0.0, index=features_df.index)
    prob = np.full(n, 0.62, dtype=float)
    _aligned_fresh = ((oi_q == "FRESH_LONG") & (_sig_dir >= 0)) | ((oi_q == "FRESH_SHORT") & (_sig_dir <= 0))
    _counter_fresh = ((oi_q == "FRESH_SHORT") & (_sig_dir > 0)) | ((oi_q == "FRESH_LONG") & (_sig_dir < 0))
    prob = prob + np.where(_aligned_fresh, 0.08, 0.0) - np.where(_counter_fresh, 0.12, 0.0)
    prob = prob - np.where(oi_q == "SHORT_COVER", 0.18, 0.0)
    prob = prob - np.where(oi_q == "LIQ_FLUSH", np.where(_sig_dir < 0, 0.05, 0.18), 0.0)
    prob = prob + np.where(er >= 0.30, 0.08, -0.06)
    prob = prob - np.where(btc_align < 0, 0.22, 0.0)
    _crowded_long = (fr > 0.0004) & (_sig_dir >= 0)
    _crowded_short = (fr < -0.0004) & (_sig_dir <= 0)
    _carry_short_bonus = (fr > 0.0004) & (_sig_dir < 0)
    _carry_long_bonus = (fr < -0.0004) & (_sig_dir > 0)
    prob = (
        prob
        - np.where(_crowded_long | _crowded_short, 0.12, 0.0)
        + np.where(_carry_short_bonus | _carry_long_bonus, 0.05, 0.0)
    )
    prob = prob - np.where(ls_z.abs() > 2.5, 0.10, 0.0)
    return pd.Series(np.clip(prob, 0.05, 1.0), index=features_df.index, dtype=float)


_P479_META_LABELING_ENSEMBLE = True


def build_causal_meta_features(
    df: pd.DataFrame,
    signals: pd.Series | np.ndarray,
    *,
    vol_window: int = 24,
    trend_span: int = 50,
    dd_window: int = 96,
) -> pd.DataFrame:
    idx = df.index
    close_s = pd.to_numeric(df["Close"], errors="coerce").ffill().bfill()
    open_s = pd.to_numeric(df.get("Open", close_s), errors="coerce").fillna(close_s)
    high_s = pd.to_numeric(df.get("High", close_s), errors="coerce").fillna(close_s)
    low_s = pd.to_numeric(df.get("Low", close_s), errors="coerce").fillna(close_s)
    vol_s = pd.to_numeric(df.get("Volume", pd.Series(1.0, index=idx)), errors="coerce").fillna(0.0).clip(lower=0.0)
    sig_s = pd.Series(np.asarray(signals, dtype=np.float64), index=idx).fillna(0.0)

    prev_c = close_s.shift(1).fillna(close_s)
    ret_1 = close_s.pct_change().fillna(0.0).clip(-0.5, 0.5)
    ret_6 = close_s.pct_change(6).fillna(0.0).clip(-0.8, 0.8)
    tr = pd.concat([(high_s - low_s).abs(), (high_s - prev_c).abs(), (low_s - prev_c).abs()], axis=1).max(axis=1)
    atr_pct = (tr.ewm(span=14, adjust=False, min_periods=1).mean() / close_s.replace(0.0, np.nan)).fillna(0.005).clip(0.0, 0.25)

    vol_short = ret_1.rolling(max(6, vol_window // 2), min_periods=3).std(ddof=0).fillna(0.005)
    vol_long = ret_1.rolling(max(24, vol_window * 2), min_periods=10).std(ddof=0).replace(0.0, np.nan).fillna(vol_short)
    vol_comp_ratio = (vol_short / vol_long.replace(0.0, np.nan)).fillna(1.0).clip(0.1, 5.0)

    if "FUNDING_RATE" in df.columns:
        fr_s = pd.to_numeric(df["FUNDING_RATE"], errors="coerce").ffill().fillna(0.0)
    elif "funding_rate" in df.columns:
        fr_s = pd.to_numeric(df["funding_rate"], errors="coerce").ffill().fillna(0.0)
    else:
        fr_s = pd.Series(0.0, index=idx, dtype=np.float64)
    fr_pct = fr_s.rolling(180, min_periods=10).rank(pct=True).fillna(0.5)

    if "OPEN_INTEREST" in df.columns:
        oi_s = pd.to_numeric(df["OPEN_INTEREST"], errors="coerce").ffill()
        oi_chg4 = oi_s.pct_change(4).fillna(0.0).clip(-0.5, 0.5)
    elif "open_interest" in df.columns:
        oi_s = pd.to_numeric(df["open_interest"], errors="coerce").ffill()
        oi_chg4 = oi_s.pct_change(4).fillna(0.0).clip(-0.5, 0.5)
    else:
        oi_chg4 = pd.Series(0.0, index=idx, dtype=np.float64)

    vol_med = vol_s.shift(1).rolling(20, min_periods=5).median().replace(0.0, np.nan).fillna(vol_s.replace(0.0, 1.0))
    vol_ratio = (vol_s / vol_med.replace(0.0, np.nan)).fillna(1.0).clip(0.0, 10.0)
    bar_rng = (high_s - low_s).abs().replace(0.0, np.nan)
    body_slope = ((close_s - open_s) / bar_rng).fillna(0.0).clip(-1.0, 1.0)
    vp_slope = (body_slope * np.log1p(vol_ratio)).fillna(0.0)

    ema_t = close_s.ewm(span=max(10, int(trend_span)), adjust=False, min_periods=1).mean()
    trend_dist = ((close_s - ema_t) / ema_t.replace(0.0, np.nan)).fillna(0.0).clip(-0.5, 0.5)
    sig_dir = np.sign(sig_s)
    trend_align = (trend_dist * sig_dir).fillna(0.0)

    roll_max = close_s.rolling(max(12, int(dd_window)), min_periods=5).max().replace(0.0, np.nan).fillna(close_s)
    dd_depth = ((close_s - roll_max) / roll_max).fillna(0.0).clip(-0.9, 0.0)

    delta = close_s.diff().fillna(0.0)
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=1).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=1).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0).clip(0.0, 100.0)

    feats = pd.DataFrame(
        {
            "vol_comp_ratio": vol_comp_ratio,
            "atr_pct": atr_pct,
            "ret_1": ret_1,
            "ret_6": ret_6,
            "funding_rate": fr_s,
            "funding_pct": fr_pct,
            "oi_chg_4": oi_chg4,
            "vol_ratio": vol_ratio,
            "vp_slope": vp_slope,
            "trend_dist": trend_dist,
            "trend_align": trend_align,
            "dd_depth": dd_depth,
            "rsi_14": rsi,
            "sig_dir": sig_dir,
            "sig_abs": sig_s.abs(),
        },
        index=idx,
    )
    return feats.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def compute_directional_triple_barrier_labels(
    df: pd.DataFrame,
    signals: pd.Series | np.ndarray,
    *,
    pt_atr_mult: float = 2.0,
    sl_atr_mult: float = 1.5,
    max_hold_bars: int = 24,
    roundtrip_cost_bps: float = 9.0,
) -> pd.DataFrame:
    c = pd.to_numeric(df["Close"], errors="coerce").to_numpy(dtype=np.float64)
    h = pd.to_numeric(df.get("High", df["Close"]), errors="coerce").to_numpy(dtype=np.float64)
    l = pd.to_numeric(df.get("Low", df["Close"]), errors="coerce").to_numpy(dtype=np.float64)
    sig = np.asarray(signals, dtype=np.float64)
    n = len(c)
    prev_c = np.roll(c, 1)
    prev_c[0] = c[0]
    tr = np.maximum(np.abs(h - l), np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr = pd.Series(tr).ewm(span=14, adjust=False, min_periods=1).mean().to_numpy(dtype=np.float64)

    cost = float(roundtrip_cost_bps) / 10000.0
    y_bin = np.zeros(n, dtype=np.int32)
    net_rets = np.zeros(n, dtype=np.float64)
    end_idx = np.arange(n, dtype=np.int32)
    touch_types: list[str] = ["NONE"] * n

    for i in range(n - 1):
        d = 1 if sig[i] > 0.0 else (-1 if sig[i] < 0.0 else 0)
        if d == 0 or not np.isfinite(c[i]) or c[i] <= 0.0:
            continue
        atr_i = max(atr[i], c[i] * 0.001)
        if d > 0:
            pt_px = c[i] + pt_atr_mult * atr_i
            sl_px = c[i] - sl_atr_mult * atr_i
        else:
            pt_px = c[i] - pt_atr_mult * atr_i
            sl_px = c[i] + sl_atr_mult * atr_i
        lim_j = min(n - 1, i + max(1, int(max_hold_bars)))
        exit_j = lim_j
        exit_px = c[lim_j]
        ttype = "VERTICAL"
        for j in range(i + 1, lim_j + 1):
            hit_pt = (h[j] >= pt_px) if d > 0 else (l[j] <= pt_px)
            hit_sl = (l[j] <= sl_px) if d > 0 else (h[j] >= sl_px)
            if hit_sl:
                exit_j = j
                exit_px = sl_px
                ttype = "SL"
                break
            if hit_pt:
                exit_j = j
                exit_px = pt_px
                ttype = "PT"
                break
        gross_r = d * ((exit_px - c[i]) / c[i])
        net_r = gross_r - cost
        net_rets[i] = float(net_r) if np.isfinite(net_r) else 0.0
        end_idx[i] = int(exit_j)
        touch_types[i] = ttype
        y_bin[i] = 1 if net_r > 0.0 else 0

    return pd.DataFrame(
        {
            "event_start_idx": np.arange(n, dtype=np.int32),
            "event_end_idx": end_idx,
            "net_ret": net_rets,
            "touch_type": touch_types,
            "meta_label": y_bin,
        },
        index=df.index,
    )


def purged_embargoed_walk_forward_splits(
    n_samples: int,
    event_end_idx: np.ndarray | list[int],
    *,
    n_splits: int = 3,
    embargo_bars: int = 12,
    min_train_samples: int = 40,
) -> list[tuple[np.ndarray, np.ndarray]]:
    n = int(n_samples)
    k = max(2, int(n_splits))
    emb = max(0, int(embargo_bars))
    ends = np.asarray(event_end_idx, dtype=np.int64)
    if len(ends) != n or n < max(min_train_samples + k, 12):
        return []
    fold_size = n // (k + 1)
    if fold_size < 5:
        return []
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(k):
        test_start = fold_size * (f + 1)
        test_end = n if f == k - 1 else min(n, test_start + fold_size)
        if test_end <= test_start:
            continue
        raw_train_end = max(0, test_start - emb)
        train_idx = np.array(
            [i for i in range(raw_train_end) if ends[i] < test_start],
            dtype=np.int64,
        )
        test_idx = np.arange(test_start, test_end, dtype=np.int64)
        if len(train_idx) >= min(min_train_samples, max(8, test_start // 3)) and len(test_idx) >= 5:
            splits.append((train_idx, test_idx))
    return splits


def _build_meta_base_models(random_state: int = 42) -> list[tuple[str, Any]]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    models: list[tuple[str, Any]] = [
        ("logreg", make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=0.5, random_state=random_state)))
    ]
    try:
        from lightgbm import LGBMClassifier
        models.append(
            (
                "lgbm",
                LGBMClassifier(
                    n_estimators=80,
                    max_depth=3,
                    num_leaves=7,
                    learning_rate=0.05,
                    min_child_samples=10,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=random_state,
                    verbose=-1,
                ),
            )
        )
    except Exception as _exc:
        _logger.debug("LightGBM unavailable for meta ensemble: %s", _exc)
    try:
        from xgboost import XGBClassifier
        models.append(
            (
                "xgb",
                XGBClassifier(
                    n_estimators=80,
                    max_depth=3,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    eval_metric="logloss",
                    random_state=random_state,
                    verbosity=0,
                ),
            )
        )
    except Exception as _exc:
        _logger.debug("XGBoost unavailable for meta ensemble: %s", _exc)
    return models


class CalibratedMetaEnsemble:
    def __init__(self, feature_columns: list[str], models: list[tuple[str, Any]], weights: list[float] | None = None) -> None:
        self.feature_columns = list(feature_columns)
        self.models = models
        self.weights = list(weights) if weights else [1.0 / max(1, len(models))] * len(models)

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            arr = X[self.feature_columns].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float64)
        else:
            arr = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if len(arr) == 0:
            return np.zeros((0, 2), dtype=np.float64)
        probs = np.zeros(len(arr), dtype=np.float64)
        w_sum = 0.0
        for (_, mdl), w in zip(self.models, self.weights):
            try:
                p = np.asarray(mdl.predict_proba(arr)[:, 1], dtype=np.float64)
                p = np.nan_to_num(p, nan=0.5, posinf=1.0, neginf=0.0)
                probs += float(w) * np.clip(p, 0.0, 1.0)
                w_sum += float(w)
            except Exception as _exc:
                _logger.debug("Meta ensemble member predict warning: %s", _exc)
        if w_sum > 0.0:
            probs = probs / w_sum
        else:
            probs = np.full(len(arr), 0.5, dtype=np.float64)
        probs = np.clip(probs, 0.0, 1.0)
        return np.column_stack([1.0 - probs, probs])


def fit_calibrated_meta_ensemble(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    random_state: int = 42,
) -> tuple[CalibratedMetaEnsemble, list[str]]:
    from sklearn.calibration import CalibratedClassifierCV

    arr = X.replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int32)
    pos_n = int((y_arr == 1).sum())
    neg_n = int((y_arr == 0).sum())
    min_cls = min(pos_n, neg_n)
    fitted: list[tuple[str, Any]] = []
    names: list[str] = []
    for name, est in _build_meta_base_models(random_state=random_state):
        try:
            if min_cls >= 6:
                cv_n = min(3, min_cls // 2)
                cal = CalibratedClassifierCV(est, method="sigmoid", cv=max(2, cv_n))
                cal.fit(arr, y_arr)
                fitted.append((name, cal))
            else:
                est.fit(arr, y_arr)
                fitted.append((name, est))
            names.append(name)
        except Exception as _exc:
            _logger.debug("Meta ensemble fit fallback on %s: %s", name, _exc)
    return CalibratedMetaEnsemble(list(X.columns), fitted), names


def train_calibrated_meta_ensemble(
    X: pd.DataFrame,
    y: np.ndarray,
    event_end_idx: np.ndarray,
    *,
    n_splits: int = 3,
    embargo_bars: int = 12,
    min_train_samples: int = 40,
    random_state: int = 42,
) -> dict[str, Any]:
    from sklearn.metrics import roc_auc_score

    n = len(X)
    oof_probs = np.full(n, np.nan, dtype=np.float64)
    splits = purged_embargoed_walk_forward_splits(
        n,
        event_end_idx,
        n_splits=n_splits,
        embargo_bars=embargo_bars,
        min_train_samples=min_train_samples,
    )
    used_models: list[str] = []
    for tr_idx, te_idx in splits:
        y_tr = np.asarray(y[tr_idx], dtype=np.int32)
        if len(np.unique(y_tr)) < 2:
            oof_probs[te_idx] = float(np.mean(y_tr))
            continue
        ens, names = fit_calibrated_meta_ensemble(X.iloc[tr_idx], y_tr, random_state=random_state)
        used_models = names or used_models
        oof_probs[te_idx] = ens.predict_proba(X.iloc[te_idx])[:, 1]

    valid_mask = np.isfinite(oof_probs)
    oof_auc = 0.5
    if valid_mask.sum() >= 10 and len(np.unique(y[valid_mask])) >= 2:
        try:
            oof_auc = float(roc_auc_score(y[valid_mask], oof_probs[valid_mask]))
        except Exception as _exc:
            _logger.debug("OOF AUC warning: %s", _exc)

    final_model = None
    if len(np.unique(y)) >= 2 and n >= 10:
        final_model, final_names = fit_calibrated_meta_ensemble(X, np.asarray(y, dtype=np.int32), random_state=random_state)
        used_models = final_names or used_models
    return {
        "oof_probs": oof_probs,
        "oof_valid_count": int(valid_mask.sum()),
        "oof_auc": round(float(oof_auc), 4),
        "n_splits_used": len(splits),
        "models_used": used_models,
        "final_model": final_model,
    }


def _meta_artifact_path(profile: str, symbol: str, timeframe: str, model_dir: str | Path | None = None) -> Path:
    import os as _os
    base_d = Path(model_dir) if model_dir else (Path(_os.getenv("QUANT_LOCAL_STATE_DIR") or r"C:\quant_envs\state") / "models")
    sym_clean = str(symbol or "").upper().replace("/", "").replace(":", "")
    prof_clean = str(profile or "").lower().strip()
    tf_clean = str(timeframe or "").lower().strip()
    return base_d / f"meta_{prof_clean}_{sym_clean}_{tf_clean}.pkl"


class CausalMetaFilter:
    def __init__(
        self,
        base_strategy: Any,
        *,
        profile: str,
        symbol: str,
        timeframe: str,
        model_dir: str | Path | None = None,
        threshold: float | None = None,
    ) -> None:
        self.base_strategy = base_strategy
        self.profile = str(profile)
        self.symbol = str(symbol)
        self.timeframe = str(timeframe)
        self.model_dir = model_dir
        self.model_path = _meta_artifact_path(profile, symbol, timeframe, model_dir=model_dir)
        self.meta_path = self.model_path.with_suffix(".json")
        self.threshold = threshold
        self.enabled = False
        self._artifact: dict[str, Any] | None = None
        self.preferred_timeframe = getattr(base_strategy, "preferred_timeframe", timeframe)
        self.name = f"{getattr(base_strategy, 'name', profile)}_meta"
        self.max_stop_loss_pct = getattr(base_strategy, "max_stop_loss_pct", 0.015)
        self._load_if_available()

    def _load_if_available(self) -> None:
        if not self.model_path.is_file():
            self.enabled = False
            return
        try:
            import pickle as _pkl
            with self.model_path.open("rb") as fh:
                art = _pkl.load(fh)
            if isinstance(art, dict) and art.get("model") is not None and art.get("feature_columns"):
                self._artifact = art
                if self.threshold is None:
                    self.threshold = float(art.get("threshold", 0.55))
                self.enabled = True
        except Exception as _exc:
            _logger.warning("CausalMetaFilter fallback to raw strategy (%s): %s", self.model_path, _exc)
            self.enabled = False

    def generate_signals(
        self,
        df: pd.DataFrame,
        *,
        btc_df: pd.DataFrame | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        import inspect as _insp
        gen = self.base_strategy.generate_signals
        if "btc_df" in _insp.signature(gen).parameters:
            out = gen(df, btc_df=btc_df, **kwargs)
        else:
            out = gen(df, **kwargs)
        if not self.enabled or self._artifact is None or out.empty or "signal" not in out.columns:
            return out
        sig_s = pd.to_numeric(out["signal"], errors="coerce").fillna(0.0)
        nz_mask = sig_s != 0.0
        if not nz_mask.any():
            return out
        try:
            feats = build_causal_meta_features(out, sig_s)
            cols = list(self._artifact["feature_columns"])
            mdl = self._artifact["model"]
            thr = float(self.threshold if self.threshold is not None else 0.55)
            probs = np.asarray(mdl.predict_proba(feats[cols])[:, 1], dtype=np.float64)
            probs = np.nan_to_num(probs, nan=0.5, posinf=1.0, neginf=0.0)
            scale = np.where(probs >= thr, np.clip(0.65 + 0.70 * ((probs - thr) / max(0.05, 1.0 - thr)), 0.5, 1.25), 0.0)
            out = out.copy()
            out["meta_prob"] = probs
            out["signal"] = np.where(nz_mask, sig_s.to_numpy(dtype=np.float64) * scale, 0.0)
        except Exception as _exc:
            _logger.warning("CausalMetaFilter runtime fallback to raw signal: %s", _exc)
        return out
