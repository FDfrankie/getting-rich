"""Cross-domain causal shared factors for both Crypto (1D Series) and BRAIN Alpha (2D DataFrame)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _to_numeric_clean(obj: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    if isinstance(obj, pd.DataFrame):
        return obj.apply(pd.to_numeric, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    return pd.to_numeric(obj, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)


def _safe_window(window: int | float, *, min_w: int, default: int) -> int:
    # P288: reject bool window and catch OverflowError
    if isinstance(window, bool):
        return default
    try:
        wf = float(window)
        return max(min_w, int(wf)) if np.isfinite(wf) else default
    except (TypeError, ValueError, OverflowError):
        return default


def signed_amihud(
    close: pd.Series | pd.DataFrame,
    volume: pd.Series | pd.DataFrame,
    window: int = 20,
) -> pd.Series | pd.DataFrame:
    """Strictly causal Signed Amihud illiquidity: sign(ret) * |ret| / (close * volume + eps)."""
    w = _safe_window(window, min_w=1, default=20)
    # P288: coerce dirty/object inputs safely via pd.to_numeric
    _p379_marker = "P379_SHARED_FACTORS_ASSET_DUP_GUARD"
    clean_close = _to_numeric_clean(close)
    if not clean_close.index.is_unique:
        clean_close = clean_close[~clean_close.index.duplicated(keep="last")]
    clean_vol = _to_numeric_clean(volume)
    if not clean_vol.index.is_unique:
        clean_vol = clean_vol[~clean_vol.index.duplicated(keep="last")]
    ret = clean_close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    dollar_vol = (clean_close * clean_vol).clip(lower=0.0).fillna(0.0)
    raw = np.sign(ret) * (ret.abs() / (dollar_vol + 1e-6))
    _p338_marker = "P338_SHARED_FACTORS_WINDOW_BENCH_GUARD"
    return raw.replace([np.inf, -np.inf], np.nan).rolling(w, min_periods=min(w, max(2, w // 4))).mean().fillna(0.0)


def rolling_skewness_and_vov(
    returns: pd.Series | pd.DataFrame,
    window: int = 20,
) -> tuple[pd.Series | pd.DataFrame, pd.Series | pd.DataFrame]:
    """Strictly causal rolling skewness and Volatility-of-Volatility (VoV)."""
    w = _safe_window(window, min_w=5, default=20)
    clean_ret = _to_numeric_clean(returns)
    min_p = max(5, w // 2)
    skew = clean_ret.rolling(w, min_periods=min_p).skew().fillna(0.0)
    vol = clean_ret.rolling(w, min_periods=min_p).std().fillna(0.0)
    vov = vol.rolling(w, min_periods=min_p).std().fillna(0.0)
    return skew, vov


def benchmark_beta_residual(
    asset_returns: pd.Series | pd.DataFrame,
    bench_returns: pd.Series | pd.DataFrame,
    window: int = 24,
) -> pd.Series | pd.DataFrame:
    """Strictly causal rolling residual return orthogonal to benchmark (BTC or Market)."""
    w = _safe_window(window, min_w=6, default=24)
    asset_returns = _to_numeric_clean(asset_returns)
    if not asset_returns.index.is_unique:
        asset_returns = asset_returns[~asset_returns.index.duplicated(keep="last")]
    if isinstance(asset_returns, pd.DataFrame) and not asset_returns.columns.is_unique:
        asset_returns = asset_returns.loc[:, ~asset_returns.columns.duplicated(keep="last")]
    if isinstance(bench_returns, pd.DataFrame):
        if bench_returns.shape[1] == 0:
            return asset_returns.fillna(0.0)
        bench_returns = bench_returns.iloc[:, 0]
    bench_returns = _to_numeric_clean(bench_returns)
    if not bench_returns.index.is_unique:
        bench_returns = bench_returns[~bench_returns.index.duplicated(keep="last")]
    min_p = max(6, w // 3)
    var_b = bench_returns.rolling(w, min_periods=min_p).var().replace(0.0, np.nan)
    if isinstance(asset_returns, pd.DataFrame):
        cov = asset_returns.rolling(w, min_periods=min_p).cov(bench_returns)
        beta = cov.div(var_b, axis=0).fillna(0.0)
        return (asset_returns - beta.mul(bench_returns, axis=0)).fillna(0.0)
    cov = asset_returns.rolling(w, min_periods=min_p).cov(bench_returns)
    beta = (cov / var_b).fillna(0.0)
    return (asset_returns - beta * bench_returns).fillna(0.0)


btc_beta_residual = benchmark_beta_residual

__all__ = ["signed_amihud", "rolling_skewness_and_vov", "benchmark_beta_residual", "btc_beta_residual"]
