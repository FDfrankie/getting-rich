"""Cross-domain causal shared factors for both Crypto (1D Series) and BRAIN Alpha (2D DataFrame)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _safe_window(window: int | float, *, min_w: int, default: int) -> int:
    try:
        wf = float(window)
        return max(min_w, int(wf)) if np.isfinite(wf) else default
    except (TypeError, ValueError):
        return default


def signed_amihud(
    close: pd.Series | pd.DataFrame,
    volume: pd.Series | pd.DataFrame,
    window: int = 20,
) -> pd.Series | pd.DataFrame:
    """Strictly causal Signed Amihud illiquidity: sign(ret) * |ret| / (close * volume + eps)."""
    w = _safe_window(window, min_w=1, default=20)
    clean_close = close.astype(float).replace([np.inf, -np.inf], np.nan)
    clean_vol = volume.astype(float).replace([np.inf, -np.inf], np.nan)
    ret = clean_close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    dollar_vol = (clean_close * clean_vol).clip(lower=0.0).fillna(0.0)
    raw = np.sign(ret) * (ret.abs() / (dollar_vol + 1e-6))
    return raw.replace([np.inf, -np.inf], np.nan).rolling(w, min_periods=max(2, w // 4)).mean().fillna(0.0)


def rolling_skewness_and_vov(
    returns: pd.Series | pd.DataFrame,
    window: int = 20,
) -> tuple[pd.Series | pd.DataFrame, pd.Series | pd.DataFrame]:
    """Strictly causal rolling skewness and Volatility-of-Volatility (VoV)."""
    w = _safe_window(window, min_w=5, default=20)
    clean_ret = returns.astype(float).replace([np.inf, -np.inf], np.nan)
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
    if isinstance(bench_returns, pd.DataFrame):
        bench_returns = bench_returns.iloc[:, 0]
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
