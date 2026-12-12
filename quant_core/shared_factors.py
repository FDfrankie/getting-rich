"""Cross-domain causal shared factors for both Crypto (1D Series) and BRAIN Alpha (2D DataFrame)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def signed_amihud(
    close: pd.Series | pd.DataFrame,
    volume: pd.Series | pd.DataFrame,
    window: int = 20,
) -> pd.Series | pd.DataFrame:
    """Strictly causal Signed Amihud illiquidity: sign(ret) * |ret| / (close * volume + eps)."""
    w = max(1, int(window))
    ret = close.pct_change(fill_method=None).fillna(0.0)
    dollar_vol = (close.astype(float) * volume.astype(float)).clip(lower=0.0)
    raw = np.sign(ret) * (ret.abs() / (dollar_vol + 1e-6))
    return raw.rolling(w, min_periods=max(2, w // 4)).mean().fillna(0.0)


def rolling_skewness_and_vov(
    returns: pd.Series | pd.DataFrame,
    window: int = 20,
) -> tuple[pd.Series | pd.DataFrame, pd.Series | pd.DataFrame]:
    """Strictly causal rolling skewness and Volatility-of-Volatility (VoV)."""
    w = max(5, int(window))
    min_p = max(5, w // 2)
    skew = returns.rolling(w, min_periods=min_p).skew().fillna(0.0)
    vol = returns.rolling(w, min_periods=min_p).std().fillna(0.0)
    vov = vol.rolling(w, min_periods=min_p).std().fillna(0.0)
    return skew, vov


def benchmark_beta_residual(
    asset_returns: pd.Series | pd.DataFrame,
    bench_returns: pd.Series | pd.DataFrame,
    window: int = 24,
) -> pd.Series | pd.DataFrame:
    """Strictly causal rolling residual return orthogonal to benchmark (BTC or Market)."""
    w = max(6, int(window))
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
