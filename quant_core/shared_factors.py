"""Cross-domain causal shared factors for both Crypto (1D Series) and BRAIN Alpha (2D DataFrame)."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

_P677_SHARED_FACTORS_BETA_INF_AND_TYPE_GUARD = True


def _to_numeric_clean(obj: pd.Series | pd.DataFrame | None) -> pd.Series | pd.DataFrame:
    _p386_clean_marker = "P386_SHARED_FACTORS_NULL_AND_DUP_COL_GUARD"
    if obj is None or isinstance(obj, (str, bytes, bytearray, Mapping)):
        return pd.Series(dtype=float)
    if isinstance(obj, pd.DataFrame):
        cleaned = obj.apply(pd.to_numeric, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
        if not cleaned.index.is_unique:
            cleaned = cleaned[~cleaned.index.duplicated(keep="last")]
        if not cleaned.columns.is_unique:
            cleaned = cleaned.loc[:, ~cleaned.columns.duplicated(keep="last")]
        return cleaned
    if isinstance(obj, pd.Series):
        raw = obj
    else:
        try:
            raw = pd.Series(list(obj), dtype=object)
        except TypeError:
            return pd.Series(dtype=float)
    cleaned = pd.to_numeric(raw, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    if not cleaned.index.is_unique:
        cleaned = cleaned[~cleaned.index.duplicated(keep="last")]
    return cleaned


def _safe_window(window: int | float, *, min_w: int, default: int) -> int:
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
    _p379_marker = "P379_SHARED_FACTORS_ASSET_DUP_GUARD"
    _p386_amihud_marker = "P386_SHARED_FACTORS_AMIHUD_EMPTY_GUARD"
    if close is None or volume is None:
        return pd.Series(dtype=float)
    clean_close = _to_numeric_clean(close)
    if not clean_close.index.is_unique:
        clean_close = clean_close[~clean_close.index.duplicated(keep="last")]
    clean_vol = _to_numeric_clean(volume)
    if not clean_vol.index.is_unique:
        clean_vol = clean_vol[~clean_vol.index.duplicated(keep="last")]
    _p402_amihud_marker = "P402_SHARED_FACTORS_AMIHUD_ALIGN_GUARD"
    ret = clean_close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if isinstance(clean_close, pd.DataFrame) and isinstance(clean_vol, pd.Series):
        dollar_vol = clean_close.mul(clean_vol.reindex(clean_close.index), axis=0).clip(lower=0.0).fillna(0.0)
    elif isinstance(clean_close, pd.Series) and isinstance(clean_vol, pd.DataFrame):
        dollar_vol = clean_vol.mul(clean_close.reindex(clean_vol.index), axis=0).clip(lower=0.0).fillna(0.0)
    else:
        dollar_vol = (clean_close * clean_vol).clip(lower=0.0).fillna(0.0)
    if isinstance(ret, pd.Series) and isinstance(dollar_vol, pd.DataFrame):
        ret = pd.DataFrame({c: ret for c in dollar_vol.columns}, index=ret.index)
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
    _p402_skew_marker = "P402_SHARED_FACTORS_SKEW_VOV_INF_GUARD"
    skew = clean_ret.rolling(w, min_periods=min_p).skew().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    vol = clean_ret.rolling(w, min_periods=min_p).std().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    vov = vol.rolling(w, min_periods=min_p).std().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return skew, vov


def benchmark_beta_residual(
    asset_returns: pd.Series | pd.DataFrame,
    bench_returns: pd.Series | pd.DataFrame,
    window: int = 24,
) -> pd.Series | pd.DataFrame:
    """Strictly causal rolling residual return orthogonal to benchmark (BTC or Market)."""
    w = _safe_window(window, min_w=6, default=24)
    _p386_beta_marker = "P386_SHARED_FACTORS_BETA_NULL_GUARD"
    if asset_returns is None or bench_returns is None:
        return pd.Series(dtype=float)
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
    var_raw = bench_returns.rolling(w, min_periods=min_p).var()
    var_b = var_raw.where(var_raw > 1e-12, np.nan)
    try:
        if isinstance(asset_returns, pd.DataFrame):
            cov = asset_returns.rolling(w, min_periods=min_p).cov(bench_returns)
            beta = cov.div(var_b, axis=0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            return (asset_returns - beta.mul(bench_returns, axis=0)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        cov = asset_returns.rolling(w, min_periods=min_p).cov(bench_returns)
        beta = (cov / var_b).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return (asset_returns - beta * bench_returns).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    except TypeError:
        return asset_returns.fillna(0.0) * 0.0


btc_beta_residual = benchmark_beta_residual

__all__ = ["signed_amihud", "rolling_skewness_and_vov", "benchmark_beta_residual", "btc_beta_residual"]
