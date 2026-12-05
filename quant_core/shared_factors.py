"""P100 Cross-Domain Shared Factors (WorldQuant BRAIN <-> Crypto USDT-M).

Stateless, strictly causal vectorized indicators shared between:
  - Crypto Crash-Cascade & Cross-Sectional Weakest-Coin Selection
  - WorldQuant BRAIN 10-Region Alpha Factory
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def signed_amihud(close: pd.Series, volume: pd.Series, *, span: int = 6, z_window: int = 48) -> pd.Series:
    """Signed Amihud illiquidity Z-score: Z < -2.0 flags sell-pressure into liquidity vacuum."""
    ret = close.pct_change().fillna(0.0)
    dollar_vol = (close.abs() * volume.abs()).replace(0.0, np.nan)
    raw = (ret / (dollar_vol + 1e-9)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    ema = raw.ewm(span=max(2, int(span)), adjust=False).mean()
    mu = ema.rolling(z_window, min_periods=10).mean()
    sd = ema.rolling(z_window, min_periods=10).std().replace(0.0, np.nan)
    return ((ema - mu) / sd).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-6.0, 6.0)


def rolling_skewness_and_vov(close: pd.Series, *, window: int = 24) -> tuple[pd.Series, pd.Series]:
    """Causal rolling return skewness and volatility-of-volatility (VoV)."""
    ret = close.pct_change().fillna(0.0)
    skew = ret.rolling(window, min_periods=max(8, window // 2)).skew().fillna(0.0)
    vol = ret.rolling(window, min_periods=max(8, window // 2)).std()
    vov = (vol.rolling(window, min_periods=max(8, window // 2)).std() / vol.replace(0.0, np.nan)).fillna(0.0)
    return skew, vov


def btc_beta_residual(alt_close: pd.Series, btc_close: pd.Series, *, window: int = 48) -> pd.Series:
    """Rolling OLS residual return of an altcoin relative to BTC (negative = weakest short candidate)."""
    r_alt = alt_close.pct_change().fillna(0.0)
    r_btc = btc_close.pct_change().fillna(0.0)
    cov = r_alt.rolling(window, min_periods=12).cov(r_btc)
    var = r_btc.rolling(window, min_periods=12).var().replace(0.0, np.nan)
    beta = (cov / var).fillna(1.0).clip(-3.0, 5.0)
    return (r_alt - beta * r_btc).fillna(0.0)
