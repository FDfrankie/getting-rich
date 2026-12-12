"""Causal volatility-scaled decay, regime damping, and MTF alignment (CKB-006/011)."""
from __future__ import annotations

import numpy as np
import pandas as pd

FrameOrSeries = pd.Series | pd.DataFrame


def ts_decay_linear(x: FrameOrSeries, window: int = 5) -> FrameOrSeries:
    """Strictly causal linear-weighted moving average matching BRAIN ts_decay_linear."""
    w = max(1, int(window))
    weights = np.arange(1, w + 1, dtype=float)
    weights /= weights.sum()
    def _decay_valid(s: np.ndarray) -> float:
        w_slice = weights[-len(s):]
        mask = np.isfinite(s)
        if not np.any(mask):
            return float("nan")
        return float(np.dot(s[mask], w_slice[mask]) / w_slice[mask].sum())

    return x.rolling(w, min_periods=1).apply(_decay_valid, raw=True)


def vol_scaled_decay(
    signal: FrameOrSeries,
    returns: FrameOrSeries,
    *,
    decay_window: int = 5,
    vol_window: int = 20,
    target_vol: float = 0.01,
    max_leverage: float = 2.0,
) -> FrameOrSeries:
    """Smooth signal with linear decay and scale inversely by realized volatility."""
    smoothed = ts_decay_linear(signal, decay_window)
    vol = returns.rolling(vol_window, min_periods=max(5, vol_window // 2)).std()
    scale = (float(target_vol) / (vol + 1e-6)).clip(lower=0.0, upper=float(max_leverage))
    return (smoothed * scale).fillna(0.0)


def causal_mtf_align(
    ltf_index: pd.DatetimeIndex,
    htf_features: pd.DataFrame,
    *,
    shift_bars: int = 1,
) -> pd.DataFrame:
    """Enforce CKB-006: shift completed higher-timeframe bars before forward-fill onto LTF."""
    if shift_bars < 1:
        raise ValueError("shift_bars must be >= 1 to guarantee zero HTF lookahead bias.")
    shifted = htf_features.shift(int(shift_bars))
    return shifted.reindex(ltf_index, method="ffill")


def vol_regime_damper(
    returns: FrameOrSeries,
    *,
    vol_window: int = 20,
    rank_window: int = 252,
    floor: float = 0.25,
) -> FrameOrSeries:
    """Continuous causal high-vol regime damper in [floor, 1.0]."""
    vol = returns.rolling(vol_window, min_periods=max(5, vol_window // 2)).std()
    vol_pct = vol.rolling(rank_window, min_periods=vol_window).rank(pct=True).fillna(0.5)
    return (1.0 - (1.0 - float(floor)) * vol_pct).clip(lower=float(floor), upper=1.0)
