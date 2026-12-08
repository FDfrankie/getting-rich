"""Shared turnover & fee-bleed control for Crypto USDT-M (1D) and BRAIN Panels (2D)."""
from __future__ import annotations

import numpy as np
import pandas as pd

FrameOrSeries = pd.Series | pd.DataFrame


def hump_deadband(
    target_weights: FrameOrSeries,
    *,
    hump: float = 0.05,
) -> FrameOrSeries:
    """Strictly causal BRAIN-style hump() deadband eliminating micro-rebalance fee drag."""
    h = max(0.0, float(hump))
    arr = target_weights.to_numpy(dtype=float, copy=True)
    is_1d = arr.ndim == 1
    mat = arr[:, None] if is_1d else arr

    out = np.zeros_like(mat)
    prev = np.zeros(mat.shape[1], dtype=float)
    for t in range(mat.shape[0]):
        cur = np.where(np.isfinite(mat[t]), mat[t], prev)
        delta = np.abs(cur - prev)
        update_mask = (delta >= h) | ((cur == 0.0) & (prev != 0.0))
        prev = np.where(update_mask, cur, prev)
        out[t] = prev

    if is_1d:
        return pd.Series(out[:, 0], index=target_weights.index, name=target_weights.name)
    return pd.DataFrame(out, index=target_weights.index, columns=target_weights.columns)


def trade_when_mask(
    trigger: FrameOrSeries,
    signal: FrameOrSeries,
    exit_trigger: FrameOrSeries | None = None,
) -> FrameOrSeries:
    """Causal equivalent of BRAIN trade_when(trigger, signal, exit_trigger)."""
    trig = trigger.astype(bool)
    sig = signal.astype(float)
    out = sig.where(trig).ffill().fillna(0.0)
    if exit_trigger is not None:
        out = out.where(~exit_trigger.astype(bool), 0.0)
    return out


def turnover_kink_penalty(turnover: float, *, low_kink: float = 0.125, high_kink: float = 0.30) -> float:
    """Unified BRAIN IPS / Crypto fee-drag kink penalty (0.125 floor per v212/v213)."""
    tv = max(0.0, float(turnover))
    if tv < 0.01:
        return 0.50
    if tv <= low_kink:
        return 0.0
    if tv <= high_kink:
        return 0.85 * ((tv - low_kink) / max(1e-9, high_kink - low_kink))
    return 0.85 + 2.20 * ((tv - high_kink) / 0.40)


def emit_brain_cusum_trade_when(alpha_expr: str, *, z_window: int = 20, z_thresh: float = 2.0) -> str:
    """Emit Power-Pool-safe FastExpr gating an alpha on volatility-scaled return shocks."""
    return f"trade_when(abs(ts_zscore(returns, {int(z_window)})) > {float(z_thresh):.2f}, {alpha_expr}, -1)"
