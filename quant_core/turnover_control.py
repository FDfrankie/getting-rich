"""Shared turnover & fee-bleed control for Crypto USDT-M (1D) and BRAIN Panels (2D)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

FrameOrSeries = pd.Series | pd.DataFrame


def hump_deadband(
    target_weights: FrameOrSeries,
    *,
    hump: float = 0.05,
) -> FrameOrSeries:
    """Strictly causal BRAIN-style hump() deadband eliminating micro-rebalance fee drag."""
    if isinstance(hump, bool):
        h_raw = 0.05
    else:
        try:
            h_raw = float(hump)
        except (TypeError, ValueError):
            h_raw = 0.05
    h = max(0.0, h_raw) if math.isfinite(h_raw) else 0.05
    if isinstance(target_weights, pd.DataFrame):
        coerced = target_weights.apply(pd.to_numeric, errors="coerce")
    else:
        coerced = pd.to_numeric(target_weights, errors="coerce")
    arr = coerced.to_numpy(dtype=float, copy=True)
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
    trig = trigger.astype("boolean").fillna(False).astype(bool)
    if isinstance(signal, pd.DataFrame):
        sig = signal.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    else:
        sig = pd.to_numeric(signal, errors="coerce").replace([np.inf, -np.inf], np.nan)
    out = sig.where(trig)
    if exit_trigger is not None:
        exit_mask = exit_trigger.astype("boolean").fillna(False).astype(bool)
        out = out.where(~exit_mask, 0.0)
    return out.ffill().fillna(0.0)


def turnover_kink_penalty(turnover: float, *, low_kink: float = 0.125, high_kink: float = 0.30) -> float:
    """Unified BRAIN IPS / Crypto fee-drag kink penalty (0.125 floor per v212/v213)."""
    if any(isinstance(v, bool) for v in (turnover, low_kink, high_kink)):
        return 1.0
    try:
        tv_raw = float(turnover)
        lk_raw = float(low_kink)
        hk_raw = float(high_kink)
    except (TypeError, ValueError):
        return 1.0
    if not (math.isfinite(tv_raw) and math.isfinite(lk_raw) and math.isfinite(hk_raw)):
        return 1.0
    tv = max(0.0, tv_raw)
    lk = max(0.0, lk_raw)
    hk = max(lk + 1e-9, hk_raw)
    if tv < 0.01:
        return 0.50
    if tv <= lk:
        return 0.0
    if tv <= hk:
        return 0.85 * ((tv - lk) / max(1e-9, hk - lk))
    return 0.85 + 2.20 * ((tv - hk) / 0.40)


def emit_brain_cusum_trade_when(alpha_expr: str, *, z_window: int = 20, z_thresh: float = 2.0) -> str:
    """Emit Power-Pool-safe FastExpr gating an alpha on volatility-scaled return shocks."""
    expr = str(alpha_expr or "").strip()
    if not expr:
        raise ValueError("alpha_expr must be non-empty")
    if isinstance(z_window, bool):
        win = 20
    else:
        try:
            wf = float(z_window)
            win = max(2, int(wf)) if math.isfinite(wf) else 20
        except (TypeError, ValueError, OverflowError):
            win = 20
    if isinstance(z_thresh, bool):
        thresh_raw = 2.0
    else:
        try:
            thresh_raw = float(z_thresh)
        except (TypeError, ValueError):
            thresh_raw = 2.0
    thresh = max(0.0, thresh_raw) if math.isfinite(thresh_raw) else 2.0
    return f"trade_when(abs(ts_zscore(returns, {win})) > {thresh:.2f}, {expr}, -1)"
