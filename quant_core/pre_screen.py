"""Offline pre-screening gates: Triple-Barrier (CKB-005) and Regime-Split Sharpe."""
from __future__ import annotations

import numpy as np
import pandas as pd


def triple_barrier_outcomes(
    close: pd.Series,
    events: pd.Index,
    *,
    vol: pd.Series,
    pt_mult: float = 2.0,
    sl_mult: float = 1.0,
    max_horizon: int = 20,
) -> pd.Series:
    """Causal Triple-Barrier labels (+1 TP hit first, -1 SL hit first, 0 vertical expiry)."""
    if close.empty or len(events) == 0:
        return pd.Series(dtype=int)
    if not close.index.is_unique:
        close = close[~close.index.duplicated(keep="last")]
    if not vol.index.is_unique:
        vol = vol[~vol.index.duplicated(keep="last")]
    pt_m = float(pt_mult) if (isinstance(pt_mult, (int, float)) and np.isfinite(pt_mult) and pt_mult > 0.0) else 2.0
    sl_m = float(sl_mult) if (isinstance(sl_mult, (int, float)) and np.isfinite(sl_mult) and sl_mult > 0.0) else 1.0
    horizon = max(1, int(max_horizon))

    labels: dict[pd.Timestamp, int] = {}
    idx_pos = close.index.get_indexer(events)
    prices = close.to_numpy(dtype=float)
    vols = vol.reindex(close.index).to_numpy(dtype=float)

    for ts, pos in zip(events, idx_pos):
        if pos < 0 or pos >= len(prices) - 1 or not np.isfinite(vols[pos]) or vols[pos] <= 0:
            continue
        entry = prices[pos]
        if not np.isfinite(entry) or entry <= 0.0:
            continue
        up = entry * (1.0 + pt_m * vols[pos])
        dn = entry * (1.0 - sl_m * vols[pos])
        end = min(len(prices) - 1, pos + horizon)
        hit = 0
        for j in range(pos + 1, end + 1):
            if prices[j] >= up:
                hit = 1
                break
            if prices[j] <= dn:
                hit = -1
                break
        labels[ts] = hit
    return pd.Series(labels, dtype=int) if labels else pd.Series(dtype=int)


def regime_split_sharpe_gate(
    strategy_returns: pd.Series,
    market_vol: pd.Series,
    *,
    min_regime_sharpe: float = 0.50,
    ann_factor: float = 252.0,
) -> dict[str, float | bool]:
    """Reject alphas that only profit in one volatility regime."""
    ann_f = float(ann_factor) if (isinstance(ann_factor, (int, float)) and np.isfinite(ann_factor) and ann_factor > 0.0) else 252.0
    min_sr = float(min_regime_sharpe) if (isinstance(min_regime_sharpe, (int, float)) and np.isfinite(min_regime_sharpe)) else 0.50
    aligned = pd.concat([strategy_returns.rename("r"), market_vol.rename("v")], axis=1).dropna()
    if len(aligned) < 40:
        return {"passed": False, "low_vol_sharpe": 0.0, "high_vol_sharpe": 0.0}
    med_v = aligned["v"].median()
    lo = aligned.loc[aligned["v"] <= med_v, "r"]
    hi = aligned.loc[aligned["v"] > med_v, "r"]

    def _sr(s: pd.Series) -> float:
        if len(s) < 2:
            return 0.0
        std = float(s.std(ddof=1))
        if not np.isfinite(std) or std <= 1e-12:
            return 0.0
        return float(s.mean() / std * np.sqrt(ann_f))

    sr_lo, sr_hi = _sr(lo), _sr(hi)
    return {
        "passed": (sr_lo >= min_sr) and (sr_hi >= min_sr),
        "low_vol_sharpe": round(sr_lo, 4),
        "high_vol_sharpe": round(sr_hi, 4),
    }
