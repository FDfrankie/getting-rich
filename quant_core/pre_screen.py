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
    _p384_tb_marker = "P384_PRE_SCREEN_NULL_SERIES_GUARD"
    if close is None or vol is None or events is None:
        return pd.Series(dtype=int)
    if not isinstance(close, pd.Series) or not isinstance(vol, pd.Series):
        return pd.Series(dtype=int)
    _p411_tb_marker = "P411_PRE_SCREEN_EVENTS_INDEX_GUARD"
    if isinstance(events, (str, bytes, bytearray)):
        return pd.Series(dtype=int)
    try:
        events = events if isinstance(events, pd.Index) else pd.Index(events)
    except TypeError:
        return pd.Series(dtype=int)
    if close.empty or vol.empty or len(events) == 0:
        return pd.Series(dtype=int)
    if not close.index.is_unique:
        close = close[~close.index.duplicated(keep="last")]
    if not close.index.is_monotonic_increasing:
        close = close.sort_index()
    if not vol.index.is_unique:
        vol = vol[~vol.index.duplicated(keep="last")]
    pt_m = (
        float(pt_mult)
        if (not isinstance(pt_mult, bool) and isinstance(pt_mult, (int, float)) and np.isfinite(pt_mult) and pt_mult > 0.0)
        else 2.0
    )
    sl_m = (
        float(sl_mult)
        if (not isinstance(sl_mult, bool) and isinstance(sl_mult, (int, float)) and np.isfinite(sl_mult) and sl_mult > 0.0)
        else 1.0
    )
    horizon = 20
    if not isinstance(max_horizon, bool):
        try:
            hf = float(max_horizon)
            if np.isfinite(hf):
                horizon = max(1, int(hf))
        except (TypeError, ValueError, OverflowError):
            horizon = 20

    labels: dict[pd.Timestamp, int] = {}
    idx_pos = close.index.get_indexer(events)
    prices = pd.to_numeric(close, errors="coerce").to_numpy(dtype=float)
    vols = pd.to_numeric(vol.reindex(close.index), errors="coerce").to_numpy(dtype=float)

    for ts, pos in zip(events, idx_pos):
        if pos < 0 or pos >= len(prices) - 1 or not np.isfinite(vols[pos]) or vols[pos] <= 0:
            continue
        entry = prices[pos]
        if not np.isfinite(entry) or entry <= 0.0:
            continue
        _p411_bound_marker = "P411_PRE_SCREEN_FINITE_BARRIER_GUARD"
        up = entry * (1.0 + pt_m * vols[pos])
        dn = entry * (1.0 - sl_m * vols[pos])
        if not (np.isfinite(up) and np.isfinite(dn)):
            continue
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
    ann_f = (
        float(ann_factor)
        if (not isinstance(ann_factor, bool) and isinstance(ann_factor, (int, float)) and np.isfinite(ann_factor) and ann_factor > 0.0)
        else 252.0
    )
    min_sr = (
        float(min_regime_sharpe)
        if (not isinstance(min_regime_sharpe, bool) and isinstance(min_regime_sharpe, (int, float)) and np.isfinite(min_regime_sharpe))
        else 0.50
    )
    _p337_marker = "P337_PRE_SCREEN_DUP_INDEX_GUARD"
    _p384_rs_marker = "P384_PRE_SCREEN_REGIME_SPLIT_NULL_GUARD"
    if not isinstance(strategy_returns, pd.Series) or not isinstance(market_vol, pd.Series):
        return {"passed": False, "low_vol_sharpe": 0.0, "high_vol_sharpe": 0.0}
    if strategy_returns.empty or market_vol.empty:
        return {"passed": False, "low_vol_sharpe": 0.0, "high_vol_sharpe": 0.0}
    r_s = pd.to_numeric(strategy_returns, errors="coerce").rename("r")
    if not r_s.index.is_unique:
        r_s = r_s[~r_s.index.duplicated(keep="last")]
    v_s = pd.to_numeric(market_vol, errors="coerce").rename("v")
    if not v_s.index.is_unique:
        v_s = v_s[~v_s.index.duplicated(keep="last")]
    aligned = (
        pd.concat(
            [r_s, v_s],
            axis=1,
        )
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    if len(aligned) < 40:
        return {"passed": False, "low_vol_sharpe": 0.0, "high_vol_sharpe": 0.0}
    med_v = aligned["v"].median()
    lo = aligned.loc[aligned["v"] <= med_v, "r"]
    hi = aligned.loc[aligned["v"] > med_v, "r"]

    _p411_rs_marker = "P411_PRE_SCREEN_REGIME_BOTH_VALID_GUARD"

    def _sr(s: pd.Series) -> float:
        if len(s) < 2:
            return 0.0
        std = float(s.std(ddof=1))
        if not np.isfinite(std) or std <= 1e-12:
            return 0.0
        mean_val = float(s.mean())
        if not np.isfinite(mean_val):
            return 0.0
        sr_val = float(mean_val / std * np.sqrt(ann_f))
        return sr_val if np.isfinite(sr_val) else 0.0

    sr_lo, sr_hi = _sr(lo), _sr(hi)
    both_regimes_valid = (len(lo) >= 2) and (len(hi) >= 2)
    return {
        "passed": both_regimes_valid and (sr_lo >= min_sr) and (sr_hi >= min_sr),
        "low_vol_sharpe": round(sr_lo, 4),
        "high_vol_sharpe": round(sr_hi, 4),
    }
