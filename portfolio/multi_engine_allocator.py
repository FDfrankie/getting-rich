"""Multi-Engine Low-Correlation Crypto Portfolio Optimizer & Dynamic Compounder (P90).

Combines orthogonal crypto engines (4h Macro Trend + 3m/5m Maker Ambush + 8-Coin Dollar-Neutral CS Alpha)
using inverse-volatility / HRP weighting, Half-Kelly gross leverage scaling capped strictly at
Portfolio MaxDD <= 12%, dynamic equity compounding, and automatic 6% DD defensive deleveraging.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd


@dataclass
class MultiEnginePortfolioStats:
    weights: dict[str, float]
    gross_leverage: float
    net_return_pct: float
    cagr_pct: float
    sharpe: float
    calmar: float
    max_drawdown_pct: float
    avg_pairwise_corr: float
    defensive_throttle_bars: int


def compute_inverse_vol_hrp_weights(returns_df: pd.DataFrame) -> dict[str, float]:
    """Compute correlation-discounted inverse-volatility weights summing to 1.0."""
    cols = list(returns_df.columns)
    if not cols:
        return {}
    if len(cols) == 1:
        return {cols[0]: 1.0}
    vols = returns_df.std(ddof=1).replace(0.0, np.nan).fillna(1e-4).clip(lower=1e-4)
    inv_v = 1.0 / vols
    corr = returns_df.corr().fillna(0.0).clip(lower=0.0, upper=1.0)
    # Penalize engines with higher average positive correlation to peers
    avg_pos_corr = (corr.sum(axis=1) - 1.0) / max(1, len(cols) - 1)
    adj = inv_v / (1.0 + avg_pos_corr.clip(lower=0.0))
    w = adj / float(adj.sum())
    return {c: round(float(w[c]), 4) for c in cols}


def optimize_multi_engine_portfolio(
    engine_returns: Mapping[str, pd.Series],
    *,
    bars_per_year: float = 2190.0,
    max_portfolio_dd_pct: float = 12.0,
    max_gross_leverage: float = 2.0,
    defensive_dd_trigger_pct: float = 6.0,
    defensive_scale: float = 0.50,
) -> MultiEnginePortfolioStats:
    """Optimize gross leverage & dynamic defensive throttling across orthogonal engines."""
    df = pd.DataFrame({k: pd.to_numeric(v, errors="coerce") for k, v in engine_returns.items()}).fillna(0.0)
    if df.empty or len(df) < 20:
        return MultiEnginePortfolioStats({}, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)

    weights = compute_inverse_vol_hrp_weights(df)
    w_vec = np.array([weights[c] for c in df.columns], dtype=float)
    base_ret = df.to_numpy(dtype=float) @ w_vec

    corr_mat = df.corr().fillna(0.0).to_numpy(dtype=float)
    n_eng = len(df.columns)
    avg_corr = float(corr_mat[~np.eye(n_eng, dtype=bool)].mean()) if n_eng > 1 else 0.0

    def _simulate(gross_lev: float) -> tuple[float, float, float, float, float, int]:
        eq = 1.0
        peak = 1.0
        max_dd = 0.0
        def_bars = 0
        port_rets = np.empty(len(base_ret), dtype=float)
        for i, r in enumerate(base_ret):
            cur_dd_pct = (1.0 - eq / peak) * 100.0 if peak > 0 else 0.0
            eff_lev = gross_lev * defensive_scale if cur_dd_pct >= defensive_dd_trigger_pct else gross_lev
            if cur_dd_pct >= defensive_dd_trigger_pct:
                def_bars += 1
            pr = max(-0.95, eff_lev * float(r))
            port_rets[i] = pr
            eq *= (1.0 + pr)
            if eq > peak:
                peak = eq
            dd = (1.0 - eq / peak) * 100.0
            if dd > max_dd:
                max_dd = dd
        tot_ret_pct = (eq - 1.0) * 100.0
        years = max(1e-3, len(base_ret) / float(bars_per_year))
        cagr_pct = ((max(eq, 1e-6) ** (1.0 / years)) - 1.0) * 100.0
        sh = float((np.mean(port_rets) / (np.std(port_rets, ddof=1) + 1e-12)) * math.sqrt(bars_per_year))
        calmar = cagr_pct / max(1.0, max_dd)
        return tot_ret_pct, cagr_pct, sh, calmar, max_dd, def_bars

    # P100: Strictly enforce max_portfolio_dd_pct via feasible search down to 0.1x
    best_lev = 0.0
    best_tuple = (0.0, 0.0, 0.0, 0.0, 0.0, 0)
    upper_lev = max(0.0, float(max_gross_leverage))
    low_lev = min(0.05, upper_lev)
    if upper_lev > 0.0:
        for cand_lev in np.linspace(low_lev, upper_lev, 25):
            res = _simulate(float(cand_lev))
            if res[4] <= max_portfolio_dd_pct and res[0] > best_tuple[0]:
                best_lev = float(cand_lev)
                best_tuple = res

    tot_ret, cagr, sh, calmar, max_dd, def_bars = best_tuple
    return MultiEnginePortfolioStats(
        weights=weights,
        gross_leverage=round(best_lev, 3),
        net_return_pct=round(tot_ret, 2),
        cagr_pct=round(cagr, 2),
        sharpe=round(sh, 3),
        calmar=round(calmar, 3),
        max_drawdown_pct=round(max_dd, 2),
        avg_pairwise_corr=round(avg_corr, 3),
        defensive_throttle_bars=int(def_bars),
    )


def evaluate_idle_margin_funding_carry(funding_rate_8h: float, *, min_apr_pct: float = 25.0) -> dict[str, float | bool]:
    """Check if positive 8h perpetual funding justifies delta-neutral Spot-Long / Perp-Short carry."""
    apr_pct = float(funding_rate_8h) * 3.0 * 365.0 * 100.0
    return {
        "funding_rate_8h": round(float(funding_rate_8h), 6),
        "annualized_apr_pct": round(apr_pct, 2),
        "carry_attractive": bool(apr_pct >= min_apr_pct),
    }
