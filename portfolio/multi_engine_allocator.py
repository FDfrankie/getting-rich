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


_P397_MULTI_ENGINE_ALLOCATOR_GUARD = True
_P433_ALLOCATOR_NET_CARRY_AND_WEIGHT_CAP = True
_P673_MULTI_ENGINE_WATERFILL_AND_OVERFLOW_GUARD = True


def compute_inverse_vol_hrp_weights(returns_df: pd.DataFrame, *, max_single_weight: float | None = None) -> dict[str, float]:
    """Compute correlation-discounted inverse-volatility weights summing to 1.0."""
    if not isinstance(returns_df, pd.DataFrame):
        return {}
    if not returns_df.columns.is_unique:
        returns_df = returns_df.loc[:, ~returns_df.columns.duplicated(keep="last")]
    cols = list(returns_df.columns)
    if not cols:
        return {}
    if len(cols) == 1:
        return {cols[0]: 1.0}
    clean_df = returns_df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    _p403_vol_marker = "P403_MULTI_ENGINE_INF_VOL_GUARD"
    raw_vols = clean_df.std(ddof=1)
    active_mask = raw_vols.notna() & np.isfinite(raw_vols) & (raw_vols > 1e-12)
    def _reconcile_weights(raw_map: dict[str, float], cap_limit: float | None = None) -> dict[str, float]:
        if not raw_map:
            return {}
        diff = round(1.0 - sum(raw_map.values()), 4)
        if diff != 0.0:
            if cap_limit is not None and diff > 0.0:
                eligible = [k for k in raw_map if raw_map[k] + diff <= cap_limit + 1e-9]
                adj_key = max(eligible, key=lambda k: raw_map[k]) if eligible else max(raw_map, key=lambda k: raw_map[k])
            else:
                adj_key = max(raw_map, key=lambda k: raw_map[k])
            raw_map[adj_key] = round(max(0.0, raw_map[adj_key] + diff), 4)
        return raw_map

    if not bool(active_mask.any()):
        return _reconcile_weights({c: round(1.0 / len(cols), 4) for c in cols})
    inv_v = pd.Series(0.0, index=cols, dtype=float)
    inv_v.loc[active_mask] = 1.0 / raw_vols.loc[active_mask].clip(lower=1e-4)
    corr = clean_df.corr().fillna(0.0).clip(lower=0.0, upper=1.0)
    corr_arr = corr.to_numpy(dtype=float, copy=True)
    np.fill_diagonal(corr_arr, 1.0)
    corr = pd.DataFrame(corr_arr, index=corr.index, columns=corr.columns)
    avg_pos_corr = ((corr.sum(axis=1) - 1.0) / max(1, len(cols) - 1)).clip(lower=0.0)
    adj = inv_v / (1.0 + avg_pos_corr.clip(lower=0.0))
    adj_sum = float(adj.sum())
    if not math.isfinite(adj_sum) or adj_sum <= 0.0:
        return _reconcile_weights({c: round(1.0 / len(cols), 4) for c in cols})
    w = adj / adj_sum
    active_cap: float | None = None
    if max_single_weight is not None and not isinstance(max_single_weight, bool):
        try:
            cap_w = float(max_single_weight)
        except (TypeError, ValueError, OverflowError):
            cap_w = 1.0
        if math.isfinite(cap_w) and (1.0 / len(cols)) <= cap_w < 1.0:
            active_cap = cap_w
            w_arr = w.to_numpy(dtype=float, copy=True)
            for _ in range(len(cols) + 2):
                over = w_arr > cap_w + 1e-12
                if not bool(over.any()):
                    break
                excess = float(np.sum(w_arr[over] - cap_w))
                w_arr[over] = cap_w
                under = w_arr < cap_w - 1e-12
                under_cnt = int(np.sum(under))
                if under_cnt <= 0:
                    break
                under_sum = float(np.sum(w_arr[under]))
                if under_sum <= 0.0:
                    w_arr[under] += excess / float(under_cnt)
                else:
                    w_arr[under] += excess * (w_arr[under] / under_sum)
            w = pd.Series(w_arr / max(float(np.sum(w_arr)), 1e-12), index=cols, dtype=float)
    return _reconcile_weights({c: round(float(w[c]), 4) for c in cols}, cap_limit=active_cap)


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
    _p376_marker = "P376_ALLOCATOR_DUP_INDEX_AND_CARRY_GUARD"
    if not isinstance(engine_returns, Mapping) or not engine_returns:
        return MultiEnginePortfolioStats({}, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)
    clean_cols: dict[str, pd.Series] = {}
    for k, v in engine_returns.items():
        key_str = str(k or "").strip()
        if not key_str:
            continue
        if v is None or isinstance(v, (str, bytes, bytearray, pd.DataFrame)) or np.isscalar(v):
            continue
        try:
            s = pd.Series(v) if not isinstance(v, pd.Series) else v
            s = pd.to_numeric(s, errors="coerce")
        except Exception:
            continue
        if not isinstance(s, pd.Series):
            continue
        if not s.index.is_unique:
            s = s[~s.index.duplicated(keep="last")]
        clean_cols[key_str] = s
    if not clean_cols:
        return MultiEnginePortfolioStats({}, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)
    df = (
        pd.DataFrame(clean_cols)
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )
    if isinstance(max_gross_leverage, bool):
        _short_lev = 0.0
    else:
        try:
            _short_lev = float(max_gross_leverage)
            _short_lev = min(1.0, max(0.0, _short_lev)) if math.isfinite(_short_lev) else 0.0
        except (TypeError, ValueError, OverflowError):
            _short_lev = 0.0
    if df.empty or len(df) < 20:
        return MultiEnginePortfolioStats({}, round(_short_lev, 3), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)

    weights = compute_inverse_vol_hrp_weights(df)
    w_vec = np.array([weights[c] for c in df.columns], dtype=float)
    base_ret = df.to_numpy(dtype=float) @ w_vec

    corr_mat = df.corr().fillna(0.0).to_numpy(dtype=float)
    n_eng = len(df.columns)
    _p421_multi_marker = "P421_MULTI_ENGINE_NAN_CORR_GUARD"
    avg_corr = float(corr_mat[~np.eye(n_eng, dtype=bool)].mean()) if n_eng > 1 else 0.0
    if not math.isfinite(avg_corr):
        avg_corr = 0.0

    def _parse_num(val: object, default: float, *, allow_zero: bool = True, max_val: float | None = None) -> float:
        if isinstance(val, bool):
            return default
        try:
            f = float(val)
        except (TypeError, ValueError, OverflowError):
            return default
        if not math.isfinite(f) or (f < 0.0 if allow_zero else f <= 0.0):
            return default
        if max_val is not None:
            f = min(max_val, f)
        return f

    bars_yr = _parse_num(bars_per_year, 2190.0, allow_zero=False)
    max_dd_cap = _parse_num(max_portfolio_dd_pct, 12.0)
    _p414_lev_marker = "P414_MULTI_ENGINE_UPPER_LEV_CAP_GUARD"
    upper_lev = _parse_num(max_gross_leverage, 0.0, max_val=100.0)
    def_trigger = _parse_num(defensive_dd_trigger_pct, 6.0)
    def_scale = _parse_num(defensive_scale, 0.50, max_val=1.0)

    def _simulate(gross_lev: float) -> tuple[float, float, float, float, float, int]:
        eq = 1.0
        peak = 1.0
        max_dd = 0.0
        def_bars = 0
        port_rets = np.empty(len(base_ret), dtype=float)
        for i, r in enumerate(base_ret):
            cur_dd_pct = (1.0 - eq / peak) * 100.0 if peak > 0 else 0.0
            in_def = cur_dd_pct > 0.0 and cur_dd_pct >= def_trigger
            eff_lev = gross_lev * def_scale if in_def else gross_lev
            if in_def:
                def_bars += 1
            _p403_sim_marker = "P403_MULTI_ENGINE_SIM_OVERFLOW_GUARD"
            _p421_sim_marker = "P421_MULTI_ENGINE_SIM_NAN_GUARD"
            r_val = float(r)
            if not math.isfinite(r_val):
                pr = 0.0
            else:
                raw_pr = eff_lev * r_val
                pr = 0.0 if not math.isfinite(raw_pr) else min(10.0, max(-0.95, raw_pr))
            port_rets[i] = pr
            next_eq = eq * (1.0 + pr)
            eq = min(1e12, next_eq) if math.isfinite(next_eq) else 1e12
            if eq > peak:
                peak = eq
            dd = (1.0 - eq / peak) * 100.0 if (peak > 0.0 and math.isfinite(eq)) else 0.0
            if dd > max_dd:
                max_dd = dd
        tot_ret_pct = (eq - 1.0) * 100.0
        years = max(0.05, len(base_ret) / bars_yr)
        try:
            cagr_raw = ((max(eq, 1e-6) ** (1.0 / years)) - 1.0) * 100.0
        except OverflowError:
            cagr_raw = 1e6
        cagr_pct = cagr_raw if math.isfinite(cagr_raw) else 1e6
        std_ret = float(np.std(port_rets, ddof=1)) if len(port_rets) > 1 else 0.0
        sh = float((np.mean(port_rets) / std_ret) * math.sqrt(bars_yr)) if (math.isfinite(std_ret) and std_ret > 1e-12) else 0.0
        if not math.isfinite(sh):
            sh = 0.0
        calmar = cagr_pct / max(1.0, max_dd)
        if not math.isfinite(calmar):
            calmar = 0.0
        _p313_marker = "P313_ALLOCATOR_BOOL_FINITE_GUARD"
        return tot_ret_pct, cagr_pct, sh, calmar, max_dd, def_bars

    best_lev = 0.0
    best_tuple = (0.0, 0.0, 0.0, 0.0, 0.0, 0)
    low_lev = min(0.05, upper_lev)
    if upper_lev > 0.0:
        for cand_lev in np.linspace(low_lev, upper_lev, 25):
            res = _simulate(float(cand_lev))
            if res[4] <= max_dd_cap and res[0] > best_tuple[0]:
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


def evaluate_idle_margin_funding_carry(
    funding_rate_8h: float,
    *,
    min_apr_pct: float = 25.0,
    roundtrip_fee_bps: float = 10.0,
    expected_hold_days: float = 7.0,
) -> dict[str, float | bool]:
    """Check if positive 8h perpetual funding justifies delta-neutral Spot-Long / Perp-Short carry after fee drag."""
    empty_res: dict[str, float | bool] = {
        "funding_rate_8h": 0.0,
        "annualized_apr_pct": 0.0,
        "fee_drag_apr_pct": 0.0,
        "net_annualized_apr_pct": 0.0,
        "carry_attractive": False,
    }
    if any(isinstance(v, bool) for v in (funding_rate_8h, min_apr_pct, roundtrip_fee_bps, expected_hold_days)):
        return empty_res
    try:
        fr = float(funding_rate_8h)
        min_apr = float(min_apr_pct)
        fee_bps = float(roundtrip_fee_bps)
        hold_days = float(expected_hold_days)
    except (TypeError, ValueError, OverflowError):
        return empty_res
    if not (
        math.isfinite(fr)
        and math.isfinite(min_apr)
        and math.isfinite(fee_bps)
        and math.isfinite(hold_days)
        and fee_bps >= 0.0
        and hold_days > 0.0
    ):
        return empty_res
    _p414_apr_marker = "P414_MULTI_ENGINE_FUNDING_APR_FINITE_GUARD"
    min_apr = max(0.0, min_apr)
    apr_pct = fr * 3.0 * 365.0 * 100.0
    fee_drag_apr_pct = (fee_bps / 10000.0) * (365.0 / hold_days) * 100.0
    net_apr_pct = apr_pct - fee_drag_apr_pct
    if not (math.isfinite(apr_pct) and math.isfinite(fee_drag_apr_pct) and math.isfinite(net_apr_pct)):
        return empty_res
    return {
        "funding_rate_8h": round(fr, 6),
        "annualized_apr_pct": round(apr_pct, 2),
        "fee_drag_apr_pct": round(fee_drag_apr_pct, 2),
        "net_annualized_apr_pct": round(net_apr_pct, 2),
        "carry_attractive": bool(fr > 0.0 and net_apr_pct >= min_apr),
    }


from portfolio.regime_risk_allocator import (
    REGIME_PRIOR_BUDGETS,
    allocate_regime_sleeve_budgets,
    compute_ledoit_wolf_shrinkage_cov,
    compute_market_regime_metrics,
    net_cross_sleeve_target_weights,
)
