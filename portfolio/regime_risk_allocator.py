from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import pandas as pd


REGIME_PRIOR_BUDGETS: dict[str, dict[str, float]] = {
    "STRONG_TREND": {"sleeve_a_trend": 0.85, "sleeve_b_squeeze": 0.15, "sleeve_c_neutral": 0.00},
    "TRANSITION": {"sleeve_a_trend": 0.70, "sleeve_b_squeeze": 0.10, "sleeve_c_neutral": 0.20},
    "CHOP_RANGE": {"sleeve_a_trend": 0.45, "sleeve_b_squeeze": 0.05, "sleeve_c_neutral": 0.50},
    "HIGH_VOL_STRESS": {"sleeve_a_trend": 0.75, "sleeve_b_squeeze": 0.10, "sleeve_c_neutral": 0.15},
}


_P672_REGIME_ALLOC_GUARD = True


def _finite_float(val: Any, default: float) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError):
        return default
    return out if math.isfinite(out) else default


def compute_ledoit_wolf_shrinkage_cov(
    returns_df: pd.DataFrame,
    *,
    bars_per_year: float = 365.0,
    ewma_halflife: int = 60,
    shrinkage_alpha: float | None = None,
) -> tuple[np.ndarray, float]:
    _p620_lw_marker = "P620_REGIME_ALLOCATOR_FINITE_AND_NONE_GUARDS"
    if (
        returns_df is None
        or not isinstance(returns_df, pd.DataFrame)
        or returns_df.empty
        or returns_df.shape[1] == 0
    ):
        n_k = max(1, int(returns_df.shape[1]) if isinstance(returns_df, pd.DataFrame) and returns_df.shape[1] > 0 else 1)
        return np.eye(n_k, dtype=float) * 0.16, 1.0
    vals = returns_df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    if vals.ndim != 2 or vals.shape[0] < 10 or vals.shape[1] == 0:
        n_k = max(1, int(returns_df.shape[1]) if returns_df.shape[1] > 0 else 1)
        return np.eye(n_k, dtype=float) * 0.16, 1.0
    n_t, n_k = vals.shape
    bars_f = max(1.0, _finite_float(bars_per_year, 365.0))
    hl = max(5.0, _finite_float(ewma_halflife, 60.0))
    lam = math.exp(-math.log(2.0) / hl)
    w = np.array([lam ** (n_t - 1 - i) for i in range(n_t)], dtype=float)
    w /= max(float(np.sum(w)), 1e-12)
    mu = w @ vals
    centered = vals - mu
    cov_s = (centered * w[:, None]).T @ centered
    cov_ann = cov_s * bars_f
    diag_vals = np.maximum(np.nan_to_num(np.diag(cov_ann), nan=0.16, posinf=0.16, neginf=1e-6), 1e-6)
    diag_mat = np.diag(diag_vals)
    if shrinkage_alpha is None:
        mu_var = float(np.mean(diag_vals))
        target = np.eye(n_k, dtype=float) * max(mu_var if math.isfinite(mu_var) else 0.16, 1e-6)
        diff = cov_ann - target
        delta_sq = float(np.sum(diff * diff))
        sample_sq = float(np.sum((centered[:, :, None] * centered[:, None, :] - cov_s[None, :, :]) ** 2)) / max(1.0, float(n_t * n_t))
        sample_sq_ann = sample_sq * (bars_f ** 2)
        if not (math.isfinite(delta_sq) and math.isfinite(sample_sq_ann)):
            alpha = 0.85
        else:
            ratio = sample_sq_ann / max(delta_sq, 1e-9)
            alpha = max(0.05, min(0.85, ratio)) if math.isfinite(ratio) else 0.85
    else:
        alpha = max(0.0, min(1.0, _finite_float(shrinkage_alpha, 0.50)))
    sigma = (1.0 - alpha) * cov_ann + alpha * diag_mat
    if not np.all(np.isfinite(sigma)):
        return diag_mat, 1.0
    return sigma, round(float(alpha), 4)


def compute_market_regime_metrics(
    close_panel_df: pd.DataFrame,
    *,
    window: int = 20,
    lookback_pct_window: int = 180,
) -> dict[str, Any]:
    w = max(5, int(_finite_float(window, 20.0)))
    if (
        close_panel_df is None
        or not isinstance(close_panel_df, pd.DataFrame)
        or close_panel_df.empty
        or len(close_panel_df) < max(w + 5, 25)
    ):
        return {
            "regime": "TRANSITION",
            "efficiency_ratio": 0.35,
            "csd_5d": 0.03,
            "csd_pct": 0.50,
            "realized_vol_ann": 0.50,
            "vol_pct": 0.50,
            "trend_affinity": 0.50,
            "vol_target_scalar": 1.0,
        }
    clean = close_panel_df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    clean = clean.where(clean > 0.0)
    net_chg = (clean - clean.shift(w)).abs()
    path_sum = clean.diff().abs().rolling(w, min_periods=max(3, w // 2)).sum().replace(0.0, np.nan)
    er_panel = (net_chg / path_sum).clip(0.0, 1.0)
    er_last = er_panel.iloc[-1].dropna()
    er_val = float(er_last.mean()) if len(er_last) else 0.35
    if not math.isfinite(er_val):
        er_val = 0.35

    r5 = clean.pct_change(5, fill_method=None).replace([np.inf, -np.inf], np.nan)
    csd_series = r5.std(axis=1, ddof=1).dropna()
    csd_val = float(csd_series.iloc[-1]) if len(csd_series) else 0.03
    if not math.isfinite(csd_val):
        csd_val = 0.03
    lb_p = max(30, int(_finite_float(lookback_pct_window, 180.0)))
    if len(csd_series) >= 15:
        csd_hist = csd_series.tail(lb_p)
        csd_pct = float((csd_hist <= csd_val).mean())
        if not math.isfinite(csd_pct):
            csd_pct = 0.50
    else:
        csd_pct = 0.50

    r1 = clean.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    ew_ret = r1.mean(axis=1).dropna()
    rv_series = ew_ret.rolling(w, min_periods=max(5, w // 2)).std(ddof=1) * math.sqrt(365.0)
    rv_series = rv_series.dropna()
    rv_val = float(rv_series.iloc[-1]) if len(rv_series) else 0.50
    if not math.isfinite(rv_val):
        rv_val = 0.50
    if len(rv_series) >= 15:
        rv_hist = rv_series.tail(lb_p)
        vol_pct = float((rv_hist <= rv_val).mean())
        if not math.isfinite(vol_pct):
            vol_pct = 0.50
    else:
        vol_pct = 0.50

    if vol_pct >= 0.85:
        regime = "HIGH_VOL_STRESS"
        vol_scalar = 0.75
    elif er_val >= 0.42:
        regime = "STRONG_TREND"
        vol_scalar = 1.05
    elif er_val <= 0.25:
        regime = "CHOP_RANGE"
        vol_scalar = 0.90
    else:
        regime = "TRANSITION"
        vol_scalar = 1.00

    trend_aff = max(0.0, min(1.0, (er_val - 0.15) / 0.40))
    return {
        "regime": regime,
        "efficiency_ratio": round(float(er_val), 4),
        "csd_5d": round(float(csd_val), 5),
        "csd_pct": round(float(csd_pct), 4),
        "realized_vol_ann": round(float(rv_val), 4),
        "vol_pct": round(float(vol_pct), 4),
        "trend_affinity": round(float(trend_aff), 4),
        "vol_target_scalar": round(float(vol_scalar), 4),
    }


def allocate_regime_sleeve_budgets(
    regime_metrics: Mapping[str, Any],
    sleeve_returns_df: pd.DataFrame | None = None,
    *,
    prior_blend: float = 0.60,
    enable_sleeve_b: bool = True,
    enable_sleeve_c: bool = True,
) -> dict[str, Any]:
    rm = regime_metrics if isinstance(regime_metrics, Mapping) else {}
    reg = str(rm.get("regime") or "TRANSITION").strip().upper()
    if reg not in REGIME_PRIOR_BUDGETS:
        reg = "TRANSITION"
    prior = dict(REGIME_PRIOR_BUDGETS[reg])
    if not enable_sleeve_b:
        prior["sleeve_b_squeeze"] = 0.0
    if not enable_sleeve_c:
        prior["sleeve_c_neutral"] = 0.0
    p_sum = sum(prior.values())
    prior = {k: v / max(p_sum, 1e-12) for k, v in prior.items()}

    rp_weights = dict(prior)
    shrink_used = 0.0
    if isinstance(sleeve_returns_df, pd.DataFrame) and len(sleeve_returns_df) >= 30:
        dedup_sleeves = sleeve_returns_df.loc[:, ~sleeve_returns_df.columns.duplicated()]
        cols = [
            c
            for c in prior.keys()
            if c in dedup_sleeves.columns
            and (enable_sleeve_b or c != "sleeve_b_squeeze")
            and (enable_sleeve_c or c != "sleeve_c_neutral")
        ]
        if len(cols) >= 2:
            sub = (
                dedup_sleeves[cols]
                .apply(pd.to_numeric, errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
            )
            if len(sub) >= 20:
                sigma, shrink_used = compute_ledoit_wolf_shrinkage_cov(sub, bars_per_year=365.0, ewma_halflife=60)
                diag_v = np.maximum(np.nan_to_num(np.diag(sigma), nan=0.16, posinf=0.16, neginf=1e-6), 1e-6)
                std_v = np.sqrt(diag_v)
                corr_m = np.clip(np.nan_to_num(sigma / np.outer(std_v, std_v), nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
                raw_rp = np.zeros(len(cols), dtype=float)
                for i in range(len(cols)):
                    pos_c = sum(max(0.0, float(corr_m[i, j])) for j in range(len(cols)) if j != i)
                    raw_rp[i] = 1.0 / math.sqrt(float(diag_v[i]) * (1.0 + pos_c))
                raw_rp /= max(float(np.sum(raw_rp)), 1e-12)
                rp_weights = {k: 0.0 for k in prior.keys()}
                for c, wv in zip(cols, raw_rp):
                    rp_weights[c] = float(wv)

    alpha = max(0.0, min(1.0, _finite_float(prior_blend, 0.60)))
    blended = {
        k: alpha * prior[k] + (1.0 - alpha) * rp_weights.get(k, prior[k])
        for k in prior.keys()
    }
    if not enable_sleeve_b:
        blended["sleeve_b_squeeze"] = 0.0
    if not enable_sleeve_c:
        blended["sleeve_c_neutral"] = 0.0
    b_sum = sum(blended.values())
    final_b = {k: round(float(v / max(b_sum, 1e-12)), 4) for k, v in blended.items()}
    vol_scalar_out = max(0.0, _finite_float(rm.get("vol_target_scalar", 1.0), 1.0))
    return {
        "regime": reg,
        "vol_target_scalar": round(vol_scalar_out, 4),
        "shrinkage_alpha": shrink_used,
        "prior_budgets": {k: round(float(v), 4) for k, v in prior.items()},
        "risk_parity_budgets": {k: round(float(v), 4) for k, v in rp_weights.items()},
        "budgets": final_b,
    }


def net_cross_sleeve_target_weights(
    sleeve_symbol_weights: Mapping[str, Mapping[str, float]],
    sleeve_budgets: Mapping[str, float],
    *,
    target_portfolio_vol: float = 0.32,
    returns_df: pd.DataFrame | None = None,
    bars_per_year: float = 365.0,
    max_gross_leverage: float = 1.50,
    min_gross_floor: float = 0.0,
) -> dict[str, Any]:
    if not isinstance(sleeve_symbol_weights, Mapping):
        return {
            "net_weights": {},
            "gross_before_netting": 0.0,
            "gross_after_netting": 0.0,
            "netting_savings_pct": 0.0,
            "net_exposure": 0.0,
            "expected_port_vol": 0.0,
        }
    budgets_map = sleeve_budgets if isinstance(sleeve_budgets, Mapping) else {}
    all_syms: list[str] = sorted({
        str(sym)
        for s_map in sleeve_symbol_weights.values()
        if isinstance(s_map, Mapping)
        for sym in s_map.keys()
    })
    if not all_syms:
        return {
            "net_weights": {},
            "gross_before_netting": 0.0,
            "gross_after_netting": 0.0,
            "netting_savings_pct": 0.0,
            "net_exposure": 0.0,
            "expected_port_vol": 0.0,
        }

    gross_before = 0.0
    net_map: dict[str, float] = {s: 0.0 for s in all_syms}
    for s_name, s_map in sleeve_symbol_weights.items():
        if not isinstance(s_map, Mapping):
            continue
        b = max(0.0, _finite_float(budgets_map.get(s_name, 0.0), 0.0))
        if b <= 1e-12:
            continue
        for sym, w_raw in s_map.items():
            if w_raw is None or isinstance(w_raw, bool):
                continue
            try:
                wf = float(w_raw)
            except (TypeError, ValueError, OverflowError):
                continue
            if not math.isfinite(wf):
                continue
            contrib = b * wf
            if not math.isfinite(contrib):
                continue
            sym_key = str(sym)
            next_net = net_map[sym_key] + contrib
            next_gross = gross_before + abs(contrib)
            if not (math.isfinite(next_net) and math.isfinite(next_gross)):
                continue
            gross_before = next_gross
            net_map[sym_key] = next_net

    target_vol_f = max(0.0, _finite_float(target_portfolio_vol, 0.32))
    bars_f = max(1.0, _finite_float(bars_per_year, 365.0))
    max_gross_f = max(0.0, _finite_float(max_gross_leverage, 1.50))
    min_floor_f = max(0.0, _finite_float(min_gross_floor, 0.0))

    w_vec = np.array([net_map[s] for s in all_syms], dtype=float)
    exp_vol = 0.0
    scale = 1.0
    if isinstance(returns_df, pd.DataFrame) and not returns_df.empty:
        dedup_ret = returns_df.loc[:, ~returns_df.columns.duplicated()]
        common_cols = [s for s in all_syms if s in dedup_ret.columns]
        if len(common_cols) >= 1 and len(dedup_ret) >= 15:
            sigma, _ = compute_ledoit_wolf_shrinkage_cov(dedup_ret[common_cols], bars_per_year=bars_f)
            w_sub = np.array([net_map[s] for s in common_cols], dtype=float)
            p_var = float(w_sub @ sigma @ w_sub)
            exp_vol = math.sqrt(max(p_var, 0.0)) if math.isfinite(p_var) else 0.0
            if exp_vol > 1e-6 and target_vol_f > 0.0:
                cand_scale = target_vol_f / exp_vol
                if math.isfinite(cand_scale):
                    scale = cand_scale

    scaled_vec = w_vec * scale
    eff_port_vol = exp_vol * scale
    if not (np.all(np.isfinite(scaled_vec)) and math.isfinite(eff_port_vol)):
        scaled_vec = np.zeros_like(w_vec)
        eff_port_vol = 0.0
    gross_scaled = float(np.sum(np.abs(scaled_vec)))
    if max_gross_f <= 0.0 or not math.isfinite(gross_scaled):
        scaled_vec = np.zeros_like(scaled_vec)
        eff_port_vol = 0.0
        gross_scaled = 0.0
    elif gross_scaled > max_gross_f and gross_scaled > 1e-12:
        cap_mult = max_gross_f / gross_scaled
        scaled_vec *= cap_mult
        eff_port_vol *= cap_mult
        gross_scaled = float(np.sum(np.abs(scaled_vec)))
    elif min_floor_f > 0.0 and 1e-6 < gross_scaled < min_floor_f:
        boost = min(max_gross_f, min_floor_f) / gross_scaled
        scaled_vec *= boost
        eff_port_vol *= boost
        gross_scaled = float(np.sum(np.abs(scaled_vec)))

    gross_after_raw = float(np.sum(np.abs(w_vec)))
    if not math.isfinite(gross_after_raw):
        gross_after_raw = 0.0
    savings_pct = (
        ((gross_before - gross_after_raw) / gross_before * 100.0)
        if math.isfinite(gross_before) and gross_before > 1e-12
        else 0.0
    )
    final_weights = {
        s: round(float(wv), 6)
        for s, wv in zip(all_syms, scaled_vec)
        if math.isfinite(float(wv)) and abs(wv) > 1e-6
    }
    return {
        "net_weights": final_weights,
        "gross_before_netting": round(float(gross_before), 6),
        "gross_after_netting": round(float(gross_scaled), 6),
        "raw_gross_after_netting": round(float(gross_after_raw), 6),
        "netting_savings_pct": round(float(max(0.0, savings_pct)), 2),
        "net_exposure": round(float(sum(final_weights.values())), 6),
        "expected_port_vol": round(float(eff_port_vol), 4),
    }
