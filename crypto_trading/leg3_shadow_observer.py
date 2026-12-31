from __future__ import annotations

import json
import logging
import math
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_logger = logging.getLogger(__name__)

SHADOW_ONLY: bool = True
LIVE_ORDER_ENTRY_APPROVED: bool = False

SYMBOLS_12: tuple[str, ...] = (
    "ETHUSDT", "XRPUSDT", "LINKUSDT", "SUIUSDT",
    "BTCUSDT", "BNBUSDT", "SOLUSDT", "AVAXUSDT",
    "DOGEUSDT", "NEARUSDT", "LTCUSDT", "UNIUSDT",
)
ALTS_NO_BTC: tuple[str, ...] = tuple(s for s in SYMBOLS_12 if s != "BTCUSDT")

B_1D_C0_PARAMS: dict[str, Any] = {
    "config_id": "B_cs_momentum_reversal_1d_c0",
    "lookback": 10,
    "vol_win": 20,
    "k": 3,
    "direction": 1,
    "rebal": 3,
    "deadband": 0.04,
    "use_sharpe": False,
    "skip": 0,
}

C_1D_C1_PARAMS: dict[str, Any] = {
    "config_id": "C_btc_resid_momentum_1d_c1",
    "beta_win": 60,
    "mom_win": 20,
    "vol_win": 30,
    "k": 3,
    "direction": 1,
    "beta_hedge": True,
    "rebal": 3,
    "deadband": 0.04,
}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _load_daily_close_panel(market_cache_dir: Path, symbols: tuple[str, ...] = SYMBOLS_12) -> pd.DataFrame:
    series_map: dict[str, pd.Series] = {}
    for sym in symbols:
        cand = market_cache_dir / f"{sym}_1d_1500.csv"
        if not cand.is_file():
            matches = sorted(market_cache_dir.glob(f"{sym}_1d_*.csv"))
            cand = matches[-1] if matches else cand
        if not cand.is_file():
            continue
        df = pd.read_csv(cand)
        if df.empty:
            continue
        ts_col = "OpenTime" if "OpenTime" in df.columns else ("open_time" if "open_time" in df.columns else df.columns[0])
        c_col = "Close" if "Close" in df.columns else ("close" if "close" in df.columns else (df.columns[4] if len(df.columns) > 4 else df.columns[-1]))
        raw_ts = df[ts_col]
        num_ts = pd.to_numeric(raw_ts, errors="coerce")
        if num_ts.notna().any():
            ts_unit = "s" if float(num_ts.dropna().abs().median()) < 1e11 else "ms"
            idx = pd.to_datetime(num_ts, unit=ts_unit, utc=True, errors="coerce")
        else:
            idx = pd.to_datetime(raw_ts, utc=True, errors="coerce")
        vals = pd.to_numeric(df[c_col], errors="coerce")
        s = pd.Series(vals.to_numpy(dtype=float), index=idx)
        s = s[s.index.notna()].dropna()
        if s.empty:
            continue
        s = s[~s.index.duplicated(keep="last")].sort_index()
        series_map[sym] = s
    if not series_map:
        return pd.DataFrame()
    return pd.DataFrame(series_map).sort_index()


def _causal_inv_vol(ret: pd.DataFrame, vol_win: int) -> np.ndarray:
    vol = ret.rolling(vol_win, min_periods=max(5, vol_win // 2)).std().replace(0.0, np.nan)
    iv = (1.0 / vol).replace([np.inf, -np.inf], np.nan)
    return iv.to_numpy(dtype=float)


def _norm_cs_long_short(scores: np.ndarray, inv_vol: np.ndarray, k: int, direction: int = 1) -> np.ndarray:
    t_len, n_sym = scores.shape
    out = np.zeros((t_len, n_sym), dtype=float)
    for t in range(t_len):
        sc = scores[t]
        iv = inv_vol[t]
        valid = np.isfinite(sc) & np.isfinite(iv) & (iv > 0.0)
        v_idx = np.where(valid)[0]
        if len(v_idx) < 2 * k:
            continue
        ordered = v_idx[np.argsort(sc[v_idx])]
        lo_idx = ordered[:k]
        hi_idx = ordered[-k:]
        long_idx = hi_idx if direction >= 0 else lo_idx
        short_idx = lo_idx if direction >= 0 else hi_idx
        w_l = iv[long_idx]
        w_s = iv[short_idx]
        if float(w_l.sum()) <= 0.0 or float(w_s.sum()) <= 0.0:
            continue
        out[t, long_idx] = 0.5 * (w_l / float(w_l.sum()))
        out[t, short_idx] = -0.5 * (w_s / float(w_s.sum()))
    return out


def _apply_deadband_rebal(raw_w: np.ndarray, rebal_every: int, deadband: float) -> np.ndarray:
    t_len, n_sym = raw_w.shape
    out = np.zeros((t_len, n_sym), dtype=float)
    cur = np.zeros(n_sym, dtype=float)
    for t in range(t_len):
        if t % max(1, rebal_every) == 0:
            target = raw_w[t]
            if float(np.abs(target - cur).sum()) >= deadband or float(np.abs(cur).sum()) == 0.0:
                cur = target.copy()
        out[t] = cur
    return out


def compute_b_1d_c0_weights(close_df: pd.DataFrame, params: dict[str, Any] | None = None) -> pd.DataFrame:
    p = dict(B_1D_C0_PARAMS)
    if params:
        p.update(params)
    cols = [s for s in SYMBOLS_12 if s in close_df.columns]
    if len(cols) < 2 * int(p["k"]):
        return pd.DataFrame(0.0, index=close_df.index, columns=cols)
    sub = close_df[cols].astype(float)
    ret = sub.pct_change()
    lb = int(p["lookback"])
    skip = int(p.get("skip", 0))
    score = (sub.shift(skip).pct_change(lb) if skip > 0 else sub.pct_change(lb))
    iv = _causal_inv_vol(ret, int(p["vol_win"]))
    raw_w = _norm_cs_long_short(score.to_numpy(dtype=float), iv, int(p["k"]), direction=int(p["direction"]))
    exec_w = _apply_deadband_rebal(raw_w, int(p["rebal"]), float(p["deadband"]))
    return pd.DataFrame(exec_w, index=sub.index, columns=cols)


def compute_c_1d_c1_weights(close_df: pd.DataFrame, params: dict[str, Any] | None = None) -> pd.DataFrame:
    p = dict(C_1D_C1_PARAMS)
    if params:
        p.update(params)
    cols = [s for s in SYMBOLS_12 if s in close_df.columns]
    if "BTCUSDT" not in cols or len(cols) < 2 * int(p["k"]) + 1:
        return pd.DataFrame(0.0, index=close_df.index, columns=cols)
    sub = close_df[cols].astype(float)
    ret = sub.pct_change()
    alts = [s for s in cols if s != "BTCUSDT"]
    r_btc = ret["BTCUSDT"]
    beta_win = int(p["beta_win"])
    mom_win = int(p["mom_win"])
    vol_win = int(p["vol_win"])
    var_btc = r_btc.rolling(beta_win, min_periods=max(10, beta_win // 2)).var().replace(0.0, np.nan)
    resid_df = pd.DataFrame(index=sub.index, columns=alts, dtype=float)
    beta_df = pd.DataFrame(index=sub.index, columns=alts, dtype=float)
    for sym in alts:
        cov = ret[sym].rolling(beta_win, min_periods=max(10, beta_win // 2)).cov(r_btc)
        b_lag = (cov / var_btc).shift(1).clip(-1.0, 4.0)
        beta_df[sym] = b_lag
        resid_df[sym] = ret[sym] - b_lag.fillna(1.0) * r_btc
    r_mu = resid_df.rolling(mom_win, min_periods=max(4, mom_win // 2)).mean()
    r_sd = resid_df.rolling(mom_win, min_periods=max(4, mom_win // 2)).std().replace(0.0, np.nan)
    score = (r_mu / r_sd).replace([np.inf, -np.inf], np.nan)
    iv = _causal_inv_vol(resid_df.fillna(0.0), vol_win)
    raw_alts = _norm_cs_long_short(score.to_numpy(dtype=float), iv, int(p["k"]), direction=int(p["direction"]))
    exec_alts = _apply_deadband_rebal(raw_alts, int(p["rebal"]), float(p["deadband"]))
    w_full = np.zeros((len(sub.index), len(cols)), dtype=float)
    btc_idx = cols.index("BTCUSDT")
    for j, sym in enumerate(alts):
        w_full[:, cols.index(sym)] = exec_alts[:, j]
    if bool(p.get("beta_hedge", True)):
        b_mat = beta_df.fillna(1.0).to_numpy(dtype=float)
        hedge = -np.sum(exec_alts * b_mat, axis=1)
        w_full[:, btc_idx] = np.clip(hedge, -0.75, 0.75)
    return pd.DataFrame(w_full, index=sub.index, columns=cols)


def compute_blend_bc_weights(
    close_df: pd.DataFrame,
    *,
    b_weight: float = 0.50,
    c_weight: float = 0.50,
    b_params: dict[str, Any] | None = None,
    c_params: dict[str, Any] | None = None,
) -> pd.DataFrame:
    wb = compute_b_1d_c0_weights(close_df, params=b_params)
    wc = compute_c_1d_c1_weights(close_df, params=c_params)
    common = [c for c in wb.columns if c in wc.columns]
    if not common:
        return pd.DataFrame(0.0, index=close_df.index, columns=[])
    bw_raw = max(0.0, float(b_weight)) if math.isfinite(float(b_weight)) else 0.5
    cw_raw = max(0.0, float(c_weight)) if math.isfinite(float(c_weight)) else 0.5
    tot = bw_raw + cw_raw
    if tot <= 1e-12:
        bw, cw = 0.5, 0.5
    else:
        bw, cw = bw_raw / tot, cw_raw / tot
    blend = wb[common].fillna(0.0) * bw + wc[common].fillna(0.0) * cw
    row_net = blend.sum(axis=1)
    active_cnt = (blend.abs() > 1e-9).sum(axis=1).replace(0, np.nan)
    adj = (row_net / active_cnt).fillna(0.0)
    mask = blend.abs() > 1e-9
    blend = blend.where(~mask, blend.sub(adj, axis=0))
    gross = blend.abs().sum(axis=1)
    over = gross > 1.0
    if bool(over.any()):
        blend.loc[over] = blend.loc[over].div(gross.loc[over], axis=0)
    return blend


def load_daily_funding_panel(
    market_cache_dir: Path,
    symbols: tuple[str, ...] = SYMBOLS_12,
) -> pd.DataFrame:
    series_map: dict[str, pd.Series] = {}
    for sym in symbols:
        cand = market_cache_dir / f"{sym}_funding_full.csv"
        if not cand.is_file():
            cand = market_cache_dir / f"{sym}_funding_hist.csv"
        if not cand.is_file():
            cand = market_cache_dir / f"{sym}_funding_500.csv"
        if not cand.is_file():
            continue
        try:
            df = pd.read_csv(cand)
            if df.empty:
                continue
            ts_col = next((c for c in ("FundingTime", "fundingTime", "OpenTime", "timestamp", "time") if c in df.columns), df.columns[0])
            fr_col = next((c for c in ("FundingRate", "fundingRate", "funding_rate", "rate") if c in df.columns), df.columns[-1])
            raw_ts = df[ts_col]
            num_ts = pd.to_numeric(raw_ts, errors="coerce")
            if num_ts.notna().any():
                ts_unit = "s" if float(num_ts.dropna().abs().median()) < 1e11 else "ms"
                idx = pd.to_datetime(num_ts, unit=ts_unit, utc=True, errors="coerce")
            else:
                idx = pd.to_datetime(raw_ts, utc=True, errors="coerce")
            vals = pd.to_numeric(df[fr_col], errors="coerce").fillna(0.0)
            s = pd.Series(vals.to_numpy(dtype=float), index=idx)
            s = s[s.index.notna()].dropna()
            if s.empty:
                continue
            s = s[~s.index.duplicated(keep="last")].sort_index()
            daily_s = s.resample("1D").sum()
            daily_s.index = daily_s.index.normalize()
            series_map[sym] = daily_s
        except Exception as _exc:
            _logger.debug("funding cache read skipped for %s: %s", sym, _exc)
    if not series_map:
        return pd.DataFrame()
    return pd.DataFrame(series_map).sort_index().fillna(0.0)


def compute_deflated_sharpe_ratio(
    daily_returns: pd.Series | np.ndarray,
    *,
    n_trials: int = 12,
    periods_per_year: float = 365.0,
) -> float:
    from statistics import NormalDist

    arr = np.asarray(pd.to_numeric(pd.Series(daily_returns), errors="coerce").to_numpy(dtype=float), dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(len(arr))
    if n < 30:
        return 0.0
    sd = float(np.std(arr, ddof=1))
    if not math.isfinite(sd) or sd <= 1e-12:
        return 0.0
    sr_daily = float(np.mean(arr)) / sd
    z = (arr - float(np.mean(arr))) / sd
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))
    if not (math.isfinite(sr_daily) and math.isfinite(skew) and math.isfinite(kurt)):
        return 0.0
    nd = NormalDist()
    try:
        nt_raw = int(n_trials) if not isinstance(n_trials, bool) else 12
    except (TypeError, ValueError):
        nt_raw = 12
    nt = max(2, nt_raw)
    gamma_e = 0.5772156649
    e_max_z = (1.0 - gamma_e) * nd.inv_cdf(1.0 - 1.0 / nt) + gamma_e * nd.inv_cdf(1.0 - 1.0 / (nt * math.e))
    sr_std = math.sqrt(max(1e-9, (1.0 - skew * sr_daily + ((kurt - 1.0) / 4.0) * (sr_daily ** 2)) / max(1.0, n - 1.0)))
    sr0 = max(0.0, e_max_z / math.sqrt(max(1.0, n - 1.0)))
    z_stat = (sr_daily - sr0) / sr_std
    if not math.isfinite(z_stat):
        return 0.0
    z_stat = max(-10.0, min(10.0, z_stat))
    return round(float(nd.cdf(z_stat)), 4)


def simulate_shadow_nav(
    weights_df: pd.DataFrame,
    close_df: pd.DataFrame,
    *,
    fee_bps_per_side: float,
    slippage_bps_per_side: float = 0.0,
    funding_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    common_cols = [c for c in weights_df.columns if c in close_df.columns]
    if not common_cols or weights_df.empty or close_df.empty:
        empty_s = pd.Series(dtype=float)
        return {
            "days": 0,
            "final_nav": 1.0,
            "net_return_pct": 0.0,
            "cagr_pct": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_dd_pct": 0.0,
            "avg_daily_turnover": 0.0,
            "fee_drag_sum_pct": 0.0,
            "funding_carry_sum_pct": 0.0,
            "dsr": 0.0,
            "daily_returns": empty_s,
            "nav_series": empty_s,
        }
    w_aligned = weights_df[common_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    ret_df = close_df[common_cols].pct_change().replace([np.inf, -np.inf], np.nan).reindex(w_aligned.index).fillna(0.0)
    w = w_aligned.to_numpy(dtype=float)
    ret = ret_df.to_numpy(dtype=float)
    w_prev = np.vstack([np.zeros((1, len(common_cols))), w[:-1]])
    gross_r = np.sum(w_prev * ret, axis=1)
    turn = np.sum(np.abs(w - w_prev), axis=1)
    fb = float(fee_bps_per_side) if math.isfinite(float(fee_bps_per_side)) else 0.0
    sb = float(slippage_bps_per_side) if math.isfinite(float(slippage_bps_per_side)) else 0.0
    eff_bps = max(0.0, fb) + max(0.0, sb)
    cost = turn * (eff_bps / 10000.0)
    fund_carry = np.zeros(len(w_aligned), dtype=float)
    if funding_df is not None and not funding_df.empty:
        f_aligned = funding_df.copy()
        f_aligned.index = pd.to_datetime(f_aligned.index, utc=True).normalize()
        w_idx_norm = pd.to_datetime(w_aligned.index, utc=True).normalize()
        f_mat = f_aligned.reindex(index=w_idx_norm, columns=common_cols).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
        fund_carry = -np.sum(w_prev * f_mat, axis=1)
    net_r = gross_r - cost + fund_carry
    nav = np.cumprod(np.maximum(0.01, 1.0 + net_r))
    peak = np.maximum.accumulate(nav)
    dd = (nav / np.maximum(peak, 1e-12)) - 1.0
    mu = float(np.mean(net_r))
    sd = float(np.std(net_r, ddof=1)) if len(net_r) > 1 else 0.0
    sharpe = (mu / sd) * math.sqrt(365.0) if sd > 1e-12 else 0.0
    neg_r = net_r[net_r < 0.0]
    neg_sd = float(np.std(neg_r, ddof=1)) if len(neg_r) > 5 else 0.0
    sortino = (mu / neg_sd) * math.sqrt(365.0) if neg_sd > 1e-12 else 0.0
    years = max(0.05, len(net_r) / 365.0)
    cagr_pct = (float(nav[-1]) ** (1.0 / years) - 1.0) * 100.0 if len(nav) else 0.0
    return {
        "days": int(len(net_r)),
        "final_nav": round(float(nav[-1]) if len(nav) else 1.0, 6),
        "net_return_pct": round(float((nav[-1] - 1.0) * 100.0) if len(nav) else 0.0, 3),
        "cagr_pct": round(float(cagr_pct), 3),
        "sharpe": round(float(sharpe), 4),
        "sortino": round(float(sortino), 4),
        "max_dd_pct": round(float(abs(dd.min()) * 100.0) if len(dd) else 0.0, 3),
        "avg_daily_turnover": round(float(np.mean(turn)) if len(turn) else 0.0, 4),
        "fee_drag_sum_pct": round(float(np.sum(cost) * 100.0), 3),
        "funding_carry_sum_pct": round(float(np.sum(fund_carry) * 100.0), 3),
        "dsr": compute_deflated_sharpe_ratio(net_r, n_trials=12),
        "daily_returns": pd.Series(net_r, index=weights_df.index),
        "nav_series": pd.Series(nav, index=weights_df.index),
    }


def evaluate_leg3_promotion_gate(
    close_df: pd.DataFrame,
    funding_df: pd.DataFrame | None = None,
    ref_trend_daily: pd.Series | None = None,
) -> dict[str, Any]:
    import itertools

    w_blend = compute_blend_bc_weights(close_df)
    s1 = simulate_shadow_nav(w_blend, close_df, fee_bps_per_side=2.0, slippage_bps_per_side=0.5, funding_df=funding_df)
    s2 = simulate_shadow_nav(w_blend, close_df, fee_bps_per_side=4.0, slippage_bps_per_side=1.0, funding_df=funding_df)
    s3 = simulate_shadow_nav(w_blend, close_df, fee_bps_per_side=6.0, slippage_bps_per_side=1.5, funding_df=funding_df)

    grid_rets: list[np.ndarray] = []
    for lb in (7, 10, 14, 20):
        wb_g = compute_b_1d_c0_weights(close_df, params={"lookback": lb})
        for mw in (14, 20, 30):
            wc_g = compute_c_1d_c1_weights(close_df, params={"mom_win": mw})
            common_g = [c for c in wb_g.columns if c in wc_g.columns]
            wg = 0.5 * wb_g[common_g] + 0.5 * wc_g[common_g]
            rg = simulate_shadow_nav(wg, close_df, fee_bps_per_side=4.0, slippage_bps_per_side=1.0, funding_df=funding_df)
            grid_rets.append(rg["daily_returns"].to_numpy(dtype=float))
    cscv_pbo = 1.0
    if len(grid_rets) >= 4:
        mat = np.column_stack(grid_rets)
        s = 8
        t_len = (mat.shape[0] // s) * s
        if t_len >= 64:
            blocks = np.array_split(mat[-t_len:, :], s, axis=0)
            overfit = 0
            combos = list(itertools.combinations(range(s), s // 2))
            for is_idx in combos:
                oos_idx = tuple(i for i in range(s) if i not in is_idx)
                is_a = np.vstack([blocks[i] for i in is_idx])
                oos_a = np.vstack([blocks[i] for i in oos_idx])
                is_mu, is_sd = np.nanmean(is_a, axis=0), np.nanstd(is_a, axis=0, ddof=1)
                oos_mu, oos_sd = np.nanmean(oos_a, axis=0), np.nanstd(oos_a, axis=0, ddof=1)
                is_sr = np.where(is_sd > 1e-12, is_mu / is_sd, 0.0)
                oos_sr = np.where(oos_sd > 1e-12, oos_mu / oos_sd, 0.0)
                best_j = int(np.argmax(is_sr))
                rank = float(np.sum(oos_sr <= oos_sr[best_j])) / float(len(oos_sr))
                if rank <= 0.5:
                    overfit += 1
            cscv_pbo = round(overfit / max(1, len(combos)), 4)

    corr_vs_trend = _corr_pair(s2["daily_returns"], ref_trend_daily, None) if ref_trend_daily is not None else 0.0
    abs_corr = abs(float(corr_vs_trend)) if corr_vs_trend is not None else 0.0
    dr_s2 = s2["daily_returns"].to_numpy(dtype=float)
    folds = np.array_split(dr_s2, 4)
    folds_pos = sum(1 for f in folds if len(f) > 20 and float(np.sum(f)) > 0.0)

    def _window_sharpe(arr: np.ndarray, days: int) -> float | None:
        if len(arr) < days:
            return None
        sub = arr[-days:]
        sd_w = float(np.std(sub, ddof=1)) if len(sub) > 1 else 0.0
        if not math.isfinite(sd_w) or sd_w <= 1e-12:
            return 0.0
        return round(float(np.mean(sub) / sd_w) * math.sqrt(365.0), 4)

    r365_sh = _window_sharpe(dr_s2, 365)
    r180_sh = _window_sharpe(dr_s2, 180)
    r60_sh = _window_sharpe(dr_s2, 60)
    decay_gated = False
    if len(dr_s2) >= 200:
        if (r365_sh is not None and r365_sh < 0.30) or (r180_sh is not None and r180_sh < 0.0):
            decay_gated = True
    base_passed = bool(
        s2["sharpe"] > 0.60
        and cscv_pbo < 0.25
        and abs_corr < 0.25
        and s2["dsr"] > 0.50
    )
    passed = bool(base_passed and not decay_gated)
    block_reason = "OOS_DECAY_GATED" if decay_gated else ("" if passed else "BASE_GATE_FAILED")
    return {
        "passed": passed,
        "decay_gated": decay_gated,
        "block_reason": block_reason,
        "recommended_mode": "BINANCE_TESTNET_PAPER_ONLY" if passed else "SHADOW_ONLY",
        "live_order_entry_approved": False,
        "sharpe_2x": s2["sharpe"],
        "rolling_365d_sharpe": r365_sh,
        "rolling_180d_sharpe": r180_sh,
        "rolling_60d_sharpe": r60_sh,
        "dsr_2x": s2["dsr"],
        "cscv_pbo": cscv_pbo,
        "corr_vs_trend": corr_vs_trend,
        "folds_positive_2x": f"{folds_pos}/4",
        "fee_1x": {k: v for k, v in s1.items() if k not in ("daily_returns", "nav_series")},
        "fee_2x": {k: v for k, v in s2.items() if k not in ("daily_returns", "nav_series")},
        "fee_3x": {k: v for k, v in s3.items() if k not in ("daily_returns", "nav_series")},
        "thresholds": {
            "sharpe_2x_gt": 0.60,
            "rolling_365d_sharpe_gte": 0.30,
            "rolling_180d_sharpe_gte": 0.0,
            "cscv_pbo_lt": 0.25,
            "abs_corr_lt": 0.25,
            "dsr_gt": 0.50,
        },
    }


def _load_active_reference_daily_returns(market_cache_dir: Path) -> dict[str, pd.Series]:
    refs: dict[str, pd.Series] = {}
    try:
        from crypto_trading.continuous_rebalance_engine import ContinuousRebalanceConfig, backtest_continuous_target_weight
        from crypto_trading.strategies.vol_target_tsmom_strategy import VolTargetTSMOMStrategy

        def _read_4h_ohlc(fp: Path) -> pd.DataFrame:
            df = pd.read_csv(fp)
            ts_col = "OpenTime" if "OpenTime" in df.columns else ("open_time" if "open_time" in df.columns else df.columns[0])
            ts = pd.to_datetime(df[ts_col], unit="ms", utc=True)
            ren = {c: c.capitalize() for c in ("open", "high", "low", "close", "volume") if c in df.columns}
            return df.rename(columns=ren).set_index(ts)[["Open", "High", "Low", "Close", "Volume"]].astype(float).sort_index()

        btc_p = market_cache_dir / "BTCUSDT_4h_7500.csv"
        btc_df = _read_4h_ohlc(btc_p) if btc_p.is_file() else None
        cfg = ContinuousRebalanceConfig(deadband=0.05, emergency_atr_mult=4.5, maker_fee=0.0002, taker_fee=0.0005, slippage=0.0001, periods_per_year=365.0, emergency_exit_cooldown_bars=2)
        sleeve_rets = []
        for sym in ("ETHUSDT", "LINKUSDT", "SUIUSDT"):
            fp = market_cache_dir / f"{sym}_4h_7500.csv"
            if not fp.is_file():
                continue
            ohlc = _read_4h_ohlc(fp)
            bsub = btc_df.loc[btc_df.index.intersection(ohlc.index)] if btc_df is not None else None
            r = backtest_continuous_target_weight(ohlc, VolTargetTSMOMStrategy(target_ann_vol=0.25, vol_estimator="yz", max_leverage_scale=1.0), config=cfg, fee_multiplier=1.0, btc_df=bsub)
            dr_raw = r.get("daily_returns")
            dr = pd.Series(dr_raw) if dr_raw is not None else pd.Series(dtype=float)
            dr.index = pd.to_datetime(dr.index, utc=True)
            sleeve_rets.append(dr)
            if sym == "ETHUSDT":
                refs["ETH_VT_TSMOM"] = dr
        if sleeve_rets:
            refs["TREND_SLEEVE_EW"] = pd.concat(sleeve_rets, axis=1).fillna(0.0).mean(axis=1) * 0.75
        xrp_p = market_cache_dir / "XRPUSDT_4h_7500.csv"
        if xrp_p.is_file():
            xdf = _read_4h_ohlc(xrp_p)
            xdr = xdf["Close"].resample("1D").last().pct_change().dropna()
            xdr.index = pd.to_datetime(xdr.index, utc=True)
            refs["XRP_SPOT_DAILY"] = xdr
    except Exception as _exc:
        _logger.debug("Leg-3 shadow active reference load skipped: %s", _exc)
    return refs


def _corr_pair(s1: pd.Series, s2: pd.Series, tail_days: int | None = None) -> float | None:
    df = pd.concat([s1.rename("a"), s2.rename("b")], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if tail_days is not None:
        df = df.iloc[-tail_days:]
    if len(df) < 10 or float(df["a"].std()) <= 1e-12 or float(df["b"].std()) <= 1e-12:
        return None
    val = float(df["a"].corr(df["b"]))
    return round(val, 4) if math.isfinite(val) else None


def _refresh_closed_market_cache(
    market_cache_dir: Path,
    symbols: tuple[str, ...] = SYMBOLS_12,
    intervals: tuple[tuple[str, str], ...] = (("1d", "1d_1500"), ("4h", "4h_7500")),
) -> dict[str, int]:
    if os.getenv("PYTEST_CURRENT_TEST"):
        return {"skipped": 1, "appended": 0}
    import urllib.request

    appended_total = 0
    errors = 0
    try:
        with urllib.request.urlopen("https://fapi.binance.com/fapi/v1/time", timeout=6) as r:
            server_now_ms = int(json.loads(r.read().decode("utf-8")).get("serverTime") or 0)
    except Exception as exc:
        _logger.debug("Leg3 server time fetch skipped: %s", exc)
        return {"skipped": 1, "appended": 0, "errors": 1}
    if server_now_ms <= 0:
        return {"skipped": 1, "appended": 0, "errors": 1}
    for sym in symbols:
        for iv, suffix in intervals:
            csv_p = market_cache_dir / f"{sym}_{suffix}.csv"
            if not csv_p.is_file():
                continue
            try:
                df_old = pd.read_csv(csv_p)
                if df_old.empty or "OpenTime" not in df_old.columns:
                    continue
                ts_col_name = "OpenTime" if "OpenTime" in df_old.columns else ("open_time" if "open_time" in df_old.columns else df_old.columns[0])
                valid_ots = pd.to_numeric(df_old[ts_col_name], errors="coerce").dropna()
                if valid_ots.empty:
                    continue
                last_ot = int(valid_ots.max())
                if last_ot < 100_000_000_000:
                    last_ot *= 1000
                url = f"https://fapi.binance.com/fapi/v1/klines?symbol={sym}&interval={iv}&startTime={last_ot + 1}&limit=100"
                with urllib.request.urlopen(url, timeout=8) as kr:
                    klines = json.loads(kr.read().decode("utf-8"))
                if not isinstance(klines, list) or not klines:
                    continue
                new_rows = []
                for k in klines:
                    if not isinstance(k, list) or len(k) < 7:
                        continue
                    ct = int(k[6])
                    if ct >= server_now_ms:
                        continue
                    ot = int(k[0])
                    row_obj: dict[str, Any] = {
                        "OpenTime": ot,
                        "Open": float(k[1]),
                        "High": float(k[2]),
                        "Low": float(k[3]),
                        "Close": float(k[4]),
                        "Volume": float(k[5]),
                        "CloseTime": ct,
                        "Timestamp": datetime.fromtimestamp(ot / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S+00:00"),
                    }
                    if len(k) >= 12:
                        row_obj["QuoteVol"] = float(k[7])
                        row_obj["Trades"] = float(k[8])
                        row_obj["TakerBuyBaseVol"] = float(k[9])
                        row_obj["TakerBuyQuoteVol"] = float(k[10])
                        row_obj["Ignore"] = float(k[11])
                    new_rows.append(row_obj)
                if not new_rows:
                    continue
                from crypto_trading.market_data_store import merge_and_save_ohlcv as _mds_merge_save
                appended_total += _mds_merge_save(csv_p, df_old, new_rows)
            except Exception as exc:
                errors += 1
                _logger.debug("Leg3 kline refresh skipped for %s %s: %s", sym, iv, exc)
    return {"skipped": 0, "appended": appended_total, "errors": errors}


def update_leg3_shadow_log(
    root: Path | str | None = None,
    *,
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    base = Path(root) if root is not None else Path(__file__).resolve().parent.parent
    mc = base / "data_persistence" / "market_cache"
    target_out = Path(out_path) if out_path is not None else (base / "data_persistence" / "crypto_leg3_shadow_log.json")

    refresh_stats = _refresh_closed_market_cache(mc, SYMBOLS_12)
    close_df = _load_daily_close_panel(mc)
    if close_df.empty or len(close_df) < 60:
        payload: dict[str, Any] = {
            "ok": False,
            "reason": "INSUFFICIENT_DAILY_CACHE",
            "shadow_only": True,
            "live_order_entry_approved": False,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_write_json(target_out, payload)
        return payload

    w_b = compute_b_1d_c0_weights(close_df)
    w_c = compute_c_1d_c1_weights(close_df)
    w_bc = compute_blend_bc_weights(close_df)
    funding_df = load_daily_funding_panel(mc, SYMBOLS_12)
    refs = _load_active_reference_daily_returns(mc)

    strategies: dict[str, Any] = {}
    for sid, wdf, params in (
        ("B_cs_momentum_reversal_1d_c0", w_b, B_1D_C0_PARAMS),
        ("C_btc_resid_momentum_1d_c1", w_c, C_1D_C1_PARAMS),
        ("BLEND_BC_market_neutral_1d", w_bc, {"b_weight": 0.5, "c_weight": 0.5}),
    ):
        sim_m4 = simulate_shadow_nav(wdf, close_df, fee_bps_per_side=2.0, slippage_bps_per_side=0.5, funding_df=funding_df)
        sim_t10 = simulate_shadow_nav(wdf, close_df, fee_bps_per_side=5.0, slippage_bps_per_side=1.0, funding_df=funding_df)
        corrs: dict[str, Any] = {}
        for rname, rser in refs.items():
            corrs[rname] = {
                "full": _corr_pair(sim_m4["daily_returns"], rser, None),
                "rolling_90d": _corr_pair(sim_m4["daily_returns"], rser, 90),
                "rolling_30d": _corr_pair(sim_m4["daily_returns"], rser, 30),
            }
        latest_row = wdf.iloc[-1]
        latest_w = {k: round(float(v), 4) for k, v in latest_row.items() if abs(float(v)) >= 1e-4}
        recent_idx = wdf.index[-30:]
        recent_30d = [
            {
                "date": ts.strftime("%Y-%m-%d"),
                "nav_m4": round(float(sim_m4["nav_series"].loc[ts]), 6),
                "nav_t10": round(float(sim_t10["nav_series"].loc[ts]), 6),
                "ret_m4_pct": round(float(sim_m4["daily_returns"].loc[ts] * 100.0), 4),
            }
            for ts in recent_idx
        ]
        strategies[sid] = {
            "params": {k: v for k, v in params.items() if k != "config_id"},
            "latest_bar_utc": wdf.index[-1].isoformat(),
            "latest_target_weights": latest_w,
            "gross_exposure": round(float(np.abs(latest_row).sum()), 4),
            "net_exposure": round(float(latest_row.sum()), 4),
            "maker_4bps_rt": {k: v for k, v in sim_m4.items() if k not in ("daily_returns", "nav_series")},
            "taker_10bps_rt": {k: v for k, v in sim_t10.items() if k not in ("daily_returns", "nav_series")},
            "rolling_correlations": corrs,
            "recent_30d_history": recent_30d,
        }

    _ref_trend = refs.get("TREND_SLEEVE_EW")
    if _ref_trend is None:
        _ref_trend = refs.get("ETH_VT_TSMOM")
    promo_gate = evaluate_leg3_promotion_gate(
        close_df,
        funding_df=funding_df,
        ref_trend_daily=_ref_trend,
    )
    now_dt_utc = datetime.now(timezone.utc)
    latest_1d_ts = close_df.index[-1]
    data_stale_days = round(max(0.0, (now_dt_utc - latest_1d_ts.to_pydatetime()).total_seconds() / 86400.0), 2)
    payload = {
        "ok": True,
        "schema_version": 2,
        "shadow_only": not bool(promo_gate.get("passed")),
        "live_order_entry_approved": LIVE_ORDER_ENTRY_APPROVED,
        "updated_at_utc": now_dt_utc.isoformat(),
        "latest_1d_bar_utc": latest_1d_ts.isoformat(),
        "data_stale_days": data_stale_days,
        "stale_warning": bool(data_stale_days > 2.0),
        "cache_refresh": refresh_stats,
        "funding_panel_loaded": bool(not funding_df.empty),
        "symbols_loaded": list(close_df.columns),
        "days_loaded": int(len(close_df)),
        "promotion_gate": promo_gate,
        "strategies": strategies,
    }
    _atomic_write_json(target_out, payload)
    return payload
