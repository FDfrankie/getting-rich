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
        c_col = "Close" if "Close" in df.columns else ("close" if "close" in df.columns else df.columns[4])
        idx = pd.to_datetime(df[ts_col], unit="ms", utc=True, errors="coerce")
        vals = pd.to_numeric(df[c_col], errors="coerce")
        s = pd.Series(vals.to_numpy(dtype=float), index=idx).dropna()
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


def simulate_shadow_nav(
    weights_df: pd.DataFrame,
    close_df: pd.DataFrame,
    *,
    fee_bps_per_side: float,
) -> dict[str, Any]:
    common_cols = [c for c in weights_df.columns if c in close_df.columns]
    w = weights_df[common_cols].fillna(0.0).to_numpy(dtype=float)
    ret = close_df[common_cols].pct_change().fillna(0.0).to_numpy(dtype=float)
    w_prev = np.vstack([np.zeros((1, len(common_cols))), w[:-1]])
    gross_r = np.sum(w_prev * ret, axis=1)
    turn = np.sum(np.abs(w - w_prev), axis=1)
    cost = turn * (float(fee_bps_per_side) / 10000.0)
    net_r = gross_r - cost
    nav = np.cumprod(1.0 + net_r)
    peak = np.maximum.accumulate(nav)
    dd = (nav / np.maximum(peak, 1e-12)) - 1.0
    mu = float(np.mean(net_r))
    sd = float(np.std(net_r, ddof=1)) if len(net_r) > 1 else 0.0
    sharpe = (mu / sd) * math.sqrt(365.0) if sd > 1e-12 else 0.0
    return {
        "days": int(len(net_r)),
        "final_nav": round(float(nav[-1]) if len(nav) else 1.0, 6),
        "net_return_pct": round(float((nav[-1] - 1.0) * 100.0) if len(nav) else 0.0, 3),
        "sharpe": round(float(sharpe), 4),
        "max_dd_pct": round(float(abs(dd.min()) * 100.0) if len(dd) else 0.0, 3),
        "avg_daily_turnover": round(float(np.mean(turn)) if len(turn) else 0.0, 4),
        "fee_drag_sum_pct": round(float(np.sum(cost) * 100.0), 3),
        "daily_returns": pd.Series(net_r, index=weights_df.index),
        "nav_series": pd.Series(nav, index=weights_df.index),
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
    df = pd.concat([s1.rename("a"), s2.rename("b")], axis=1).dropna()
    if tail_days is not None:
        df = df.iloc[-tail_days:]
    if len(df) < 10 or float(df["a"].std()) <= 1e-12 or float(df["b"].std()) <= 1e-12:
        return None
    val = float(df["a"].corr(df["b"]))
    return round(val, 4) if math.isfinite(val) else None


def update_leg3_shadow_log(
    root: Path | str | None = None,
    *,
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    base = Path(root) if root is not None else Path(__file__).resolve().parent.parent
    mc = base / "data_persistence" / "market_cache"
    target_out = Path(out_path) if out_path is not None else (base / "data_persistence" / "crypto_leg3_shadow_log.json")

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
    refs = _load_active_reference_daily_returns(mc)

    strategies: dict[str, Any] = {}
    for sid, wdf, params in (
        ("B_cs_momentum_reversal_1d_c0", w_b, B_1D_C0_PARAMS),
        ("C_btc_resid_momentum_1d_c1", w_c, C_1D_C1_PARAMS),
    ):
        sim_m4 = simulate_shadow_nav(wdf, close_df, fee_bps_per_side=2.0)
        sim_t10 = simulate_shadow_nav(wdf, close_df, fee_bps_per_side=5.0)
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

    payload = {
        "ok": True,
        "schema_version": 1,
        "shadow_only": SHADOW_ONLY,
        "live_order_entry_approved": LIVE_ORDER_ENTRY_APPROVED,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "latest_1d_bar_utc": close_df.index[-1].isoformat(),
        "symbols_loaded": list(close_df.columns),
        "days_loaded": int(len(close_df)),
        "strategies": strategies,
    }
    _atomic_write_json(target_out, payload)
    return payload
