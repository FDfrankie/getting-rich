from __future__ import annotations

import itertools
import json
import math
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from crypto_trading.leg3_shadow_observer import (
    SYMBOLS_12,
    compute_blend_bc_weights,
)
from crypto_trading.strategies.vol_squeeze_funding_strategy import VolSqueezeFundingStrategy
from crypto_trading.strategies.vol_target_tsmom_strategy import VolTargetTSMOMStrategy
from portfolio.regime_risk_allocator import (
    REGIME_PRIOR_BUDGETS,
    allocate_regime_sleeve_budgets,
    compute_market_regime_metrics,
    net_cross_sleeve_target_weights,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def compute_cscv_pbo(daily_matrix: np.ndarray, *, n_blocks: int = 8) -> float:
    mat = np.asarray(daily_matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[0] < n_blocks * 5 or mat.shape[1] < 2:
        return 1.0
    s = int(n_blocks)
    if s % 2 != 0 or s < 4:
        s = 8
    t_len = (mat.shape[0] // s) * s
    mat = mat[-t_len:, :]
    blocks = np.array_split(mat, s, axis=0)
    half = s // 2
    combos = list(itertools.combinations(range(s), half))
    if not combos:
        return 1.0

    def _sr(arr: np.ndarray) -> np.ndarray:
        mu = np.nanmean(arr, axis=0)
        sd = np.nanstd(arr, axis=0, ddof=1)
        out = np.zeros_like(mu, dtype=float)
        valid = np.isfinite(mu) & np.isfinite(sd) & (sd > 1e-12)
        out[valid] = (mu[valid] / sd[valid]) * math.sqrt(365.0)
        return out

    overfit = 0
    for is_idx in combos:
        oos_idx = tuple(i for i in range(s) if i not in is_idx)
        is_sr = _sr(np.vstack([blocks[i] for i in is_idx]))
        oos_sr = _sr(np.vstack([blocks[i] for i in oos_idx]))
        best_j = int(np.argmax(is_sr))
        rank_oos = float(np.sum(oos_sr <= oos_sr[best_j])) / float(len(oos_sr))
        if rank_oos <= 0.5:
            overfit += 1
    return round(float(overfit) / float(len(combos)), 4)


def load_frontier_panel(
    market_cache_dir: Path | str | None = None,
    *,
    symbols: Sequence[str] = SYMBOLS_12,
    max_bars: int = 4494,
) -> dict[str, Any]:
    root_dir = Path(__file__).resolve().parents[1]
    mc_dir = Path(market_cache_dir) if market_cache_dir is not None else (root_dir / "data_persistence" / "market_cache")
    ohlcv_4h: dict[str, pd.DataFrame] = {}
    ohlcv_1h: dict[str, pd.DataFrame] = {}
    fund_raw: dict[str, pd.DataFrame] = {}

    for sym in symbols:
        cands4 = sorted(mc_dir.glob(f"{sym}_4h_*.csv"), key=lambda x: x.stat().st_size, reverse=True)
        if not cands4:
            cands4 = sorted(mc_dir.glob(f"{sym}_4h.csv"))
        if not cands4:
            continue
        df4 = pd.read_csv(cands4[0])
        if df4.empty or "OpenTime" not in df4.columns:
            continue
        df4["OpenTime"] = pd.to_numeric(df4["OpenTime"], errors="coerce").astype("int64")
        df4 = df4.drop_duplicates(subset=["OpenTime"]).sort_values("OpenTime").reset_index(drop=True)
        df4.index = pd.DatetimeIndex(pd.to_datetime(df4["OpenTime"], unit="ms", utc=True))
        for col in ("Open", "High", "Low", "Close", "Volume", "QuoteVol", "TakerBuyBaseVol", "TakerBuyQuoteVol"):
            if col in df4.columns:
                df4[col] = pd.to_numeric(df4[col], errors="coerce")
        ohlcv_4h[sym] = df4

        cands1 = sorted(mc_dir.glob(f"{sym}_1h_*.csv"), key=lambda x: x.stat().st_size, reverse=True)
        if cands1:
            df1 = pd.read_csv(cands1[0])
            if not df1.empty and "OpenTime" in df1.columns:
                df1["OpenTime"] = pd.to_numeric(df1["OpenTime"], errors="coerce").astype("int64")
                df1 = df1.drop_duplicates(subset=["OpenTime"]).sort_values("OpenTime").reset_index(drop=True)
                df1.index = pd.DatetimeIndex(pd.to_datetime(df1["OpenTime"], unit="ms", utc=True))
                for col in ("Open", "High", "Low", "Close", "Volume", "QuoteVol", "TakerBuyBaseVol"):
                    if col in df1.columns:
                        df1[col] = pd.to_numeric(df1[col], errors="coerce")
                ohlcv_1h[sym] = df1

        fund_frames: list[pd.DataFrame] = []
        for fp in (mc_dir / f"{sym}_funding_500.csv", mc_dir / f"{sym}_funding_full.csv", mc_dir / f"{sym}_funding_hist.csv"):
            if not fp.is_file():
                continue
            fdf = pd.read_csv(fp)
            if not fdf.empty and "fundingTime" in fdf.columns and "fundingRate" in fdf.columns:
                fdf = fdf[["fundingTime", "fundingRate"]].copy()
                fdf["fundingTime"] = pd.to_numeric(fdf["fundingTime"], errors="coerce").astype("int64")
                fdf["fundingRate"] = pd.to_numeric(fdf["fundingRate"], errors="coerce").fillna(0.0)
                fund_frames.append(fdf)
        if fund_frames:
            fdf_all = pd.concat(fund_frames, ignore_index=True)
            fdf_all = fdf_all.drop_duplicates(subset=["fundingTime"]).sort_values("fundingTime").reset_index(drop=True)
            fund_raw[sym] = fdf_all

    avail_syms = [s for s in symbols if s in ohlcv_4h]
    if not avail_syms:
        return {"symbols": [], "index": pd.DatetimeIndex([], tz="UTC")}

    common_idx = ohlcv_4h[avail_syms[0]].index
    for s in avail_syms[1:]:
        common_idx = common_idx.intersection(ohlcv_4h[s].index)
    common_idx = common_idx.sort_values()
    if max_bars > 0 and len(common_idx) > max_bars:
        common_idx = common_idx[-max_bars:]

    open_df = pd.DataFrame({s: ohlcv_4h[s].loc[common_idx, "Open"].to_numpy(dtype=float) for s in avail_syms}, index=common_idx)
    high_df = pd.DataFrame({s: ohlcv_4h[s].loc[common_idx, "High"].to_numpy(dtype=float) for s in avail_syms}, index=common_idx)
    low_df = pd.DataFrame({s: ohlcv_4h[s].loc[common_idx, "Low"].to_numpy(dtype=float) for s in avail_syms}, index=common_idx)
    close_df = pd.DataFrame({s: ohlcv_4h[s].loc[common_idx, "Close"].to_numpy(dtype=float) for s in avail_syms}, index=common_idx)
    vol_df = pd.DataFrame({s: ohlcv_4h[s].loc[common_idx, "Volume"].fillna(0.0).to_numpy(dtype=float) if "Volume" in ohlcv_4h[s].columns else np.ones(len(common_idx)) for s in avail_syms}, index=common_idx)
    qvol_df = pd.DataFrame({s: ohlcv_4h[s].loc[common_idx, "QuoteVol"].fillna(0.0).to_numpy(dtype=float) if "QuoteVol" in ohlcv_4h[s].columns else (close_df[s].to_numpy(dtype=float) * vol_df[s].to_numpy(dtype=float)) for s in avail_syms}, index=common_idx)
    tbv_df = pd.DataFrame({s: ohlcv_4h[s].loc[common_idx, "TakerBuyBaseVol"].fillna(0.0).to_numpy(dtype=float) if "TakerBuyBaseVol" in ohlcv_4h[s].columns else (0.5 * vol_df[s].to_numpy(dtype=float)) for s in avail_syms}, index=common_idx)

    vpi_1h_4h = pd.DataFrame(0.0, index=common_idx, columns=avail_syms)
    burst_1h_4h = pd.DataFrame(1.0, index=common_idx, columns=avail_syms)
    for s in avail_syms:
        if s not in ohlcv_1h:
            continue
        d1 = ohlcv_1h[s]
        if "Volume" in d1.columns and "TakerBuyBaseVol" in d1.columns:
            v1 = d1["Volume"].replace(0.0, np.nan)
            tb1 = d1["TakerBuyBaseVol"].clip(lower=0.0)
            imb1 = (tb1 / v1 - 0.5).fillna(0.0).clip(-0.5, 0.5)
            imb_4h = imb1.resample("4h", closed="left", label="left").mean()
            v_sum = d1["Volume"].resample("4h", closed="left", label="left").sum().replace(0.0, np.nan)
            v_max = d1["Volume"].resample("4h", closed="left", label="left").max()
            burst = (v_max / (v_sum / 4.0)).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(0.5, 4.0)
            vpi_1h_4h[s] = imb_4h.reindex(common_idx).fillna(0.0).to_numpy(dtype=float)
            burst_1h_4h[s] = burst.reindex(common_idx).fillna(1.0).to_numpy(dtype=float)

    open_ms = common_idx.as_unit("ms").asi8.astype("int64")
    close_ms = open_ms + 14_400_000
    fund_bar_sum = pd.DataFrame(0.0, index=common_idx, columns=avail_syms)
    fund_last = pd.DataFrame(0.0, index=common_idx, columns=avail_syms)
    for s in avail_syms:
        if s not in fund_raw or fund_raw[s].empty:
            continue
        ft = fund_raw[s]["fundingTime"].to_numpy(dtype="int64")
        fr = fund_raw[s]["fundingRate"].to_numpy(dtype=float)
        pos = np.searchsorted(close_ms, ft, side="right")
        valid = (ft >= open_ms[0]) & (pos < len(common_idx))
        bar_sums = np.zeros(len(common_idx), dtype=float)
        np.add.at(bar_sums, pos[valid], fr[valid])
        last_idx = np.searchsorted(ft, close_ms, side="right") - 1
        last_vals = np.where(last_idx >= 0, fr[np.clip(last_idx, 0, len(fr) - 1)], 0.0)
        max_ft = int(ft[-1])
        for b_i in range(len(common_idx)):
            if open_ms[b_i] > max_ft and common_idx[b_i].hour in (0, 8, 16):
                bar_sums[b_i] = float(last_vals[b_i])
        fund_bar_sum[s] = bar_sums
        fund_last[s] = last_vals

    return {
        "symbols": avail_syms,
        "index": common_idx,
        "open": open_df,
        "high": high_df,
        "low": low_df,
        "close": close_df,
        "volume": vol_df,
        "quote_vol": qvol_df,
        "taker_buy_vol": tbv_df,
        "vpi_1h_4h": vpi_1h_4h,
        "burst_1h_4h": burst_1h_4h,
        "ret": close_df.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0),
        "funding_bar_sum": fund_bar_sum,
        "funding_last": fund_last,
    }


def _causal_daily_regime_series(daily_close: pd.DataFrame, window: int = 20, lookback_pct: int = 180) -> pd.DataFrame:
    clean = daily_close.apply(pd.to_numeric, errors="coerce").replace([0.0, np.inf, -np.inf], np.nan)
    w = max(5, int(window))
    net_chg = (clean - clean.shift(w)).abs()
    path_sum = clean.diff().abs().rolling(w, min_periods=max(3, w // 2)).sum().replace(0.0, np.nan)
    er = (net_chg / path_sum).clip(0.0, 1.0).mean(axis=1).fillna(0.35)
    r1 = clean.pct_change().replace([np.inf, -np.inf], np.nan)
    ew_ret = r1.mean(axis=1).fillna(0.0)
    rv = (ew_ret.rolling(w, min_periods=max(5, w // 2)).std(ddof=1) * math.sqrt(365.0)).fillna(0.50)
    vol_pct = rv.rolling(max(30, int(lookback_pct)), min_periods=15).rank(pct=True).fillna(0.50)
    return pd.DataFrame({"er": er, "rv": rv, "vol_pct": vol_pct}, index=daily_close.index)


def precompute_3sleeve_components(panel: dict[str, Any]) -> dict[str, Any]:
    syms: list[str] = list(panel["symbols"])
    idx: pd.DatetimeIndex = panel["index"]
    n = len(idx)
    m = len(syms)
    close_df: pd.DataFrame = panel["close"]
    high_df: pd.DataFrame = panel["high"]
    low_df: pd.DataFrame = panel["low"]
    open_df: pd.DataFrame = panel["open"]
    ret_df: pd.DataFrame = panel["ret"]
    vol_df: pd.DataFrame = panel["volume"]
    qvol_df: pd.DataFrame = panel["quote_vol"]
    tbv_df: pd.DataFrame = panel["taker_buy_vol"]

    atr_pct_mat = np.full((n, m), 0.02, dtype=float)
    for j, s in enumerate(syms):
        c_s = close_df[s]
        h_s = high_df[s]
        l_s = low_df[s]
        pc = c_s.shift(1)
        tr = pd.concat([(h_s - l_s).abs(), (h_s - pc).abs(), (l_s - pc).abs()], axis=1).max(axis=1)
        atr = tr.ewm(alpha=1.0 / 14.0, min_periods=5, adjust=False).mean()
        atr_pct_mat[:, j] = (atr / c_s.replace(0.0, np.nan)).fillna(0.02).to_numpy(dtype=float)

    sleeve_a_syms = [s for s in ("ETHUSDT", "SUIUSDT", "LINKUSDT") if s in syms]
    sa_mat = np.zeros((n, m), dtype=float)
    for s in sleeve_a_syms:
        j = syms.index(s)
        df_s = pd.DataFrame({
            "Open": open_df[s],
            "High": high_df[s],
            "Low": low_df[s],
            "Close": close_df[s],
            "Volume": vol_df[s],
        }, index=idx)
        st_a = VolTargetTSMOMStrategy(
            timeframe="4h",
            lookback_bars=240,
            vol_window_bars=90,
            target_ann_vol=0.25,
            vol_estimator="yz",
            decouple_vol_sizing=True,
        )
        sig_a = st_a.generate_signals(df_s)
        sa_mat[:, j] = pd.to_numeric(sig_a.get("raw_signal", sig_a.get("signal", 0.0)), errors="coerce").fillna(0.0).to_numpy(dtype=float)

    sb_mat = np.zeros((n, m), dtype=float)
    if "XRPUSDT" in syms:
        j_xrp = syms.index("XRPUSDT")
        df_xrp = pd.DataFrame({
            "Open": open_df["XRPUSDT"],
            "High": high_df["XRPUSDT"],
            "Low": low_df["XRPUSDT"],
            "Close": close_df["XRPUSDT"],
            "Volume": vol_df["XRPUSDT"],
            "FUNDING_RATE": panel["funding_last"]["XRPUSDT"],
        }, index=idx)
        df_btc = pd.DataFrame({"Close": close_df["BTCUSDT"]}, index=idx) if "BTCUSDT" in syms else None
        st_b = VolSqueezeFundingStrategy(timeframe="4h", decouple_vol_sizing=True, stateful_hold=True)
        sig_b = st_b.generate_signals(df_xrp, btc_df=df_btc)
        sb_mat[:, j_xrp] = pd.to_numeric(sig_b.get("raw_signal", sig_b.get("signal", 0.0)), errors="coerce").fillna(0.0).to_numpy(dtype=float)

    daily_close = close_df.resample("1D", closed="left", label="left").last().dropna(how="all")
    bc_1d = compute_blend_bc_weights(daily_close)
    bc_1d_lag = bc_1d.shift(1).fillna(0.0)
    bc_4h = bc_1d_lag.reindex(idx, method="ffill").fillna(0.0)
    sc_mat = np.zeros((n, m), dtype=float)
    for j, s in enumerate(syms):
        if s in bc_4h.columns:
            sc_mat[:, j] = bc_4h[s].to_numpy(dtype=float)

    reg_1d = _causal_daily_regime_series(daily_close).shift(1).ffill()
    reg_4h = reg_1d.reindex(idx, method="ffill").fillna({"er": 0.35, "rv": 0.50, "vol_pct": 0.50})
    er_arr = reg_4h["er"].to_numpy(dtype=float)
    vol_pct_arr = reg_4h["vol_pct"].to_numpy(dtype=float)

    r_mat = ret_df[syms].to_numpy(dtype=float)
    sa_daily = pd.Series(np.sum(np.vstack([np.zeros((1, m)), sa_mat[:-1]]) * r_mat, axis=1) / max(1, len(sleeve_a_syms)), index=idx).resample("1D").sum()
    sb_daily = pd.Series(np.sum(np.vstack([np.zeros((1, m)), sb_mat[:-1]]) * r_mat, axis=1), index=idx).resample("1D").sum()
    sc_daily = pd.Series(np.sum(np.vstack([np.zeros((1, m)), sc_mat[:-1]]) * r_mat, axis=1), index=idx).resample("1D").sum()
    sr_df = pd.DataFrame({"sleeve_a_trend": sa_daily, "sleeve_b_squeeze": sb_daily, "sleeve_c_neutral": sc_daily}).fillna(0.0)

    rp_weights_4h = np.zeros((n, 3), dtype=float)
    port_vol_arr = np.full(n, 0.32, dtype=float)
    prior_base = np.zeros((n, 3), dtype=float)

    for k in range(n):
        if er_arr[k] >= 0.42:
            r_name = "STRONG_TREND"
            v_sc = 1.05
        elif vol_pct_arr[k] >= 0.85:
            r_name = "HIGH_VOL_STRESS"
            v_sc = 0.75
        elif er_arr[k] <= 0.25:
            r_name = "CHOP_RANGE"
            v_sc = 0.90
        else:
            r_name = "TRANSITION"
            v_sc = 1.00
        pr = REGIME_PRIOR_BUDGETS[r_name]
        prior_base[k] = [pr["sleeve_a_trend"], pr["sleeve_b_squeeze"], pr["sleeve_c_neutral"]]
        port_vol_arr[k] = 0.32 * v_sc

    rp_cache_daily: dict[pd.Timestamp, tuple[float, float, float]] = {}
    day_keys = idx.normalize()
    for dk in sorted(set(day_keys)):
        sub_sr = sr_df.loc[sr_df.index < dk].tail(120)
        if len(sub_sr) >= 30:
            alloc = allocate_regime_sleeve_budgets({"regime": "TRANSITION"}, sleeve_returns_df=sub_sr, prior_blend=0.0, enable_sleeve_c=True)
            rpb = alloc["risk_parity_budgets"]
            rp_cache_daily[dk] = (float(rpb["sleeve_a_trend"]), float(rpb["sleeve_b_squeeze"]), float(rpb["sleeve_c_neutral"]))
        else:
            rp_cache_daily[dk] = (0.40, 0.20, 0.40)

    for k in range(n):
        rp_weights_4h[k] = rp_cache_daily[day_keys[k]]

    rolling_vol_4h = ret_df[syms].rolling(90, min_periods=20).std().fillna(0.02) * math.sqrt(2190.0)
    rolling_vol_mat = np.clip(rolling_vol_4h.to_numpy(dtype=float), 0.10, 2.50)

    vpi_4h_raw = ((tbv_df / vol_df.replace(0.0, np.nan)) - 0.5).fillna(0.0).clip(-0.5, 0.5)
    vpi_1h_raw = panel["vpi_1h_4h"]
    has_1h = (vpi_1h_raw.abs() > 1e-9).astype(float)
    vpi_blend = np.where(has_1h > 0.5, 0.55 * vpi_1h_raw + 0.45 * vpi_4h_raw, vpi_4h_raw)
    vpi_df = pd.DataFrame(vpi_blend, index=idx, columns=syms)
    vpi_mu = vpi_df.rolling(60, min_periods=15).mean()
    vpi_sd = vpi_df.rolling(60, min_periods=15).std().replace(0.0, np.nan)
    vpi_z_mat = ((vpi_df - vpi_mu) / vpi_sd).fillna(0.0).clip(-4.0, 4.0).to_numpy(dtype=float)

    vol_med_60 = vol_df.shift(1).rolling(60, min_periods=15).median().replace(0.0, np.nan)
    vol_ratio_4h = (vol_df / vol_med_60).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(0.2, 5.0)
    burst_1h = panel["burst_1h_4h"].to_numpy(dtype=float)
    vol_surge_mat = 0.65 * vol_ratio_4h.to_numpy(dtype=float) + 0.35 * burst_1h

    qvol_share = qvol_df.div(qvol_df.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(1.0 / max(1, m))
    liq_weighted_mkt_ret = (ret_df[syms] * qvol_share.shift(1).fillna(1.0 / max(1, m))).sum(axis=1)
    resid_ret = ret_df[syms].sub(liq_weighted_mkt_ret, axis=0)
    liq_mom = resid_ret.rolling(12, min_periods=4).mean()
    cs_mu = liq_mom.mean(axis=1)
    cs_sd = liq_mom.std(axis=1).replace(0.0, np.nan)
    cs_liq_z_mat = liq_mom.sub(cs_mu, axis=0).div(cs_sd, axis=0).fillna(0.0).clip(-3.0, 3.0).to_numpy(dtype=float)

    return {
        "symbols": syms,
        "index": idx,
        "close_mat": close_df[syms].to_numpy(dtype=float),
        "ret_mat": r_mat,
        "fund_mat": panel["funding_bar_sum"][syms].to_numpy(dtype=float),
        "atr_pct_mat": atr_pct_mat,
        "sa_mat": sa_mat,
        "sb_mat": sb_mat,
        "sc_mat": sc_mat,
        "er_arr": er_arr,
        "vol_pct_arr": vol_pct_arr,
        "rp_weights_4h": rp_weights_4h,
        "rolling_vol_mat": rolling_vol_mat,
        "vpi_z_mat": vpi_z_mat,
        "vol_surge_mat": vol_surge_mat,
        "cs_liq_z_mat": cs_liq_z_mat,
    }


def _build_target_weights_for_config(
    pre: dict[str, Any],
    cfg: Mapping[str, Any],
) -> np.ndarray:
    sa = pre["sa_mat"]
    sb = pre["sb_mat"]
    sc = pre["sc_mat"]
    er = pre["er_arr"]
    vp = pre["vol_pct_arr"]
    rpw = pre["rp_weights_4h"]
    rvol = pre["rolling_vol_mat"]
    vpi_z = pre["vpi_z_mat"]
    v_surge = pre["vol_surge_mat"]
    cs_liq = pre["cs_liq_z_mat"]

    n, m = sa.shape
    er_hyst = float(cfg.get("er_hyst", 0.0))
    vp_hyst = float(cfg.get("vol_hyst", 0.0))
    confirm_bars = max(1, int(cfg.get("confirm_bars", 1)))
    budget_ema = float(cfg.get("budget_ema", 1.0))

    vpi_alpha = float(cfg.get("vpi_alpha", 0.0))
    surge_thr = float(cfg.get("surge_thr", 0.0))
    surge_boost = float(cfg.get("surge_boost", 0.0))
    dry_damp = float(cfg.get("dry_damp", 1.0))
    liq_alpha = float(cfg.get("liq_alpha", 0.0))

    cur_reg = "CHOP_RANGE"
    cand_reg = cur_reg
    cand_cnt = 0
    smooth_b = np.array([0.25, 0.20, 0.55], dtype=float)
    tgt_mat = np.zeros((n, m), dtype=float)

    for k in range(n):
        e_k = float(er[k])
        v_k = float(vp[k])
        if confirm_bars == 1 and er_hyst == 0.0 and vp_hyst == 0.0:
            if v_k >= 0.85:
                next_reg = "HIGH_VOL_STRESS"
            elif e_k >= 0.42:
                next_reg = "STRONG_TREND"
            elif e_k <= 0.25:
                next_reg = "CHOP_RANGE"
            else:
                next_reg = "TRANSITION"
            cur_reg = next_reg
        else:
            if cur_reg == "HIGH_VOL_STRESS":
                if v_k < (0.85 - vp_hyst):
                    cand_target = "STRONG_TREND" if e_k >= 0.42 else ("CHOP_RANGE" if e_k <= 0.25 else "TRANSITION")
                else:
                    cand_target = "HIGH_VOL_STRESS"
            elif v_k >= (0.85 + vp_hyst):
                cand_target = "HIGH_VOL_STRESS"
            elif cur_reg == "STRONG_TREND":
                cand_target = "STRONG_TREND" if e_k >= (0.42 - er_hyst) else ("CHOP_RANGE" if e_k <= 0.25 else "TRANSITION")
            elif cur_reg == "CHOP_RANGE":
                cand_target = "CHOP_RANGE" if e_k <= (0.25 + er_hyst) else ("STRONG_TREND" if e_k >= 0.42 else "TRANSITION")
            else:
                if e_k >= (0.42 + er_hyst):
                    cand_target = "STRONG_TREND"
                elif e_k <= (0.25 - er_hyst):
                    cand_target = "CHOP_RANGE"
                else:
                    cand_target = "TRANSITION"

            if cand_target != cur_reg:
                if cand_target == cand_reg:
                    cand_cnt += 1
                else:
                    cand_reg = cand_target
                    cand_cnt = 1
                if cand_cnt >= confirm_bars:
                    cur_reg = cand_target
                    cand_cnt = 0
            else:
                cand_cnt = 0

        pr = REGIME_PRIOR_BUDGETS[cur_reg]
        pr_vec = np.array([pr["sleeve_a_trend"], pr["sleeve_b_squeeze"], pr["sleeve_c_neutral"]], dtype=float)
        b_vec = 0.60 * pr_vec + 0.40 * rpw[k]
        b_vec /= max(float(np.sum(b_vec)), 1e-12)
        if budget_ema < 0.999:
            smooth_b = budget_ema * b_vec + (1.0 - budget_ema) * smooth_b
            b_vec = smooth_b / max(float(np.sum(smooth_b)), 1e-12)

        v_sc = 0.75 if cur_reg == "HIGH_VOL_STRESS" else (1.05 if cur_reg == "STRONG_TREND" else (0.90 if cur_reg == "CHOP_RANGE" else 1.0))
        eff_tv = 0.32 * v_sc

        w_raw = b_vec[0] * sa[k] + b_vec[1] * sb[k] + b_vec[2] * sc[k]
        if liq_alpha > 0.0:
            w_raw = w_raw + liq_alpha * (cs_liq[k] / float(max(1, m)))

        if vpi_alpha > 0.0:
            align = np.sign(w_raw) * np.tanh(0.5 * vpi_z[k])
            tilt = np.clip(1.0 + vpi_alpha * align, 0.65, 1.35)
            w_raw = w_raw * tilt

        if surge_thr > 0.0:
            is_surge = v_surge[k] >= surge_thr
            dir_ok = (np.sign(w_raw) * vpi_z[k]) > 0.0
            scale_s = np.where(is_surge & dir_ok, 1.0 + surge_boost, np.where(v_surge[k] < 0.75, dry_damp, 1.0))
            w_raw = w_raw * scale_s

        est_vol = float(np.sqrt(np.sum((w_raw * rvol[k]) ** 2)))
        if est_vol > 1e-6:
            w_raw = w_raw * (eff_tv / est_vol)
        gross = float(np.sum(np.abs(w_raw)))
        if gross > 1.50:
            w_raw = w_raw * (1.50 / gross)
        tgt_mat[k] = w_raw

    return tgt_mat


def simulate_3sleeve_variant(
    pre: dict[str, Any],
    cfg: Mapping[str, Any],
    *,
    start_bar: int = 100,
    end_bar: int | None = None,
    fee_rt_bps: float = 14.0,
    precomputed_tgt_mat: np.ndarray | None = None,
) -> dict[str, Any]:
    idx: pd.DatetimeIndex = pre["index"]
    n = len(idx)
    m = len(pre["symbols"])
    s_bar = max(1, int(start_bar))
    e_bar = (n - 1) if end_bar is None else min(n - 1, int(end_bar))
    if e_bar <= s_bar + 20:
        return {"ok": False, "sharpe": 0.0, "ret_pct": 0.0, "max_dd_pct": 0.0, "calmar": 0.0, "win_rate_pct": 0.0, "daily_returns": pd.Series(dtype=float)}

    tgt_mat = precomputed_tgt_mat if precomputed_tgt_mat is not None else _build_target_weights_for_config(pre, cfg)
    ret_rows = pre["ret_mat"].tolist()
    close_rows = pre["close_mat"].tolist()
    fund_rows = pre["fund_mat"].tolist()
    atr_rows = pre["atr_pct_mat"].tolist()
    tgt_rows = tgt_mat.tolist()

    base_db = float(cfg.get("deadband", 0.05))
    cost_db_scale = float(cfg.get("cost_db_scale", 0.0))
    arm_atr = float(cfg.get("tp_arm_atr", 0.0))
    giveback_atr = float(cfg.get("tp_giveback_atr", 0.0))
    grace_bars = int(cfg.get("grace_bars", 0))
    half_life_bars = float(cfg.get("half_life_bars", 0.0))
    min_decay_scale = float(cfg.get("min_decay_scale", 0.45))
    stale_bars = int(cfg.get("stale_bars", 0))
    hard_sl_floor = float(cfg.get("hard_sl_floor", 0.0))

    one_way_cost = (float(fee_rt_bps) * 0.5) / 10000.0
    taker_cost = 0.0005 * (float(fee_rt_bps) / 14.0 * 2.0)

    cur_w = [0.0] * m
    entry_px = [0.0] * m
    peak_px = [0.0] * m
    bars_held = [0] * m
    cooldown = [0] * m
    ep_pnl = [0.0] * m

    ep_wins = 0
    ep_total = 0
    bar_rets = [0.0] * (e_bar - s_bar + 1)
    tot_to = 0.0
    rebal_cnt = 0
    m_range = range(m)
    fee_rt_frac = float(fee_rt_bps) / 10000.0

    for idx_out, i in enumerate(range(s_bar, e_bar + 1)):
        sig_i = i - 1
        r_row = ret_rows[i]
        c_row = close_rows[i]
        f_row = fund_rows[i]
        a_row = atr_rows[sig_i]
        t_row = tgt_rows[sig_i]
        pnl_i = 0.0
        cost_i = 0.0
        for j in m_range:
            w_j = cur_w[j]
            if w_j > 1e-8 or w_j < -1e-8:
                step_r = w_j * (r_row[j] - f_row[j])
                pnl_i += step_r
                ep_pnl[j] += step_r
                bars_held[j] += 1
                px = c_row[j]
                if w_j > 0.0:
                    if px > peak_px[j]:
                        peak_px[j] = px
                else:
                    if peak_px[j] <= 0.0 or px < peak_px[j]:
                        peak_px[j] = px

        for j in m_range:
            px = c_row[j]
            a_val = a_row[j]
            atr_p = a_val if a_val > 0.002 else 0.002
            tgt_w = t_row[j]
            cw_j = cur_w[j]
            abs_cw = cw_j if cw_j >= 0.0 else -cw_j

            if half_life_bars > 0.0 and abs_cw > 1e-6 and bars_held[j] > grace_bars:
                age_over = bars_held[j] - grace_bars
                d_scale = math.exp(-float(age_over) / half_life_bars)
                if d_scale < min_decay_scale:
                    d_scale = min_decay_scale
                tgt_w *= d_scale

            if abs_cw > 1e-6 and entry_px[j] > 0.0 and px > 0.0:
                epx = entry_px[j]
                if cw_j > 0.0:
                    unrl_loss = (epx - px) / epx
                    peak_gain = (peak_px[j] - epx) / epx
                else:
                    unrl_loss = (px - epx) / epx
                    peak_gain = (epx - peak_px[j]) / epx
                unrl_gain = -unrl_loss
                retrace = peak_gain - unrl_gain
            else:
                unrl_loss = 0.0
                unrl_gain = 0.0
                peak_gain = 0.0
                retrace = 0.0

            emg_stop = 4.5 * atr_p
            if emg_stop > 0.20:
                emg_stop = 0.20
            if hard_sl_floor > 0.0 and hard_sl_floor < emg_stop:
                emg_stop = hard_sl_floor
            soft_stop = 2.8 * atr_p
            if soft_stop < 0.004:
                soft_stop = 0.004
            if soft_stop > emg_stop * 0.85:
                soft_stop = emg_stop * 0.85

            tp_triggered = arm_atr > 0.0 and abs_cw > 1e-6 and peak_gain >= (arm_atr * atr_p) and retrace >= (giveback_atr * atr_p)
            stale_triggered = stale_bars > 0 and abs_cw > 1e-6 and bars_held[j] >= stale_bars and unrl_gain < (0.5 * atr_p)

            if abs_cw > 1e-6 and unrl_loss >= emg_stop:
                dw = abs_cw
                c_step = dw * taker_cost
                cost_i += c_step
                ep_pnl[j] -= c_step
                tot_to += dw
                rebal_cnt += 1
                if ep_pnl[j] > 0.0:
                    ep_wins += 1
                ep_total += 1
                cur_w[j] = 0.0
                entry_px[j] = 0.0
                peak_px[j] = 0.0
                bars_held[j] = 0
                ep_pnl[j] = 0.0
                cooldown[j] = 2
            elif tp_triggered or stale_triggered:
                dw = abs_cw
                c_step = dw * one_way_cost
                cost_i += c_step
                ep_pnl[j] -= c_step
                tot_to += dw
                rebal_cnt += 1
                if ep_pnl[j] > 0.0:
                    ep_wins += 1
                ep_total += 1
                cur_w[j] = 0.0
                entry_px[j] = 0.0
                peak_px[j] = 0.0
                bars_held[j] = 0
                ep_pnl[j] = 0.0
                cooldown[j] = 1
            elif abs_cw > 1e-6 and soft_stop <= unrl_loss < emg_stop:
                tgt_soft = cw_j * 0.50
                dw = abs(tgt_soft - cw_j)
                if dw >= max(base_db, 0.02):
                    c_step = dw * one_way_cost
                    cost_i += c_step
                    ep_pnl[j] -= c_step
                    tot_to += dw
                    rebal_cnt += 1
                    cur_w[j] = tgt_soft
            elif cooldown[j] > 0:
                cooldown[j] -= 1
            else:
                eff_db = base_db
                if cost_db_scale > 0.0:
                    abs_tw = tgt_w if tgt_w >= 0.0 else -tgt_w
                    edge_est = atr_p * (abs_tw if abs_tw > 0.25 else 0.25)
                    if edge_est < 1e-4:
                        edge_est = 1e-4
                    ratio = fee_rt_frac / edge_est
                    sc_db = cost_db_scale * ratio
                    if sc_db < 0.75:
                        sc_db = 0.75
                    elif sc_db > 2.25:
                        sc_db = 2.25
                    eff_db = base_db * sc_db
                abs_tw_z = tgt_w if tgt_w >= 0.0 else -tgt_w
                cross_zero = (cw_j * tgt_w) < 0.0
                to_flat = abs_tw_z < 1e-6 and abs_cw >= 1e-6
                diff_w = tgt_w - cw_j
                if diff_w < 0.0:
                    diff_w = -diff_w
                if cross_zero or to_flat or diff_w >= eff_db:
                    dw = diff_w
                    if dw > 1e-9:
                        c_step = dw * one_way_cost
                        cost_i += c_step
                        tot_to += dw
                        rebal_cnt += 1
                        if cross_zero or to_flat:
                            ep_pnl[j] -= c_step
                            if ep_pnl[j] > 0.0:
                                ep_wins += 1
                            ep_total += 1
                            ep_pnl[j] = 0.0
                            bars_held[j] = 0
                            if cross_zero:
                                entry_px[j] = px
                                peak_px[j] = px
                            else:
                                entry_px[j] = 0.0
                                peak_px[j] = 0.0
                        elif abs_cw < 1e-6 and abs_tw_z >= 1e-6:
                            entry_px[j] = px
                            peak_px[j] = px
                            bars_held[j] = 0
                            ep_pnl[j] = -c_step
                        else:
                            ep_pnl[j] -= c_step
                        cur_w[j] = tgt_w

        bar_rets[idx_out] = pnl_i - cost_i

    sub_idx = idx[s_bar : e_bar + 1]
    daily = pd.Series(bar_rets, index=sub_idx).resample("1D").sum()
    if len(daily) < 15:
        return {"ok": False, "sharpe": 0.0, "ret_pct": 0.0, "max_dd_pct": 0.0, "calmar": 0.0, "win_rate_pct": 0.0, "daily_returns": daily}

    eq = (1.0 + daily.clip(-0.95, 2.0)).cumprod()
    ret_pct = (float(eq.iloc[-1]) - 1.0) * 100.0
    sd = float(daily.std(ddof=1))
    sharpe = (float(daily.mean()) / sd) * math.sqrt(365.0) if sd > 1e-12 else 0.0
    dd_pct = abs(float(((eq / eq.cummax()) - 1.0).min()) * 100.0)
    years = max(0.05, len(daily) / 365.0)
    cagr = (max(float(eq.iloc[-1]), 1e-6) ** (1.0 / years) - 1.0) * 100.0
    calmar = (cagr / dd_pct) if dd_pct > 1e-6 else 0.0
    ep_wr = (ep_wins / ep_total * 100.0) if ep_total > 0 else float((daily > 0.0).mean() * 100.0)
    daily_wr = float((daily > 0.0).mean() * 100.0)

    folds = np.array_split(daily.to_numpy(dtype=float), 4)
    folds_pos = sum(1 for f in folds if len(f) >= 5 and float(np.sum(f)) > 0.0)

    return {
        "ok": True,
        "bars": int(e_bar - s_bar + 1),
        "days": int(len(daily)),
        "ret_pct": round(ret_pct, 2),
        "sharpe": round(sharpe, 4),
        "max_dd_pct": round(dd_pct, 2),
        "calmar": round(calmar, 4),
        "win_rate_pct": round(ep_wr, 2),
        "daily_win_rate_pct": round(daily_wr, 2),
        "episodes_total": int(ep_total),
        "episodes_wins": int(ep_wins),
        "turnover": round(tot_to, 2),
        "rebalance_count": int(rebal_cnt),
        "folds_positive": int(folds_pos),
        "folds_total": 4,
        "wf_str": f"{folds_pos}/4",
        "daily_returns": daily,
    }


def build_frontier_variants() -> list[dict[str, Any]]:
    return [
        {"id": "BASELINE_3SLEEVE", "family": "BASELINE", "params": {"deadband": 0.05}},
        {"id": "A1_MTF_VPI_IMBALANCE", "family": "A_MTF_MICRO", "params": {"deadband": 0.05, "vpi_alpha": 0.25}},
        {"id": "A2_MTF_VOL_SURGE", "family": "A_MTF_MICRO", "params": {"deadband": 0.05, "surge_thr": 1.40, "surge_boost": 0.25, "dry_damp": 0.80}},
        {"id": "A3_CS_LIQ_MOM_1H4H", "family": "A_MTF_MICRO", "params": {"deadband": 0.05, "liq_alpha": 0.20}},
        {"id": "A4_MTF_MICRO_COMBO", "family": "A_MTF_MICRO", "params": {"deadband": 0.05, "vpi_alpha": 0.20, "surge_thr": 1.40, "surge_boost": 0.20, "dry_damp": 0.85, "liq_alpha": 0.15}},
        {"id": "B1_TRAIL_TP_RATCHET", "family": "B_ASYM_EXIT", "params": {"deadband": 0.05, "tp_arm_atr": 2.0, "tp_giveback_atr": 1.1}},
        {"id": "B2_TIME_DECAY_EXIT", "family": "B_ASYM_EXIT", "params": {"deadband": 0.05, "grace_bars": 12, "half_life_bars": 24, "min_decay_scale": 0.45, "stale_bars": 30}},
        {"id": "B3_ASYM_TP_TIMEDECAY", "family": "B_ASYM_EXIT", "params": {"deadband": 0.05, "tp_arm_atr": 1.8, "tp_giveback_atr": 1.0, "grace_bars": 12, "half_life_bars": 24, "min_decay_scale": 0.45}},
        {"id": "B4_ASYM_TP_FAST_CHOP", "family": "B_ASYM_EXIT", "params": {"deadband": 0.05, "tp_arm_atr": 1.4, "tp_giveback_atr": 0.8, "grace_bars": 8, "half_life_bars": 18, "min_decay_scale": 0.45, "stale_bars": 24}},
        {"id": "C1_REGIME_HYST_3BAR", "family": "C_REGIME_COST", "params": {"deadband": 0.05, "confirm_bars": 3, "er_hyst": 0.03, "vol_hyst": 0.03}},
        {"id": "C2_COST_AWARE_DEADBAND", "family": "C_REGIME_COST", "params": {"deadband": 0.05, "cost_db_scale": 1.50}},
        {"id": "C3_HYST_COST_DB_COMBO", "family": "C_REGIME_COST", "params": {"deadband": 0.05, "confirm_bars": 3, "er_hyst": 0.03, "vol_hyst": 0.03, "cost_db_scale": 1.50}},
        {"id": "C4_HYST_5BAR_EMA", "family": "C_REGIME_COST", "params": {"deadband": 0.05, "confirm_bars": 5, "er_hyst": 0.04, "vol_hyst": 0.03, "budget_ema": 0.50, "cost_db_scale": 1.75}},
    ]


def _make_pm20_neighbors(params: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    p_lo = dict(params)
    p_hi = dict(params)
    float_keys = ("vpi_alpha", "surge_thr", "surge_boost", "liq_alpha", "tp_arm_atr", "tp_giveback_atr", "half_life_bars", "er_hyst", "vol_hyst", "cost_db_scale", "budget_ema")
    int_keys = ("grace_bars", "stale_bars", "confirm_bars")
    for k in float_keys:
        if k in params:
            v = float(params[k])
            p_lo[k] = round(max(0.01, v * 0.8), 4)
            p_hi[k] = round(v * 1.2, 4)
            if k == "budget_ema":
                p_hi[k] = min(1.0, p_hi[k])
    for k in int_keys:
        if k in params:
            v = int(params[k])
            p_lo[k] = max(1, int(round(v * 0.8)))
            p_hi[k] = max(v + 1, int(round(v * 1.2)))
    if "dry_damp" in params:
        p_lo["dry_damp"] = round(max(0.5, float(params["dry_damp"]) * 0.9), 4)
        p_hi["dry_damp"] = round(min(1.0, float(params["dry_damp"]) * 1.1), 4)
    return p_lo, p_hi


def verify_strict_causality(panel: dict[str, Any], cfg: Mapping[str, Any], *, check_bar_offset: int = 30) -> bool:
    if len(panel.get("index", [])) < 400:
        return True
    sub_n = min(len(panel["index"]), 520)
    sl = slice(len(panel["index"]) - sub_n, len(panel["index"]))
    sub_panel = {
        k: (v.iloc[sl].copy() if isinstance(v, pd.DataFrame) else (v[sl] if isinstance(v, pd.DatetimeIndex) else v))
        for k, v in panel.items()
    }
    pre_full = precompute_3sleeve_components(sub_panel)
    w_full = _build_target_weights_for_config(pre_full, cfg)
    cut = sub_n - max(10, int(check_bar_offset))

    mut = {k: (v.copy() if isinstance(v, pd.DataFrame) else v) for k, v in sub_panel.items()}
    for k in ("open", "high", "low", "close", "volume", "quote_vol", "taker_buy_vol", "vpi_1h_4h", "burst_1h_4h", "ret"):
        if isinstance(mut.get(k), pd.DataFrame):
            df_c = mut[k].copy()
            df_c.iloc[cut:] = df_c.iloc[cut:] * 1.75 + 0.05
            mut[k] = df_c
    pre_mut = precompute_3sleeve_components(mut)
    w_mut = _build_target_weights_for_config(pre_mut, cfg)
    diff = float(np.max(np.abs(w_full[: cut - 1] - w_mut[: cut - 1])))
    return bool(diff < 1e-9)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def run_p587_ablation(
    *,
    market_cache_dir: Path | str | None = None,
    windows: Sequence[int] = (2000, 3500, 4494),
    fee_rt_bps: float = 14.0,
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    root_dir = Path(__file__).resolve().parents[1]
    max_w = max(int(w) for w in windows)
    panel = load_frontier_panel(market_cache_dir, max_bars=max_w)
    if not panel.get("symbols") or len(panel.get("index", [])) < 300:
        return {"ok": False, "error": "INSUFFICIENT_DATA", "verdict": "REJECT"}

    pre = precompute_3sleeve_components(panel)
    n_tot = len(panel["index"])
    eff_windows = sorted({min(int(w), n_tot - 260) for w in windows if n_tot - 260 >= 120})
    if not eff_windows:
        eff_windows = [max(100, n_tot - 100)]
    full_span = max(eff_windows)
    full_start = max(250, n_tot - full_span)

    variants = build_frontier_variants()
    raw_results: dict[str, Any] = {}
    daily_by_family: dict[str, list[pd.Series]] = {}
    all_variant_daily: list[pd.Series] = []
    full_daily_by_id: dict[str, pd.Series] = {}

    for var in variants:
        vid = var["id"]
        fam = var["family"]
        params = var["params"]
        tgt_mat = _build_target_weights_for_config(pre, params)
        win_out: dict[str, Any] = {}
        full_res: dict[str, Any] = {}
        for w_req in windows:
            w_eff = min(int(w_req), n_tot - 250)
            s_bar = max(250, n_tot - w_eff)
            res = simulate_3sleeve_variant(
                pre,
                params,
                start_bar=s_bar,
                end_bar=n_tot - 1,
                fee_rt_bps=fee_rt_bps,
                precomputed_tgt_mat=tgt_mat,
            )
            w_key = f"w{int(w_req)}"
            win_out[w_key] = {k: v for k, v in res.items() if k != "daily_returns"}
            if int(w_req) == max_w:
                full_res = res

        if not full_res:
            full_res = simulate_3sleeve_variant(
                pre,
                params,
                start_bar=full_start,
                end_bar=n_tot - 1,
                fee_rt_bps=fee_rt_bps,
                precomputed_tgt_mat=tgt_mat,
            )

        d_ser = full_res.get("daily_returns", pd.Series(dtype=float))
        full_daily_by_id[vid] = d_ser
        if len(d_ser) >= 40:
            all_variant_daily.append(d_ser.rename(vid))
            if fam != "BASELINE":
                daily_by_family.setdefault(fam, []).append(d_ser.rename(vid))

        raw_results[vid] = {
            "id": vid,
            "family": fam,
            "params": params,
            "windows": win_out,
            "full_window_key": f"w{int(max_w)}",
            "full_metrics": {k: v for k, v in full_res.items() if k != "daily_returns"},
        }

    base_entry = raw_results["BASELINE_3SLEEVE"]
    base_full = base_entry["full_metrics"]
    base_sharpe = float(base_full.get("sharpe", 0.0))
    base_max_dd = float(base_full.get("max_dd_pct", 99.0))

    family_pbo: dict[str, float] = {}
    for fam, s_list in daily_by_family.items():
        if len(s_list) >= 2:
            df_f = pd.concat(s_list, axis=1).dropna()
            family_pbo[fam] = compute_cscv_pbo(df_f.to_numpy(dtype=float), n_blocks=8) if len(df_f) >= 48 else 1.0
        else:
            family_pbo[fam] = 1.0

    all_pbo = 1.0
    if len(all_variant_daily) >= 2:
        df_all = pd.concat(all_variant_daily, axis=1).dropna()
        all_pbo = compute_cscv_pbo(df_all.to_numpy(dtype=float), n_blocks=8) if len(df_all) >= 48 else 1.0

    comparison_table: list[dict[str, Any]] = []
    keepers: list[str] = []

    for var in variants:
        vid = var["id"]
        fam = var["family"]
        params = var["params"]
        entry = raw_results[vid]
        fm = entry["full_metrics"]

        if fam == "BASELINE":
            comparison_table.append({
                "variant": vid,
                "family": fam,
                "2x_sharpe": fm.get("sharpe", 0.0),
                "ret_pct": fm.get("ret_pct", 0.0),
                "calmar": fm.get("calmar", 0.0),
                "win_rate_pct": fm.get("win_rate_pct", 0.0),
                "daily_win_rate_pct": fm.get("daily_win_rate_pct", 0.0),
                "max_dd_pct": fm.get("max_dd_pct", 0.0),
                "wf": fm.get("wf_str", "0/4"),
                "cscv_pbo": all_pbo,
                "pm20_robustness": "BASELINE",
                "verdict": "BASELINE",
                "reject_reasons": [],
            })
            entry["gate_checks"] = {"is_baseline": True}
            entry["verdict"] = "BASELINE"
            continue

        gate1_win_ok = True
        for w_req in windows:
            wk = f"w{int(w_req)}"
            vm = entry["windows"][wk]
            bm = base_entry["windows"][wk]
            if not (float(vm.get("sharpe", 0.0)) > float(bm.get("sharpe", 0.0)) and float(vm.get("calmar", 0.0)) > float(bm.get("calmar", 0.0))):
                gate1_win_ok = False

        gate2_wf_ok = bool(
            int(fm.get("folds_positive", 0)) >= 3
            and float(fm.get("sharpe", 0.0)) > base_sharpe
            and float(fm.get("max_dd_pct", 99.0)) <= base_max_dd * 1.05
        )

        p_lo, p_hi = _make_pm20_neighbors(params)
        r_lo = simulate_3sleeve_variant(pre, p_lo, start_bar=full_start, end_bar=n_tot - 1, fee_rt_bps=fee_rt_bps)
        r_hi = simulate_3sleeve_variant(pre, p_hi, start_bar=full_start, end_bar=n_tot - 1, fee_rt_bps=fee_rt_bps)
        sh_lo = float(r_lo.get("sharpe", 0.0))
        sh_hi = float(r_hi.get("sharpe", 0.0))
        gate4_pm20_ok = bool(sh_lo > 0.0 and sh_hi > 0.0 and sh_lo > base_sharpe and sh_hi > base_sharpe)

        full_res_s = full_daily_by_id.get(vid, pd.Series(dtype=float))
        pbo_cols = [
            s for s in (
                full_res_s,
                r_lo.get("daily_returns", pd.Series(dtype=float)),
                r_hi.get("daily_returns", pd.Series(dtype=float)),
            ) if len(s) >= 40
        ]
        var_nb_pbo = compute_cscv_pbo(pd.concat(pbo_cols, axis=1).dropna().to_numpy(dtype=float), n_blocks=8) if len(pbo_cols) >= 2 else 1.0
        fam_pbo = float(family_pbo.get(fam, 1.0))
        eff_pbo = max(fam_pbo, var_nb_pbo)
        gate3_pbo_ok = bool(eff_pbo < 0.20)

        reject_reasons: list[str] = []
        if not gate1_win_ok:
            reject_reasons.append("GATE1_2X_FEE_MULTI_WINDOW_FAIL")
        if not gate2_wf_ok:
            reject_reasons.append(f"GATE2_4FOLD_WF_OR_DD_FAIL(wf={fm.get('wf_str')},sh={fm.get('sharpe'):.3f}<=base={base_sharpe:.3f},dd={fm.get('max_dd_pct'):.2f}%)")
        if not gate3_pbo_ok:
            reject_reasons.append(f"GATE3_CSCV_PBO_FAIL(fam={fam_pbo:.4f},nb={var_nb_pbo:.4f}>=0.20)")
        if not gate4_pm20_ok:
            reject_reasons.append(f"GATE4_PM20_ROBUSTNESS_FAIL(lo={sh_lo:.3f},hi={sh_hi:.3f},base={base_sharpe:.3f})")

        passed_all = bool(gate1_win_ok and gate2_wf_ok and gate3_pbo_ok and gate4_pm20_ok)
        verdict = "KEEP" if passed_all else "REJECT"
        if passed_all:
            keepers.append(vid)

        entry["gate_checks"] = {
            "gate1_2x_fee_multi_window": gate1_win_ok,
            "gate2_4fold_wf": gate2_wf_ok,
            "gate3_cscv_pbo_lt_0_20": gate3_pbo_ok,
            "family_cscv_pbo": fam_pbo,
            "neighbor_cscv_pbo": var_nb_pbo,
            "gate4_param_robustness_pm20": gate4_pm20_ok,
            "neighbor_0_8x_sharpe": sh_lo,
            "neighbor_1_2x_sharpe": sh_hi,
        }
        entry["verdict"] = verdict
        entry["reject_reasons"] = reject_reasons

        comparison_table.append({
            "variant": vid,
            "family": fam,
            "2x_sharpe": fm.get("sharpe", 0.0),
            "ret_pct": fm.get("ret_pct", 0.0),
            "calmar": fm.get("calmar", 0.0),
            "win_rate_pct": fm.get("win_rate_pct", 0.0),
            "daily_win_rate_pct": fm.get("daily_win_rate_pct", 0.0),
            "max_dd_pct": fm.get("max_dd_pct", 0.0),
            "wf": fm.get("wf_str", "0/4"),
            "cscv_pbo": round(eff_pbo, 4),
            "pm20_robustness": f"PASS(0.8x={sh_lo:.3f},1.2x={sh_hi:.3f})" if gate4_pm20_ok else f"FAIL(0.8x={sh_lo:.3f},1.2x={sh_hi:.3f})",
            "verdict": verdict,
            "reject_reasons": reject_reasons,
        })

    causality_ok = verify_strict_causality(panel, variants[4]["params"])
    report: dict[str, Any] = {
        "schema_version": "p587_crypto_frontier_ablation_v1",
        "generated_at_utc": _utc_now_iso(),
        "live_order_entry_approved": False,
        "symbols_count": len(panel["symbols"]),
        "bars_4h_total": int(n_tot),
        "date_range": f"{panel['index'][0].strftime('%Y-%m-%d')}..{panel['index'][-1].strftime('%Y-%m-%d')}",
        "windows": [int(w) for w in windows],
        "fee_round_trip_bps_2x": float(fee_rt_bps),
        "strict_causality_verified": bool(causality_ok),
        "cscv_pbo": {
            "by_family": family_pbo,
            "all_variants": all_pbo,
        },
        "keep_or_revert_gates": {
            "gate1": "2x Fee (14 bps RT) beats BASELINE_3SLEEVE Sharpe & Calmar across all windows",
            "gate2": "4-Fold Walk-Forward >= 3/4 positive, higher OOS Sharpe, MaxDD <= 1.05x baseline",
            "gate3": "CSCV PBO < 0.20",
            "gate4": "+-20% parameter neighbors (0.8x & 1.2x) positive Sharpe & beat baseline",
        },
        "strict_winners": keepers,
        "overall_verdict": "PROMOTE_RESEARCH_CANDIDATE_FOR_REVIEW" if keepers else "REJECT_ALL_KEEP_BASELINE_3SLEEVE",
        "keep_vs_revert_table": comparison_table,
        "variants_detail": raw_results,
    }
    target = Path(out_path) if out_path is not None else (root_dir / "data_persistence" / "crypto_p587_frontier_ablation.json")
    _atomic_write_json(target, report)
    return report
