from __future__ import annotations

import argparse
import itertools
import json
import math
import pathlib
import sys
from datetime import datetime, timezone
from typing import Any, Sequence

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crypto_trading.continuous_rebalance_engine import (
    ContinuousRebalanceConfig,
    backtest_continuous_target_weight,
)
from crypto_trading.strategies.vol_squeeze_funding_strategy import VolSqueezeFundingStrategy
from crypto_trading.strategies.vol_target_tsmom_strategy import VolTargetTSMOMStrategy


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

    def _sharpe_vec(arr: np.ndarray) -> np.ndarray:
        mu = np.nanmean(arr, axis=0)
        sd = np.nanstd(arr, axis=0, ddof=1)
        out = np.zeros_like(mu, dtype=float)
        valid = np.isfinite(mu) & np.isfinite(sd) & (sd > 1e-12)
        out[valid] = (mu[valid] / sd[valid]) * math.sqrt(365.0)
        return out

    overfit_cnt = 0
    total_cnt = 0
    for is_idx in combos:
        oos_idx = tuple(i for i in range(s) if i not in is_idx)
        is_arr = np.vstack([blocks[i] for i in is_idx])
        oos_arr = np.vstack([blocks[i] for i in oos_idx])
        is_sr = _sharpe_vec(is_arr)
        oos_sr = _sharpe_vec(oos_arr)
        best_j = int(np.argmax(is_sr))
        rank_oos = float(np.sum(oos_sr <= oos_sr[best_j])) / float(len(oos_sr))
        if rank_oos <= 0.5:
            overfit_cnt += 1
        total_cnt += 1
    return round(float(overfit_cnt) / float(max(1, total_cnt)), 4)


def rolling_worst_return_pct(daily: pd.Series, window_days: int = 90) -> float:
    s = pd.to_numeric(daily, errors="coerce").dropna()
    if len(s) < max(15, int(window_days)):
        return 0.0
    log_r = np.log1p(np.clip(s.to_numpy(dtype=float), -0.99, 10.0))
    cs = np.concatenate([[0.0], np.cumsum(log_r)])
    w = int(window_days)
    win_ret = np.expm1(cs[w:] - cs[:-w])
    return round(float(np.min(win_ret)) * 100.0, 3)


def _summarize_daily_series(daily: pd.Series) -> dict[str, float]:
    s = pd.to_numeric(daily, errors="coerce").dropna()
    if len(s) < 15:
        return {
            "net_return_pct": 0.0,
            "sharpe": 0.0,
            "max_dd_pct": 0.0,
            "ann_vol_pct": 0.0,
            "worst_90d_pct": 0.0,
            "days": int(len(s)),
        }
    eq = (1.0 + s).cumprod()
    peak = eq.cummax()
    dd = ((eq / peak) - 1.0).min()
    sd = float(s.std(ddof=1))
    mu = float(s.mean())
    sr = (mu / sd) * math.sqrt(365.0) if (math.isfinite(sd) and sd > 1e-12) else 0.0
    net_pct = (float(eq.iloc[-1]) - 1.0) * 100.0
    return {
        "net_return_pct": round(net_pct, 3),
        "sharpe": round(sr, 3),
        "max_dd_pct": round(abs(float(dd)) * 100.0, 3),
        "ann_vol_pct": round(sd * math.sqrt(365.0) * 100.0, 2) if math.isfinite(sd) else 0.0,
        "worst_90d_pct": rolling_worst_return_pct(s, 90),
        "days": int(len(s)),
    }


def compute_inverse_vol_weights(sleeve_daily: dict[str, pd.Series]) -> dict[str, float]:
    inv_v: dict[str, float] = {}
    for sym, ser in sleeve_daily.items():
        s = pd.to_numeric(ser, errors="coerce").dropna()
        sd = float(s.std(ddof=1)) if len(s) >= 15 else 0.0
        inv_v[sym] = (1.0 / sd) if (math.isfinite(sd) and sd > 1e-9) else 1.0
    tot = sum(inv_v.values())
    if tot <= 1e-12:
        n = max(1, len(sleeve_daily))
        return {k: round(1.0 / n, 4) for k in sleeve_daily}
    return {k: round(v / tot, 4) for k, v in inv_v.items()}


def combine_trend_sleeve(
    sleeve_daily: dict[str, pd.Series],
    xrp_daily: pd.Series | None = None,
    *,
    sleeve_weights: dict[str, float] | None = None,
    xrp_weight: float = 0.50,
) -> dict[str, Any]:
    if not sleeve_daily:
        return {"ok": False, "error": "empty_sleeve"}
    df = pd.DataFrame({k: pd.to_numeric(v, errors="coerce") for k, v in sleeve_daily.items()}).dropna(how="all").fillna(0.0)
    cols = list(df.columns)
    if sleeve_weights:
        raw_w = np.array([max(0.0, float(sleeve_weights.get(c, 0.0))) for c in cols], dtype=float)
    else:
        raw_w = np.ones(len(cols), dtype=float)
    w_sum = float(np.sum(raw_w))
    norm_w = (raw_w / w_sum) if w_sum > 1e-12 else np.full(len(cols), 1.0 / len(cols), dtype=float)
    sleeve_ret = pd.Series(df.to_numpy(dtype=float) @ norm_w, index=df.index)
    out: dict[str, Any] = {
        "ok": True,
        "sleeve_weights": {c: round(float(w), 4) for c, w in zip(cols, norm_w)},
        "sleeve_metrics": _summarize_daily_series(sleeve_ret),
    }
    if xrp_daily is not None and len(xrp_daily) >= 15:
        aligned = pd.concat([sleeve_ret.rename("sleeve"), pd.to_numeric(xrp_daily, errors="coerce").rename("xrp")], axis=1).dropna()
        if len(aligned) >= 15:
            corr = float(aligned["sleeve"].corr(aligned["xrp"]))
            corr = corr if math.isfinite(corr) else 0.0
            xw = max(0.0, min(1.0, float(xrp_weight)))
            port_ret = xw * aligned["xrp"] + (1.0 - xw) * aligned["sleeve"]
            out["corr_sleeve_vs_xrp"] = round(corr, 4)
            out["portfolio_metrics"] = _summarize_daily_series(port_ret)
    return out


def _avg_nominal_utilization(df: pd.DataFrame, strategy: VolTargetTSMOMStrategy) -> float:
    sig_df = strategy.generate_signals(df)
    sig = pd.to_numeric(sig_df.get("signal", 0.0), errors="coerce").fillna(0.0).abs()
    return round(float(sig.mean()), 4) if len(sig) else 0.0


def run_ablation(
    *,
    windows: Sequence[int] = (2000, 3500, 4400),
    target_vols: Sequence[float] = (0.25, 0.35, 0.45, 0.55),
    sleeve_symbols: Sequence[str] = ("ETHUSDT", "SUIUSDT", "LINKUSDT"),
    grid_lookbacks: Sequence[int] = (120, 180, 240, 360),
    grid_vol_windows: Sequence[int] = (60, 90, 120),
    out_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    from scripts.backtest_crypto_usdt_walkforward import (
        enrich_ohlcv_with_derivatives,
        fetch_binance_usdt_klines,
        fetch_funding_rate_history,
        fetch_open_interest_history,
        fetch_top_trader_ls_ratio,
        resolve_market_cache_dir,
    )

    cache_dir = resolve_market_cache_dir(ROOT)
    max_bars = max(int(w) for w in windows)
    btc_full = fetch_binance_usdt_klines("BTCUSDT", "4h", max_bars, cache_dir=cache_dir)
    data_map: dict[str, pd.DataFrame] = {}
    for sym in list(sleeve_symbols) + ["XRPUSDT"]:
        raw = fetch_binance_usdt_klines(sym, "4h", max_bars, cache_dir=cache_dir)
        f_df = fetch_funding_rate_history(sym, 500, cache_dir=cache_dir)
        oi_df = fetch_open_interest_history(sym, "5m", 500, cache_dir=cache_dir)
        ls_df = fetch_top_trader_ls_ratio(sym, "15m", 500, cache_dir=cache_dir)
        data_map[sym] = enrich_ohlcv_with_derivatives(raw, f_df, oi_df, ls_df)

    cfg = ContinuousRebalanceConfig(
        deadband=0.05,
        emergency_atr_mult=4.5,
        maker_fee=0.0002,
        taker_fee=0.0005,
        slippage=0.0001,
        max_weight=1.0,
        emergency_exit_cooldown_bars=2,
    )

    eth_sweep: dict[str, Any] = {}
    sleeve_sweep: dict[str, Any] = {}
    sleeve_invvol_sweep: dict[str, Any] = {}

    for w in windows:
        w_key = f"{int(w)}b"
        eth_sweep[w_key] = {}
        sleeve_sweep[w_key] = {}
        sleeve_invvol_sweep[w_key] = {}
        xrp_df = data_map["XRPUSDT"].tail(int(w)).copy()
        btc_slice = btc_full.tail(int(w)).copy()
        xrp_res = backtest_continuous_target_weight(
            xrp_df,
            VolSqueezeFundingStrategy(timeframe="4h"),
            config=cfg,
            fee_multiplier=2.0,
            btc_df=btc_slice,
            n_folds=4,
        )
        xrp_daily = xrp_res.get("daily_returns", pd.Series(dtype=float))

        for tv in target_vols:
            tv_key = f"tv_{tv:.2f}"
            per_sym_daily: dict[str, pd.Series] = {}
            per_sym_util: dict[str, float] = {}
            for sym in sleeve_symbols:
                sym_df = data_map[sym].tail(int(w)).copy()
                strat = VolTargetTSMOMStrategy(
                    timeframe="4h",
                    lookback_bars=240,
                    vol_window_bars=90,
                    target_ann_vol=float(tv),
                    max_leverage_scale=1.0,
                )
                res_1x = backtest_continuous_target_weight(sym_df, strat, config=cfg, fee_multiplier=1.0, n_folds=4)
                res_2x = backtest_continuous_target_weight(sym_df, strat, config=cfg, fee_multiplier=2.0, n_folds=4)
                util = _avg_nominal_utilization(sym_df, strat)
                per_sym_util[sym] = util
                d2x = res_2x.get("daily_returns", pd.Series(dtype=float))
                per_sym_daily[sym] = d2x
                if sym == "ETHUSDT":
                    eth_sweep[w_key][tv_key] = {
                        "net_1x_pct": round(float(res_1x.get("net_return_pct", 0.0)), 3),
                        "net_2x_pct": round(float(res_2x.get("net_return_pct", 0.0)), 3),
                        "sharpe_2x": round(float(res_2x.get("sharpe", 0.0)), 3),
                        "max_dd_2x_pct": round(float(res_2x.get("max_dd_pct", 0.0)), 3),
                        "worst_90d_pct": rolling_worst_return_pct(d2x, 90),
                        "folds_positive_2x": f"{int(res_2x.get('folds_positive', 0))}/{int(res_2x.get('folds_total', 4))}",
                        "avg_nominal_util": util,
                    }

            comb_eq = combine_trend_sleeve(per_sym_daily, xrp_daily=xrp_daily, xrp_weight=0.50)
            comb_eq["avg_sleeve_nominal_util"] = round(float(np.mean(list(per_sym_util.values()))), 4)
            sleeve_sweep[w_key][tv_key] = comb_eq

            iv_w = compute_inverse_vol_weights(per_sym_daily)
            comb_iv = combine_trend_sleeve(per_sym_daily, xrp_daily=xrp_daily, sleeve_weights=iv_w, xrp_weight=0.50)
            comb_iv["avg_sleeve_nominal_util"] = round(float(np.mean(list(per_sym_util.values()))), 4)
            sleeve_invvol_sweep[w_key][tv_key] = comb_iv

    grid_cols: list[pd.Series] = []
    for lb in grid_lookbacks:
        for vw in grid_vol_windows:
            leg_series: list[pd.Series] = []
            for sym in sleeve_symbols:
                sym_df = data_map[sym].tail(max_bars).copy()
                strat = VolTargetTSMOMStrategy(
                    timeframe="4h",
                    lookback_bars=int(lb),
                    vol_window_bars=int(vw),
                    target_ann_vol=0.35,
                    max_leverage_scale=1.0,
                )
                r2x = backtest_continuous_target_weight(sym_df, strat, config=cfg, fee_multiplier=2.0, n_folds=4)
                d2x = r2x.get("daily_returns", pd.Series(dtype=float))
                if len(d2x) >= 60:
                    leg_series.append(d2x)
            if len(leg_series) == len(sleeve_symbols):
                mat_df = pd.concat(leg_series, axis=1).dropna()
                if len(mat_df) >= 60:
                    grid_cols.append(mat_df.mean(axis=1).rename(f"lb{lb}_vw{vw}"))

    sleeve_grid_pbo = 1.0
    if len(grid_cols) >= 4:
        pbo_df = pd.concat(grid_cols, axis=1).dropna()
        if len(pbo_df) >= 64:
            sleeve_grid_pbo = compute_cscv_pbo(pbo_df.to_numpy(dtype=float), n_blocks=8)

    from crypto_trading.multi_symbol_runner import compute_covariance_risk_parity_weights
    cov_rp_sweep: dict[str, Any] = {}
    leg3_overlay: dict[str, Any] = {}
    leg3_daily_map: dict[str, pd.Series] = {}
    leg3_shadow_path = ROOT / "data_persistence" / "crypto_leg3_shadow_log.json"
    if leg3_shadow_path.is_file():
        try:
            l3_raw = json.loads(leg3_shadow_path.read_text(encoding="utf-8-sig"))
            strats_blk = l3_raw.get("strategies") if isinstance(l3_raw, dict) else {}
            if isinstance(strats_blk, dict):
                for sname in ("B_cs_momentum_reversal_1d_c0", "C_btc_resid_momentum_1d_c1"):
                    sblk = strats_blk.get(sname) or {}
                    hist = sblk.get("recent_30d_history") or []
                    if hist:
                        idx_d = pd.to_datetime([h["date"] for h in hist], utc=True)
                        leg3_daily_map[sname] = pd.Series([float(h.get("ret_m4_pct", 0.0)) / 100.0 for h in hist], index=idx_d)
        except Exception:
            leg3_daily_map = {}

    for w in windows:
        w_key = f"{int(w)}b"
        cov_rp_sweep[w_key] = {}
        xrp_df_c = data_map["XRPUSDT"].tail(int(w)).copy()
        btc_sl_c = btc_full.tail(int(w)).copy()
        def _ensure_dt_idx(frame: pd.DataFrame) -> pd.DataFrame:
            if isinstance(frame.index, pd.DatetimeIndex):
                return frame
            for tcol in ("timestamp", "Timestamp", "open_time", "datetime", "date", "time"):
                if tcol in frame.columns:
                    ts_raw = frame[tcol]
                    if pd.api.types.is_numeric_dtype(ts_raw):
                        dt_idx = pd.to_datetime(ts_raw, unit="ms", utc=True)
                    else:
                        dt_idx = pd.to_datetime(ts_raw, utc=True)
                    out_f = frame.copy()
                    out_f.index = dt_idx
                    return out_f
            return frame

        xrp_df_c = _ensure_dt_idx(xrp_df_c)
        btc_sl_c = _ensure_dt_idx(btc_sl_c)
        xrp_sig_df = VolSqueezeFundingStrategy(timeframe="4h", decouple_vol_sizing=True).generate_signals(xrp_df_c, btc_df=btc_sl_c)
        ret_cols: dict[str, pd.Series] = {"XRPUSDT": pd.to_numeric(xrp_df_c["Close"], errors="coerce").pct_change().fillna(0.0)}
        sig_cols: dict[str, pd.Series] = {"XRPUSDT": pd.to_numeric(xrp_sig_df["raw_signal"], errors="coerce").fillna(0.0)}
        for sym in sleeve_symbols:
            sdf_c = _ensure_dt_idx(data_map[sym].tail(int(w)).copy())
            s_out = VolTargetTSMOMStrategy(timeframe="4h", lookback_bars=240, vol_window_bars=90, target_ann_vol=0.35, decouple_vol_sizing=True).generate_signals(sdf_c)
            ret_cols[sym] = pd.to_numeric(sdf_c["Close"], errors="coerce").pct_change().fillna(0.0)
            sig_cols[sym] = pd.to_numeric(s_out["raw_signal"], errors="coerce").fillna(0.0)
        rets_4 = pd.DataFrame(ret_cols).dropna()
        sigs_4 = pd.DataFrame(sig_cols).reindex(rets_4.index).fillna(0.0)
        fee_rt_2x = 2.0 * (0.0002 + 0.0001)
        for pair_label, pair_syms in (("2leg_eth_xrp", ["ETHUSDT", "XRPUSDT"]), ("4leg_cov_rp", list(sleeve_symbols) + ["XRPUSDT"])):
            cov_rp_sweep[w_key][pair_label] = {}
            for tv in (0.25, 0.35, 0.45):
                tv_key = f"tv_{tv:.2f}"
                sub_r = rets_4[pair_syms]
                sub_s = sigs_4[pair_syms]
                prev_w = {s: 0.0 for s in pair_syms}
                bar_rets = []
                utils = []
                for i in range(90, len(sub_r)):
                    if i % 6 == 0:
                        cur_sig = {s: float(sub_s.iloc[i - 1][s]) for s in pair_syms}
                        win_r = sub_r.iloc[max(0, i - 240):i]
                        tgt_w = compute_covariance_risk_parity_weights(
                            win_r,
                            cur_sig,
                            target_portfolio_vol=float(tv),
                            bars_per_year=2190.0,
                            ewma_halflife_bars=90,
                            shrinkage_alpha=0.25,
                            max_gross_leverage=1.5,
                        )
                        to = sum(abs(tgt_w[s] - prev_w[s]) for s in pair_syms)
                        cost = to * fee_rt_2x
                        prev_w = tgt_w
                    else:
                        cost = 0.0
                    gross_r = sum(prev_w[s] * float(sub_r.iloc[i][s]) for s in pair_syms)
                    bar_rets.append(gross_r - cost)
                    utils.append(sum(abs(prev_w[s]) for s in pair_syms))
                if bar_rets:
                    br_s = pd.Series(bar_rets, index=sub_r.index[90:])
                    d_s = (1.0 + br_s).resample("1D").prod() - 1.0
                    d_metrics = _summarize_daily_series(d_s)
                    d_metrics["avg_notional_util"] = round(float(np.mean(utils)), 4)
                    cov_rp_sweep[w_key][pair_label][tv_key] = d_metrics
                    if w == max_bars and pair_label == "4leg_cov_rp" and abs(tv - 0.35) < 1e-6 and leg3_daily_map:
                        for l3_name, l3_ser in leg3_daily_map.items():
                            d_idx = d_s.copy()
                            if d_idx.index.tz is None:
                                d_idx.index = d_idx.index.tz_localize("UTC")
                            else:
                                d_idx.index = d_idx.index.tz_convert("UTC")
                            al = pd.concat([d_idx.rename("base"), l3_ser.rename("l3")], axis=1).dropna()
                            if len(al) >= 15:
                                blend = 0.80 * al["base"] + 0.20 * al["l3"]
                                leg3_overlay[l3_name] = {
                                    "aligned_days": int(len(al)),
                                    "corr_vs_4leg": round(float(al["base"].corr(al["l3"])), 4),
                                    "base_metrics": _summarize_daily_series(al["base"]),
                                    "blend_80_20_metrics": _summarize_daily_series(blend),
                                }

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "live_order_entry_approved": False,
        "windows": [int(w) for w in windows],
        "target_vols": [float(tv) for tv in target_vols],
        "sleeve_symbols": list(sleeve_symbols),
        "sleeve_param_grid_cscv_pbo": sleeve_grid_pbo,
        "sleeve_param_grid_variants": len(grid_cols),
        "eth_sweep": eth_sweep,
        "trend_sleeve_equal_weight_vs_xrp": sleeve_sweep,
        "trend_sleeve_inverse_vol_vs_xrp": sleeve_invvol_sweep,
        "decoupled_covariance_risk_parity_2x": cov_rp_sweep,
        "leg3_overlay_recent_aligned": leg3_overlay,
    }
    target = out_path or (ROOT / "data_persistence" / "vt_tsmom_sleeve_ablation.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="P544 VT_TSMOM Grid PBO & 3-Coin Trend Sleeve Ablation")
    parser.add_argument("--windows", nargs="+", type=int, default=[2000, 3500, 4400])
    parser.add_argument("--target-vols", nargs="+", type=float, default=[0.25, 0.35, 0.45, 0.55])
    parser.add_argument("--out", default=str(ROOT / "data_persistence" / "vt_tsmom_sleeve_ablation.json"))
    args = parser.parse_args()
    res = run_ablation(windows=args.windows, target_vols=args.target_vols, out_path=pathlib.Path(args.out))
    print(json.dumps({"ok": True, "grid_pbo": res["sleeve_param_grid_cscv_pbo"], "variants": res["sleeve_param_grid_variants"], "out": args.out}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
