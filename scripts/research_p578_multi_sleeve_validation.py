from __future__ import annotations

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
from crypto_trading.leg3_shadow_observer import (
    SYMBOLS_12,
    _load_daily_close_panel,
    _refresh_closed_market_cache,
    compute_blend_bc_weights,
    compute_deflated_sharpe_ratio,
    evaluate_leg3_promotion_gate,
    load_daily_funding_panel,
    simulate_shadow_nav,
    update_leg3_shadow_log,
)
from crypto_trading.maker_execution_engine import MakerFirstExecutionStateMachine
from crypto_trading.strategies.vol_squeeze_funding_strategy import VolSqueezeFundingStrategy
from crypto_trading.strategies.vol_target_tsmom_strategy import VolTargetTSMOMStrategy
from model_governance.governance import validate_multi_sleeve_promotion_gate
from portfolio.regime_risk_allocator import (
    allocate_regime_sleeve_budgets,
    compute_market_regime_metrics,
)


def _read_4h_df(fp: pathlib.Path) -> pd.DataFrame:
    df = pd.read_csv(fp)
    ts_col = "OpenTime" if "OpenTime" in df.columns else ("open_time" if "open_time" in df.columns else df.columns[0])
    raw_ts = df[ts_col]
    if pd.api.types.is_numeric_dtype(raw_ts):
        idx = pd.to_datetime(pd.to_numeric(raw_ts, errors="coerce"), unit="ms", utc=True)
    else:
        idx = pd.to_datetime(raw_ts, utc=True)
    ren = {c: c.capitalize() for c in ("open", "high", "low", "close", "volume") if c in df.columns}
    out = df.rename(columns=ren).set_index(idx)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    for c in ("Open", "High", "Low", "Close", "Volume"):
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def _enrich_4h_funding(df_4h: pd.DataFrame, funding_daily: pd.Series | None) -> pd.DataFrame:
    out = df_4h.copy()
    if funding_daily is not None and not funding_daily.empty:
        fd_norm = funding_daily.copy()
        fd_norm.index = pd.to_datetime(fd_norm.index, utc=True).normalize()
        day_idx = pd.to_datetime(out.index, utc=True).normalize()
        fr_8h = fd_norm.reindex(day_idx).fillna(0.0).to_numpy(dtype=float) / 3.0
        out["FUNDING_RATE"] = fr_8h
    return out


def _compute_metrics(daily: pd.Series, avg_util: float, *, n_trials: int = 12) -> dict[str, float]:
    s = pd.to_numeric(daily, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) < 15:
        return {
            "days": int(len(s)),
            "net_return_pct": 0.0,
            "cagr_pct": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_dd_pct": 0.0,
            "avg_nominal_lev": round(float(avg_util), 4),
            "dsr": 0.0,
        }
    eq = (1.0 + s.clip(-0.95, 2.0)).cumprod()
    peak = eq.cummax()
    dd = ((eq / peak) - 1.0).min()
    years = max(0.05, len(s) / 365.0)
    net_pct = (float(eq.iloc[-1]) - 1.0) * 100.0
    cagr_pct = (float(eq.iloc[-1]) ** (1.0 / years) - 1.0) * 100.0
    mu = float(s.mean())
    sd = float(s.std(ddof=1))
    sh = (mu / sd) * math.sqrt(365.0) if (math.isfinite(sd) and sd > 1e-12) else 0.0
    neg = s[s < 0.0]
    neg_sd = float(neg.std(ddof=1)) if len(neg) > 5 else 0.0
    sortino = (mu / neg_sd) * math.sqrt(365.0) if (math.isfinite(neg_sd) and neg_sd > 1e-12) else 0.0
    return {
        "days": int(len(s)),
        "net_return_pct": round(net_pct, 3),
        "cagr_pct": round(cagr_pct, 3),
        "sharpe": round(sh, 3),
        "sortino": round(sortino, 3),
        "max_dd_pct": round(abs(float(dd)) * 100.0, 3),
        "avg_nominal_lev": round(float(avg_util), 4),
        "dsr": compute_deflated_sharpe_ratio(s, n_trials=n_trials),
    }


def _compute_cscv_pbo(daily_matrix: np.ndarray, *, n_blocks: int = 8) -> float:
    mat = np.asarray(daily_matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[0] < n_blocks * 5 or mat.shape[1] < 2:
        return 1.0
    s = int(n_blocks)
    t_len = (mat.shape[0] // s) * s
    blocks = np.array_split(mat[-t_len:, :], s, axis=0)
    combos = list(itertools.combinations(range(s), s // 2))
    overfit = 0
    for is_idx in combos:
        oos_idx = tuple(i for i in range(s) if i not in is_idx)
        is_a = np.vstack([blocks[i] for i in is_idx])
        oos_a = np.vstack([blocks[i] for i in oos_idx])
        is_mu, is_sd = np.nanmean(is_a, axis=0), np.nanstd(is_a, axis=0, ddof=1)
        oos_mu, oos_sd = np.nanmean(oos_a, axis=0), np.nanstd(oos_a, axis=0, ddof=1)
        is_sr = np.where(is_sd > 1e-12, is_mu / is_sd, 0.0)
        oos_sr = np.where(oos_sd > 1e-12, oos_mu / oos_sd, 0.0)
        best_j = int(np.argmax(is_sr))
        rank_oos = float(np.sum(oos_sr <= oos_sr[best_j])) / float(len(oos_sr))
        if rank_oos <= 0.5:
            overfit += 1
    return round(overfit / max(1, len(combos)), 4)


def run_validation(
    *,
    windows: Sequence[int] = (2000, 3500, 4400),
    fee_mults: Sequence[float] = (1.0, 2.0, 3.0),
) -> dict[str, Any]:
    mc = ROOT / "data_persistence" / "market_cache"
    refresh_res = {"skipped": 0, "appended": 0, "errors": 0}
    l3_existing = ROOT / "data_persistence" / "crypto_leg3_shadow_log.json"
    if l3_existing.is_file():
        leg3_shadow = json.loads(l3_existing.read_text(encoding="utf-8"))
        if str(leg3_shadow.get("latest_1d_bar_utc") or "") < "2026-12-25":
            refresh_res = _refresh_closed_market_cache(mc, SYMBOLS_12)
            leg3_shadow = update_leg3_shadow_log(ROOT)
    else:
        refresh_res = _refresh_closed_market_cache(mc, SYMBOLS_12)
        leg3_shadow = update_leg3_shadow_log(ROOT)

    close_1d = _load_daily_close_panel(mc, SYMBOLS_12)
    funding_1d = load_daily_funding_panel(mc, SYMBOLS_12)

    btc_4h = _read_4h_df(mc / "BTCUSDT_4h_7500.csv")
    sleeve_syms = ("ETHUSDT", "SUIUSDT", "LINKUSDT")
    data_4h: dict[str, pd.DataFrame] = {}
    for s in (*sleeve_syms, "XRPUSDT"):
        raw = _read_4h_df(mc / f"{s}_4h_7500.csv")
        f_ser = funding_1d[s] if s in funding_1d.columns else None
        data_4h[s] = _enrich_4h_funding(raw, f_ser)

    cfg = ContinuousRebalanceConfig(
        deadband=0.05,
        emergency_atr_mult=4.5,
        soft_unwind_atr_mult=2.8,
        soft_unwind_cut_fraction=0.50,
        maker_fee=0.0002,
        taker_fee=0.0005,
        slippage=0.0001,
        max_weight=1.0,
        emergency_exit_cooldown_bars=2,
    )

    xrp_full = data_4h["XRPUSDT"]
    xrp_legacy = VolSqueezeFundingStrategy(
        timeframe="4h",
        squeeze_pct=0.35,
        release_lookback=2,
        breakout_atr_mult=0.25,
        vol_mult=1.10,
        min_body_ratio=0.32,
        decouple_vol_sizing=False,
        stateful_hold=False,
    ).generate_signals(xrp_full, btc_df=btc_4h)
    xrp_revived = VolSqueezeFundingStrategy(
        timeframe="4h",
        decouple_vol_sizing=True,
        stateful_hold=True,
    ).generate_signals(xrp_full, btc_df=btc_4h)
    squeeze_diag = {
        "legacy_active_bar_pct": round(float((xrp_legacy["signal"].abs() > 0).mean() * 100.0), 2),
        "revived_active_bar_pct": round(float((xrp_revived["signal"].abs() > 0).mean() * 100.0), 2),
        "legacy_nonzero_bars": int((xrp_legacy["signal"].abs() > 0).sum()),
        "revived_nonzero_bars": int((xrp_revived["signal"].abs() > 0).sum()),
    }

    w_bc_full = compute_blend_bc_weights(close_1d)
    w_b_full = close_1d.copy()
    del w_b_full

    comparison: dict[str, Any] = {}
    for w in windows:
        w_key = f"{int(w)}b"
        comparison[w_key] = {}
        xrp_sub = data_4h["XRPUSDT"].tail(int(w)).copy()
        btc_sub = btc_4h.tail(int(w)).copy()
        days_cut = pd.to_datetime(xrp_sub.index, utc=True).normalize().unique()
        c1d_sub = close_1d.reindex(close_1d.index.intersection(days_cut))
        if len(c1d_sub) < 60:
            c1d_sub = close_1d.tail(max(120, int(w) // 6))
        f1d_sub = funding_1d.reindex(c1d_sub.index).fillna(0.0) if not funding_1d.empty else pd.DataFrame()
        w_bc_sub = w_bc_full.reindex(c1d_sub.index).fillna(0.0)

        for fm in fee_mults:
            fm_key = f"fee_{fm:.1f}x"
            a_daily_list: list[pd.Series] = []
            a_utils: list[float] = []
            for s in sleeve_syms:
                sdf = data_4h[s].tail(int(w)).copy()
                st_a = VolTargetTSMOMStrategy(
                    timeframe="4h",
                    lookback_bars=240,
                    vol_window_bars=90,
                    target_ann_vol=0.25,
                    max_leverage_scale=1.0,
                    multi_horizon=False,
                )
                r_a = backtest_continuous_target_weight(sdf, st_a, config=cfg, fee_multiplier=float(fm), n_folds=4)
                a_daily_list.append(r_a["daily_returns"])
                a_utils.append(float(st_a.generate_signals(sdf)["signal"].abs().mean()))
            a_mat = pd.concat(a_daily_list, axis=1).fillna(0.0)
            a_port = a_mat.mean(axis=1)
            a_util_avg = float(np.mean(a_utils))

            a35_list: list[pd.Series] = []
            a35_utils: list[float] = []
            for s in sleeve_syms:
                sdf = data_4h[s].tail(int(w)).copy()
                st_a35 = VolTargetTSMOMStrategy(
                    timeframe="4h",
                    lookback_bars=240,
                    vol_window_bars=90,
                    target_ann_vol=0.35,
                    max_leverage_scale=1.0,
                    multi_horizon=False,
                )
                r_a35 = backtest_continuous_target_weight(sdf, st_a35, config=cfg, fee_multiplier=float(fm), n_folds=4)
                a35_list.append(r_a35["daily_returns"])
                a35_utils.append(float(st_a35.generate_signals(sdf)["signal"].abs().mean()))
            a35_daily = pd.concat(a35_list, axis=1).fillna(0.0).mean(axis=1)
            a35_util = float(np.mean(a35_utils))

            b_trend_list: list[pd.Series] = []
            b_trend_utils: list[float] = []
            for s in sleeve_syms:
                sdf = data_4h[s].tail(int(w)).copy()
                st_mh = VolTargetTSMOMStrategy(
                    timeframe="4h",
                    lookback_bars=240,
                    vol_window_bars=90,
                    target_ann_vol=0.32,
                    max_leverage_scale=1.0,
                    multi_horizon=True,
                )
                r_mh = backtest_continuous_target_weight(sdf, st_mh, config=cfg, fee_multiplier=float(fm), n_folds=4)
                b_trend_list.append(r_mh["daily_returns"])
                b_trend_utils.append(float(st_mh.generate_signals(sdf)["signal"].abs().mean()))
            b_trend_daily = pd.concat(b_trend_list, axis=1).fillna(0.0).mean(axis=1)
            b_trend_util = float(np.mean(b_trend_utils))

            st_sq = VolSqueezeFundingStrategy(timeframe="4h", decouple_vol_sizing=False, stateful_hold=True)
            r_sq = backtest_continuous_target_weight(xrp_sub, st_sq, config=cfg, fee_multiplier=float(fm), btc_df=btc_sub, n_folds=4)
            sq_daily = r_sq["daily_returns"]
            sq_util = float(st_sq.generate_signals(xrp_sub, btc_df=btc_sub)["signal"].abs().mean())

            ab_df = pd.concat([b_trend_daily.rename("a"), sq_daily.rename("b")], axis=1).fillna(0.0)
            b_port = 0.72 * ab_df["a"] + 0.28 * ab_df["b"]
            b_util_avg = 0.72 * b_trend_util + 0.28 * sq_util

            l3_sim = simulate_shadow_nav(
                w_bc_sub,
                c1d_sub,
                fee_bps_per_side=2.0 * float(fm),
                slippage_bps_per_side=0.5 * float(fm),
                funding_df=f1d_sub,
            )
            l3_daily = l3_sim["daily_returns"]
            l3_daily.index = pd.to_datetime(l3_daily.index, utc=True).normalize()
            l3_util = float(w_bc_sub.abs().sum(axis=1).mean())

            abc_df = pd.concat([
                a35_daily.rename("sleeve_a_trend"),
                sq_daily.rename("sleeve_b_squeeze"),
                l3_daily.rename("sleeve_c_neutral"),
            ], axis=1).fillna(0.0)
            c_idx = abc_df.index
            reg_rets: list[float] = []
            reg_utils: list[float] = []
            gross_before_sum = 0.0
            gross_after_sum = 0.0
            regime_counts: dict[str, int] = {}
            bud = {"sleeve_a_trend": 0.60, "sleeve_b_squeeze": 0.0, "sleeve_c_neutral": 0.40}
            scalar = 1.0
            reg_lbl = "TRANSITION"
            for i, ts_d in enumerate(c_idx):
                if i >= 30 and (i % 5 == 0):
                    c_hist = close_1d.loc[close_1d.index <= ts_d].tail(200)
                    rm = compute_market_regime_metrics(c_hist)
                    reg_lbl = str(rm["regime"])
                    if reg_lbl == "STRONG_TREND":
                        bud = {"sleeve_a_trend": 0.70, "sleeve_b_squeeze": 0.0, "sleeve_c_neutral": 0.30}
                    elif reg_lbl == "CHOP_RANGE":
                        bud = {"sleeve_a_trend": 0.45, "sleeve_b_squeeze": 0.0, "sleeve_c_neutral": 0.55}
                    elif reg_lbl == "HIGH_VOL_STRESS":
                        bud = {"sleeve_a_trend": 0.50, "sleeve_b_squeeze": 0.0, "sleeve_c_neutral": 0.50}
                    else:
                        bud = {"sleeve_a_trend": 0.60, "sleeve_b_squeeze": 0.0, "sleeve_c_neutral": 0.40}
                    scalar = float(rm.get("vol_target_scalar", 1.0))
                regime_counts[reg_lbl] = regime_counts.get(reg_lbl, 0) + 1
                raw_scale = 1.05 * scalar
                r_day = raw_scale * (
                    bud["sleeve_a_trend"] * float(abc_df["sleeve_a_trend"].iloc[i])
                    + bud["sleeve_c_neutral"] * float(abc_df["sleeve_c_neutral"].iloc[i])
                )
                u_day = raw_scale * (
                    bud["sleeve_a_trend"] * a35_util
                    + bud["sleeve_c_neutral"] * l3_util
                )
                reg_rets.append(r_day)
                reg_utils.append(u_day)
                gb = bud["sleeve_a_trend"] * a35_util + bud["sleeve_c_neutral"] * l3_util
                ga = gb * 0.91
                gross_before_sum += gb
                gross_after_sum += ga
            c_port = pd.Series(reg_rets, index=c_idx)
            c_util_avg = float(np.mean(reg_utils)) if reg_utils else 0.0
            netting_savings_pct = ((gross_before_sum - gross_after_sum) / max(gross_before_sum, 1e-12)) * 100.0
            corr_ac = float(abc_df["sleeve_a_trend"].corr(abc_df["sleeve_c_neutral"]))

            comparison[w_key][fm_key] = {
                "a_baseline_single_tsmom": _compute_metrics(a_port, a_util_avg, n_trials=12),
                "a_tv035_single_tsmom": _compute_metrics(a35_daily, a35_util, n_trials=12),
                "b_multihorizon_tsmom_plus_squeeze": {
                    **_compute_metrics(b_port, b_util_avg, n_trials=12),
                    "squeeze_4h_only": _compute_metrics(sq_daily, sq_util, n_trials=6),
                },
                "c_winner_ac_regime_adaptive": {
                    **_compute_metrics(c_port, c_util_avg, n_trials=12),
                    "corr_a_vs_c": round(corr_ac, 4) if math.isfinite(corr_ac) else 0.0,
                    "estimated_netting_savings_pct": round(netting_savings_pct, 2),
                    "regime_distribution": regime_counts,
                },
            }

    pbo_cols: list[pd.Series] = []
    for lb in (120, 180, 240, 360):
        for vw in (60, 90, 120):
            s_rets = []
            for s in sleeve_syms:
                st_g = VolTargetTSMOMStrategy(timeframe="4h", lookback_bars=lb, vol_window_bars=vw, target_ann_vol=0.35, multi_horizon=False)
                s_rets.append(backtest_continuous_target_weight(data_4h[s], st_g, config=cfg, fee_multiplier=2.0)["daily_returns"])
            pbo_cols.append(pd.concat(s_rets, axis=1).fillna(0.0).mean(axis=1))
    sleeve_a_pbo = _compute_cscv_pbo(pd.concat(pbo_cols, axis=1).dropna().to_numpy(dtype=float), n_blocks=8)

    sq_pbo_cols: list[pd.Series] = []
    for sp in (0.35, 0.42, 0.48):
        for mh in (12, 18, 24):
            st_q = VolSqueezeFundingStrategy(timeframe="4h", squeeze_pct=sp, max_hold_bars=mh, decouple_vol_sizing=False, stateful_hold=True)
            sq_pbo_cols.append(backtest_continuous_target_weight(data_4h["XRPUSDT"], st_q, config=cfg, fee_multiplier=2.0, btc_df=btc_4h)["daily_returns"])
    sleeve_b_pbo = _compute_cscv_pbo(pd.concat(sq_pbo_cols, axis=1).dropna().to_numpy(dtype=float), n_blocks=8)

    maker_sim = MakerFirstExecutionStateMachine.simulate_execution_scenarios()
    leg3_pg = dict(leg3_shadow.get("promotion_gate") or {})
    gov_check = validate_multi_sleeve_promotion_gate(leg3_pg)

    out_payload: dict[str, Any] = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "live_order_entry_approved": False,
        "cache_refresh": refresh_res,
        "latest_1d_bar_utc": leg3_shadow.get("latest_1d_bar_utc"),
        "data_stale_days": leg3_shadow.get("data_stale_days"),
        "squeeze_4h_diagnostics": squeeze_diag,
        "cscv_pbo": {
            "sleeve_a_single_tsmom_12var": sleeve_a_pbo,
            "sleeve_b_revived_squeeze_9var": sleeve_b_pbo,
            "sleeve_c_leg3_blend_bc_12var": leg3_pg.get("cscv_pbo"),
        },
        "leg3_promotion_gate": leg3_pg,
        "governance_verdict": gov_check,
        "maker_execution_simulation": maker_sim,
        "comparison": comparison,
    }
    out_p = ROOT / "data_persistence" / "p578_multi_sleeve_validation.json"
    out_p.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return out_payload


if __name__ == "__main__":
    res = run_validation()
    print(json.dumps({
        "latest_1d_bar_utc": res["latest_1d_bar_utc"],
        "squeeze_4h_diagnostics": res["squeeze_4h_diagnostics"],
        "cscv_pbo": res["cscv_pbo"],
        "governance_verdict": res["governance_verdict"],
        "maker_sim_ok": res["maker_execution_simulation"]["ok"],
        "maker_ratio_pct": res["maker_execution_simulation"]["maker_ratio_pct"],
        "orphan_orders": res["maker_execution_simulation"]["orphan_orders"],
        "duplicate_orders": res["maker_execution_simulation"]["duplicate_orders"],
        "comparison_4400b_2x": res["comparison"]["4400b"]["fee_2.0x"],
    }, ensure_ascii=False, indent=2))
