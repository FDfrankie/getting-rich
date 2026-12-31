"""BRAIN-style Multi-Fold Historical Pre-Judgment Gate for Crypto Strategies (P66).

Before deploying or switching a crypto strategy/symbol/timeframe live or in paper mode,
this module evaluates the candidate on both Full Walk-Forward OOS and N chronological
disjoint historical folds using the same causal 2bps Maker penetration simulator.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import pathlib
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping

import pandas as pd

from crypto_trading.strategies.conditional_prob_rl_strategy import ConditionalProbRLStrategy
from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy
from crypto_trading.strategies.fib_condprob_kline_strategy import FibCondProbKLineStrategy
from crypto_trading.strategies.institutional_alpha_router import InstitutionalAlphaRouter
from crypto_trading.strategies.regime_adaptive_router import RegimeAdaptiveRouter
from crypto_trading.strategies.vol_squeeze_funding_strategy import VolSqueezeFundingStrategy
from crypto_trading.strategies.vol_target_tsmom_strategy import VolTargetTSMOMStrategy
from scripts.backtest_crypto_usdt_walkforward import WalkForwardMetrics, simulate_walkforward_oos

TZ_TAIPEI = timezone(timedelta(hours=8))


def _normalize_symbol_key(symbol: Any) -> str:
    return str(symbol or "").upper().replace("/", "").replace("-", "").replace("_", "").split(":")[0].strip()


@dataclass
class FoldPreJudgeResult:
    fold_index: int
    bars_oos: int
    trades: int
    win_rate_pct: float
    net_return_pct: float
    profit_factor: float
    sharpe_annualized: float
    max_drawdown_pct: float
    positive: bool


@dataclass
class PreJudgeReport:
    strategy_name: str
    symbol: str
    timeframe: str
    execution_mode: str
    full_trades: int
    full_win_rate_pct: float
    full_net_return_pct: float
    full_profit_factor: float
    full_sharpe: float
    full_max_drawdown_pct: float
    full_buy_hold_pct: float
    full_gate_passed: bool
    folds_positive: int
    folds_total: int
    fold_consistency: float
    crypto_fitness: float
    verdict: str
    reasons: list[str]
    folds: list[FoldPreJudgeResult]


def compute_crypto_fitness(metrics: WalkForwardMetrics) -> float:
    """Compute a BRAIN-inspired risk-adjusted fitness score from OOS backtest metrics."""
    try:
        net_ret = float(metrics.net_return_pct)
        sharpe = float(metrics.sharpe_annualized)
        max_dd = float(metrics.max_drawdown_pct)
        pf = float(metrics.profit_factor)
    except (TypeError, ValueError):
        return 0.0
    if not (math.isfinite(net_ret) and math.isfinite(sharpe) and math.isfinite(max_dd) and math.isfinite(pf)):
        return 0.0
    if metrics.trades <= 0 or net_ret <= 0.0 or sharpe <= 0.0:
        return round(min(0.0, sharpe * 0.25), 3)
    ret_dd_ratio = max(0.0, net_ret) / max(1.0, max_dd)
    pf_factor = min(3.0, max(0.5, pf)) / 1.5
    fitness = sharpe * math.sqrt(ret_dd_ratio) * pf_factor
    return round(fitness, 3) if math.isfinite(fitness) else 0.0


def compute_risk_parity_portfolio(
    profile_returns: dict[str, pd.Series],
    *,
    periods_per_year: float = 365.0,
    use_shrinkage_sharpe: bool = True,
    shrinkage_k: float = 180.0,
    max_single_weight: float = 0.65,
    profile_trades: Mapping[str, int] | None = None,
    min_active_trades_ref: float = 60.0,
) -> dict[str, Any]:
    if not profile_returns:
        return {
            "ok": False,
            "error": "NO_PROMOTE_RETURNS",
            "profiles": [],
            "weights": {},
            "correlation_matrix": {},
            "portfolio_sharpe": 0.0,
            "portfolio_net_return_pct": 0.0,
            "portfolio_max_dd_pct": 0.0,
            "worst_month_dd_pct": 0.0,
        }
    import numpy as _np
    df_r = pd.DataFrame({k: pd.to_numeric(v, errors="coerce").replace([_np.inf, -_np.inf], _np.nan).fillna(0.0) for k, v in profile_returns.items()}).replace([_np.inf, -_np.inf], _np.nan).fillna(0.0)
    cols = list(df_r.columns)
    n_bars = len(df_r)
    stds = {c: float(df_r[c].std(ddof=1)) if n_bars > 1 else 0.0 for c in cols}
    shrunk_sh: dict[str, float] = {}
    active_bars_map: dict[str, int] = {}
    trade_conf_map: dict[str, float] = {}
    raw_score: dict[str, float] = {}
    try:
        eff_ppy = float(periods_per_year)
    except (TypeError, ValueError):
        eff_ppy = 365.0
    if not math.isfinite(eff_ppy) or eff_ppy <= 0.0:
        eff_ppy = 365.0
    try:
        eff_shrink_k = float(shrinkage_k)
    except (TypeError, ValueError):
        eff_shrink_k = 180.0
    if not math.isfinite(eff_shrink_k) or eff_shrink_k < 1.0:
        eff_shrink_k = 180.0
    try:
        eff_ref_trades = float(min_active_trades_ref)
    except (TypeError, ValueError):
        eff_ref_trades = 60.0
    ref_trades = max(1.0, eff_ref_trades) if math.isfinite(eff_ref_trades) else 60.0
    try:
        eff_max_w = float(max_single_weight)
    except (TypeError, ValueError):
        eff_max_w = 0.65
    if not math.isfinite(eff_max_w) or eff_max_w <= 0.0 or eff_max_w >= 1.0:
        eff_max_w = 0.65
    for c in cols:
        col_s = df_r[c]
        s = stds[c]
        active_mask = col_s.abs() > 1e-12
        active_cnt = int(active_mask.sum())
        active_bars_map[c] = active_cnt
        t_conf = 1.0
        if isinstance(profile_trades, Mapping) and c in profile_trades:
            try:
                t_val = max(0.0, float(profile_trades[c]))
                t_conf = min(1.0, math.sqrt(max(1.0, t_val) / ref_trades)) if t_val > 0.0 else 0.1
            except (TypeError, ValueError):
                t_conf = 1.0
        trade_conf_map[c] = round(float(t_conf), 4)
        if not math.isfinite(s) or s <= 1e-12 or active_cnt <= 0:
            shrunk_sh[c] = 0.0
            raw_score[c] = 0.0
            continue
        eff_std = s
        if 3 <= active_cnt < n_bars:
            active_std = float(col_s[active_mask].std(ddof=1))
            if math.isfinite(active_std) and active_std > 1e-12:
                eff_std = max(s, active_std * math.sqrt(float(active_cnt) / float(n_bars)), active_std * 0.50)
        shrink_factor = float(active_cnt) / (float(active_cnt) + eff_shrink_k)
        sample_sh = (float(col_s.mean()) / eff_std) * math.sqrt(eff_ppy)
        ss = sample_sh * shrink_factor * t_conf
        shrunk_sh[c] = round(float(ss), 3) if math.isfinite(ss) else 0.0
        if use_shrinkage_sharpe:
            sh_mult = max(0.05, max(0.0, ss)) if math.isfinite(ss) else 0.05
            cand_score = (sh_mult * t_conf) / eff_std
        else:
            cand_score = t_conf / eff_std
        raw_score[c] = cand_score if (math.isfinite(cand_score) and cand_score > 0.0) else 0.0
    score_sum = sum(raw_score.values())
    if math.isfinite(score_sum) and score_sum > 0.0:
        weights = {c: raw_score[c] / score_sum for c in cols}
    else:
        weights = {c: 1.0 / len(cols) for c in cols}
    if len(cols) >= 2 and 0.0 < eff_max_w < 1.0:
        cap = max(eff_max_w, 1.0 / len(cols))
        for _ in range(10):
            over = [c for c in cols if weights[c] > cap + 1e-9]
            if not over:
                break
            excess = sum(weights[c] - cap for c in over)
            for c in over:
                weights[c] = cap
            under = [c for c in cols if weights[c] < cap - 1e-9]
            under_sum = sum(weights[c] for c in under)
            if not under or under_sum <= 1e-12:
                break
            for c in under:
                weights[c] += excess * (weights[c] / under_sum)
        w_tot = sum(weights.values())
        if w_tot > 0.0:
            weights = {c: weights[c] / w_tot for c in cols}
    w_vec = _np.array([weights[c] for c in cols], dtype=_np.float64)
    port_r = pd.Series(df_r.to_numpy(dtype=_np.float64) @ w_vec, index=df_r.index)
    port_r_clipped = port_r.clip(-0.95, 2.0)
    eq = (1.0 + port_r_clipped).cumprod()
    peak = eq.cummax()
    dd = (peak - eq) / peak.replace(0.0, _np.nan)
    p_std = float(port_r.std(ddof=1)) if len(port_r) > 1 else 0.0
    p_sh = (float(port_r.mean()) / p_std) * math.sqrt(eff_ppy) if p_std > 1e-12 else 0.0
    worst_month_dd = 0.0
    if isinstance(df_r.index, pd.DatetimeIndex) and len(port_r_clipped) > 0:
        m_ret = (1.0 + port_r_clipped).resample("ME").prod() - 1.0
        if len(m_ret) > 0:
            worst_month_dd = round(float(min(0.0, float(m_ret.min())) * 100.0), 3)
    corr_mat = df_r.corr().fillna(0.0).round(3).to_dict() if len(cols) >= 2 else ({cols[0]: {cols[0]: 1.0}} if cols else {})
    return {
        "ok": True,
        "weighting_mode": "SHRINKAGE_SHARPE_RISK_PARITY" if use_shrinkage_sharpe else "INVERSE_VOL_RISK_PARITY",
        "max_single_weight": eff_max_w if len(cols) >= 2 else 1.0,
        "shrunk_sharpe_by_profile": shrunk_sh,
        "active_bars_by_profile": active_bars_map,
        "trade_confidence_by_profile": trade_conf_map,
        "profiles": cols,
        "bars": int(n_bars),
        "weights": {k: round(float(v), 4) for k, v in weights.items()},
        "correlation_matrix": corr_mat,
        "portfolio_net_return_pct": (round(float((eq.iloc[-1] - 1.0) * 100.0), 3) if (len(eq) and math.isfinite(float(eq.iloc[-1]))) else 0.0),
        "portfolio_sharpe": round(float(p_sh), 3) if math.isfinite(p_sh) else 0.0,
        "portfolio_max_dd_pct": (round(float(dd.max() * 100.0), 3) if (len(dd) and math.isfinite(float(dd.max()))) else 0.0),
        "worst_month_dd_pct": (worst_month_dd if math.isfinite(worst_month_dd) else 0.0),
        "tail_equity_curve": [
            {"ts": str(ix), "equity": round(float(val), 5)}
            for ix, val in eq.iloc[-60:].items()
        ],
    }


def prejudge_strategy_multi_window(
    df: pd.DataFrame,
    strategy_factory: Callable[[], Any],
    *,
    strategy_name: str,
    symbol: str,
    timeframe: str,
    fee_one_way: float = 0.0004,
    slippage_one_way: float = 0.00015,
    execution_mode: str = "MAKER_ENTRY_TAKER_SL",
    windows: tuple[int, ...] = (2000, 3500, 5000),
    min_trades: int = 60,
    fee_stress_multipliers: tuple[float, ...] = (1.5, 2.0),
    n_folds: int = 3,
    btc_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    if df is None or df.empty:
        raise ValueError("Input OHLCV DataFrame is empty")
    fee_f = float(fee_one_way)
    slip_f = float(slippage_one_way)
    if not (math.isfinite(fee_f) and fee_f >= 0.0 and math.isfinite(slip_f) and slip_f >= 0.0):
        raise ValueError("fee_one_way and slippage_one_way must be finite and non-negative")
    total_len = len(df)
    parsed_windows: set[int] = set()
    for w in windows:
        try:
            wi = int(w)
        except (TypeError, ValueError):
            continue
        if 200 <= wi <= total_len:
            parsed_windows.add(wi)
    eff_windows = sorted(parsed_windows)
    if not eff_windows or eff_windows[-1] < total_len:
        if total_len not in eff_windows:
            eff_windows.append(total_len)
    eff_windows = sorted(eff_windows)

    window_results: list[dict[str, Any]] = []
    reject_reasons: list[str] = []
    for w in eff_windows:
        d_slice = df.iloc[-w:].copy()
        b_slice = _align_btc_slice(d_slice, btc_df, fallback_tail=w)
        rep = prejudge_strategy(
            d_slice,
            strategy_factory,
            strategy_name=strategy_name,
            symbol=symbol,
            timeframe=timeframe,
            fee_one_way=fee_one_way,
            slippage_one_way=slippage_one_way,
            execution_mode=execution_mode,
            n_folds=n_folds,
            btc_df=b_slice,
        )
        w_ok = bool(
            rep.verdict == "PROMOTE"
            or (
                math.isfinite(float(rep.full_net_return_pct))
                and math.isfinite(float(rep.full_sharpe))
                and math.isfinite(float(rep.full_max_drawdown_pct))
                and math.isfinite(float(rep.full_profit_factor))
                and int(rep.full_trades) > 0
                and rep.full_net_return_pct > 0.0
                and rep.full_sharpe > 0.50
                and rep.folds_positive >= max(1, (rep.folds_total * 2 + 2) // 3)
            )
        )
        window_results.append(
            {
                "bars": int(w),
                "verdict": rep.verdict,
                "net_return_pct": round(float(rep.full_net_return_pct), 3),
                "sharpe": round(float(rep.full_sharpe), 3),
                "profit_factor": round(float(rep.full_profit_factor), 3),
                "max_dd_pct": round(float(rep.full_max_drawdown_pct), 3),
                "trades": int(rep.full_trades),
                "folds_positive": int(rep.folds_positive),
                "folds_total": int(rep.folds_total),
                "crypto_fitness": round(float(rep.crypto_fitness), 3),
                "window_passed": w_ok,
            }
        )
        if not w_ok:
            reject_reasons.append(f"WINDOW_{w}_FAILED(net={rep.full_net_return_pct:.2f}%,sh={rep.full_sharpe:.2f},folds={rep.folds_positive}/{rep.folds_total})")

    full_res = window_results[-1]
    if int(full_res["trades"]) < int(min_trades):
        reject_reasons.append(f"LOW_TRADES({full_res['trades']}<{int(min_trades)})")

    stress_results: list[dict[str, Any]] = []
    for mult in fee_stress_multipliers:
        try:
            m_val = float(mult)
        except (TypeError, ValueError):
            reject_reasons.append(f"INVALID_FEE_STRESS_MULT({mult})")
            continue
        if not math.isfinite(m_val) or m_val <= 0.0:
            reject_reasons.append(f"INVALID_FEE_STRESS_MULT({mult})")
            continue
        s_rep = prejudge_strategy(
            df,
            strategy_factory,
            strategy_name=strategy_name,
            symbol=symbol,
            timeframe=timeframe,
            fee_one_way=float(fee_one_way) * m_val,
            slippage_one_way=float(slippage_one_way) * m_val,
            execution_mode=execution_mode,
            n_folds=n_folds,
            btc_df=btc_df,
        )
        s_ok = bool(math.isfinite(float(s_rep.full_net_return_pct)) and s_rep.full_net_return_pct > 0.0)
        stress_results.append(
            {
                "fee_multiplier": m_val,
                "net_return_pct": round(float(s_rep.full_net_return_pct), 3),
                "sharpe": round(float(s_rep.full_sharpe), 3),
                "profit_factor": round(float(s_rep.full_profit_factor), 3),
                "max_dd_pct": round(float(s_rep.full_max_drawdown_pct), 3),
                "trades": int(s_rep.full_trades),
                "passed": s_ok,
            }
        )
        if not s_ok:
            reject_reasons.append(f"FEE_STRESS_{m_val:.1f}X_NEG({s_rep.full_net_return_pct:.2f}%)")

    final_verdict = "PROMOTE" if not reject_reasons else "REJECT"
    return {
        "strategy_name": strategy_name,
        "symbol": symbol,
        "timeframe": timeframe,
        "execution_mode": execution_mode,
        "verdict": final_verdict,
        "min_trades_required": int(min_trades),
        "windows_evaluated": window_results,
        "fee_stress": stress_results,
        "full_bars": int(total_len),
        "full_trades": int(full_res["trades"]),
        "full_net_return_pct": full_res["net_return_pct"],
        "full_sharpe": full_res["sharpe"],
        "full_max_dd_pct": full_res["max_dd_pct"],
        "full_profit_factor": full_res["profit_factor"],
        "crypto_fitness": full_res["crypto_fitness"],
        "reject_reasons": reject_reasons,
    }


def _align_btc_slice(
    target_df: pd.DataFrame,
    btc_df: pd.DataFrame | None,
    *,
    fallback_tail: int | None = None,
    fallback_range: tuple[int, int] | None = None,
) -> pd.DataFrame | None:
    if btc_df is None or btc_df.empty or target_df is None or target_df.empty:
        return None
    if "OpenTime" in target_df.columns and "OpenTime" in btc_df.columns:
        t_ot = pd.to_numeric(target_df["OpenTime"], errors="coerce").dropna()
        b_ot = pd.to_numeric(btc_df["OpenTime"], errors="coerce")
        if not t_ot.empty:
            t_min, t_max = t_ot.min(), t_ot.max()
            cand = btc_df[(b_ot >= t_min) & (b_ot <= t_max)].copy()
            return cand if not cand.empty else None
    if "Timestamp" in target_df.columns and "Timestamp" in btc_df.columns:
        t_ts = pd.to_datetime(target_df["Timestamp"], utc=True, errors="coerce").dropna()
        b_ts = pd.to_datetime(btc_df["Timestamp"], utc=True, errors="coerce")
        if not t_ts.empty:
            t_min, t_max = t_ts.min(), t_ts.max()
            cand = btc_df[(b_ts >= t_min) & (b_ts <= t_max)].copy()
            return cand if not cand.empty else None
    if isinstance(target_df.index, pd.DatetimeIndex) and isinstance(btc_df.index, pd.DatetimeIndex):
        t_idx = target_df.index.tz_localize("UTC") if target_df.index.tz is None else target_df.index.tz_convert("UTC")
        b_idx = btc_df.index.tz_localize("UTC") if btc_df.index.tz is None else btc_df.index.tz_convert("UTC")
        if len(t_idx) > 0:
            t_min, t_max = t_idx.min(), t_idx.max()
            cand = btc_df[(b_idx >= t_min) & (b_idx <= t_max)].copy()
            return cand if not cand.empty else None
    if fallback_range is not None:
        s_idx, e_idx = fallback_range
        if len(btc_df) >= e_idx:
            return btc_df.iloc[s_idx:e_idx].copy()
    if fallback_tail is not None and len(btc_df) >= fallback_tail:
        return btc_df.iloc[-fallback_tail:].copy()
    return btc_df.copy()


def _bind_btc_lead(strategy: Any, btc_slice: pd.DataFrame | None) -> Any:
    if btc_slice is not None and hasattr(strategy, "generate_signals"):
        orig_gen = strategy.generate_signals
        if "btc_df" in inspect.signature(orig_gen).parameters:
            strategy.generate_signals = lambda d, _g=orig_gen, _b=btc_slice: _g(d, btc_df=_b)
    return strategy


def build_strategy_for_profile(
    profile: str,
    *,
    timeframe: str,
    maker_mode: bool = True,
    symbol: str | None = None,
    use_meta_filter: bool = False,
    meta_model_dir: str | pathlib.Path | None = None,
) -> tuple[Any, float, float, str]:
    """Return (strategy, fee_one_way, slippage_one_way, execution_mode) for a named profile."""
    key = profile.strip().lower()
    if key in ("cta_trend_4h", "cta_trend", "donchian_4h", "donchian_trend_4h"):
        fee_rt = 0.0007 if maker_mode else 0.0010
        strat, fee, slip, mode = DonchianTrend4hStrategy(timeframe=timeframe), (0.00035 if maker_mode else 0.0005), (0.00010 if maker_mode else 0.00015), ("MAKER_PULLBACK" if maker_mode else "TAKER")
    elif key in ("regime_adaptive", "regime_adaptive_router", "regime_adaptive_4h"):
        strat, fee, slip, mode = RegimeAdaptiveRouter(timeframe=timeframe), 0.00035, 0.00010, "MAKER_ADAPTIVE"
    elif key in ("fib_condprob", "fib_condprob_elite", "elite_fib") or key.startswith("fib_condprob_"):
        fee_rt = 0.0007 if maker_mode else 0.0010
        strat, fee, slip, mode = FibCondProbKLineStrategy(timeframe=timeframe, fee_roundtrip=fee_rt, maker_mode=maker_mode), (0.00035 if maker_mode else 0.0005), (0.00010 if maker_mode else 0.00015), ("MAKER_ENTRY_TAKER_SL" if maker_mode else "TAKER")
    elif key in ("condprob", "condprob_maker") or key.startswith("condprob_"):
        strat, fee, slip, mode = ConditionalProbRLStrategy(timeframe=timeframe, fee_roundtrip=0.0004 if maker_mode else 0.0010, maker_mode=maker_mode), (0.0002 if maker_mode else 0.0005), (0.00003 if maker_mode else 0.00010), ("MAKER_FIRST" if maker_mode else "TAKER")
    elif key in ("institutional_router", "institutional"):
        strat, fee, slip, mode = InstitutionalAlphaRouter(timeframe=timeframe, fee_roundtrip=0.00036, maker_mode=True), 0.00018, 0.00003, "MAKER_BNB"
    elif key in ("vol_squeeze_funding", "vol_squeeze") or key.startswith("vol_squeeze_funding_"):
        strat, fee, slip, mode = VolSqueezeFundingStrategy(timeframe=timeframe), (0.00035 if maker_mode else 0.0005), (0.00010 if maker_mode else 0.00015), ("MAKER_ENTRY_TAKER_SL" if maker_mode else "TAKER")
    elif key in ("vol_target_tsmom", "vt_tsmom") or key.startswith("vol_target_tsmom_") or key.startswith("vt_tsmom_"):
        lb = 240 if timeframe == "4h" else (60 if timeframe == "1d" else 120)
        vw = 90 if timeframe == "4h" else (20 if timeframe == "1d" else 60)
        strat, fee, slip, mode = VolTargetTSMOMStrategy(timeframe=timeframe, lookback_bars=lb, vol_window_bars=vw), (0.00035 if maker_mode else 0.0005), (0.00010 if maker_mode else 0.00015), ("MAKER_ENTRY_TAKER_SL" if maker_mode else "TAKER")
    else:
        raise ValueError(f"Unknown pre-judge strategy profile: {profile}")
    if use_meta_filter and symbol:
        from crypto_trading.meta_labeling import CausalMetaFilter
        mf = CausalMetaFilter(strat, profile=key, symbol=symbol, timeframe=timeframe, model_dir=meta_model_dir)
        if mf.enabled:
            strat = mf
    return strat, fee, slip, mode


def _classify_verdict(
    full: WalkForwardMetrics,
    folds: list[FoldPreJudgeResult],
    crypto_fitness: float,
) -> tuple[str, list[str]]:
    folds_pos = sum(1 for f in folds if f.positive)
    req_pos = max(1, math.ceil((2 * len(folds)) / 3.0)) if folds else 1
    reasons: list[str] = list(getattr(full, "gate_reasons", None) or [])
    try:
        sharpe = float(getattr(full, "sharpe_annualized", 0.0) or 0.0)
        net_ret = float(getattr(full, "net_return_pct", 0.0) or 0.0)
        fitness_val = float(crypto_fitness)
        max_dd = float(getattr(full, "max_drawdown_pct", 0.0) or 0.0)
        pf_val = float(getattr(full, "profit_factor", 0.0) or 0.0)
    except (TypeError, ValueError):
        reasons.append("non_finite_oos_metrics")
        return "REJECT", reasons
    if not all(math.isfinite(v) for v in (sharpe, net_ret, fitness_val, max_dd, pf_val)):
        reasons.append("non_finite_oos_metrics")
        return "REJECT", reasons
    if folds and folds_pos < req_pos:
        reasons.append(f"folds_positive {folds_pos}/{len(folds)} < {req_pos}")
    if fitness_val < 1.25:
        reasons.append(f"crypto_fitness {fitness_val:.2f} < 1.25")
    try:
        _gross = float(getattr(full, "gross_return_pct", 0.0) or 0.0)
        _fees = float(getattr(full, "total_fees_pct", 0.0) or 0.0)
    except (TypeError, ValueError):
        _gross = float("nan")
        _fees = float("nan")
    _fee_drag_ok = True
    if not (math.isfinite(_gross) and math.isfinite(_fees)):
        _fee_drag_ok = False
        reasons.append("non_finite_fee_metrics")
    elif _fees < 0.0:
        _fee_drag_ok = False
        reasons.append(f"invalid_negative_fees ({_fees:.2f}%)")
    elif _gross > 0.0 and _fees > 0.40 * _gross:
        _fee_drag_ok = False
        reasons.append(f"fee_drag_excessive ({_fees:.2f}% > 40% of gross {_gross:.2f}%)")

    if full.gate_passed and _fee_drag_ok and folds_pos >= req_pos and sharpe >= 1.50 and crypto_fitness >= 1.25:
        return "PROMOTE", []
    if full.gate_passed and _fee_drag_ok and net_ret > 0.0 and sharpe >= 0.80 and folds_pos >= req_pos:
        return "PAPER_ONLY", reasons
    return "REJECT", reasons


def prejudge_strategy(
    df: pd.DataFrame,
    strategy_factory: Callable[[], Any],
    *,
    strategy_name: str,
    symbol: str,
    timeframe: str,
    fee_one_way: float = 0.0002,
    slippage_one_way: float = 0.00003,
    execution_mode: str = "MAKER_AMBUSH",
    warmup_bars: int = 300,
    n_folds: int = 3,
    btc_df: pd.DataFrame | None = None,
) -> PreJudgeReport:
    """Run Full OOS + N disjoint chronological OOS fold replays to pre-judge profitability."""
    if df is None or df.empty:
        raise ValueError("Input OHLCV DataFrame is empty")

    norm_sym = _normalize_symbol_key(symbol)
    btc_full = None if (btc_df is None or norm_sym == "BTCUSDT") else btc_df
    full_strat = _bind_btc_lead(strategy_factory(), btc_full)
    full_metrics = simulate_walkforward_oos(
        df,
        full_strat,
        label=strategy_name,
        symbol=symbol,
        timeframe=timeframe,
        fee_one_way=fee_one_way,
        slippage_one_way=slippage_one_way,
        warmup_bars=warmup_bars,
        execution_mode=execution_mode,
    )

    n = len(df)
    eval_start = min(warmup_bars, max(1, n // 4)) if n < 100 else min(warmup_bars, max(100, n // 4))
    usable = max(0, n - eval_start)
    folds: list[FoldPreJudgeResult] = []
    try:
        req_folds = int(n_folds)
    except (TypeError, ValueError):
        req_folds = 3
    actual_folds = max(1, min(max(1, req_folds), max(1, usable // 60)))

    for idx in range(actual_folds):
        f_start = eval_start + (usable * idx) // actual_folds
        f_end = eval_start + (usable * (idx + 1)) // actual_folds
        slice_start = max(0, f_start - warmup_bars)
        fold_df = df.iloc[slice_start:f_end].copy()
        raw_fw = max(1, f_start - slice_start)
        fold_warmup = max(100, raw_fw) if n >= 400 else min(max(1, len(fold_df) - 1), raw_fw)
        btc_slice = _align_btc_slice(
            fold_df,
            btc_full,
            fallback_range=(slice_start, f_end),
        )
        fold_strat = _bind_btc_lead(strategy_factory(), btc_slice)
        fm = simulate_walkforward_oos(
            fold_df,
            fold_strat,
            label=f"{strategy_name}_fold{idx + 1}",
            symbol=symbol,
            timeframe=timeframe,
            fee_one_way=fee_one_way,
            slippage_one_way=slippage_one_way,
            warmup_bars=fold_warmup,
            execution_mode=execution_mode,
        )
        _net_ret = float(fm.net_return_pct)
        _pf = float(fm.profit_factor)
        is_pos = bool(math.isfinite(_net_ret) and math.isfinite(_pf) and _net_ret > 0.0 and _pf >= 1.0 and int(fm.trades) >= 5)
        folds.append(
            FoldPreJudgeResult(
                fold_index=int(idx + 1),
                bars_oos=int(fm.bars_oos),
                trades=int(fm.trades),
                win_rate_pct=float(fm.win_rate_pct),
                net_return_pct=float(fm.net_return_pct),
                profit_factor=float(fm.profit_factor),
                sharpe_annualized=float(fm.sharpe_annualized),
                max_drawdown_pct=float(fm.max_drawdown_pct),
                positive=is_pos,
            )
        )

    fitness = float(compute_crypto_fitness(full_metrics))
    folds_pos = sum(1 for f in folds if f.positive)
    verdict, reasons = _classify_verdict(full_metrics, folds, fitness)
    return PreJudgeReport(
        strategy_name=strategy_name,
        symbol=symbol,
        timeframe=timeframe,
        execution_mode=execution_mode,
        full_trades=int(full_metrics.trades),
        full_win_rate_pct=float(full_metrics.win_rate_pct),
        full_net_return_pct=float(full_metrics.net_return_pct),
        full_profit_factor=float(full_metrics.profit_factor),
        full_sharpe=float(full_metrics.sharpe_annualized),
        full_max_drawdown_pct=float(full_metrics.max_drawdown_pct),
        full_buy_hold_pct=float(full_metrics.buy_hold_return_pct),
        full_gate_passed=bool(full_metrics.gate_passed),
        folds_positive=int(folds_pos),
        folds_total=int(len(folds)),
        fold_consistency=float(round(folds_pos / max(1, len(folds)), 3)),
        crypto_fitness=fitness,
        verdict=verdict,
        reasons=list(reasons),
        folds=folds,
    )


def _atomic_write(path: pathlib.Path, content: str) -> None:
    from quant_core.io_utils import atomic_write_text

    atomic_write_text(path, content, fsync=True)


def _sanitize_json_value(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    if hasattr(obj, "item"):
        return _sanitize_json_value(obj.item())
    return obj


_P470_PREJUDGE_PRESERVE_UNTESTED_PROFILES = True


def write_prejudge_report(
    reports: list[PreJudgeReport],
    out_dir: pathlib.Path,
    *,
    write_approved_profiles: bool = True,
    preserve_untested_symbols: bool = True,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Atomically write BRAIN-style Crypto Strategy Pre-Judgment JSON and Markdown reports."""
    ts = datetime.now(TZ_TAIPEI).strftime("%Y-%m-%d %H:%M:%S+08:00")
    promoted = [r for r in reports if r.verdict == "PROMOTE"]

    def _fitness_key(r: PreJudgeReport) -> float:
        return r.crypto_fitness if math.isfinite(r.crypto_fitness) else float("-inf")

    best = max(promoted, key=_fitness_key) if promoted else (max(reports, key=_fitness_key) if reports else None)
    payload = {
        "generated_at_taipei": ts,
        "recommended": asdict(best) if best else None,
        "reports": [asdict(r) for r in reports],
    }

    json_path = out_dir / "CRYPTO_STRATEGY_PREJUDGE_REPORT.json"
    md_path = out_dir / "CRYPTO_STRATEGY_PREJUDGE_REPORT.md"
    _atomic_write(json_path, json.dumps(_sanitize_json_value(payload), indent=2, ensure_ascii=False, allow_nan=False, default=str))

    lines = [
        "# Crypto Strategy Pre-Judgment Gate Report (P66 Multi-Fold Historical Replay)",
        "",
        f"- **Generated (Taipei)**: `{ts}`",
        "- **Verdict Criteria**: `PROMOTE` = Full OOS Gate PASS (`Sharpe >= 1.50`, `PF >= 1.25`, `MaxDD <= 15%`, `Net > 0%`) + `Crypto Fitness >= 1.25` + `>= 2/3` disjoint historical folds profitable",
        f"- **Top Pick**: `{best.strategy_name} @ {best.symbol} {best.timeframe} -> {best.verdict} (Fitness {best.crypto_fitness:.2f}, Sharpe {best.full_sharpe:.2f}, Net {best.full_net_return_pct:+.2f}%)`" if best else "- **Top Pick**: `None`",
        "",
        "| Strategy | Symbol | TF | Trades | Win% | Net Ret% | PF | Sharpe | MaxDD% | Folds+ | Fitness | Verdict |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :--- |",
    ]
    for r in reports:
        lines.append(
            f"| {r.strategy_name} | {r.symbol} | {r.timeframe} | {r.full_trades} | "
            f"{r.full_win_rate_pct:.1f}% | {r.full_net_return_pct:+.2f}% | {r.full_profit_factor:.2f} | "
            f"{r.full_sharpe:.2f} | {r.full_max_drawdown_pct:.2f}% | "
            f"{r.folds_positive}/{r.folds_total} | {r.crypto_fitness:.2f} | **{r.verdict}** |"
        )
    _atomic_write(md_path, "\n".join(lines) + "\n")

    if not write_approved_profiles:
        return json_path, md_path

    approved_rows = [r for r in reports if str(r.verdict).upper() in ("PROMOTE", "PAPER_ONLY")]
    approved_rows.sort(
        key=lambda r: (
            0 if str(r.verdict).upper() == "PROMOTE" else 1,
            -(float(r.crypto_fitness) if math.isfinite(float(r.crypto_fitness)) else float("-inf")),
            -(float(r.full_sharpe) if math.isfinite(float(r.full_sharpe)) else float("-inf")),
        )
    )
    new_profiles = [
        {
            "strategy_name": r.strategy_name,
            "symbol": r.symbol,
            "timeframe": r.timeframe,
            "execution_mode": r.execution_mode,
            "verdict": r.verdict,
            "crypto_fitness": r.crypto_fitness,
            "full_net_return_pct": r.full_net_return_pct,
            "full_profit_factor": r.full_profit_factor,
            "full_sharpe": r.full_sharpe,
            "full_max_drawdown_pct": r.full_max_drawdown_pct,
            "full_trades": r.full_trades,
            "folds_positive": r.folds_positive,
            "folds_total": r.folds_total,
        }
        for r in approved_rows
    ]
    approved_path = out_dir / "approved_crypto_profiles.json"
    if preserve_untested_symbols and approved_path.is_file():
        tested_keys = {
            (
                _normalize_symbol_key(r.symbol),
                str(r.strategy_name or "").strip().lower(),
                str(r.timeframe or "").strip().lower(),
            )
            for r in reports
            if _normalize_symbol_key(r.symbol)
        }
        tested_sym_strat = {(k[0], k[1]) for k in tested_keys}
        try:
            prev_raw = json.loads(approved_path.read_text(encoding="utf-8-sig"))
        except Exception:
            prev_raw = {}
        prev_profiles = prev_raw.get("profiles") if isinstance(prev_raw, dict) else None
        if isinstance(prev_profiles, list):
            seen_prev: set[tuple[str, str, str]] = set()
            for prow in prev_profiles:
                if not isinstance(prow, dict):
                    continue
                psym = _normalize_symbol_key(prow.get("symbol"))
                pstrat = str(prow.get("strategy_name") or prow.get("strategy") or "").strip().lower()
                ptf = str(prow.get("timeframe") or "").strip().lower()
                pver = str(prow.get("verdict") or "").strip().upper()
                if not psym or pver not in ("PROMOTE", "PAPER_ONLY"):
                    continue
                pkey = (psym, pstrat, ptf)
                if pkey in tested_keys or pkey in seen_prev:
                    continue
                if not ptf and (psym, pstrat) in tested_sym_strat:
                    continue
                seen_prev.add(pkey)
                new_profiles.append(dict(prow))

    def _finite_sort_key(val: Any) -> float:
        try:
            f = float(val)
            return -f if math.isfinite(f) else float("inf")
        except (TypeError, ValueError):
            return float("inf")

    new_profiles.sort(
        key=lambda p: (
            0 if str(p.get("verdict") or "").strip().upper() == "PROMOTE" else 1,
            _finite_sort_key(p.get("crypto_fitness")),
            _finite_sort_key(p.get("full_sharpe")),
        )
    )

    approved_payload = {
        "generated_at_taipei": ts,
        "source": "CRYPTO_STRATEGY_PREJUDGE_REPORT.json",
        "mtf_structure_defaults": {
            "DonchianTrend4hStrategy": True,
            "FibCondProbKLineStrategy": False,
        },
        "live_order_entry_approved": False,
        "note": "PROMOTE/PAPER_ONLY profiles only; REJECT pairs are strictly excluded.",
        "profiles": new_profiles,
    }
    _atomic_write(
        approved_path,
        json.dumps(
            _sanitize_json_value(approved_payload),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=str,
        ),
    )
    return json_path, md_path
