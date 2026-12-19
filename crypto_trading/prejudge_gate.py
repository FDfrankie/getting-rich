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
from typing import Any, Callable

import pandas as pd

from crypto_trading.strategies.conditional_prob_rl_strategy import ConditionalProbRLStrategy
from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy
from crypto_trading.strategies.fib_condprob_kline_strategy import FibCondProbKLineStrategy
from crypto_trading.strategies.institutional_alpha_router import InstitutionalAlphaRouter
from crypto_trading.strategies.regime_adaptive_router import RegimeAdaptiveRouter
from crypto_trading.strategies.vol_squeeze_funding_strategy import VolSqueezeFundingStrategy
from scripts.backtest_crypto_usdt_walkforward import WalkForwardMetrics, simulate_walkforward_oos

TZ_TAIPEI = timezone(timedelta(hours=8))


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
    df_r = pd.DataFrame({k: pd.to_numeric(v, errors="coerce").fillna(0.0) for k, v in profile_returns.items()}).fillna(0.0)
    cols = list(df_r.columns)
    stds = {c: float(df_r[c].std(ddof=1)) if len(df_r) > 1 else 0.0 for c in cols}
    inv_vol = {c: (1.0 / s if s > 1e-12 else 0.0) for c, s in stds.items()}
    iv_sum = sum(inv_vol.values())
    weights = {c: (inv_vol[c] / iv_sum if iv_sum > 0.0 else 1.0 / len(cols)) for c in cols}
    w_vec = _np.array([weights[c] for c in cols], dtype=_np.float64)
    port_r = pd.Series(df_r.to_numpy(dtype=_np.float64) @ w_vec, index=df_r.index)
    eq = (1.0 + port_r.clip(-0.95, 2.0)).cumprod()
    peak = eq.cummax()
    dd = (peak - eq) / peak.replace(0.0, _np.nan)
    p_std = float(port_r.std(ddof=1)) if len(port_r) > 1 else 0.0
    p_sh = (float(port_r.mean()) / p_std) * math.sqrt(float(periods_per_year)) if p_std > 1e-12 else 0.0
    worst_month_dd = 0.0
    if isinstance(df_r.index, pd.DatetimeIndex) and len(port_r) > 0:
        m_ret = (1.0 + port_r).resample("ME").prod() - 1.0
        if len(m_ret) > 0:
            worst_month_dd = round(float(min(0.0, float(m_ret.min())) * 100.0), 3)
    corr_mat = df_r.corr().fillna(0.0).round(3).to_dict() if len(cols) >= 2 else ({cols[0]: {cols[0]: 1.0}} if cols else {})
    return {
        "ok": True,
        "profiles": cols,
        "bars": int(len(df_r)),
        "weights": {k: round(float(v), 4) for k, v in weights.items()},
        "correlation_matrix": corr_mat,
        "portfolio_net_return_pct": round(float((eq.iloc[-1] - 1.0) * 100.0), 3) if len(eq) else 0.0,
        "portfolio_sharpe": round(float(p_sh), 3) if math.isfinite(p_sh) else 0.0,
        "portfolio_max_dd_pct": round(float(dd.max() * 100.0), 3) if len(dd) else 0.0,
        "worst_month_dd_pct": worst_month_dd,
        "tail_equity_curve": [
            {"ts": str(ix), "equity": round(float(val), 5)}
            for ix, val in eq.iloc[-60:].items()
        ],
    }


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
    sharpe = float(getattr(full, "sharpe_annualized", 0.0) or 0.0)
    net_ret = float(getattr(full, "net_return_pct", 0.0) or 0.0)
    if not all(math.isfinite(v) for v in (sharpe, net_ret, float(crypto_fitness))):
        reasons.append("non_finite_oos_metrics")
        return "REJECT", reasons
    if folds and folds_pos < req_pos:
        reasons.append(f"folds_positive {folds_pos}/{len(folds)} < {req_pos}")
    if crypto_fitness < 1.25:
        reasons.append(f"crypto_fitness {crypto_fitness:.2f} < 1.25")
    _gross = float(getattr(full, "gross_return_pct", 0.0) or 0.0)
    _fees = float(getattr(full, "total_fees_pct", 0.0) or 0.0)
    _fee_drag_ok = True
    if math.isfinite(_gross) and math.isfinite(_fees) and _gross > 0.0 and _fees > 0.40 * _gross:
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

    norm_sym = str(symbol or "").upper().replace("/", "").replace("-", "").replace("_", "").split(":")[0].strip()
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
        btc_slice: pd.DataFrame | None = None
        if btc_full is not None and not btc_full.empty:
            if "OpenTime" in fold_df.columns and "OpenTime" in btc_full.columns:
                fold_ot = pd.to_numeric(fold_df["OpenTime"], errors="coerce").dropna()
                btc_ot = pd.to_numeric(btc_full["OpenTime"], errors="coerce")
                if not fold_ot.empty:
                    t_min, t_max = fold_ot.min(), fold_ot.max()
                    cand_btc = btc_full[(btc_ot >= t_min) & (btc_ot <= t_max)].copy()
                    btc_slice = cand_btc if not cand_btc.empty else None
            elif "Timestamp" in fold_df.columns and "Timestamp" in btc_full.columns:
                fold_ts = pd.to_datetime(fold_df["Timestamp"], utc=True, errors="coerce").dropna()
                btc_ts = pd.to_datetime(btc_full["Timestamp"], utc=True, errors="coerce")
                if not fold_ts.empty:
                    t_min, t_max = fold_ts.min(), fold_ts.max()
                    cand_btc = btc_full[(btc_ts >= t_min) & (btc_ts <= t_max)].copy()
                    btc_slice = cand_btc if not cand_btc.empty else None
            elif isinstance(fold_df.index, pd.DatetimeIndex) and isinstance(btc_full.index, pd.DatetimeIndex):
                f_idx = fold_df.index.tz_localize("UTC") if fold_df.index.tz is None else fold_df.index.tz_convert("UTC")
                b_idx = btc_full.index.tz_localize("UTC") if btc_full.index.tz is None else btc_full.index.tz_convert("UTC")
                if len(f_idx) > 0:
                    t_min, t_max = f_idx.min(), f_idx.max()
                    cand_btc = btc_full[(b_idx >= t_min) & (b_idx <= t_max)].copy()
                    btc_slice = cand_btc if not cand_btc.empty else None
            elif len(btc_full) >= f_end:
                btc_slice = btc_full.iloc[slice_start:f_end].copy()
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
                str(r.symbol or "").strip().upper(),
                str(r.strategy_name or "").strip().lower(),
                str(r.timeframe or "").strip().lower(),
            )
            for r in reports
            if str(r.symbol or "").strip()
        }
        tested_sym_strat = {(k[0], k[1]) for k in tested_keys}
        try:
            prev_raw = json.loads(approved_path.read_text(encoding="utf-8-sig"))
        except Exception:
            prev_raw = {}
        prev_profiles = prev_raw.get("profiles") if isinstance(prev_raw, dict) else None
        if isinstance(prev_profiles, list):
            for prow in prev_profiles:
                if not isinstance(prow, dict):
                    continue
                psym = str(prow.get("symbol") or "").strip().upper()
                pstrat = str(prow.get("strategy_name") or prow.get("strategy") or "").strip().lower()
                ptf = str(prow.get("timeframe") or "").strip().lower()
                pver = str(prow.get("verdict") or "").strip().upper()
                if not psym or pver not in ("PROMOTE", "PAPER_ONLY"):
                    continue
                if (psym, pstrat, ptf) in tested_keys:
                    continue
                if not ptf and (psym, pstrat) in tested_sym_strat:
                    continue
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
