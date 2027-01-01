from __future__ import annotations

import math
from dataclasses import dataclass

from crypto_trading.execution_core import RebalanceDecision as _CoreRebalanceDecision
from typing import Any, Callable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ContinuousRebalanceConfig:
    deadband: float = 0.05
    emergency_atr_mult: float = 4.5
    soft_unwind_atr_mult: float = 2.8
    soft_unwind_cut_fraction: float = 0.50
    max_portfolio_daily_dd: float = 0.03
    maker_fee: float = 0.0002
    taker_fee: float = 0.0005
    slippage: float = 0.0001
    max_weight: float = 1.0
    min_rebalance_notional_usdt: float = 25.0
    periods_per_year: float = 365.0
    emergency_exit_cooldown_bars: int = 2


def _coerce_float_or_nan(val: Any) -> float:
    if val is None or isinstance(val, bool):
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def _finite_float_default(val: Any, default: float) -> float:
    out = _coerce_float_or_nan(val)
    return out if math.isfinite(out) else default


def compute_rebalance_order(
    current_weight: float,
    target_weight: float,
    equity_usdt: float,
    mark_price: float,
    *,
    atr_pct: float = 0.02,
    unrealized_loss_pct: float = 0.0,
    daily_dd_pct: float = 0.0,
    soft_unwind_latched: bool = False,
    config: ContinuousRebalanceConfig | None = None,
) -> dict[str, Any]:
    _p621_rebal_marker = "P621_CONTINUOUS_REBALANCE_FINITE_AND_ALIGNMENT_GUARDS"
    cfg = config or ContinuousRebalanceConfig()
    raw_eq = _coerce_float_or_nan(equity_usdt)
    raw_px = _coerce_float_or_nan(mark_price)
    raw_cur_w = _coerce_float_or_nan(current_weight)
    raw_tgt_w = _coerce_float_or_nan(target_weight)
    raw_atr_p = _coerce_float_or_nan(atr_pct)
    raw_unrl = _coerce_float_or_nan(unrealized_loss_pct)
    raw_dd = _coerce_float_or_nan(daily_dd_pct)
    atr_p = max(0.002, raw_atr_p) if (math.isfinite(raw_atr_p) and raw_atr_p > 0.0) else 0.02
    max_w = max(0.01, _finite_float_default(cfg.max_weight, 1.0))
    deadband = max(0.0, _finite_float_default(cfg.deadband, 0.05))
    min_notional = max(0.0, _finite_float_default(cfg.min_rebalance_notional_usdt, 25.0))
    max_daily_dd = max(0.001, _finite_float_default(cfg.max_portfolio_daily_dd, 0.03))
    emg_mult = max(0.5, _finite_float_default(cfg.emergency_atr_mult, 4.5))
    emg_stop_pct = min(0.20, max(0.005, emg_mult * atr_p))

    if not all(math.isfinite(v) for v in (raw_eq, raw_px, raw_cur_w, raw_tgt_w)) or raw_eq <= 0.0 or raw_px <= 0.0:
        safe_cur = max(-max_w, min(max_w, raw_cur_w)) if math.isfinite(raw_cur_w) else 0.0
        return {
            "action": "HOLD",
            "order_type": "NONE",
            "current_weight": round(safe_cur, 6),
            "target_weight": round(safe_cur, 6),
            "delta_weight": 0.0,
            "notional_usdt": 0.0,
            "qty": 0.0,
            "emergency_stop_pct": round(emg_stop_pct, 4),
            "reason": "NON_FINITE_INPUT",
        }

    eq = max(0.0, raw_eq)
    px = max(0.0, raw_px)
    cur_w = max(-max_w, min(max_w, raw_cur_w))
    tgt_w = max(-max_w, min(max_w, raw_tgt_w))

    if abs(cur_w) > 1e-6 and math.isfinite(raw_unrl) and raw_unrl >= emg_stop_pct:
        delta_w = -cur_w
        notional = abs(delta_w) * eq
        return {
            "action": "EMERGENCY_EXIT",
            "order_type": "MARKET_EMERGENCY",
            "current_weight": round(cur_w, 6),
            "target_weight": 0.0,
            "delta_weight": round(delta_w, 6),
            "notional_usdt": round(notional, 4),
            "qty": round(notional / px, 8) if px > 0.0 else 0.0,
            "emergency_stop_pct": round(emg_stop_pct, 4),
            "reason": f"ATR_EMERGENCY_STOP({raw_unrl:.4f}>={emg_stop_pct:.4f})",
        }

    soft_mult = max(0.0, _finite_float_default(cfg.soft_unwind_atr_mult, 2.8))
    soft_stop_pct = min(emg_stop_pct * 0.85, max(0.004, soft_mult * atr_p))
    cut_frac = max(0.10, min(0.90, _finite_float_default(cfg.soft_unwind_cut_fraction, 0.50)))
    if (
        (not bool(soft_unwind_latched))
        and abs(cur_w) > 1e-6
        and math.isfinite(raw_unrl)
        and soft_stop_pct > 0.0
        and soft_stop_pct <= raw_unrl < emg_stop_pct
        and (tgt_w * cur_w > 0.0 and abs(tgt_w) > abs(cur_w) * (1.0 - cut_frac) + 1e-6)
    ):
        tgt_soft = cur_w * (1.0 - cut_frac)
        if abs(tgt_soft) * eq < min_notional:
            tgt_soft = 0.0
        delta_w = tgt_soft - cur_w
        notional = abs(delta_w) * eq
        if notional >= min_notional or tgt_soft == 0.0:
            _su_side = "SELL" if cur_w > 0.0 else "BUY"
            _su_qty = round(notional / px, 8) if px > 0.0 else 0.0
            _CoreRebalanceDecision(
                action="SOFT_UNWIND",
                side=_su_side,
                qty=float(_su_qty),
                reason=f"SOFT_MAKER_UNWIND({raw_unrl:.4f}>={soft_stop_pct:.4f})",
                target_notional=float(tgt_soft * eq),
                current_notional=float(cur_w * eq),
            )
            return {
                "action": "SOFT_UNWIND",
                "order_type": "LIMIT_MAKER",
                "current_weight": round(cur_w, 6),
                "target_weight": round(tgt_soft, 6),
                "delta_weight": round(delta_w, 6),
                "notional_usdt": round(notional, 4),
                "qty": _su_qty,
                "soft_stop_pct": round(soft_stop_pct, 4),
                "emergency_stop_pct": round(emg_stop_pct, 4),
                "reason": f"SOFT_MAKER_UNWIND({raw_unrl:.4f}>={soft_stop_pct:.4f})",
            }

    is_risk_increasing = (abs(tgt_w) > abs(cur_w) + 1e-9) or (cur_w * tgt_w < 0.0)
    unrl_invalid = (abs(cur_w) > 1e-6) and (not math.isfinite(raw_unrl))
    if is_risk_increasing and ((not math.isfinite(raw_dd)) or unrl_invalid or raw_dd >= max_daily_dd):
        dd_reason = (
            "NON_FINITE_RISK_METRIC"
            if ((not math.isfinite(raw_dd)) or unrl_invalid)
            else f"DAILY_DD_HALT({raw_dd:.4f}>={max_daily_dd:.4f})"
        )
        return {
            "action": "DD_HALT",
            "order_type": "NONE",
            "current_weight": round(cur_w, 6),
            "target_weight": round(tgt_w, 6),
            "delta_weight": 0.0,
            "notional_usdt": 0.0,
            "qty": 0.0,
            "emergency_stop_pct": round(emg_stop_pct, 4),
            "reason": dd_reason,
        }

    delta_w = tgt_w - cur_w
    cross_zero = (cur_w * tgt_w) < 0.0
    to_flat = abs(tgt_w) < 1e-6 and abs(cur_w) >= 1e-6
    if (not cross_zero) and (not to_flat) and abs(delta_w) < deadband:
        return {
            "action": "HOLD",
            "order_type": "NONE",
            "current_weight": round(cur_w, 6),
            "target_weight": round(tgt_w, 6),
            "delta_weight": 0.0,
            "notional_usdt": 0.0,
            "qty": 0.0,
            "emergency_stop_pct": round(emg_stop_pct, 4),
            "reason": f"DEADBAND_HOLD(|dw|={abs(delta_w):.4f}<{deadband:.4f})",
        }

    notional = abs(delta_w) * eq
    if (not to_flat) and (not cross_zero) and notional < min_notional:
        return {
            "action": "HOLD",
            "order_type": "NONE",
            "current_weight": round(cur_w, 6),
            "target_weight": round(tgt_w, 6),
            "delta_weight": 0.0,
            "notional_usdt": 0.0,
            "qty": 0.0,
            "emergency_stop_pct": round(emg_stop_pct, 4),
            "reason": f"MIN_NOTIONAL_HOLD({notional:.2f}<{min_notional:.2f})",
        }

    return {
        "action": "REBALANCE",
        "order_type": "LIMIT_MAKER",
        "current_weight": round(cur_w, 6),
        "target_weight": round(tgt_w, 6),
        "delta_weight": round(delta_w, 6),
        "notional_usdt": round(notional, 4),
        "qty": round(notional / px, 8) if px > 0.0 else 0.0,
        "emergency_stop_pct": round(emg_stop_pct, 4),
        "reason": "MAKER_REBALANCE",
    }


def _extract_datetime_index(df: pd.DataFrame) -> pd.DatetimeIndex:
    if isinstance(df.index, pd.DatetimeIndex):
        return df.index if df.index.tz is not None else df.index.tz_localize("UTC")
    for col in ("OpenTime", "timestamp", "open_time", "time", "Date", "datetime"):
        if col in df.columns:
            raw = df[col]
            if pd.api.types.is_numeric_dtype(raw):
                _arr = raw.to_numpy(dtype=float)
                _fin = _arr[np.isfinite(_arr)]
                vmax = float(np.max(_fin)) if len(_fin) else 0.0
                unit = "ms" if vmax > 1e11 else "s"
                return pd.DatetimeIndex(pd.to_datetime(raw.to_numpy(), unit=unit, utc=True))
            return pd.DatetimeIndex(pd.to_datetime(raw.to_numpy(), utc=True, errors="coerce"))
    return pd.date_range("2025-01-01", periods=len(df), freq="4h", tz="UTC")


def _compute_atr_pct(df: pd.DataFrame, span: int = 14) -> np.ndarray:
    cc = "Close" if "Close" in df.columns else "close"
    hc = "High" if "High" in df.columns else "high"
    lc = "Low" if "Low" in df.columns else "low"
    close = pd.to_numeric(df[cc], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if hc in df.columns and lc in df.columns:
        high = pd.to_numeric(df[hc], errors="coerce").replace([np.inf, -np.inf], np.nan)
        low = pd.to_numeric(df[lc], errors="coerce").replace([np.inf, -np.inf], np.nan)
        prev_c = close.shift(1)
        tr = pd.concat([(high - low).abs(), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
        atr = tr.ewm(alpha=1.0 / float(span), min_periods=span, adjust=False).mean()
        return (atr / close.replace(0.0, np.nan)).fillna(0.02).to_numpy(dtype=float)
    return close.pct_change().abs().ewm(alpha=1.0 / float(span), min_periods=span, adjust=False).mean().fillna(0.02).to_numpy(dtype=float)


def backtest_continuous_target_weight(
    df: pd.DataFrame,
    strategy: Any,
    *,
    config: ContinuousRebalanceConfig | None = None,
    fee_multiplier: float = 1.0,
    btc_df: pd.DataFrame | None = None,
    n_folds: int = 4,
) -> dict[str, Any]:
    cfg = config or ContinuousRebalanceConfig()
    if df is None or len(df) < 30:
        return {
            "ok": False,
            "net_return_pct": 0.0,
            "sharpe": 0.0,
            "max_dd_pct": 0.0,
            "profit_factor": 0.0,
            "turnover": 0.0,
            "rebalance_count": 0,
            "emergency_exits": 0,
            "folds_positive": 0,
            "folds_total": n_folds,
            "daily_returns": pd.Series(dtype=float),
        }

    sig_df = strategy.generate_signals(df, btc_df=btc_df)
    cc = "Close" if "Close" in df.columns else "close"
    close = pd.to_numeric(df[cc], errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    if isinstance(sig_df, pd.DataFrame) and "signal" in sig_df.columns:
        raw_tgt = (
            pd.to_numeric(sig_df["signal"], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
    else:
        raw_tgt = np.zeros(len(df), dtype=float)
    atr_pct = _compute_atr_pct(df)
    idx = _extract_datetime_index(df)

    n = len(df)
    bar_rets = np.zeros(n, dtype=float)
    cur_w = 0.0
    entry_px = close[0] if n > 0 and math.isfinite(close[0]) and close[0] > 0.0 else 1.0
    cooldown_rem = 0
    rebal_cnt = 0
    emg_cnt = 0
    tot_to = 0.0
    fee_mult_f = max(0.0, _finite_float_default(fee_multiplier, 1.0))
    maker_cost = (max(0.0, _finite_float_default(cfg.maker_fee, 0.0002)) + max(0.0, _finite_float_default(cfg.slippage, 0.0001)) * 0.5) * fee_mult_f
    taker_cost = (max(0.0, _finite_float_default(cfg.taker_fee, 0.0005)) + max(0.0, _finite_float_default(cfg.slippage, 0.0001))) * fee_mult_f

    soft_cnt = 0
    soft_unwind_latched = False
    for i in range(1, n):
        c_prev = close[i - 1]
        c_cur = close[i]
        r_bar = ((c_cur / c_prev) - 1.0) if (math.isfinite(c_prev) and math.isfinite(c_cur) and c_prev > 0.0 and c_cur > 0.0) else 0.0
        pnl = cur_w * r_bar
        cost = 0.0
        tgt_w = max(-cfg.max_weight, min(cfg.max_weight, float(raw_tgt[i - 1])))

        if abs(cur_w) > 1e-6 and math.isfinite(c_cur) and entry_px > 0.0:
            unrl_loss = ((entry_px - c_cur) / entry_px) if cur_w > 0.0 else ((c_cur - entry_px) / entry_px)
        else:
            unrl_loss = 0.0
            soft_unwind_latched = False

        _bt_atr = _finite_float_default(atr_pct[i - 1], 0.02)
        _bt_atr = max(0.002, _bt_atr) if _bt_atr > 0.0 else 0.02
        _bt_emg_mult = max(0.5, _finite_float_default(cfg.emergency_atr_mult, 4.5))
        _bt_soft_mult = max(0.0, _finite_float_default(cfg.soft_unwind_atr_mult, 2.8))
        emg_stop = min(0.20, max(0.005, _bt_emg_mult * _bt_atr))
        soft_stop = min(emg_stop * 0.85, max(0.004, _bt_soft_mult * _bt_atr))
        if soft_unwind_latched and unrl_loss < soft_stop * 0.50:
            soft_unwind_latched = False
        if abs(cur_w) > 1e-6 and unrl_loss >= emg_stop:
            dw = abs(cur_w)
            cost += dw * taker_cost
            tot_to += dw
            cur_w = 0.0
            emg_cnt += 1
            soft_unwind_latched = False
            cooldown_rem = max(0, int(cfg.emergency_exit_cooldown_bars))
        elif (not soft_unwind_latched) and abs(cur_w) > 1e-6 and soft_stop <= unrl_loss < emg_stop:
            cut_frac = max(0.10, min(0.90, float(cfg.soft_unwind_cut_fraction)))
            tgt_soft = cur_w * (1.0 - cut_frac)
            if abs(tgt_soft - cur_w) >= max(cfg.deadband, 0.02):
                dw = abs(tgt_soft - cur_w)
                cost += dw * maker_cost
                tot_to += dw
                cur_w = tgt_soft
                soft_cnt += 1
                soft_unwind_latched = True
        elif cooldown_rem > 0:
            cooldown_rem -= 1
        else:
            cross_zero = (cur_w * tgt_w) < 0.0
            to_flat = abs(tgt_w) < 1e-6 and abs(cur_w) >= 1e-6
            if cross_zero or to_flat or abs(tgt_w - cur_w) >= cfg.deadband:
                dw = abs(tgt_w - cur_w)
                if dw > 1e-9:
                    cost += dw * maker_cost
                    tot_to += dw
                    rebal_cnt += 1
                    if cross_zero or to_flat or (abs(cur_w) < 1e-6 and abs(tgt_w) >= 1e-6):
                        entry_px = c_cur if math.isfinite(c_cur) and c_cur > 0.0 else entry_px
                        soft_unwind_latched = False
                    elif abs(tgt_w) > abs(cur_w) and (cur_w * tgt_w) > 0.0 and math.isfinite(c_cur) and c_cur > 0.0:
                        _add_w = abs(tgt_w) - abs(cur_w)
                        entry_px = ((abs(cur_w) * entry_px) + (_add_w * c_cur)) / max(abs(tgt_w), 1e-12)
                    cur_w = tgt_w

        bar_rets[i] = pnl - cost

    daily = (1.0 + pd.Series(bar_rets, index=idx).dropna().clip(lower=-0.99)).resample("1D").prod() - 1.0
    if len(daily) < 15:
        return {
            "ok": False,
            "net_return_pct": 0.0,
            "sharpe": 0.0,
            "max_dd_pct": 0.0,
            "profit_factor": 0.0,
            "turnover": round(tot_to, 3),
            "rebalance_count": rebal_cnt,
            "emergency_exits": emg_cnt,
            "folds_positive": 0,
            "folds_total": n_folds,
            "daily_returns": daily,
        }

    eq = (1.0 + daily.clip(-0.95, 2.0)).cumprod()
    net_pct = (float(eq.iloc[-1]) - 1.0) * 100.0
    sd = float(daily.std(ddof=1))
    sh = (float(daily.mean()) / sd * math.sqrt(cfg.periods_per_year)) if sd > 1e-12 else 0.0
    dd_pct = float(((eq / eq.cummax()) - 1.0).min()) * 100.0
    pos = float(daily[daily > 0.0].sum())
    neg = float(abs(daily[daily < 0.0].sum()))
    pf = (pos / neg) if neg > 1e-12 else 99.0
    folds = np.array_split(daily.to_numpy(dtype=float), max(1, int(n_folds)))
    f_pos = sum(1 for f in folds if len(f) > 5 and float(np.sum(f)) > 0.0)
    return {
        "ok": True,
        "net_return_pct": round(net_pct, 3),
        "sharpe": round(sh, 3),
        "max_dd_pct": round(abs(dd_pct), 3),
        "profit_factor": round(pf, 3),
        "turnover": round(tot_to, 3),
        "rebalance_count": int(rebal_cnt),
        "soft_unwinds": int(soft_cnt),
        "emergency_exits": int(emg_cnt),
        "folds_positive": int(f_pos),
        "folds_total": int(n_folds),
        "daily_returns": daily,
    }


def evaluate_continuous_multi_window(
    df: pd.DataFrame,
    strategy_factory: Callable[[], Any],
    *,
    windows: tuple[int, ...] = (2000, 3500, 4400),
    fee_multipliers: tuple[float, ...] = (1.0, 1.5, 2.0),
    n_folds: int = 4,
    config: ContinuousRebalanceConfig | None = None,
    btc_df: pd.DataFrame | None = None,
    min_sharpe_2x: float = 0.25,
    min_folds_ratio: float = 0.75,
) -> dict[str, Any]:
    cfg = config or ContinuousRebalanceConfig()
    win_rows: list[dict[str, Any]] = []
    all_win_ok = True
    btc_idx = _extract_datetime_index(btc_df) if (btc_df is not None and len(btc_df) > 0) else None
    for w in windows:
        sub = df.iloc[-int(w):].copy() if len(df) > int(w) else df.copy()
        if btc_df is not None and btc_idx is not None and len(sub) > 0:
            sub_idx = _extract_datetime_index(sub)
            valid_sub = sub_idx.dropna()
            if len(valid_sub) > 0:
                mask = (btc_idx >= valid_sub.min()) & (btc_idx <= valid_sub.max())
                btc_aligned = btc_df.loc[mask].copy()
                btc_sub = btc_aligned if len(btc_aligned) >= 10 else (btc_df.iloc[-len(sub):].copy() if len(btc_df) > len(sub) else btc_df.copy())
            else:
                btc_sub = btc_df.iloc[-len(sub):].copy() if len(btc_df) > len(sub) else btc_df.copy()
        else:
            btc_sub = btc_df
        res = backtest_continuous_target_weight(sub, strategy_factory(), config=cfg, fee_multiplier=1.0, btc_df=btc_sub, n_folds=n_folds)
        req_f = max(1, int(math.ceil(n_folds * min_folds_ratio)))
        passed = bool(
            res["ok"]
            and math.isfinite(float(res["net_return_pct"]))
            and math.isfinite(float(res["sharpe"]))
            and res["net_return_pct"] > 0.0
            and res["sharpe"] >= 0.40
            and res["folds_positive"] >= req_f
        )
        if not passed:
            all_win_ok = False
        win_rows.append({
            "bars": int(len(sub)),
            "net_return_pct": res["net_return_pct"],
            "sharpe": res["sharpe"],
            "max_dd_pct": res["max_dd_pct"],
            "profit_factor": res["profit_factor"],
            "turnover": res["turnover"],
            "rebalance_count": res["rebalance_count"],
            "emergency_exits": res["emergency_exits"],
            "folds_positive": res["folds_positive"],
            "folds_total": res["folds_total"],
            "passed": passed,
        })

    stress_rows: list[dict[str, Any]] = []
    stress_ok = True
    full_daily = pd.Series(dtype=float)
    for fm in fee_multipliers:
        res_f = backtest_continuous_target_weight(df, strategy_factory(), config=cfg, fee_multiplier=fm, btc_df=btc_df, n_folds=n_folds)
        if fm == 1.0:
            full_daily = res_f["daily_returns"]
        ok_f = bool(
            res_f["ok"]
            and math.isfinite(float(res_f["net_return_pct"]))
            and math.isfinite(float(res_f["sharpe"]))
            and res_f["net_return_pct"] > 0.0
            and (fm < 2.0 or res_f["sharpe"] >= min_sharpe_2x)
        )
        if not ok_f:
            stress_ok = False
        stress_rows.append({
            "fee_multiplier": float(fm),
            "net_return_pct": res_f["net_return_pct"],
            "sharpe": res_f["sharpe"],
            "max_dd_pct": res_f["max_dd_pct"],
            "profit_factor": res_f["profit_factor"],
            "turnover": res_f["turnover"],
            "emergency_exits": res_f["emergency_exits"],
            "passed": ok_f,
        })

    return {
        "verdict": "PROMOTE" if (all_win_ok and stress_ok) else "REJECT",
        "windows": win_rows,
        "fee_stress": stress_rows,
        "daily_returns": full_daily,
    }


def compute_hrp_penalized_weights(
    daily_returns: pd.DataFrame,
    *,
    max_single_weight: float = 0.60,
    min_single_weight: float = 0.05,
) -> dict[str, float]:
    if daily_returns is None or daily_returns.empty:
        return {}
    cols = list(daily_returns.columns)
    n = len(cols)
    if n == 1:
        return {str(cols[0]): 1.0}
    clean = daily_returns.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 10:
        eq = round(1.0 / n, 6)
        return {str(c): eq for c in cols}
    vols = clean.std(ddof=1).replace(0.0, np.nan).fillna(0.01).to_numpy(dtype=float)
    cmat = clean.corr().abs().fillna(0.0).to_numpy(dtype=float)
    avg_c = np.array([
        float(np.mean([cmat[i, j] for j in range(n) if j != i]))
        for i in range(n)
    ], dtype=float)
    raw = (1.0 / np.maximum(vols, 1e-6)) / (1.0 + np.maximum(avg_c, 0.0))
    total = float(np.sum(raw))
    if not math.isfinite(total) or total <= 1e-12:
        w = np.full(n, 1.0 / n, dtype=float)
    else:
        w = raw / total
    min_w = max(0.0, _finite_float_default(min_single_weight, 0.05))
    max_w = max(min_w, _finite_float_default(max_single_weight, 0.60))
    if min_w * n <= 1.0 <= max_w * n:
        cur = np.clip(w, min_w, max_w)
        for _ in range(n + 4):
            residual = 1.0 - float(np.sum(cur))
            if abs(residual) <= 1e-12:
                break
            if residual > 0.0:
                free = cur < (max_w - 1e-12)
            else:
                free = cur > (min_w + 1e-12)
            if not np.any(free):
                break
            free_sum = float(np.sum(cur[free]))
            if free_sum > 1e-12:
                cur[free] = cur[free] + residual * (cur[free] / free_sum)
            else:
                cur[free] = cur[free] + residual / float(np.sum(free))
            cur = np.clip(cur, min_w, max_w)
        w = cur
    else:
        w = np.clip(w, min_w, max_w)
        w_sum = float(np.sum(w))
        w = (w / w_sum) if (math.isfinite(w_sum) and w_sum > 1e-12) else np.full(n, 1.0 / n, dtype=float)
    return {str(c): round(float(wv), 6) for c, wv in zip(cols, w)}


def compute_vol_regime_scale(
    portfolio_returns: pd.Series,
    *,
    window: int = 20,
    min_scale: float = 0.65,
    max_scale: float = 1.05,
) -> pd.Series:
    if portfolio_returns is None or len(portfolio_returns) == 0:
        return pd.Series(dtype=float)
    s = pd.to_numeric(portfolio_returns, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    _lo_s = max(0.05, _finite_float_default(min_scale, 0.65))
    _hi_s = max(_lo_s, _finite_float_default(max_scale, 1.05))
    rv = s.rolling(max(5, int(window)), min_periods=max(3, int(window) // 2)).std().shift(1)
    med = rv.expanding(min_periods=max(5, int(window))).median()
    scale = (med / rv.replace(0.0, np.nan)).clip(_lo_s, _hi_s).fillna(1.0)
    return scale
