"""Real Binance USDT-M Historical Walk-Forward OOS Backtester & Profitability Gate (P51).

Compares 1m / 3m MTF Candlestick Conditional-Probability (Maker 4 bps vs Taker 10 bps)
against 1h Native Ensemble and Buy & Hold on real Binance USDT-M Futures klines + funding rates.

Outputs:
  - data_persistence/CRYPTO_WALKFORWARD_PROFITABILITY_REPORT.json
  - data_persistence/CRYPTO_WALKFORWARD_PROFITABILITY_REPORT.md
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import pathlib
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone, timedelta
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from crypto_trading.strategies.conditional_prob_rl_strategy import ConditionalProbRLStrategy
from crypto_trading.strategies.institutional_alpha_router import InstitutionalAlphaRouter
from crypto_trading.strategies.fib_condprob_kline_strategy import FibCondProbKLineStrategy
from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy
from crypto_trading.derivatives_data_loader import (
    enrich_ohlcv_with_derivatives,
    fetch_funding_rate_history,
    fetch_open_interest_history,
    fetch_top_trader_ls_ratio,
)

try:
    from crypto_trading.strategies.native_ensemble_strategy import NativeCryptoEnsembleStrategy
except Exception:
    NativeCryptoEnsembleStrategy = None

TZ_TAIPEI = timezone(timedelta(hours=8))

GATE_MIN_SHARPE = 1.00
GATE_MIN_PROFIT_FACTOR = 1.25
GATE_MAX_DRAWDOWN_PCT = 15.0
GATE_MIN_TRADES = 15

BARS_PER_YEAR: dict[str, float] = {
    "1m": 525600.0,
    "3m": 175200.0,
    "5m": 105120.0,
    "15m": 35040.0,
    "1h": 8760.0,
    "4h": 2190.0,
}


@dataclass
class WalkForwardMetrics:
    label: str
    symbol: str
    timeframe: str
    execution_mode: str
    fee_one_way_bps: float
    bars_oos: int
    trades: int
    win_rate_pct: float
    net_return_pct: float
    gross_return_pct: float
    total_fees_pct: float
    total_funding_pct: float
    profit_factor: float
    sharpe_annualized: float
    max_drawdown_pct: float
    buy_hold_return_pct: float
    gate_passed: bool
    gate_reasons: list[str]


def fetch_binance_usdt_klines(
    symbol: str = "BTCUSDT",
    interval: str = "3m",
    total_bars: int = 3000,
    cache_dir: pathlib.Path | None = None,
) -> pd.DataFrame:
    """Fetch real Binance USDT-M Futures klines including taker_buy_base_vol for real OFI."""
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"{symbol}_{interval}_{total_bars}.csv"
        if cache_file.exists() and (time.time() - cache_file.stat().st_mtime) < 1800:
            from crypto_trading.market_data_store import load_ohlcv as _mds_load
            df_cached = _mds_load(cache_file)
            if len(df_cached) >= min(total_bars, 500):
                return df_cached

    rows: list[list[Any]] = []
    end_time: int | None = None
    remaining = int(total_bars)
    while remaining > 0:
        limit = min(1500, remaining)
        params: dict[str, Any] = {"symbol": symbol.upper(), "interval": interval, "limit": limit}
        if end_time is not None:
            params["endTime"] = end_time
        url = "https://fapi.binance.com/fapi/v1/klines?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"User-Agent": "AntigravityQuant-P51/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            batch = json.loads(resp.read().decode("utf-8"))
        if not batch:
            break
        rows = batch + rows
        end_time = int(batch[0][0]) - 1
        remaining -= len(batch)
        if len(batch) < limit:
            break
        time.sleep(0.12)

    df = pd.DataFrame(
        rows,
        columns=[
            "OpenTime", "Open", "High", "Low", "Close", "Volume",
            "CloseTime", "QuoteVol", "Trades", "TakerBuyBaseVol", "TakerBuyQuoteVol", "Ignore",
        ],
    )
    for col in ("Open", "High", "Low", "Close", "Volume", "QuoteVol", "TakerBuyBaseVol"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Timestamp"] = pd.to_datetime(df["OpenTime"], unit="ms", utc=True)
    df = df.drop_duplicates(subset=["OpenTime"]).sort_values("OpenTime").reset_index(drop=True)

    if cache_dir is not None and not df.empty:
        from crypto_trading.market_data_store import save_ohlcv as _mds_save
        _mds_save(cache_dir / f"{symbol}_{interval}_{total_bars}.csv", df, columns=list(df.columns))
    return df


def simulate_walkforward_oos(
    df: pd.DataFrame,
    strategy: Any,
    label: str,
    symbol: str,
    timeframe: str,
    fee_one_way: float = 0.0002,
    slippage_one_way: float = 0.00005,
    funding_rate_8h: float = 0.0001,
    warmup_bars: int = 300,
    tp_atr_mult: float | None = None,
    sl_atr_mult: float | None = None,
    execution_mode: str = "MAKER_FIRST",
    max_stop_loss_pct: float | None = None,
) -> WalkForwardMetrics:
    """Strictly causal bar-by-bar OOS simulation with intrabar hard SL/TP, MTM equity, gap-through SL & funding."""
    from crypto_trading.settings import RISK_PARAMS

    def _safe_pos_float(val: Any, default: float, min_val: float = 0.0) -> float:
        try:
            f = float(val)
        except (TypeError, ValueError):
            return float(default)
        if not math.isfinite(f) or f < min_val:
            return float(default)
        return f

    _wf_sim_guard = "P657_WF_SIM_FINITE_GUARD"
    tp_atr_mult = _safe_pos_float(tp_atr_mult if tp_atr_mult is not None else getattr(strategy, "tp_atr_mult", 4.0), 4.0, 0.0)
    sl_atr_mult = _safe_pos_float(sl_atr_mult if sl_atr_mult is not None else getattr(strategy, "sl_atr_mult", 2.0), 2.0, 0.0)
    _default_max_sl = _safe_pos_float(RISK_PARAMS.get("max_stop_loss_pct", 0.035), 0.035, 0.0)
    _strat_max_sl = _safe_pos_float(getattr(strategy, "max_stop_loss_pct", 0.0) or 0.0, 0.0, 0.0)
    eff_max_sl_pct = _safe_pos_float(
        max_stop_loss_pct if max_stop_loss_pct is not None else (_strat_max_sl if _strat_max_sl > 0.0 else _default_max_sl),
        _default_max_sl,
        0.0,
    )

    sig_df = strategy.generate_signals(df)
    close = pd.to_numeric(sig_df["Close"], errors="coerce").to_numpy(dtype=np.float64)
    open_arr = (
        pd.to_numeric(sig_df["Open"], errors="coerce").fillna(sig_df["Close"]).to_numpy(dtype=np.float64)
        if "Open" in sig_df.columns
        else close
    )
    high = pd.to_numeric(sig_df["High"], errors="coerce").to_numpy(dtype=np.float64)
    low = pd.to_numeric(sig_df["Low"], errors="coerce").to_numpy(dtype=np.float64)
    atr_pct = pd.to_numeric(sig_df.get("ATR_PCT", pd.Series(0.003, index=sig_df.index)), errors="coerce").fillna(0.003).to_numpy(dtype=np.float64)
    signals = pd.to_numeric(sig_df["signal"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    exit_signals = pd.to_numeric(sig_df.get("exit_signal", pd.Series(0, index=sig_df.index)), errors="coerce").fillna(0).to_numpy(dtype=np.int8)
    ambush_px = pd.to_numeric(sig_df.get("ambush_limit_price", pd.Series(0.0, index=sig_df.index)), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    ambush_dir = pd.to_numeric(sig_df.get("ambush_dir", pd.Series(0, index=sig_df.index)), errors="coerce").fillna(0).to_numpy(dtype=np.int8)
    ambush_size = pd.to_numeric(sig_df.get("ambush_size", pd.Series(0.0, index=sig_df.index)), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    pullback_px = pd.to_numeric(sig_df.get("pullback_limit_price", pd.Series(0.0, index=sig_df.index)), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    from crypto_trading.chart_patterns import compute_trader_chart_features
    try:
        _chart_bt = compute_trader_chart_features(sig_df, swing_left=4, swing_right=2)
    except Exception:
        _chart_bt = compute_trader_chart_features(sig_df.iloc[0:0])
    sr_sup_arr = _chart_bt["sr_support"].to_numpy(dtype=np.float64)
    sr_res_arr = _chart_bt["sr_resistance"].to_numpy(dtype=np.float64)
    tl_up_arr = _chart_bt["tl_up_support"].to_numpy(dtype=np.float64)
    tl_dn_arr = _chart_bt["tl_dn_resist"].to_numpy(dtype=np.float64)
    fib_1272_l_arr = _chart_bt["fib_ext_1272_long"].to_numpy(dtype=np.float64)
    fib_1618_l_arr = _chart_bt["fib_ext_1618_long"].to_numpy(dtype=np.float64)
    fib_1272_s_arr = _chart_bt["fib_ext_1272_short"].to_numpy(dtype=np.float64)
    fib_1618_s_arr = _chart_bt["fib_ext_1618_short"].to_numpy(dtype=np.float64)
    psych_sup_arr = _chart_bt["psych_round_support"].to_numpy(dtype=np.float64)
    psych_res_arr = _chart_bt["psych_round_resist"].to_numpy(dtype=np.float64)
    enable_crash_pyr = bool(getattr(strategy, "enable_crash_short_pyramider", False))

    def _apply_bt_chart_brackets(idx_b: int, p_side: int, ep: float, atr_b: float, sl_in: float, tp_in: float) -> tuple[float, float]:
        sl_o, tp_o = float(sl_in), float(tp_in)
        if ep <= 0.0 or atr_b <= 0.0:
            return sl_o, tp_o
        if p_side > 0:
            sups = [x for x in (sr_sup_arr[idx_b], tl_up_arr[idx_b], psych_sup_arr[idx_b]) if math.isfinite(x) and (ep - sl_atr_mult * atr_b) <= x <= (ep - 0.70 * atr_b)]
            if sups:
                floor_sl = ep * (1.0 - eff_max_sl_pct) if eff_max_sl_pct > 0.0 else 0.0
                sl_o = max(sl_o, max(max(sups) - 0.25 * atr_b, floor_sl))
            if tp_o > 0.0:
                risk = max(ep - sl_o, 0.5 * atr_b)
                tps = [x for x in (fib_1272_l_arr[idx_b], fib_1618_l_arr[idx_b], sr_res_arr[idx_b]) if math.isfinite(x) and x >= ep + 1.8 * risk]
                if tps:
                    tp_o = min(max(tp_o, min(tps)), ep + 7.5 * atr_b)
                    pr = psych_res_arr[idx_b]
                    if math.isfinite(pr) and abs(tp_o - pr) <= 0.18 * atr_b and pr > ep + 1.5 * risk:
                        tp_o = pr - 0.06 * atr_b
        elif not enable_crash_pyr:
            ress = [x for x in (sr_res_arr[idx_b], tl_dn_arr[idx_b], psych_res_arr[idx_b]) if math.isfinite(x) and (ep + 0.70 * atr_b) <= x <= (ep + sl_atr_mult * atr_b)]
            if ress:
                ceil_sl = ep * (1.0 + eff_max_sl_pct) if eff_max_sl_pct > 0.0 else (ep * 1.15)
                sl_o = min(sl_o, min(min(ress) + 0.25 * atr_b, ceil_sl))
            if tp_o > 0.0:
                risk = max(sl_o - ep, 0.5 * atr_b)
                tps = [x for x in (fib_1272_s_arr[idx_b], fib_1618_s_arr[idx_b], sr_sup_arr[idx_b]) if math.isfinite(x) and 0.0 < x <= ep - 1.8 * risk]
                if tps:
                    tp_o = max(min(tp_o, max(tps)), max(1e-8, ep - 7.5 * atr_b))
                    ps = psych_sup_arr[idx_b]
                    if math.isfinite(ps) and abs(tp_o - ps) <= 0.18 * atr_b and 0.0 < ps < ep - 1.5 * risk:
                        tp_o = ps + 0.06 * atr_b
        return sl_o, tp_o
    enable_pyramiding = bool(getattr(strategy, "enable_pyramiding", False))
    pyramid_add_frac = float(getattr(strategy, "pyramid_add_fraction", 0.50))
    trail_atr_mult = float(getattr(strategy, "trail_atr_mult", 0.0) or 0.0)
    max_lev_cap = float(getattr(strategy, "max_leverage_scale", 1.35))
    pyramided = False
    breakeven_locked = False
    hold_until_sl_tp = bool(getattr(strategy, "hold_until_sl_tp", False))
    max_hold_bars = int(getattr(strategy, "max_hold_bars", 80))
    bars_held = 0

    n = len(sig_df)
    start_i = min(max(100, warmup_bars), max(1, n - 50))
    bars_per_8h = max(1.0, (8.0 * 60.0) / {"1m": 1.0, "3m": 3.0, "5m": 5.0, "15m": 15.0, "1h": 60.0, "4h": 240.0}.get(timeframe, 3.0))
    funding_per_bar = funding_rate_8h / bars_per_8h

    cash_equity = 1.0
    mtm_equity = 1.0
    peak_equity = 1.0
    max_dd = 0.0
    gross_pnl_sum = 0.0
    total_fees = 0.0
    total_funding = 0.0

    partial_tp_mult = float(getattr(strategy, "partial_tp_atr_mult", 2.0))
    pos = 0.0
    entry_price = 0.0
    hard_sl = 0.0
    hard_tp = 0.0
    partial_tp_price = 0.0
    partial_taken = False
    entry_bar_idx = -1
    peak_fav_px = 0.0
    cur_rt_pnl = 0.0
    pending_ambush: tuple[int, float, float, float] | None = None
    locked_dir_until_reset = 0.0
    post_exit_cooldown = 0
    cooldown_after_exit = {"1m": 20, "3m": 15, "5m": 10, "15m": 6, "1h": 4, "4h": 2}.get(timeframe, 10)
    trade_returns: list[float] = []
    bar_returns: list[float] = []

    for i in range(start_i, n - 1):
        prev_mtm_eq = mtm_equity
        cur_dd_pct = (peak_equity - mtm_equity) / max(peak_equity, 1e-9) * 100.0
        dd_throttle = 0.65 if cur_dd_pct >= 4.0 else 1.0
        target = float(np.clip(signals[i] * dd_throttle, -max_lev_cap, max_lev_cap))
        opened_via_ambush_this_bar = False

        if pos == 0.0 and pending_ambush is not None:
            a_dir, a_px, a_sz, ap_arm = pending_ambush
            pending_ambush = None
            _pen = float(os.getenv("BACKTEST_MAKER_PENETRATION_BPS", "2.0") or "2.0") / 10000.0
            _through = (low[i] <= a_px * (1.0 - _pen)) if a_dir > 0 else (high[i] >= a_px * (1.0 + _pen))
            if _through and (locked_dir_until_reset == 0.0 or np.sign(a_dir) != locked_dir_until_reset):
                pos = float(a_dir) * a_sz
                entry_price = a_px
                entry_bar_idx = i
                opened_via_ambush_this_bar = True
                peak_fav_px = entry_price
                ap_i = max(0.0008, float(ap_arm))
                sl_dist_pct = ap_i * sl_atr_mult
                if eff_max_sl_pct > 0.0:
                    sl_dist_pct = min(sl_dist_pct, eff_max_sl_pct)
                atr_abs = entry_price * ap_i
                if pos > 0:
                    hard_sl = entry_price * (1.0 - sl_dist_pct)
                    hard_tp = (entry_price + tp_atr_mult * atr_abs) if tp_atr_mult > 0.0 else 0.0
                    partial_tp_price = (entry_price + partial_tp_mult * atr_abs) if partial_tp_mult > 0.0 else 0.0
                else:
                    hard_sl = entry_price * (1.0 + sl_dist_pct)
                    hard_tp = (entry_price - tp_atr_mult * atr_abs) if tp_atr_mult > 0.0 else 0.0
                    partial_tp_price = (entry_price - partial_tp_mult * atr_abs) if partial_tp_mult > 0.0 else 0.0
                hard_sl, hard_tp = _apply_bt_chart_brackets(i, 1 if pos > 0 else -1, entry_price, atr_abs, hard_sl, hard_tp)
                partial_taken = False
                fee_in = abs(pos) * fee_one_way
                cash_equity *= (1.0 - fee_in)
                total_fees += fee_in
                cur_rt_pnl = -fee_in
                locked_dir_until_reset = 0.0
                bars_held = 0

        if pos != 0.0:
            exited = False
            is_stop_exit = False
            exit_p = close[i]
            same_bar_fill = (i == entry_bar_idx)
            ap_i = max(0.0008, float(atr_pct[i]))
            atr_abs = entry_price * ap_i
            if pos > 0:
                if low[i] <= hard_sl:
                    exit_p = hard_sl if same_bar_fill else min(open_arr[i], hard_sl)
                    exited = True
                    is_stop_exit = True
                elif not same_bar_fill:
                    if (not partial_taken) and partial_tp_price > 0 and high[i] >= partial_tp_price:
                        half_pos = pos * 0.5
                        raw_part = half_pos * ((partial_tp_price - entry_price) / entry_price)
                        fee_part = abs(half_pos) * fee_one_way
                        net_part = raw_part - fee_part
                        cash_equity *= (1.0 + net_part)
                        gross_pnl_sum += raw_part
                        total_fees += fee_part
                        cur_rt_pnl += net_part
                        pos -= half_pos
                        partial_taken = True
                        hard_tp = 0.0
                        hard_sl = max(hard_sl, entry_price * 1.0016)
                    if hard_tp > 0.0 and high[i] >= hard_tp:
                        exit_p = hard_tp
                        exited = True
                    elif trail_atr_mult > 0.0:
                        peak_fav_px = max(peak_fav_px, high[i]) if peak_fav_px > 0.0 else high[i]
                        hard_sl = max(hard_sl, peak_fav_px - trail_atr_mult * atr_abs)
                    else:
                        gain = high[i] - entry_price
                        if gain >= 1.6 * atr_abs:
                            hard_sl = max(hard_sl, entry_price * 1.0016)
                            breakeven_locked = True
                        if enable_pyramiding and breakeven_locked and (not pyramided) and target > 0:
                            add_sz = min(max_lev_cap - abs(pos), abs(pos) * pyramid_add_frac)
                            if add_sz > 0.05:
                                new_pos = pos + add_sz
                                entry_price = (pos * entry_price + add_sz * close[i]) / new_pos
                                fee_add = add_sz * fee_one_way
                                cash_equity *= (1.0 - fee_add)
                                total_fees += fee_add
                                cur_rt_pnl -= fee_add
                                pos = new_pos
                                hard_sl = max(hard_sl, entry_price * 1.0012)
                                pyramided = True
                        if gain >= 2.2 * atr_abs:
                            _ch_m = 2.5 if gain >= 6.0 * atr_abs else 1.5
                            hard_sl = max(hard_sl, high[i] - _ch_m * atr_abs)
                    if (close[i] - entry_price) >= 1.0 * atr_abs and math.isfinite(tl_up_arr[i]) and entry_price < tl_up_arr[i] < (close[i] - 0.35 * atr_abs):
                        hard_sl = max(hard_sl, tl_up_arr[i] - 0.25 * atr_abs)
                    _occ_cut_l = max(12, int(max_hold_bars * 0.55)) if max_hold_bars > 0 else 24
                    if (not exited) and (not enable_crash_pyr) and bars_held >= _occ_cut_l and (entry_price - close[i]) >= 1.5 * atr_abs:
                        exit_p = close[i]
                        exited = True
                        is_stop_exit = True
                    if eff_max_sl_pct > 0.0:
                        hard_sl = max(hard_sl, entry_price * (1.0 - eff_max_sl_pct))
            else:
                if high[i] >= hard_sl:
                    exit_p = hard_sl if same_bar_fill else max(open_arr[i], hard_sl)
                    exited = True
                    is_stop_exit = True
                elif not same_bar_fill:
                    if (not partial_taken) and (not enable_crash_pyr) and partial_tp_price > 0 and low[i] <= partial_tp_price:
                        half_pos = pos * 0.5
                        raw_part = half_pos * ((partial_tp_price - entry_price) / entry_price)
                        fee_part = abs(half_pos) * fee_one_way
                        net_part = raw_part - fee_part
                        cash_equity *= (1.0 + net_part)
                        gross_pnl_sum += raw_part
                        total_fees += fee_part
                        cur_rt_pnl += net_part
                        pos -= half_pos
                        partial_taken = True
                        hard_tp = 0.0
                        hard_sl = min(hard_sl, entry_price * 0.9984)
                    if hard_tp > 0.0 and low[i] <= hard_tp:
                        exit_p = hard_tp
                        exited = True
                    elif trail_atr_mult > 0.0:
                        peak_fav_px = min(peak_fav_px, low[i]) if peak_fav_px > 0.0 else low[i]
                        hard_sl = min(hard_sl, peak_fav_px + trail_atr_mult * atr_abs)
                    else:
                        gain = entry_price - low[i]
                        if gain >= 1.6 * atr_abs:
                            hard_sl = min(hard_sl, entry_price * 0.9984)
                            breakeven_locked = True
                        if enable_pyramiding and breakeven_locked and (not pyramided) and target < 0:
                            add_sz = min(max_lev_cap - abs(pos), abs(pos) * pyramid_add_frac)
                            if add_sz > 0.05:
                                new_pos = pos - add_sz
                                entry_price = (abs(pos) * entry_price + add_sz * close[i]) / abs(new_pos)
                                fee_add = add_sz * fee_one_way
                                cash_equity *= (1.0 - fee_add)
                                total_fees += fee_add
                                cur_rt_pnl -= fee_add
                                pos = new_pos
                                hard_sl = min(hard_sl, entry_price * 0.9988)
                                pyramided = True
                        if gain >= 2.2 * atr_abs:
                            _ch_ms = 2.5 if gain >= 6.0 * atr_abs else 1.5
                            hard_sl = min(hard_sl, low[i] + _ch_ms * atr_abs)
                    if (not enable_crash_pyr) and (entry_price - close[i]) >= 1.0 * atr_abs and math.isfinite(tl_dn_arr[i]) and (close[i] + 0.35 * atr_abs) < tl_dn_arr[i] < entry_price:
                        hard_sl = min(hard_sl, tl_dn_arr[i] + 0.25 * atr_abs)
                    _occ_cut_s = max(12, int(max_hold_bars * 0.55)) if max_hold_bars > 0 else 24
                    if (not exited) and (not enable_crash_pyr) and bars_held >= _occ_cut_s and (close[i] - entry_price) >= 1.5 * atr_abs:
                        exit_p = close[i]
                        exited = True
                        is_stop_exit = True
                    if eff_max_sl_pct > 0.0:
                        hard_sl = min(hard_sl, entry_price * (1.0 + eff_max_sl_pct))

            if exited:
                raw_r = pos * ((exit_p - entry_price) / entry_price)
                exit_fee = (0.0005 + max(slippage_one_way, 0.0003)) if is_stop_exit else fee_one_way
                fee_cost = abs(pos) * exit_fee
                net_r = raw_r - fee_cost
                cash_equity *= (1.0 + net_r)
                gross_pnl_sum += raw_r
                total_fees += fee_cost
                cur_rt_pnl += net_r
                trade_returns.append(cur_rt_pnl)
                cur_rt_pnl = 0.0
                peak_fav_px = 0.0
                entry_bar_idx = -1
                locked_dir_until_reset = 1.0 if pos > 0 else -1.0
                post_exit_cooldown = cooldown_after_exit
                pos = 0.0
                entry_price = 0.0
                partial_taken = False
                mtm_equity = cash_equity
                peak_equity = max(peak_equity, mtm_equity)
                dd = (peak_equity - mtm_equity) / peak_equity if peak_equity > 0 else 0.0
                max_dd = max(max_dd, dd)
                bar_returns.append((mtm_equity - prev_mtm_eq) / prev_mtm_eq if prev_mtm_eq > 0 else 0.0)
                continue

        if locked_dir_until_reset != 0.0:
            if abs(target) < 0.15 or (target * locked_dir_until_reset < 0):
                locked_dir_until_reset = 0.0
        if post_exit_cooldown > 0:
            post_exit_cooldown -= 1

        _chan_exit = (pos > 0 and exit_signals[i] == 1) or (pos < 0 and exit_signals[i] == -1)
        _timeout_exit = (max_hold_bars > 0 and bars_held >= max_hold_bars) if hold_until_sl_tp else (target == 0.0)
        _should_signal_close = (target * pos < 0) or _chan_exit or _timeout_exit
        if pos != 0.0 and _should_signal_close:
            raw_r = pos * ((close[i] - entry_price) / entry_price)
            fee_cost = abs(pos) * (fee_one_way + slippage_one_way)
            net_r = raw_r - fee_cost
            cash_equity *= (1.0 + net_r)
            gross_pnl_sum += raw_r
            total_fees += fee_cost
            cur_rt_pnl += net_r
            trade_returns.append(cur_rt_pnl)
            cur_rt_pnl = 0.0
            peak_fav_px = 0.0
            entry_bar_idx = -1
            pos = 0.0
            entry_price = 0.0
            partial_taken = False

        can_open_fresh = (post_exit_cooldown == 0) and (locked_dir_until_reset == 0.0 or (target * locked_dir_until_reset < 0))
        if pos == 0.0:
            pyramided = False
            breakeven_locked = False
            bars_held = 0
        else:
            bars_held += 1

        if pos == 0.0 and abs(target) >= 0.15 and can_open_fresh:
            if execution_mode in ("MAKER_PULLBACK", "MAKER_ADAPTIVE") and pullback_px[i] > 0.0:
                pending_ambush = (1 if target > 0 else -1, float(pullback_px[i]), abs(target), float(atr_pct[i]))
            else:
                pos = target
                entry_price = close[i]
                entry_bar_idx = i
                peak_fav_px = entry_price
                fee_cost = abs(pos) * (fee_one_way + slippage_one_way)
                cash_equity *= (1.0 - fee_cost)
                total_fees += fee_cost
                cur_rt_pnl = -fee_cost
                ap = max(0.001, float(atr_pct[i]))
                sl_dist_pct = ap * sl_atr_mult
                if eff_max_sl_pct > 0.0:
                    sl_dist_pct = min(sl_dist_pct, eff_max_sl_pct)
                partial_taken = False
                if pos > 0:
                    hard_sl = entry_price * (1.0 - sl_dist_pct)
                    hard_tp = (entry_price * (1.0 + ap * tp_atr_mult)) if tp_atr_mult > 0.0 else 0.0
                    partial_tp_price = (entry_price * (1.0 + ap * partial_tp_mult)) if partial_tp_mult > 0.0 else 0.0
                else:
                    hard_sl = entry_price * (1.0 + sl_dist_pct)
                    hard_tp = (entry_price * (1.0 - ap * tp_atr_mult)) if tp_atr_mult > 0.0 else 0.0
                    partial_tp_price = (entry_price * (1.0 - ap * partial_tp_mult)) if partial_tp_mult > 0.0 else 0.0
                hard_sl, hard_tp = _apply_bt_chart_brackets(i, 1 if pos > 0 else -1, entry_price, entry_price * ap, hard_sl, hard_tp)

        if pos == 0.0 and pending_ambush is None and post_exit_cooldown == 0 and ambush_dir[i] != 0 and ambush_px[i] > 0.0 and target == 0.0:
            a_dir = int(ambush_dir[i])
            if locked_dir_until_reset == 0.0 or np.sign(a_dir) != locked_dir_until_reset:
                a_sz = float(np.clip(ambush_size[i] * dd_throttle, 0.5, max_lev_cap))
                pending_ambush = (a_dir, float(ambush_px[i]), a_sz, float(atr_pct[i]))

        if pos != 0.0:
            f_cost = pos * funding_per_bar
            cash_equity *= (1.0 - f_cost)
            total_funding += f_cost
            cur_rt_pnl -= f_cost

        if pos != 0.0 and entry_price > 0.0:
            unrealized_r = pos * ((close[i] - entry_price) / entry_price)
            mtm_equity = cash_equity * max(0.0, 1.0 + unrealized_r)
            if entry_bar_idx < i or opened_via_ambush_this_bar:
                worst_px = low[i] if pos > 0 else high[i]
                worst_unreal_r = pos * ((worst_px - entry_price) / entry_price)
                worst_mtm = cash_equity * max(0.0, 1.0 + worst_unreal_r)
                if peak_equity > 0:
                    max_dd = max(max_dd, (peak_equity - worst_mtm) / peak_equity)
        else:
            mtm_equity = cash_equity

        peak_equity = max(peak_equity, mtm_equity)
        dd = (peak_equity - mtm_equity) / peak_equity if peak_equity > 0 else 0.0
        max_dd = max(max_dd, dd)
        bar_returns.append((mtm_equity - prev_mtm_eq) / prev_mtm_eq if prev_mtm_eq > 0 else 0.0)

    if pos != 0.0 and entry_price > 0:
        prev_mtm_eq = mtm_equity
        raw_r = pos * ((close[-1] - entry_price) / entry_price)
        fee_cost = abs(pos) * (fee_one_way + slippage_one_way)
        net_r = raw_r - fee_cost
        cash_equity *= (1.0 + net_r)
        mtm_equity = cash_equity
        gross_pnl_sum += raw_r
        total_fees += fee_cost
        cur_rt_pnl += net_r
        trade_returns.append(cur_rt_pnl)
        peak_equity = max(peak_equity, mtm_equity)
        dd = (peak_equity - mtm_equity) / peak_equity if peak_equity > 0 else 0.0
        max_dd = max(max_dd, dd)
        bar_returns.append((mtm_equity - prev_mtm_eq) / prev_mtm_eq if prev_mtm_eq > 0 else 0.0)

    equity = cash_equity

    finite_trades = [float(r) for r in trade_returns if math.isfinite(float(r))]
    wins = [r for r in finite_trades if r > 0.0]
    losses = [abs(r) for r in finite_trades if r < 0.0]
    win_rate = (len(wins) / len(finite_trades) * 100.0) if finite_trades else 0.0
    pf = (sum(wins) / sum(losses)) if losses else (99.0 if wins else 0.0)

    br = np.array(bar_returns, dtype=np.float64)
    br = br[np.isfinite(br)]
    std_r = float(np.std(br, ddof=1)) if len(br) > 1 else 0.0
    bpy = BARS_PER_YEAR.get(timeframe, 175200.0)
    sharpe = (float(np.mean(br)) / std_r * math.sqrt(bpy)) if (std_r > 1e-12 and math.isfinite(std_r)) else 0.0
    net_ret_pct = (equity - 1.0) * 100.0
    bh_ret_pct = (
        ((close[-1] / close[start_i]) - 1.0) * 100.0
        if (n > start_i and math.isfinite(float(close[start_i])) and float(close[start_i]) > 0.0 and math.isfinite(float(close[-1])))
        else 0.0
    )

    reasons: list[str] = []
    if not all(math.isfinite(v) for v in (net_ret_pct, sharpe, pf, max_dd)):
        reasons.append("non_finite_metric")
    if (not math.isfinite(net_ret_pct)) or net_ret_pct <= 0.0:
        reasons.append(f"net_return={net_ret_pct:.2f}%<=0" if math.isfinite(net_ret_pct) else "net_return=non_finite")
    if (not math.isfinite(sharpe)) or sharpe < GATE_MIN_SHARPE:
        reasons.append(f"sharpe={sharpe:.2f}<{GATE_MIN_SHARPE}" if math.isfinite(sharpe) else "sharpe=non_finite")
    if (not math.isfinite(pf)) or pf < GATE_MIN_PROFIT_FACTOR:
        reasons.append(f"pf={pf:.2f}<{GATE_MIN_PROFIT_FACTOR}" if math.isfinite(pf) else "pf=non_finite")
    if (not math.isfinite(max_dd)) or (max_dd * 100.0 > GATE_MAX_DRAWDOWN_PCT):
        reasons.append(f"max_dd={max_dd*100:.2f}%>{GATE_MAX_DRAWDOWN_PCT}%" if math.isfinite(max_dd) else "max_dd=non_finite")
    if len(finite_trades) < GATE_MIN_TRADES:
        reasons.append(f"trades={len(finite_trades)}<{GATE_MIN_TRADES}")

    def _finite_round(val: float, ndigits: int) -> float:
        return round(float(val), ndigits) if math.isfinite(float(val)) else 0.0

    return WalkForwardMetrics(
        label=label,
        symbol=symbol,
        timeframe=timeframe,
        execution_mode=execution_mode,
        fee_one_way_bps=_finite_round(fee_one_way * 10000.0, 2),
        bars_oos=max(0, n - start_i),
        trades=len(finite_trades),
        win_rate_pct=_finite_round(win_rate, 2),
        net_return_pct=_finite_round(net_ret_pct, 3),
        gross_return_pct=_finite_round(gross_pnl_sum * 100.0, 3),
        total_fees_pct=_finite_round(total_fees * 100.0, 3),
        total_funding_pct=_finite_round(total_funding * 100.0, 4),
        profit_factor=_finite_round(pf, 3),
        sharpe_annualized=_finite_round(sharpe, 3),
        max_drawdown_pct=_finite_round(max_dd * 100.0, 2),
        buy_hold_return_pct=_finite_round(bh_ret_pct, 3),
        gate_passed=(len(reasons) == 0),
        gate_reasons=reasons,
    )


def evaluate_double_oos_nested_gate(
    inner_metrics: WalkForwardMetrics,
    outer_metrics: WalkForwardMetrics,
    *,
    min_sharpe_ratio: float = 0.60,
    min_pf_ratio: float = 0.70,
    max_dd_expansion: float = 1.50,
) -> dict[str, Any]:
    """P83 Double Out-of-Sample (Nested Walk-Forward) stability gate preventing overfit promotion."""
    _nested_guard = "P657_WF_DOUBLE_OOS_FAIL_CLOSED"

    def _as_finite(val: Any) -> float | None:
        try:
            f = float(val)
        except (TypeError, ValueError):
            return None
        return f if math.isfinite(f) else None

    inner_sharpe = _as_finite(getattr(inner_metrics, "sharpe_annualized", None))
    outer_sharpe = _as_finite(getattr(outer_metrics, "sharpe_annualized", None))
    inner_pf = _as_finite(getattr(inner_metrics, "profit_factor", None))
    outer_pf = _as_finite(getattr(outer_metrics, "profit_factor", None))
    inner_dd_raw = _as_finite(getattr(inner_metrics, "max_drawdown_pct", None))
    outer_dd = _as_finite(getattr(outer_metrics, "max_drawdown_pct", None))
    min_sr_thr = _as_finite(min_sharpe_ratio)
    min_pf_thr = _as_finite(min_pf_ratio)
    max_dd_thr = _as_finite(max_dd_expansion)

    reasons: list[str] = []
    if not bool(getattr(inner_metrics, "gate_passed", False)):
        reasons.append("inner_oos_gate_failed")
    if not bool(getattr(outer_metrics, "gate_passed", False)):
        reasons.append("outer_oos_gate_failed")

    if any(
        v is None
        for v in (
            inner_sharpe,
            outer_sharpe,
            inner_pf,
            outer_pf,
            inner_dd_raw,
            outer_dd,
            min_sr_thr,
            min_pf_thr,
            max_dd_thr,
        )
    ):
        reasons.append("non_finite_nested_oos_metrics")
        return {
            "nested_promote_passed": False,
            "verdict": "REJECT_OVERFIT",
            "sharpe_stability_ratio": 0.0,
            "pf_stability_ratio": 0.0,
            "dd_expansion_ratio": 99.0,
            "reasons": reasons,
        }

    inner_dd = max(0.25, inner_dd_raw)
    sharpe_ratio = outer_sharpe / inner_sharpe if inner_sharpe > 0.0 else (1.0 if outer_sharpe > 0.0 else 0.0)
    pf_ratio = outer_pf / inner_pf if inner_pf > 0.0 else (1.0 if outer_pf > 0.0 else 0.0)
    dd_expansion = max(0.0, outer_dd) / inner_dd

    if (not math.isfinite(sharpe_ratio)) or sharpe_ratio < min_sr_thr:
        reasons.append(
            f"sharpe_stability_ratio={sharpe_ratio:.2f}<{min_sr_thr}"
            if math.isfinite(sharpe_ratio)
            else "sharpe_stability_ratio=non_finite"
        )
    if (not math.isfinite(pf_ratio)) or pf_ratio < min_pf_thr:
        reasons.append(
            f"pf_stability_ratio={pf_ratio:.2f}<{min_pf_thr}"
            if math.isfinite(pf_ratio)
            else "pf_stability_ratio=non_finite"
        )
    if (not math.isfinite(dd_expansion)) or dd_expansion > max_dd_thr:
        reasons.append(
            f"dd_expansion_ratio={dd_expansion:.2f}>{max_dd_thr}"
            if math.isfinite(dd_expansion)
            else "dd_expansion_ratio=non_finite"
        )

    passed = len(reasons) == 0
    return {
        "nested_promote_passed": passed,
        "verdict": "PROMOTE" if passed else "REJECT_OVERFIT",
        "sharpe_stability_ratio": round(sharpe_ratio, 4) if math.isfinite(sharpe_ratio) else 0.0,
        "pf_stability_ratio": round(pf_ratio, 4) if math.isfinite(pf_ratio) else 0.0,
        "dd_expansion_ratio": round(dd_expansion, 4) if math.isfinite(dd_expansion) else 99.0,
        "reasons": reasons,
    }


def write_profitability_report(
    results: list[WalkForwardMetrics],
    out_dir: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    _report_guard = "P657_WF_ATOMIC_REPORT_WRITE"
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "CRYPTO_WALKFORWARD_PROFITABILITY_REPORT.json"
    md_path = out_dir / "CRYPTO_WALKFORWARD_PROFITABILITY_REPORT.md"

    def _sharpe_key(item: WalkForwardMetrics) -> float:
        try:
            val = float(item.sharpe_annualized)
        except (TypeError, ValueError):
            return -1e18
        return val if math.isfinite(val) else -1e18

    def _sanitize_json_obj(obj: Any) -> Any:
        if isinstance(obj, float):
            return obj if math.isfinite(obj) else 0.0
        if isinstance(obj, dict):
            return {k: _sanitize_json_obj(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize_json_obj(v) for v in obj]
        return obj

    def _atomic_write_text(target: pathlib.Path, content: str) -> None:
        tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        try:
            tmp.write_text(content, encoding="utf-8", newline="\n")
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    passing = [r for r in results if r.gate_passed]
    best = max(passing, key=_sharpe_key) if passing else (max(results, key=_sharpe_key) if results else None)

    payload = _sanitize_json_obj({
        "generated_at_taipei": datetime.now(TZ_TAIPEI).strftime("%Y-%m-%d %H:%M:%S+08:00"),
        "gate_thresholds": {
            "min_sharpe": GATE_MIN_SHARPE,
            "min_profit_factor": GATE_MIN_PROFIT_FACTOR,
            "max_drawdown_pct": GATE_MAX_DRAWDOWN_PCT,
            "min_trades": GATE_MIN_TRADES,
        },
        "recommended_profile": {
            "passed_gate": bool(passing),
            "label": best.label if best else None,
            "timeframe": best.timeframe if best else "1h",
            "symbol": best.symbol if best else "BTCUSDT",
        },
        "results": [asdict(r) for r in results],
    })
    _atomic_write_text(json_path, json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")

    lines = [
        "# Crypto USDT-M Walk-Forward OOS Profitability Gate Report (P55 Institutional Suite (Zero Phantom Re-Entry))",
        "",
        f"- **Generated (Taipei)**: `{payload['generated_at_taipei']}`",
        f"- **Gate Thresholds**: Net Sharpe >= `{GATE_MIN_SHARPE}`, PF >= `{GATE_MIN_PROFIT_FACTOR}`, Max DD <= `{GATE_MAX_DRAWDOWN_PCT}%`, Trades >= `{GATE_MIN_TRADES}`, Net Return > `0%`",
        f"- **Gate Verdict**: `{'PASS -> ' + best.label if passing and best else 'FAIL (Stay Shadow/Testnet Only)'}`",
        "",
        "| Strategy | Symbol | TF | Exec | Trades | Win% | Net Ret% | Fees% | PF | Sharpe | MaxDD% | B&H% | Gate |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in results:
        verdict = "PASS" if r.gate_passed else "FAIL"
        lines.append(
            f"| {r.label} | {r.symbol} | {r.timeframe} | {r.execution_mode} ({r.fee_one_way_bps}bps) | "
            f"{r.trades} | {r.win_rate_pct:.1f}% | {r.net_return_pct:+.2f}% | {r.total_fees_pct:.2f}% | "
            f"{r.profit_factor:.2f} | {r.sharpe_annualized:.2f} | {r.max_drawdown_pct:.2f}% | "
            f"{r.buy_hold_return_pct:+.2f}% | **{verdict}** |"
        )
    _atomic_write_text(md_path, "\n".join(lines) + "\n")
    return json_path, md_path


def resolve_market_cache_dir(project_root: pathlib.Path = PROJECT_ROOT) -> pathlib.Path:
    """Resolve market_cache directory off cloud-synced Drive onto local state storage."""
    explicit = os.getenv("CRYPTO_MARKET_CACHE_DIR", "").strip()
    if explicit:
        return pathlib.Path(explicit)
    state_env = os.getenv("QUANT_LOCAL_STATE_DIR", "").strip()
    if state_env:
        return pathlib.Path(state_env) / "market_cache"
    try:
        from data_persistence.state_paths import is_cloud_synced_path
        cloud_repo = is_cloud_synced_path(project_root)
    except ImportError:
        cloud_repo = False
    if os.name == "nt" and cloud_repo:
        return pathlib.Path(r"C:\quant_envs\state") / "market_cache"
    return project_root / "data_persistence" / "market_cache"


def main() -> int:
    parser = argparse.ArgumentParser(description="P51 Binance USDT-M Walk-Forward OOS Profitability Gate")
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    parser.add_argument("--bars-1m", type=int, default=15000)
    parser.add_argument("--bars-3m", type=int, default=10000)
    parser.add_argument("--bars-1h", type=int, default=2000)
    parser.add_argument("--bars-4h", type=int, default=4400)
    args = parser.parse_args()

    cache_dir = resolve_market_cache_dir(PROJECT_ROOT)
    results: list[WalkForwardMetrics] = []

    btc_ref_3m = fetch_binance_usdt_klines("BTCUSDT", "3m", args.bars_3m, cache_dir=cache_dir)
    for sym in args.symbols:
        f_df = fetch_funding_rate_history(sym, 500, cache_dir=cache_dir)
        oi_df = fetch_open_interest_history(sym, "5m", 500, cache_dir=cache_dir)
        ls_df = fetch_top_trader_ls_ratio(sym, "15m", 500, cache_dir=cache_dir)

        df_3m = enrich_ohlcv_with_derivatives(
            fetch_binance_usdt_klines(sym, "3m", args.bars_3m, cache_dir=cache_dir), f_df, oi_df, ls_df
        )
        btc_lead = None if sym.upper() == "BTCUSDT" else btc_ref_3m
        router_3m = InstitutionalAlphaRouter(timeframe="3m", fee_roundtrip=0.00036, maker_mode=True)
        _orig_gen = router_3m.generate_signals
        router_3m.generate_signals = lambda d, _g=_orig_gen, _b=btc_lead: _g(d, btc_df=_b)
        results.append(
            simulate_walkforward_oos(
                df_3m,
                router_3m,
                label="InstitutionalRouter_3m_MakerBNB",
                symbol=sym,
                timeframe="3m",
                fee_one_way=0.00018,
                slippage_one_way=0.00003,
                execution_mode="MAKER_BNB",
            )
        )
        fib_3m = FibCondProbKLineStrategy(timeframe="3m", fee_roundtrip=0.0004, maker_mode=True)
        _fib3_gen = fib_3m.generate_signals
        fib_3m.generate_signals = lambda d, _g=_fib3_gen, _b=btc_lead: _g(d, btc_df=_b)
        results.append(
            simulate_walkforward_oos(
                df_3m,
                fib_3m,
                label="FibCondProb_Elite_3m_Maker",
                symbol=sym,
                timeframe="3m",
                fee_one_way=0.0002,
                slippage_one_way=0.00003,
                execution_mode="MAKER_AMBUSH",
            )
        )
        df_5m = enrich_ohlcv_with_derivatives(
            fetch_binance_usdt_klines(sym, "5m", max(2000, args.bars_3m // 2), cache_dir=cache_dir),
            f_df,
            oi_df,
            ls_df,
        )
        btc_ref_5m = df_5m if sym.upper() == "BTCUSDT" else fetch_binance_usdt_klines("BTCUSDT", "5m", max(2000, args.bars_3m // 2), cache_dir=cache_dir)
        btc_lead_5m = None if sym.upper() == "BTCUSDT" else btc_ref_5m
        fib_5m = FibCondProbKLineStrategy(timeframe="5m", fee_roundtrip=0.0004, maker_mode=True)
        _fib5_gen = fib_5m.generate_signals
        fib_5m.generate_signals = lambda d, _g=_fib5_gen, _b=btc_lead_5m: _g(d, btc_df=_b)
        results.append(
            simulate_walkforward_oos(
                df_5m,
                fib_5m,
                label="FibCondProb_Elite_5m_Maker",
                symbol=sym,
                timeframe="5m",
                fee_one_way=0.0002,
                slippage_one_way=0.00003,
                execution_mode="MAKER_AMBUSH",
            )
        )
        results.append(
            simulate_walkforward_oos(
                df_3m,
                ConditionalProbRLStrategy(timeframe="3m", fee_roundtrip=0.0004, maker_mode=True),
                label="CondProb_MTF_KLine_3m_Maker",
                symbol=sym,
                timeframe="3m",
                fee_one_way=0.0002,
                slippage_one_way=0.00003,
                execution_mode="MAKER_FIRST",
            )
        )
        results.append(
            simulate_walkforward_oos(
                df_3m,
                ConditionalProbRLStrategy(timeframe="3m", fee_roundtrip=0.0010, maker_mode=False),
                label="CondProb_MTF_KLine_3m_Taker",
                symbol=sym,
                timeframe="3m",
                fee_one_way=0.0005,
                slippage_one_way=0.00010,
                execution_mode="TAKER",
            )
        )

        df_1m = fetch_binance_usdt_klines(sym, "1m", args.bars_1m, cache_dir=cache_dir)
        results.append(
            simulate_walkforward_oos(
                df_1m,
                ConditionalProbRLStrategy(timeframe="1m", fee_roundtrip=0.0004, maker_mode=True),
                label="CondProb_MTF_KLine_1m_Maker",
                symbol=sym,
                timeframe="1m",
                fee_one_way=0.0002,
                slippage_one_way=0.00003,
                execution_mode="MAKER_FIRST",
            )
        )

        if NativeCryptoEnsembleStrategy is not None:
            df_1h = fetch_binance_usdt_klines(sym, "1h", args.bars_1h, cache_dir=cache_dir)
            results.append(
                simulate_walkforward_oos(
                    df_1h,
                    NativeCryptoEnsembleStrategy(),
                    label="NativeEnsemble_1h_Maker",
                    symbol=sym,
                    timeframe="1h",
                    fee_one_way=0.0002,
                    slippage_one_way=0.00005,
                    execution_mode="MAKER_FIRST",
                )
            )

        df_4h = fetch_binance_usdt_klines(sym, "4h", args.bars_4h, cache_dir=cache_dir)
        f_df_4h = fetch_funding_rate_history(sym, 500, cache_dir=cache_dir)
        oi_df_4h = fetch_open_interest_history(sym, "5m", 500, cache_dir=cache_dir)
        ls_df_4h = fetch_top_trader_ls_ratio(sym, "15m", 500, cache_dir=cache_dir)
        df_4h_deriv = enrich_ohlcv_with_derivatives(df_4h, f_df_4h, oi_df_4h, ls_df_4h)
        results.append(
            simulate_walkforward_oos(
                df_4h_deriv,
                DonchianTrend4hStrategy(timeframe="4h"),
                label="CTA_DonchianTrend_4h_Maker",
                symbol=sym,
                timeframe="4h",
                fee_one_way=0.0002,
                slippage_one_way=0.00003,
                execution_mode="MAKER_PULLBACK",
            )
        )
        try:
            from crypto_trading.strategies.regime_adaptive_router import RegimeAdaptiveRouter
            results.append(
                simulate_walkforward_oos(
                    df_4h_deriv,
                    RegimeAdaptiveRouter(timeframe="4h"),
                    label="RegimeAdaptiveRouter_4h_Maker",
                    symbol=sym,
                    timeframe="4h",
                    fee_one_way=0.0002,
                    slippage_one_way=0.00003,
                    execution_mode="MAKER_ADAPTIVE",
                )
            )
        except Exception as _ra_exc:
            logging.getLogger(__name__).warning("RegimeAdaptiveRouter walk-forward skipped for %s: %s", sym, _ra_exc)

    jp, mp = write_profitability_report(results, PROJECT_ROOT / "data_persistence")
    print(f"Wrote Walk-Forward Profitability Report: {jp} & {mp}")
    print(mp.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
