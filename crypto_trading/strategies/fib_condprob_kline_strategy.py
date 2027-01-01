"""Algorithmic Multi-Timeframe Fibonacci + Empirical-Bayes Conditional-Probability K-Line Engine (P61 Full Edition).

Integrates four elite-trader structural advantages in 100% strictly causal code:
  1. Resting Maker Limit Ambush at Fibonacci Golden Pocket (0.618/0.786 support, 0.382/0.236 resistance) -> 0 slippage, Maker fee only.
  2. 10 SPA-Verified Algorithmic K-Line Patterns (Moser & Brauneis 2026 IREF; Cohen 2021 RQFA) + Expanding-Window Beta-Binomial Conditional Probability (Kronos 2025).
  3. Volatility-Targeted Dynamic Leverage (0.75x-2.75x) + Profit-Locked Pyramiding (zero-risk add-on only after Break-Even Lock >= 1.6*ATR).
  4. Cross-Symbol Relative Strength Rotation (boosts Longs on strongest leaders vs BTC, boosts Shorts on weakest laggards).
"""
from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger("FibCondProbKLineStrategy")


def _fib_safe_float(
    val: Any,
    default: float,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if isinstance(val, bool) or val is None:
        out = float(default)
    else:
        try:
            out = float(val)
        except (TypeError, ValueError):
            out = float(default)
    if not math.isfinite(out):
        out = float(default)
    if min_val is not None and out < min_val:
        out = float(min_val)
    if max_val is not None and out > max_val:
        out = float(max_val)
    return out

try:
    from crypto_trading.strategies.momentum_breakout import BaseStrategy
except Exception:
    class BaseStrategy:
        name = "base"


FIB_LEVELS: tuple[float, ...] = (0.0, 0.236, 0.382, 0.500, 0.618, 0.786, 1.0)
BARS_PER_YEAR_MAP: dict[str, float] = {
    "1m": 525600.0,
    "3m": 175200.0,
    "5m": 105120.0,
    "15m": 35040.0,
    "1h": 8760.0,
    "4h": 2190.0,
    "1d": 365.0,
}


@dataclass
class FibPatternSignal:
    direction: int
    pattern: str
    fib_zone: str
    htf_regime: int
    posterior_win_prob: float
    expected_ev_bps: float
    ambush_limit_price: float


def compute_causal_fibonacci_grid(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    swing_window: int = 96,
    zone_tol: float = 0.045,
) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Compute strictly causal rolling swing High/Low retracement in [0, 1], zone labels, and exact Fib 0.618 / 0.382 prices."""
    n = len(close)
    win = max(1, int(swing_window))
    h_s = pd.to_numeric(pd.Series(high), errors="coerce").replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0)
    l_s = pd.to_numeric(pd.Series(low), errors="coerce").replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0)
    c_arr = pd.to_numeric(pd.Series(close), errors="coerce").replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0).to_numpy(dtype=np.float64)
    s_high = h_s.rolling(win, min_periods=1).max().to_numpy(dtype=np.float64)
    s_low = l_s.rolling(win, min_periods=1).min().to_numpy(dtype=np.float64)
    span = np.maximum(s_high - s_low, 1e-9)
    retr = np.clip(np.nan_to_num((s_high - c_arr) / span, nan=0.5, posinf=1.0, neginf=0.0), 0.0, 1.0)
    fib_618_px = np.nan_to_num(s_high - 0.618 * span, nan=0.0, posinf=0.0, neginf=0.0)
    fib_382_px = np.nan_to_num(s_high - 0.382 * span, nan=0.0, posinf=0.0, neginf=0.0)

    zones: list[str] = ["MID_RANGE"] * n
    for i in range(n):
        r = float(retr[i])
        if 0.50 - zone_tol <= r <= 0.786 + zone_tol:
            zones[i] = "GOLDEN_POCKET_SUPPORT"
        elif 0.236 - zone_tol <= r <= 0.382 + zone_tol:
            zones[i] = "SHALLOW_PULLBACK_RESIST"
        elif r >= 0.88:
            zones[i] = "SWING_LOW_EXTREME"
        elif r <= 0.12:
            zones[i] = "SWING_HIGH_EXTREME"
        else:
            zones[i] = "MID_RANGE"
    return retr, zones, fib_618_px, fib_382_px


def compute_causal_fibonacci_zones(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    swing_window: int = 96,
    zone_tol: float = 0.045,
) -> tuple[np.ndarray, list[str]]:
    retr, zones, _, _ = compute_causal_fibonacci_grid(high, low, close, swing_window=swing_window, zone_tol=zone_tol)
    return retr, zones


def detect_kline_patterns(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    atr: np.ndarray,
) -> tuple[list[str], np.ndarray]:
    """Detect 10 strictly causal algorithmic K-line micro-patterns & directional bias (+1 / -1 / 0)."""
    n = len(close)
    patterns: list[str] = ["NONE"] * n
    dirs = np.zeros(n, dtype=np.int8)
    vol_ma = pd.Series(volume).rolling(20, min_periods=5).mean().to_numpy(dtype=np.float64)

    for i in range(2, n):
        o, h, l, c = float(open_[i]), float(high[i]), float(low[i]), float(close[i])
        o1, h1, l1, c1 = float(open_[i - 1]), float(high[i - 1]), float(low[i - 1]), float(close[i - 1])
        h2, l2 = float(high[i - 2]), float(low[i - 2])
        if not (
            math.isfinite(o) and math.isfinite(h) and math.isfinite(l) and math.isfinite(c)
            and math.isfinite(o1) and math.isfinite(h1) and math.isfinite(l1) and math.isfinite(c1)
            and math.isfinite(h2) and math.isfinite(l2)
        ):
            continue
        atr_raw = float(atr[i])
        a = atr_raw if (math.isfinite(atr_raw) and atr_raw > 1e-9) else 1e-9
        rng = max(h - l, 1e-9)
        body = abs(c - o)
        upper_wick = h - max(o, c)
        lower_wick = min(o, c) - l
        v_cur = float(volume[i])
        v_ma = float(vol_ma[i])
        if math.isfinite(v_cur) and math.isfinite(v_ma) and v_ma > 1e-9:
            vol_ratio = v_cur / v_ma
        else:
            vol_ratio = 0.0

        if l < min(l1, l2) and c > max(l1, o) and lower_wick >= 0.45 * rng and rng >= 0.65 * a:
            patterns[i] = "BULL_HIKKAKE_SWEEP"
            dirs[i] = 1
            continue
        if h > max(h1, h2) and c < min(h1, o) and upper_wick >= 0.45 * rng and rng >= 0.65 * a:
            patterns[i] = "BEAR_HIKKAKE_SWEEP"
            dirs[i] = -1
            continue

        if lower_wick >= 2.0 * max(body, 0.1 * rng) and upper_wick <= 0.28 * rng and rng >= 0.60 * a:
            patterns[i] = "BULL_PIN_BAR"
            dirs[i] = 1
            continue
        if upper_wick >= 2.0 * max(body, 0.1 * rng) and lower_wick <= 0.28 * rng and rng >= 0.60 * a:
            patterns[i] = "BEAR_PIN_BAR"
            dirs[i] = -1
            continue

        if c1 < o1 and c > o and c >= o1 and o <= c1 and body >= 0.55 * a and vol_ratio >= 1.05:
            patterns[i] = "BULL_ENGULFING"
            dirs[i] = 1
            continue
        if c1 > o1 and c < o and c <= o1 and o >= c1 and body >= 0.55 * a and vol_ratio >= 1.05:
            patterns[i] = "BEAR_ENGULFING"
            dirs[i] = -1
            continue

        prev_body = abs(c1 - o1)
        if c1 < o1 and prev_body >= 0.70 * a and c > o and o > c1 and c < o1 and body <= 0.60 * prev_body:
            patterns[i] = "BULL_HARAMI"
            dirs[i] = 1
            continue
        if c1 > o1 and prev_body >= 0.70 * a and c < o and o < c1 and c > o1 and body <= 0.60 * prev_body:
            patterns[i] = "BEAR_HARAMI"
            dirs[i] = -1
            continue

        if body >= 0.72 * rng and rng >= 1.15 * a and vol_ratio >= 1.35:
            if c > o:
                patterns[i] = "BULL_MARUBOZU_VOL"
                dirs[i] = 1
            else:
                patterns[i] = "BEAR_MARUBOZU_VOL"
                dirs[i] = -1

    return patterns, dirs


def compute_relative_strength_multiplier(
    close: np.ndarray,
    btc_close: np.ndarray | None,
    direction: int,
    idx: int,
    lookback: int = 48,
) -> float:
    """Strictly causal cross-symbol Relative Strength rotation scaler (leaders for Longs, laggards for Shorts)."""
    if lookback <= 0 or btc_close is None or idx < lookback or len(btc_close) <= idx or len(close) <= idx:
        return 1.0
    if (
        (not np.isfinite(btc_close[idx]))
        or (not np.isfinite(btc_close[idx - lookback]))
        or btc_close[idx - lookback] <= 0.0
        or (not np.isfinite(close[idx]))
        or (not np.isfinite(close[idx - lookback]))
        or close[idx - lookback] <= 0.0
    ):
        return 1.0
    sym_ret = (close[idx] - close[idx - lookback]) / max(close[idx - lookback], 1e-9)
    btc_ret = (btc_close[idx] - btc_close[idx - lookback]) / max(btc_close[idx - lookback], 1e-9)
    rs = sym_ret - btc_ret
    if not math.isfinite(float(rs)):
        return 1.0
    if direction > 0:
        if rs > 0.004:
            return 1.25
        if rs < -0.008:
            return 0.70
    elif direction < 0:
        if rs < -0.004:
            return 1.25
        if rs > 0.008:
            return 0.70
    return 1.0


class FibCondProbKLineStrategy(BaseStrategy):
    """P61 Full Elite-Trader Structural Imitation Engine (Fibonacci Ambush + Bayesian K-Line + Pyramiding + Vol-Target Leverage + RS Rotation)."""

    def __init__(
        self,
        timeframe: str = "3m",
        *,
        fee_roundtrip: float = 0.0004,
        maker_mode: bool = True,
        swing_window: int | None = None,
        horizon_bars: int = 8,
        min_posterior_prob: float = 0.53,
        min_edge_to_fee_mult: float = 6.0,
        ambush_atr_fee_mult: float = 6.0,
        prior_alpha: float = 6.0,
        prior_beta: float = 6.0,
        tp_atr_mult: float = 4.2,
        partial_tp_atr_mult: float = 2.0,
        sl_atr_mult: float = 1.6,
        target_ann_vol: float = 0.48,
        min_leverage_scale: float = 0.75,
        max_leverage_scale: float = 2.75,
        enable_pyramiding: bool = True,
        pyramid_add_fraction: float = 0.50,
        enable_ambush_limits: bool = True,
        vpin_toxicity_threshold: float = 0.28,
        tfi_adverse_threshold: float = 0.15,
        price_dur_fast_bars: int = 4,
        price_dur_slow_bars: int = 20,
        price_dur_fast_mult: float = 1.15,
        price_dur_slow_mult: float = 0.65,
        price_dur_atr_mult: float = 1.5,
        price_dur_min_move: float = 0.0035,
        price_dur_block_bars: int = 24,
        ls_crowd_z_threshold: float = 1.2,
        ls_crowd_dampen_mult: float = 0.75,
        ls_crowd_boost_mult: float = 1.15,
        squeeze_ema_span: int = 8,
        squeeze_ret_bars: int = 6,
        squeeze_atr_mult: float = 3.0,
        enable_mtf_structure: bool = False,
    ) -> None:
        self.timeframe = str(timeframe or "3m").strip().lower()
        self.preferred_timeframe = self.timeframe
        self.name = f"fib_condprob_kline_{self.timeframe}"
        self.fee_roundtrip = float(fee_roundtrip)
        self.maker_mode = bool(maker_mode)
        self.swing_window = int(swing_window or {"1m": 180, "3m": 96, "5m": 72, "15m": 48, "1h": 48}.get(self.timeframe, 96))
        self.horizon_bars = int(horizon_bars)
        self.min_posterior_prob = float(min_posterior_prob)
        self.min_edge_to_fee_mult = float(min_edge_to_fee_mult)
        self.ambush_atr_fee_mult = float(ambush_atr_fee_mult)
        self.prior_alpha = float(prior_alpha)
        self.prior_beta = float(prior_beta)
        self.tp_atr_mult = float(tp_atr_mult)
        self.partial_tp_atr_mult = float(partial_tp_atr_mult)
        self.sl_atr_mult = float(sl_atr_mult)
        self.target_ann_vol = float(target_ann_vol)
        self.min_leverage_scale = float(min_leverage_scale)
        self.max_leverage_scale = float(max_leverage_scale)
        self.enable_pyramiding = bool(enable_pyramiding)
        self.enable_crash_short_pyramider = False
        self.pyramid_add_fraction = float(pyramid_add_fraction)
        self.enable_ambush_limits = bool(enable_ambush_limits)
        self.vpin_toxicity_threshold = float(vpin_toxicity_threshold)
        self.tfi_adverse_threshold = float(tfi_adverse_threshold)
        self.price_dur_fast_bars = int(price_dur_fast_bars)
        self.price_dur_slow_bars = int(price_dur_slow_bars)
        self.price_dur_fast_mult = float(price_dur_fast_mult)
        self.price_dur_slow_mult = float(price_dur_slow_mult)
        self.price_dur_atr_mult = float(price_dur_atr_mult)
        self.price_dur_min_move = float(price_dur_min_move)
        self.price_dur_block_bars = int(price_dur_block_bars)
        self.ls_crowd_z_threshold = float(ls_crowd_z_threshold)
        self.ls_crowd_dampen_mult = float(ls_crowd_dampen_mult)
        self.ls_crowd_boost_mult = float(ls_crowd_boost_mult)
        self.squeeze_ema_span = int(squeeze_ema_span)
        self.squeeze_ret_bars = int(squeeze_ret_bars)
        self.squeeze_atr_mult = float(squeeze_atr_mult)
        self.enable_mtf_structure = bool(enable_mtf_structure)
        self.mtf_mult_floor = 0.45
        self.mtf_mult_cap = 1.15
        self.hold_until_sl_tp = True
        self.post_cascade_cooldown_bars = 20
        self.post_cascade_size_mult = 0.50
        self.post_cascade_shock_atr_mult = 3.5
        self.adverse_ofi_block_threshold = 0.65
        self.max_hold_bars = int({"1m": 120, "3m": 80, "5m": 60, "15m": 40, "1h": 24}.get(self.timeframe, 80))
        self.min_history_bars = 3000
        self.requires_derivatives = True

    def _ls_crowd_multiplier(self, direction: int, ls_z_val: float) -> float:
        z_clean = _fib_safe_float(ls_z_val, 0.0)
        dir_ls = float(direction) * z_clean
        if dir_ls > self.ls_crowd_z_threshold:
            return self.ls_crowd_dampen_mult
        if dir_ls < -self.ls_crowd_z_threshold:
            return self.ls_crowd_boost_mult
        return 1.0

    def generate_signals(
        self,
        df: pd.DataFrame,
        *,
        btc_df: pd.DataFrame | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Strictly causal bar-by-bar signal + resting Fibonacci ambush limit + vol-targeted leverage generator."""
        if not isinstance(df, pd.DataFrame):
            out = pd.DataFrame()
        else:
            out = df.copy()
        req_cols = ("Open", "High", "Low", "Close", "Volume")
        if out.empty or len(out) < 30 or any(c not in out.columns for c in req_cols):
            out["signal"] = 0.0
            out["ATR_PCT"] = 0.003
            out["ambush_limit_price"] = 0.0
            out["ambush_dir"] = 0
            out["ambush_size"] = 0.0
            out["brain_alpha_score"] = 0.0
            out["vpin_20"] = 0.0
            out["tfi_16"] = 0.0
            out["vpin_toxic_block"] = 0
            out["price_duration"] = 0.0
            out["price_dur_mult"] = 1.0
            out["ls_crowd_mult"] = 1.0
            out["squeeze_block"] = 0
            out["mtf_1h_dir"] = 0
            out["mtf_4h_dir"] = 0
            out["mtf_align_mult"] = 1.0
            return out

        open_ = pd.to_numeric(out["Open"], errors="coerce").replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0).to_numpy(dtype=np.float64)
        high = pd.to_numeric(out["High"], errors="coerce").replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0).to_numpy(dtype=np.float64)
        low = pd.to_numeric(out["Low"], errors="coerce").replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0).to_numpy(dtype=np.float64)
        close = pd.to_numeric(out["Close"], errors="coerce").replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0).to_numpy(dtype=np.float64)
        volume = pd.to_numeric(out["Volume"], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float64)
        n = len(close)

        btc_close: np.ndarray | None = None
        if isinstance(btc_df, pd.DataFrame) and not btc_df.empty and "Close" in btc_df.columns:
            btc_c_raw = pd.to_numeric(btc_df["Close"], errors="coerce").replace([np.inf, -np.inf], np.nan)
            if "OpenTime" in out.columns and "OpenTime" in btc_df.columns:
                left_t = pd.DataFrame(
                    {"_ts": pd.to_numeric(out["OpenTime"], errors="coerce").astype("float64"), "_pos": np.arange(n, dtype=np.int64)}
                ).dropna(subset=["_ts"]).sort_values("_ts", kind="mergesort")
                right_t = pd.DataFrame(
                    {"_ts": pd.to_numeric(btc_df["OpenTime"], errors="coerce").astype("float64"), "_btc_close": btc_c_raw.to_numpy(dtype=np.float64)}
                ).dropna(subset=["_ts"]).sort_values("_ts", kind="mergesort")
                right_t["_btc_close"] = right_t["_btc_close"].ffill()
                right_t = right_t.dropna(subset=["_btc_close"])
                if not left_t.empty and not right_t.empty:
                    merged = pd.merge_asof(left_t, right_t, on="_ts", direction="backward")
                    btc_close = np.full(n, np.nan, dtype=np.float64)
                    btc_close[merged["_pos"].to_numpy(dtype=np.int64)] = merged["_btc_close"].to_numpy(dtype=np.float64)
            elif "Timestamp" in out.columns and "Timestamp" in btc_df.columns:
                l_ts = pd.to_datetime(out["Timestamp"], utc=True, errors="coerce").dt.as_unit("ns")
                r_ts = pd.to_datetime(btc_df["Timestamp"], utc=True, errors="coerce").dt.as_unit("ns")
                left_t = pd.DataFrame({"_ts": l_ts, "_pos": np.arange(n, dtype=np.int64)}).dropna(subset=["_ts"]).sort_values("_ts", kind="mergesort")
                right_t = pd.DataFrame({"_ts": r_ts, "_btc_close": btc_c_raw.to_numpy(dtype=np.float64)}).dropna(subset=["_ts"]).sort_values("_ts", kind="mergesort")
                right_t["_btc_close"] = right_t["_btc_close"].ffill()
                right_t = right_t.dropna(subset=["_btc_close"])
                if not left_t.empty and not right_t.empty:
                    merged = pd.merge_asof(left_t, right_t, on="_ts", direction="backward")
                    btc_close = np.full(n, np.nan, dtype=np.float64)
                    btc_close[merged["_pos"].to_numpy(dtype=np.int64)] = merged["_btc_close"].to_numpy(dtype=np.float64)
            elif isinstance(out.index, pd.DatetimeIndex) and isinstance(btc_df.index, pd.DatetimeIndex):
                l_idx = out.index.tz_localize("UTC") if out.index.tz is None else out.index.tz_convert("UTC")
                r_idx = btc_df.index.tz_localize("UTC") if btc_df.index.tz is None else btc_df.index.tz_convert("UTC")
                left_t = pd.DataFrame({"_ts": pd.to_datetime(l_idx, utc=True).as_unit("ns"), "_pos": np.arange(n, dtype=np.int64)}).dropna(subset=["_ts"]).sort_values("_ts", kind="mergesort")
                right_t = pd.DataFrame({"_ts": pd.to_datetime(r_idx, utc=True).as_unit("ns"), "_btc_close": btc_c_raw.to_numpy(dtype=np.float64)}).dropna(subset=["_ts"]).sort_values("_ts", kind="mergesort")
                right_t["_btc_close"] = right_t["_btc_close"].ffill()
                right_t = right_t.dropna(subset=["_btc_close"])
                if not left_t.empty and not right_t.empty:
                    merged = pd.merge_asof(left_t, right_t, on="_ts", direction="backward")
                    btc_close = np.full(n, np.nan, dtype=np.float64)
                    btc_close[merged["_pos"].to_numpy(dtype=np.int64)] = merged["_btc_close"].to_numpy(dtype=np.float64)
            elif len(btc_df) == n:
                btc_close = btc_c_raw.ffill().to_numpy(dtype=np.float64)

        prev_c = np.concatenate(([close[0]], close[:-1]))
        tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
        atr = pd.Series(tr).ewm(span=14, adjust=False).mean().to_numpy(dtype=np.float64)
        atr_pct = np.clip(atr / np.maximum(close, 1e-9), 0.0005, 0.08)

        log_ret = np.log(np.maximum(close, 1e-9) / np.maximum(prev_c, 1e-9))
        bars_yr = BARS_PER_YEAR_MAP.get(self.timeframe, 175200.0)
        realized_ann_vol = (
            pd.Series(log_ret).rolling(48, min_periods=10).std().fillna(0.002).to_numpy(dtype=np.float64)
            * np.sqrt(bars_yr)
        )
        vol_lev = np.clip(
            self.target_ann_vol / np.maximum(realized_ann_vol, 0.12),
            self.min_leverage_scale,
            self.max_leverage_scale,
        )

        ret_4 = pd.Series(log_ret).rolling(4, min_periods=4).sum()
        var_1 = pd.Series(log_ret).rolling(48, min_periods=16).var().fillna(1e-8)
        var_4 = ret_4.rolling(48, min_periods=16).var().fillna(4e-8)
        hurst_vr4 = (var_4 / np.maximum(4.0 * var_1, 1e-10)).fillna(1.0).clip(0.3, 2.5).to_numpy(dtype=np.float64)
        jump_hits = (np.abs(log_ret) >= 2.2 * atr_pct).astype(np.float64)
        jump_cluster_cnt = pd.Series(jump_hits).rolling(12, min_periods=1).sum().fillna(0.0).to_numpy(dtype=np.float64)

        alpha_101_raw = (close - open_) / np.maximum(high - low, 1e-9)
        alpha_101_ema = pd.Series(alpha_101_raw).ewm(span=5, adjust=False).mean().fillna(0.0).clip(-1.0, 1.0).to_numpy(dtype=np.float64)
        vol_s = pd.Series(volume)
        vol_sum20 = vol_s.rolling(20, min_periods=1).sum().fillna(0.0).to_numpy(dtype=np.float64)
        pv_sum20 = pd.Series(close * volume).rolling(20, min_periods=1).sum().fillna(0.0).to_numpy(dtype=np.float64)
        vwap20 = np.where(vol_sum20 > 1e-9, pv_sum20 / np.maximum(vol_sum20, 1e-9), close)
        vwap_z = np.tanh(((vwap20 - close) / np.maximum(close * atr_pct, 1e-9)) * 0.7)
        brain_alpha_score = np.clip(0.55 * vwap_z - 0.45 * alpha_101_ema, -1.0, 1.0)

        ema_fast = pd.Series(close).ewm(span=24, adjust=False).mean().to_numpy(dtype=np.float64)
        ema_slow = pd.Series(close).ewm(span=96, adjust=False).mean().to_numpy(dtype=np.float64)
        htf_regime = np.where(ema_fast > ema_slow * 1.0008, 1, np.where(ema_fast < ema_slow * 0.9992, -1, 0))

        if "TakerBuyBaseVol" in out.columns:
            tbv = pd.to_numeric(out["TakerBuyBaseVol"], errors="coerce").fillna(
                pd.Series(0.5 * volume, index=out.index)
            ).to_numpy(dtype=np.float64)
            signed_vol = 2.0 * tbv - volume
            ofi = signed_vol / np.maximum(volume, 1e-9)
        else:
            ofi = ((close - low) - (high - close)) / np.maximum(high - low, 1e-9)
            signed_vol = ofi * volume
        ofi_ema = pd.Series(ofi).ewm(span=5, adjust=False).mean().to_numpy(dtype=np.float64)
        vol_s_flow = pd.Series(volume)
        sv_s_flow = pd.Series(signed_vol)
        vpin_20 = (
            sv_s_flow.abs().rolling(20, min_periods=5).sum()
            / vol_s_flow.rolling(20, min_periods=5).sum().clip(lower=1e-9)
        ).fillna(0.0).to_numpy(dtype=np.float64)
        tfi_16 = (
            sv_s_flow.rolling(16, min_periods=5).sum()
            / vol_s_flow.rolling(16, min_periods=5).sum().clip(lower=1e-9)
        ).fillna(0.0).to_numpy(dtype=np.float64)
        vpin_toxic_block = np.zeros(n, dtype=np.int8)

        fib_retr, fib_zones, fib_618_px, fib_382_px = compute_causal_fibonacci_grid(
            high, low, close, swing_window=self.swing_window
        )
        patterns, pat_dirs = detect_kline_patterns(open_, high, low, close, volume, atr)

        stats: dict[tuple[str, str, int], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
        h = self.horizon_bars
        fee_bps = self.fee_roundtrip * 10000.0
        min_req_ev_bps = fee_bps * self.min_edge_to_fee_mult

        signals = np.zeros(n, dtype=np.float64)
        post_probs = np.full(n, 0.5, dtype=np.float64)
        ev_bps_arr = np.zeros(n, dtype=np.float64)
        ambush_px = np.zeros(n, dtype=np.float64)
        ambush_dir = np.zeros(n, dtype=np.int8)
        ambush_size = np.zeros(n, dtype=np.float64)
        post_cascade_regime = np.zeros(n, dtype=np.int8)
        qh_ofi_bias = np.zeros(n, dtype=np.float64)
        last_qh_ofi = 0.0
        if isinstance(df.index, pd.DatetimeIndex):
            ts_idx = df.index
        elif "Timestamp" in out.columns:
            ts_idx = pd.DatetimeIndex(pd.to_datetime(out["Timestamp"], utc=True, errors="coerce"))
        else:
            ts_idx = None
        vol_ma20 = pd.Series(volume).rolling(20, min_periods=5).mean().fillna(1.0).to_numpy(dtype=np.float64)
        cascade_rem = 0
        ls_z_arr = (
            pd.to_numeric(out["TOP_LS_ZSCORE"], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float64)
            if "TOP_LS_ZSCORE" in out.columns
            else np.zeros(n, dtype=np.float64)
        )
        ls_crowd_mult_arr = np.ones(n, dtype=np.float64)

        price_duration = np.zeros(n, dtype=np.float64)
        price_dur_mult = np.ones(n, dtype=np.float64)
        pd_anchor = float(close[0])
        pd_dur = 0
        for i in range(1, n):
            thr = max(self.price_dur_min_move, self.price_dur_atr_mult * float(atr_pct[i]))
            if abs(float(close[i]) - pd_anchor) / max(pd_anchor, 1e-9) >= thr:
                pd_anchor = float(close[i])
                pd_dur = 0
            else:
                pd_dur += 1
            price_duration[i] = float(pd_dur)
            if pd_dur <= self.price_dur_fast_bars:
                price_dur_mult[i] = self.price_dur_fast_mult
            elif pd_dur >= self.price_dur_slow_bars:
                price_dur_mult[i] = self.price_dur_slow_mult
            else:
                price_dur_mult[i] = 1.0

        ema_sq = pd.Series(close).ewm(span=self.squeeze_ema_span, adjust=False).mean().to_numpy(dtype=np.float64)
        ema_sq_slope3 = (
            np.concatenate((np.zeros(3, dtype=np.float64), ema_sq[3:] - ema_sq[:-3]))
            if n > 3
            else np.zeros(n, dtype=np.float64)
        )
        ret_sq = pd.Series(close).pct_change(self.squeeze_ret_bars).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float64)
        squeeze_up = (close > ema_sq) & (ema_sq_slope3 > 0.0) & (ret_sq > self.squeeze_atr_mult * atr_pct)
        squeeze_dn = (close < ema_sq) & (ema_sq_slope3 < 0.0) & (ret_sq < -self.squeeze_atr_mult * atr_pct)
        squeeze_block = np.zeros(n, dtype=np.int8)

        from crypto_trading.chart_patterns import compute_trader_chart_features
        from crypto_trading.mtf_structure import build_causal_htf_features, mtf_multiplier_at

        _chart_defaults: dict[str, np.ndarray] = {
            "sr_support": np.full(n, np.nan, dtype=np.float64),
            "sr_resistance": np.full(n, np.nan, dtype=np.float64),
            "tl_up_support": np.full(n, np.nan, dtype=np.float64),
            "tl_dn_resist": np.full(n, np.nan, dtype=np.float64),
            "sr_flip_long": np.zeros(n, dtype=bool),
            "sr_flip_short": np.zeros(n, dtype=bool),
            "liq_sweep_long": np.zeros(n, dtype=bool),
            "liq_sweep_short": np.zeros(n, dtype=bool),
            "fib_618_px": np.full(n, np.nan, dtype=np.float64),
            "fib_382_px": np.full(n, np.nan, dtype=np.float64),
            "fib_ext_1272_long": np.full(n, np.nan, dtype=np.float64),
            "fib_ext_1618_long": np.full(n, np.nan, dtype=np.float64),
            "fib_ext_1272_short": np.full(n, np.nan, dtype=np.float64),
            "fib_ext_1618_short": np.full(n, np.nan, dtype=np.float64),
            "chart_confluence_long": np.zeros(n, dtype=np.float64),
            "chart_confluence_short": np.zeros(n, dtype=np.float64),
            "wedge_break_long": np.zeros(n, dtype=bool),
            "wedge_break_short": np.zeros(n, dtype=bool),
            "double_bottom_long": np.zeros(n, dtype=bool),
            "double_top_short": np.zeros(n, dtype=bool),
            "psych_round_support": np.full(n, np.nan, dtype=np.float64),
            "psych_round_resist": np.full(n, np.nan, dtype=np.float64),
        }
        chart_cols: dict[str, np.ndarray] = dict(_chart_defaults)
        try:
            chart_df = compute_trader_chart_features(out, swing_left=4, swing_right=2)
            if isinstance(chart_df, pd.DataFrame) and len(chart_df) == n:
                for col in chart_df.columns:
                    chart_cols[col] = chart_df[col].to_numpy()
        except Exception as _chart_exc:
            logger.debug("compute_trader_chart_features failed; using neutral arrays: %s", _chart_exc)
        chart_conf_l = chart_cols["chart_confluence_long"]
        chart_conf_s = chart_cols["chart_confluence_short"]
        c_fib_618 = chart_cols["fib_618_px"]
        c_fib_382 = chart_cols["fib_382_px"]
        c_tl_up = chart_cols["tl_up_support"]
        c_tl_dn = chart_cols["tl_dn_resist"]
        c_sr_flip_l = chart_cols["sr_flip_long"]
        c_sr_flip_s = chart_cols["sr_flip_short"]
        c_liq_l = chart_cols["liq_sweep_long"]
        c_liq_s = chart_cols["liq_sweep_short"]
        c_wedge_l = chart_cols["wedge_break_long"]
        c_wedge_s = chart_cols["wedge_break_short"]
        c_dbl_l = chart_cols["double_bottom_long"]
        c_dbl_s = chart_cols["double_top_short"]
        c_psych_sup = chart_cols["psych_round_support"]
        c_psych_res = chart_cols["psych_round_resist"]

        mtf1h_feat: dict[str, np.ndarray] = {"htf_trend_dir": np.zeros(n, dtype=np.int8)}
        mtf4h_feat: dict[str, np.ndarray] = {"htf_trend_dir": np.zeros(n, dtype=np.int8)}
        try:
            mtf_1h = build_causal_htf_features(out, "1h")
            mtf_4h = build_causal_htf_features(out, "4h")
            if isinstance(mtf_1h, pd.DataFrame) and len(mtf_1h) == n:
                mtf1h_feat = {c: mtf_1h[c].to_numpy() for c in mtf_1h.columns}
            if isinstance(mtf_4h, pd.DataFrame) and len(mtf_4h) == n:
                mtf4h_feat = {c: mtf_4h[c].to_numpy() for c in mtf_4h.columns}
        except Exception as _mtf_exc:
            logger.debug("build_causal_htf_features failed; using neutral arrays: %s", _mtf_exc)
        if "htf_trend_dir" not in mtf1h_feat or len(mtf1h_feat["htf_trend_dir"]) != n:
            mtf1h_feat["htf_trend_dir"] = np.zeros(n, dtype=np.int8)
        if "htf_trend_dir" not in mtf4h_feat or len(mtf4h_feat["htf_trend_dir"]) != n:
            mtf4h_feat["htf_trend_dir"] = np.zeros(n, dtype=np.int8)
        mtf_align_mult = np.ones(n, dtype=np.float64)

        def _mtf_mult(idx: int, direction: int) -> float:
            if not self.enable_mtf_structure:
                return 1.0
            m1h = mtf_multiplier_at(mtf1h_feat, idx, direction, float(close[idx]))
            m4h = mtf_multiplier_at(mtf4h_feat, idx, direction, float(close[idx]))
            g = math.sqrt(max(m1h, 0.0) * max(m4h, 0.0))
            if not math.isfinite(g):
                return 1.0
            return float(min(self.mtf_mult_cap, max(self.mtf_mult_floor, g)))

        for i in range(n):
            past_i = i - h
            if past_i >= 2 and pat_dirs[past_i] != 0:
                p_dir = int(pat_dirs[past_i])
                key_past = (patterns[past_i], fib_zones[past_i], int(htf_regime[past_i]))
                c_p0 = max(float(close[past_i]), 1e-9)
                a_p0 = max(float(atr[past_i]), c_p0 * 0.001)
                tp_dist = self.tp_atr_mult * a_p0
                sl_dist = self.sl_atr_mult * a_p0
                tb_ret_bps: float | None = None
                for k_tb in range(past_i + 1, i + 1):
                    if p_dir == 1:
                        if float(low[k_tb]) <= c_p0 - sl_dist:
                            tb_ret_bps = -(sl_dist / c_p0) * 10000.0
                            break
                        if float(high[k_tb]) >= c_p0 + tp_dist:
                            tb_ret_bps = (tp_dist / c_p0) * 10000.0
                            break
                    else:
                        if float(high[k_tb]) >= c_p0 + sl_dist:
                            tb_ret_bps = -(sl_dist / c_p0) * 10000.0
                            break
                        if float(low[k_tb]) <= c_p0 - tp_dist:
                            tb_ret_bps = (tp_dist / c_p0) * 10000.0
                            break
                realized_ret_bps = tb_ret_bps if tb_ret_bps is not None else (p_dir * ((close[i] - c_p0) / c_p0) * 10000.0)
                st = stats[key_past]
                st[1] += 1.0
                if realized_ret_bps > fee_bps:
                    st[0] += 1.0
                    st[2] += realized_ret_bps
                else:
                    st[3] += abs(min(0.0, realized_ret_bps))

            if i < max(60, h + 10):
                continue

            cur_reg = int(htf_regime[i])
            atr_bps = float(atr_pct[i]) * 10000.0
            bar_ret_abs = abs(close[i] - close[i - 1]) / max(close[i - 1], 1e-9) if i > 0 else 0.0
            bar_vol_ratio = volume[i] / max(vol_ma20[i], 1e-9)
            if (atr_pct[i] > 1e-9 and bar_ret_abs >= self.post_cascade_shock_atr_mult * atr_pct[i]) or (
                bar_vol_ratio >= 4.0 and (high[i] - low[i]) >= 3.0 * max(atr[i], 1e-9)
            ):
                cascade_rem = self.post_cascade_cooldown_bars
            elif cascade_rem > 0:
                cascade_rem -= 1
            post_cascade_regime[i] = 1 if cascade_rem > 0 else 0
            cascade_mult = self.post_cascade_size_mult if cascade_rem > 0 else 1.0

            if ts_idx is not None and pd.notna(ts_idx[i]) and (int(ts_idx[i].minute) % 15 == 0):
                last_qh_ofi = float(ofi[i])
            qh_ofi_bias[i] = last_qh_ofi

            vr_val = float(hurst_vr4[i])
            jc_cnt = float(jump_cluster_cnt[i])
            v129_mult = (0.70 if jc_cnt >= 2.0 else 1.0) * (1.08 if vr_val >= 1.15 else (0.85 if vr_val < 0.78 else 1.0))
            b_score = float(brain_alpha_score[i])
            pd_mult = float(price_dur_mult[i])
            is_dead_chop = (self.price_dur_block_bars > 0) and (price_duration[i] >= self.price_dur_block_bars)

            trend_sep = abs(ema_fast[i] - ema_slow[i]) / max(close[i], 1e-9)
            min_trend_sep = max(0.0022, 0.85 * float(atr_pct[i]))
            if self.enable_ambush_limits and (not is_dead_chop) and cur_reg != 0 and trend_sep >= min_trend_sep and atr_bps >= fee_bps * self.ambush_atr_fee_mult:
                is_toxic_ambush = (
                    vpin_20[i] >= self.vpin_toxicity_threshold
                    and (float(cur_reg) * float(tfi_16[i])) < -self.tfi_adverse_threshold
                )
                is_sq_ambush = (cur_reg == -1 and bool(squeeze_up[i])) or (cur_reg == 1 and bool(squeeze_dn[i]))
                if is_toxic_ambush or is_sq_ambush:
                    if is_toxic_ambush:
                        vpin_toxic_block[i] = 1
                    if is_sq_ambush:
                        squeeze_block[i] = 1
                elif (
                    cur_reg == 1
                    and ofi_ema[i] >= -0.05
                    and ofi[i] > -self.adverse_ofi_block_threshold
                    and 0.0 < fib_618_px[i] < close[i]
                    and (close[i] - fib_618_px[i]) <= 1.6 * atr[i]
                ):
                    rs_mult = compute_relative_strength_multiplier(close, btc_close, 1, i)
                    qh_mult = 1.08 if last_qh_ofi > 0.25 else (0.90 if last_qh_ofi < -0.35 else 1.0)
                    brain_ambush_mult = 1.15 if b_score >= 0.20 else (0.95 if b_score <= -0.35 else 1.0)
                    ls_m = self._ls_crowd_multiplier(1, float(ls_z_arr[i]))
                    ls_crowd_mult_arr[i] = ls_m
                    _target_l = float(c_fib_618[i]) if np.isfinite(c_fib_618[i]) and (0.2 * atr[i] <= close[i] - c_fib_618[i] <= 2.2 * atr[i]) else float(fib_618_px[i])
                    if np.isfinite(c_tl_up[i]) and (0.1 * atr[i] <= close[i] - c_tl_up[i] <= 1.4 * atr[i]):
                        _target_l = max(_target_l, float(c_tl_up[i]))
                    if np.isfinite(c_psych_sup[i]) and abs(_target_l - float(c_psych_sup[i])) <= 0.15 * atr[i]:
                        _target_l = min(float(close[i]) * 0.9995, float(c_psych_sup[i]) + 0.04 * atr[i])
                    _conf_l = _fib_safe_float(chart_conf_l[i], 0.0, min_val=0.0, max_val=2.0)
                    _chart_boost_l = min(1.25, 1.0 + 0.25 * _conf_l)
                    _raw_amb_l = float(vol_lev[i] * 0.85 * rs_mult * qh_mult * cascade_mult * v129_mult * brain_ambush_mult * pd_mult * ls_m * _chart_boost_l)
                    if math.isfinite(_target_l) and _target_l > 0.0 and math.isfinite(_raw_amb_l):
                        ambush_px[i] = float(_target_l)
                        ambush_dir[i] = 1
                        ambush_size[i] = float(np.clip(_raw_amb_l, self.min_leverage_scale * cascade_mult * 0.7, self.max_leverage_scale))
                        if self.enable_mtf_structure:
                            m_mtf = _mtf_mult(i, int(ambush_dir[i]))
                            mtf_align_mult[i] = m_mtf
                            ambush_size[i] = float(np.clip(ambush_size[i] * m_mtf, 0.0, self.max_leverage_scale))
                elif (
                    cur_reg == -1
                    and ofi_ema[i] <= 0.05
                    and ofi[i] < self.adverse_ofi_block_threshold
                    and fib_382_px[i] > close[i]
                    and (fib_382_px[i] - close[i]) <= 1.6 * atr[i]
                ):
                    rs_mult = compute_relative_strength_multiplier(close, btc_close, -1, i)
                    qh_mult = 1.08 if last_qh_ofi < -0.25 else (0.90 if last_qh_ofi > 0.35 else 1.0)
                    brain_ambush_mult = 1.15 if (-b_score) >= 0.20 else (0.95 if (-b_score) <= -0.35 else 1.0)
                    ls_m = self._ls_crowd_multiplier(-1, float(ls_z_arr[i]))
                    ls_crowd_mult_arr[i] = ls_m
                    _target_s = float(c_fib_382[i]) if np.isfinite(c_fib_382[i]) and (0.2 * atr[i] <= c_fib_382[i] - close[i] <= 2.2 * atr[i]) else float(fib_382_px[i])
                    if np.isfinite(c_tl_dn[i]) and (0.1 * atr[i] <= c_tl_dn[i] - close[i] <= 1.4 * atr[i]):
                        _target_s = min(_target_s, float(c_tl_dn[i]))
                    if np.isfinite(c_psych_res[i]) and abs(_target_s - float(c_psych_res[i])) <= 0.15 * atr[i]:
                        _target_s = max(float(close[i]) * 1.0005, float(c_psych_res[i]) - 0.04 * atr[i])
                    _conf_s = _fib_safe_float(chart_conf_s[i], 0.0, min_val=0.0, max_val=2.0)
                    _chart_boost_s = min(1.25, 1.0 + 0.25 * _conf_s)
                    _raw_amb_s = float(vol_lev[i] * 0.85 * rs_mult * qh_mult * cascade_mult * v129_mult * brain_ambush_mult * pd_mult * ls_m * _chart_boost_s)
                    if math.isfinite(_target_s) and _target_s > 0.0 and math.isfinite(_raw_amb_s):
                        ambush_px[i] = float(_target_s)
                        ambush_dir[i] = -1
                        ambush_size[i] = float(np.clip(_raw_amb_s, self.min_leverage_scale * cascade_mult * 0.7, self.max_leverage_scale))
                        if self.enable_mtf_structure:
                            m_mtf = _mtf_mult(i, int(ambush_dir[i]))
                            mtf_align_mult[i] = m_mtf
                            ambush_size[i] = float(np.clip(ambush_size[i] * m_mtf, 0.0, self.max_leverage_scale))

            if is_dead_chop:
                continue
            cur_dir = int(pat_dirs[i])
            if cur_dir == 0:
                continue

            if (
                vpin_20[i] >= self.vpin_toxicity_threshold
                and (float(cur_dir) * float(tfi_16[i])) < -self.tfi_adverse_threshold
            ):
                vpin_toxic_block[i] = 1
                continue
            if (cur_dir == -1 and bool(squeeze_up[i])) or (cur_dir == 1 and bool(squeeze_dn[i])):
                squeeze_block[i] = 1
                continue

            cur_pat = patterns[i]
            cur_zone = fib_zones[i]
            _has_chart_l = bool(c_sr_flip_l[i] or c_liq_l[i] or c_wedge_l[i] or c_dbl_l[i] or chart_conf_l[i] >= 0.40)
            _has_chart_s = bool(c_sr_flip_s[i] or c_liq_s[i] or c_wedge_s[i] or c_dbl_s[i] or chart_conf_s[i] >= 0.40)
            fib_long_ok = cur_zone in ("GOLDEN_POCKET_SUPPORT", "SWING_LOW_EXTREME") or (cur_reg == 1 and (cur_zone == "MID_RANGE" or _has_chart_l))
            fib_short_ok = cur_zone in ("SHALLOW_PULLBACK_RESIST", "SWING_HIGH_EXTREME") or (cur_reg == -1 and (cur_zone == "MID_RANGE" or _has_chart_s))
            if cur_dir == 1 and not fib_long_ok:
                continue
            if cur_dir == -1 and not fib_short_ok:
                continue

            if cur_dir == 1 and ofi_ema[i] < -0.25:
                continue
            if cur_dir == -1 and ofi_ema[i] > 0.25:
                continue
            dir_b = cur_dir * b_score

            st_cur = stats[(cur_pat, cur_zone, cur_reg)]
            wins, trials, sum_win_bps, sum_loss_bps = st_cur
            aligned_boost = 1.2 if (cur_dir == cur_reg and ("GOLDEN_POCKET" in cur_zone or "SWEEP" in cur_pat)) else 0.0
            a0 = self.prior_alpha + aligned_boost
            b0 = self.prior_beta
            p_win = (a0 + wins) / (a0 + b0 + trials)

            prior_win_bps = self.tp_atr_mult * 0.65 * atr_bps
            prior_loss_bps = self.sl_atr_mult * atr_bps
            avg_win_bps = (prior_win_bps * 4.0 + sum_win_bps) / (4.0 + wins)
            avg_loss_bps = (prior_loss_bps * 4.0 + sum_loss_bps) / (4.0 + max(0.0, trials - wins))

            ev_bps = p_win * avg_win_bps - (1.0 - p_win) * avg_loss_bps - fee_bps
            post_probs[i] = p_win
            ev_bps_arr[i] = ev_bps

            if p_win >= self.min_posterior_prob and ev_bps >= min_req_ev_bps:
                rr = max(0.5, avg_win_bps / max(avg_loss_bps, 1.0))
                kelly_f = max(0.0, p_win - (1.0 - p_win) / rr)
                rs_mult = compute_relative_strength_multiplier(close, btc_close, cur_dir, i)
                qh_mult = 1.08 if (cur_dir * last_qh_ofi) > 0.25 else (0.90 if (cur_dir * last_qh_ofi) < -0.35 else 1.0)
                brain_mult = 1.15 if dir_b >= 0.20 else (0.95 if dir_b <= -0.35 else 1.0)
                ls_m = self._ls_crowd_multiplier(cur_dir, float(ls_z_arr[i]))
                ls_crowd_mult_arr[i] = ls_m
                _ch_sc = _fib_safe_float(chart_conf_l[i] if cur_dir == 1 else chart_conf_s[i], 0.0, min_val=0.0, max_val=2.0)
                _chart_mult = min(1.25, 1.0 + 0.25 * _ch_sc)
                raw_size = float(vol_lev[i] * (0.75 + 1.25 * kelly_f) * rs_mult * qh_mult * cascade_mult * v129_mult * brain_mult * pd_mult * ls_m * _chart_mult)
                if not math.isfinite(raw_size):
                    continue
                size = float(np.clip(raw_size, self.min_leverage_scale * cascade_mult * 0.7, self.max_leverage_scale))
                if self.enable_mtf_structure:
                    m_mtf = _mtf_mult(i, cur_dir)
                    mtf_align_mult[i] = m_mtf
                    size = float(np.clip(size * m_mtf, 0.0, self.max_leverage_scale))
                signals[i] = float(cur_dir) * size

        out["ATR"] = atr
        out["ATR_PCT"] = atr_pct
        out["fib_retracement"] = fib_retr
        out["fib_zone"] = fib_zones
        out["kline_pattern"] = patterns
        out["htf_regime"] = htf_regime
        out["cond_win_prob"] = post_probs
        out["meta_prob"] = post_probs
        out["expected_ev_bps"] = ev_bps_arr
        out["expected_edge"] = ev_bps_arr / 10000.0
        for _ckey in (
            "sr_support", "sr_resistance", "tl_up_support", "tl_dn_resist",
            "sr_flip_long", "sr_flip_short", "liq_sweep_long", "liq_sweep_short",
            "fib_ext_1272_long", "fib_ext_1618_long", "fib_ext_1272_short", "fib_ext_1618_short",
            "chart_confluence_long", "chart_confluence_short",
        ):
            out[_ckey] = chart_cols[_ckey]
        out["vol_leverage"] = vol_lev
        out["ambush_limit_price"] = ambush_px
        out["ambush_dir"] = ambush_dir
        out["ambush_size"] = ambush_size
        out["post_cascade_regime"] = post_cascade_regime
        out["qh_ofi_bias"] = qh_ofi_bias
        out["hurst_vr4"] = hurst_vr4
        out["jump_cluster_cnt"] = jump_cluster_cnt
        out["brain_alpha_score"] = brain_alpha_score
        out["vpin_20"] = vpin_20
        out["tfi_16"] = tfi_16
        out["vpin_toxic_block"] = vpin_toxic_block
        out["price_duration"] = price_duration
        out["price_dur_mult"] = price_dur_mult
        out["ls_crowd_mult"] = ls_crowd_mult_arr
        out["squeeze_block"] = squeeze_block
        out["mtf_1h_dir"] = mtf1h_feat["htf_trend_dir"].astype(np.int8)
        out["mtf_4h_dir"] = mtf4h_feat["htf_trend_dir"].astype(np.int8)
        out["mtf_align_mult"] = mtf_align_mult
        out["signal"] = signals
        return out
