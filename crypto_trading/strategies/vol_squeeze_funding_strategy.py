"""Volatility-Squeeze Breakout with Funding-Rate & OI Regime Filter (P473).

Low-correlation strategy family grounded in Crypto KB perpetual-futures research:
- Detects Bollinger-inside-Keltner volatility compression and causal release breakouts.
- Filters crowded-long (+0.05%/8h or z>=+1.5) and panic-short (-0.03%/8h or z<=-1.5) entries.
- Scales conviction using strictly causal funding/OI regime alignment and range volatility targeting.
"""
from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import pandas as pd

_logger = logging.getLogger(__name__)

try:
    from crypto_trading.strategies.momentum_breakout import BaseStrategy
except Exception:
    class BaseStrategy:
        name = "base"


_BARS_PER_YEAR: dict[str, float] = {
    "1m": 525600.0,
    "3m": 175200.0,
    "5m": 105120.0,
    "15m": 35040.0,
    "1h": 8760.0,
    "4h": 2190.0,
    "1d": 365.0,
}


class VolSqueezeFundingStrategy(BaseStrategy):
    def __init__(
        self,
        timeframe: str = "1h",
        bb_window: int = 20,
        bb_mult: float = 2.0,
        kc_window: int = 20,
        kc_mult: float = 1.5,
        squeeze_lookback: int = 96,
        squeeze_pct: float = 0.35,
        release_lookback: int = 6,
        breakout_atr_mult: float = 0.25,
        vol_mult: float = 1.10,
        min_body_ratio: float = 0.32,
        atr_span: int = 14,
        sl_atr_mult: float = 2.0,
        trail_atr_mult: float = 2.8,
        tp_atr_mult: float = 4.0,
        max_stop_loss_pct: float = 0.015,
        funding_long_cap: float = 0.0005,
        funding_short_floor: float = -0.0003,
        funding_z_window: int = 180,
        funding_z_cap: float = 1.5,
        target_ann_vol: float = 0.22,
        min_leverage_scale: float = 0.25,
        max_leverage_scale: float = 0.85,
        pullback_atr_mult: float = 0.15,
        limit_timeout_minutes: int = 20,
        cooldown_bars: int = 4,
    ) -> None:
        self.timeframe = str(timeframe or "1h").strip().lower()
        self.preferred_timeframe = self.timeframe
        self.name = f"vol_squeeze_funding_{self.timeframe}"
        self.bb_window = max(5, int(bb_window))
        self.bb_mult = float(bb_mult)
        self.kc_window = max(5, int(kc_window))
        self.kc_mult = float(kc_mult)
        self.squeeze_lookback = max(20, int(squeeze_lookback))
        self.squeeze_pct = max(0.05, min(0.80, float(squeeze_pct)))
        self.release_lookback = max(1, int(release_lookback))
        self.breakout_atr_mult = max(0.0, float(breakout_atr_mult))
        self.vol_mult = max(0.5, float(vol_mult))
        self.min_body_ratio = max(0.0, min(0.95, float(min_body_ratio)))
        self.atr_span = max(3, int(atr_span))
        self.sl_atr_mult = float(sl_atr_mult)
        self.trail_atr_mult = float(trail_atr_mult)
        self.tp_atr_mult = float(tp_atr_mult)
        self.partial_tp_atr_mult = 0.0
        self.max_stop_loss_pct = max(0.008, min(0.015, float(max_stop_loss_pct)))
        self.funding_long_cap = float(funding_long_cap)
        self.funding_short_floor = float(funding_short_floor)
        self.funding_z_window = max(20, int(funding_z_window))
        self.funding_z_cap = float(funding_z_cap)
        self.target_ann_vol = float(target_ann_vol)
        self.min_leverage_scale = float(min_leverage_scale)
        self.max_leverage_scale = float(max_leverage_scale)
        self.pullback_atr_mult = float(pullback_atr_mult)
        self.limit_timeout_minutes = int(limit_timeout_minutes)
        self.cooldown_bars = max(0, int(cooldown_bars))
        self.enable_pyramiding = False

    def generate_signals(
        self,
        df: pd.DataFrame,
        *,
        btc_df: pd.DataFrame | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        out = df.copy()
        n = len(out)
        if n == 0:
            out["signal"] = np.array([], dtype=np.float64)
            out["exit_signal"] = np.array([], dtype=np.int8)
            return out

        close_s = pd.to_numeric(out["Close"], errors="coerce").ffill().bfill()
        open_s = pd.to_numeric(out.get("Open", close_s), errors="coerce").fillna(close_s)
        high_s = pd.to_numeric(out.get("High", close_s), errors="coerce").fillna(close_s)
        low_s = pd.to_numeric(out.get("Low", close_s), errors="coerce").fillna(close_s)
        vol_s = pd.to_numeric(out.get("Volume", 1.0), errors="coerce").fillna(0.0).clip(lower=0.0)

        prev_close = close_s.shift(1).fillna(close_s)
        tr = pd.concat(
            [
                (high_s - low_s).abs(),
                (high_s - prev_close).abs(),
                (low_s - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr_s = tr.ewm(span=self.atr_span, adjust=False, min_periods=1).mean().replace(0.0, np.nan).ffill().fillna(close_s * 0.005)
        atr_pct_s = (atr_s / close_s.replace(0.0, np.nan)).fillna(0.005).clip(lower=1e-5, upper=0.25)

        bb_mid = close_s.rolling(self.bb_window, min_periods=max(5, self.bb_window // 2)).mean()
        bb_std = close_s.rolling(self.bb_window, min_periods=max(5, self.bb_window // 2)).std(ddof=0).fillna(0.0)
        bb_upper = bb_mid + self.bb_mult * bb_std
        bb_lower = bb_mid - self.bb_mult * bb_std
        bb_width = ((bb_upper - bb_lower) / bb_mid.replace(0.0, np.nan)).fillna(0.0)

        kc_mid = close_s.ewm(span=self.kc_window, adjust=False, min_periods=1).mean()
        kc_upper = kc_mid + self.kc_mult * atr_s
        kc_lower = kc_mid - self.kc_mult * atr_s

        bb_in_kc = (bb_upper < kc_upper) & (bb_lower > kc_lower)
        bw_rank = bb_width.rolling(self.squeeze_lookback, min_periods=20).rank(pct=True).fillna(0.5)
        squeeze_on = (bb_in_kc | (bw_rank <= self.squeeze_pct)).astype(bool)
        prior_squeeze = squeeze_on.shift(1).fillna(False).rolling(self.release_lookback, min_periods=1).max() > 0.5
        squeeze_release = prior_squeeze & (~squeeze_on)

        mom_ema = close_s.ewm(span=self.bb_window, adjust=False, min_periods=1).mean()
        slope = mom_ema.diff(3).fillna(0.0)
        vol_med = vol_s.shift(1).rolling(20, min_periods=5).median().replace(0.0, np.nan)
        vol_expand = (vol_s >= self.vol_mult * vol_med).fillna(True)
        bar_range = (high_s - low_s).abs().replace(0.0, np.nan)
        body_ratio = ((close_s - open_s).abs() / bar_range).fillna(0.0)
        strong_body = body_ratio >= self.min_body_ratio

        if "FUNDING_RATE" in out.columns:
            fr_s = pd.to_numeric(out["FUNDING_RATE"], errors="coerce").ffill().fillna(0.0)
        elif "funding_rate" in out.columns:
            fr_s = pd.to_numeric(out["funding_rate"], errors="coerce").ffill().fillna(0.0)
        else:
            fr_s = pd.Series(0.0, index=out.index, dtype=np.float64)

        fr_mean = fr_s.rolling(self.funding_z_window, min_periods=20).mean().fillna(0.0)
        fr_std = fr_s.rolling(self.funding_z_window, min_periods=20).std(ddof=0).replace(0.0, np.nan)
        fr_z = ((fr_s - fr_mean) / fr_std).fillna(0.0).clip(-5.0, 5.0)

        if "OPEN_INTEREST" in out.columns:
            oi_s = pd.to_numeric(out["OPEN_INTEREST"], errors="coerce").ffill()
            oi_chg = oi_s.pct_change(4).fillna(0.0).clip(-0.5, 0.5)
        elif "open_interest" in out.columns:
            oi_s = pd.to_numeric(out["open_interest"], errors="coerce").ffill()
            oi_chg = oi_s.pct_change(4).fillna(0.0).clip(-0.5, 0.5)
        else:
            oi_chg = pd.Series(0.0, index=out.index, dtype=np.float64)

        bpy = _BARS_PER_YEAR.get(self.timeframe, 8760.0)
        log_ret = np.log((close_s / prev_close.replace(0.0, np.nan)).clip(lower=1e-9)).fillna(0.0)
        ann_vol = (log_ret.rolling(30, min_periods=10).std(ddof=0).fillna(0.01) * math.sqrt(bpy)).clip(lower=0.05, upper=3.0)
        vol_lev = (self.target_ann_vol / ann_vol).clip(lower=self.min_leverage_scale, upper=self.max_leverage_scale)

        btc_ok_long = np.ones(n, dtype=bool)
        btc_ok_short = np.ones(n, dtype=bool)
        if btc_df is not None and len(btc_df) >= 20 and "Close" in btc_df.columns:
            try:
                btc_c = pd.to_numeric(btc_df["Close"], errors="coerce").reindex(out.index, method="ffill").bfill()
                btc_ema = btc_c.ewm(span=40, adjust=False, min_periods=1).mean()
                btc_ret = btc_c.pct_change(6).fillna(0.0)
                btc_ok_long = ((btc_c >= btc_ema * 0.992) | (btc_ret >= -0.015)).to_numpy(dtype=bool)
                btc_ok_short = ((btc_c <= btc_ema * 1.008) | (btc_ret <= 0.015)).to_numpy(dtype=bool)
            except Exception as _exc:
                _logger.debug("VolSqueezeFundingStrategy btc alignment skipped: %s", _exc)

        close_arr = close_s.to_numpy(dtype=np.float64)
        mom_arr = mom_ema.to_numpy(dtype=np.float64)
        slope_arr = slope.to_numpy(dtype=np.float64)
        atr_arr = atr_s.to_numpy(dtype=np.float64)
        bb_up_arr = bb_upper.to_numpy(dtype=np.float64)
        bb_lo_arr = bb_lower.to_numpy(dtype=np.float64)
        rel_arr = squeeze_release.to_numpy(dtype=bool)
        sq_arr = squeeze_on.to_numpy(dtype=bool)
        sq_arr = squeeze_on.to_numpy(dtype=bool)
        vol_ok_arr = vol_expand.to_numpy(dtype=bool)
        body_ok_arr = strong_body.to_numpy(dtype=bool)
        fr_arr = fr_s.to_numpy(dtype=np.float64)
        fr_z_arr = fr_z.to_numpy(dtype=np.float64)
        oi_arr = oi_chg.to_numpy(dtype=np.float64)
        lev_arr = vol_lev.to_numpy(dtype=np.float64)

        signals = np.zeros(n, dtype=np.float64)
        exit_signals = np.zeros(n, dtype=np.int8)
        entry_styles = np.full(n, "maker_pullback", dtype=object)

        warmup = max(self.bb_window, self.kc_window, 30)
        last_entry_i = -10**9
        for i in range(warmup, n):
            if close_arr[i] < mom_arr[i] and slope_arr[i] <= 0.0:
                exit_signals[i] = -1
            elif close_arr[i] > mom_arr[i] and slope_arr[i] >= 0.0:
                exit_signals[i] = 1

            if not (rel_arr[i] or (sq_arr[i - 1] and vol_ok_arr[i])):
                continue
            if (i - last_entry_i) < self.cooldown_bars:
                continue
            if not (vol_ok_arr[i] and body_ok_arr[i]):
                continue

            long_brk = (close_arr[i] > bb_up_arr[i] - self.breakout_atr_mult * atr_arr[i]) and (slope_arr[i] > 0.0)
            short_brk = (close_arr[i] < bb_lo_arr[i] + self.breakout_atr_mult * atr_arr[i]) and (slope_arr[i] < 0.0)

            long_funding_ok = (fr_arr[i] < self.funding_long_cap) and (fr_z_arr[i] < self.funding_z_cap)
            short_funding_ok = (fr_arr[i] > self.funding_short_floor) and (fr_z_arr[i] > -self.funding_z_cap)

            if long_brk and long_funding_ok and btc_ok_long[i]:
                fuel = 1.15 if fr_arr[i] < 0.0 else (0.85 if oi_arr[i] < -0.02 else 1.0)
                mag = max(self.min_leverage_scale, min(self.max_leverage_scale, lev_arr[i] * fuel))
                signals[i] = round(mag, 6)
                last_entry_i = i
            elif short_brk and short_funding_ok and btc_ok_short[i]:
                fuel = 1.15 if fr_arr[i] > 0.0 else (0.85 if oi_arr[i] < -0.02 else 1.0)
                mag = max(self.min_leverage_scale, min(self.max_leverage_scale, lev_arr[i] * fuel))
                signals[i] = round(-mag, 6)
                last_entry_i = i

        out["ATR"] = atr_arr
        out["ATR_PCT"] = atr_pct_s.to_numpy(dtype=np.float64)
        out["squeeze_on"] = sq_arr.astype(np.int8)
        out["squeeze_release"] = rel_arr.astype(np.int8)
        out["bb_width"] = bb_width.to_numpy(dtype=np.float64)
        out["funding_zscore"] = fr_z_arr
        out["oi_chg_4"] = oi_arr
        out["vol_leverage"] = lev_arr
        out["entry_style"] = entry_styles
        out["pullback_atr_mult"] = self.pullback_atr_mult
        out["limit_timeout_minutes"] = self.limit_timeout_minutes
        out["pullback_limit_price"] = np.where(
            signals > 0.0,
            np.maximum(1e-9, close_arr - self.pullback_atr_mult * atr_arr),
            np.where(signals < 0.0, close_arr + self.pullback_atr_mult * atr_arr, close_arr),
        )
        out["exit_signal"] = exit_signals
        out["signal"] = signals
        return out
