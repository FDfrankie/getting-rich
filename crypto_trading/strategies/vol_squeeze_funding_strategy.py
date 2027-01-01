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


_P636_VOL_SQUEEZE_FUNDING_HARDENING = True


def _safe_vsf_float(val: Any, default: float, lo: float | None = None, hi: float | None = None) -> float:
    out = default
    if val is not None and not isinstance(val, bool):
        try:
            f = float(val)
            if math.isfinite(f):
                out = f
        except (TypeError, ValueError):
            out = default
    if lo is not None:
        out = max(lo, out)
    if hi is not None:
        out = min(hi, out)
    return out


def _safe_vsf_int(val: Any, default: int, lo: int | None = None, hi: int | None = None) -> int:
    out = default
    if val is not None and not isinstance(val, bool):
        try:
            f = float(val)
            if math.isfinite(f):
                out = int(f)
        except (TypeError, ValueError, OverflowError):
            out = default
    if lo is not None:
        out = max(lo, out)
    if hi is not None:
        out = min(hi, out)
    return out


class VolSqueezeFundingStrategy(BaseStrategy):
    def __init__(
        self,
        timeframe: str = "1h",
        bb_window: int = 20,
        bb_mult: float = 2.0,
        kc_window: int = 20,
        kc_mult: float = 1.5,
        squeeze_lookback: int | None = None,
        squeeze_pct: float | None = None,
        release_lookback: int | None = None,
        breakout_atr_mult: float | None = None,
        vol_mult: float | None = None,
        min_body_ratio: float | None = None,
        atr_span: int = 14,
        sl_atr_mult: float = 2.0,
        trail_atr_mult: float = 2.8,
        tp_atr_mult: float = 4.0,
        max_stop_loss_pct: float = 0.015,
        funding_long_cap: float = 0.0005,
        funding_short_floor: float = -0.0003,
        funding_z_window: int | None = None,
        funding_z_cap: float = 1.5,
        target_ann_vol: float = 0.22,
        min_leverage_scale: float = 0.25,
        max_leverage_scale: float = 0.85,
        pullback_atr_mult: float = 0.15,
        limit_timeout_minutes: int = 20,
        cooldown_bars: int | None = None,
        decouple_vol_sizing: bool = False,
        stateful_hold: bool | None = None,
        max_hold_bars: int = 18,
    ) -> None:
        self.timeframe = str(timeframe or "1h").strip().lower()
        self.preferred_timeframe = self.timeframe
        self.name = f"vol_squeeze_funding_{self.timeframe}"
        self._tf_scale = max(1.0, _BARS_PER_YEAR["1h"] / _BARS_PER_YEAR.get(self.timeframe, 8760.0))
        _is_4h = self.timeframe == "4h"
        self.bb_window = _safe_vsf_int(bb_window, 20, 5)
        self.bb_mult = _safe_vsf_float(bb_mult, 2.0, 0.1)
        self.kc_window = _safe_vsf_int(kc_window, 20, 5)
        self.kc_mult = _safe_vsf_float(kc_mult, 1.5, 0.1)
        _sq_default = max(20, int(round(96.0 / self._tf_scale)))
        self.squeeze_lookback = _safe_vsf_int(squeeze_lookback, _sq_default, 20)
        self.squeeze_pct = _safe_vsf_float(squeeze_pct, 0.35, 0.05, 0.80)
        _rel_default = max(2, int(round(6.0 / self._tf_scale)))
        self.release_lookback = _safe_vsf_int(release_lookback, _rel_default, 1)
        self.breakout_atr_mult = _safe_vsf_float(breakout_atr_mult, 0.25, 0.0)
        self.vol_mult = _safe_vsf_float(vol_mult, 1.10, 0.5)
        self.min_body_ratio = _safe_vsf_float(min_body_ratio, 0.32, 0.0, 0.95)
        self.atr_span = _safe_vsf_int(atr_span, 14, 3)
        self.sl_atr_mult = _safe_vsf_float(sl_atr_mult, 2.0, 0.1)
        self.trail_atr_mult = _safe_vsf_float(trail_atr_mult, 2.8, 0.1)
        self.tp_atr_mult = _safe_vsf_float(tp_atr_mult, 4.0, 0.0)
        self.partial_tp_atr_mult = 0.0
        self.max_stop_loss_pct = _safe_vsf_float(max_stop_loss_pct, 0.015, 0.008, 0.015)
        self.funding_long_cap = _safe_vsf_float(funding_long_cap, 0.0005)
        self.funding_short_floor = _safe_vsf_float(funding_short_floor, -0.0003)
        _fz_default = max(30, int(round(180.0 / self._tf_scale)))
        self.funding_z_window = _safe_vsf_int(funding_z_window, _fz_default, 20)
        self.funding_z_cap = _safe_vsf_float(funding_z_cap, 1.5, 0.1)
        self.target_ann_vol = _safe_vsf_float(target_ann_vol, 0.22, 0.05, 2.0)
        self.min_leverage_scale = _safe_vsf_float(min_leverage_scale, 0.25, 0.05, 5.0)
        self.max_leverage_scale = _safe_vsf_float(max_leverage_scale, 0.85, self.min_leverage_scale, 5.0)
        self.pullback_atr_mult = _safe_vsf_float(pullback_atr_mult, 0.15, 0.0)
        self.limit_timeout_minutes = _safe_vsf_int(limit_timeout_minutes, 20, 1)
        _cd_default = max(1, int(round(4.0 / self._tf_scale)))
        self.cooldown_bars = _safe_vsf_int(cooldown_bars, _cd_default, 0)
        self.decouple_vol_sizing = bool(decouple_vol_sizing)
        self.stateful_hold = bool(decouple_vol_sizing) if stateful_hold is None else bool(stateful_hold)
        self.max_hold_bars = _safe_vsf_int(max_hold_bars, 18, 1)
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
            out["raw_signal"] = np.array([], dtype=np.float64)
            out["ann_vol"] = np.array([], dtype=np.float64)
            out["exit_signal"] = np.array([], dtype=np.int8)
            return out

        close_col = "Close" if "Close" in out.columns else ("close" if "close" in out.columns else "")
        if not close_col:
            out["signal"] = np.zeros(n, dtype=np.float64)
            out["raw_signal"] = np.zeros(n, dtype=np.float64)
            out["ann_vol"] = np.zeros(n, dtype=np.float64)
            out["exit_signal"] = np.zeros(n, dtype=np.int8)
            return out
        open_col = "Open" if "Open" in out.columns else ("open" if "open" in out.columns else "")
        high_col = "High" if "High" in out.columns else ("high" if "high" in out.columns else "")
        low_col = "Low" if "Low" in out.columns else ("low" if "low" in out.columns else "")
        vol_col = "Volume" if "Volume" in out.columns else ("volume" if "volume" in out.columns else "")
        close_s = pd.to_numeric(out[close_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        close_s = close_s.where(close_s > 0.0, np.nan).ffill()
        open_s = pd.to_numeric(out[open_col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(close_s) if open_col else close_s
        high_s = pd.to_numeric(out[high_col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(close_s) if high_col else close_s
        low_s = pd.to_numeric(out[low_col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(close_s) if low_col else close_s
        vol_s = pd.to_numeric(out[vol_col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(lower=0.0) if vol_col else pd.Series(1.0, index=out.index, dtype=np.float64)

        prev_close = close_s.shift(1).fillna(close_s)
        tr = pd.concat(
            [
                (high_s - low_s).abs(),
                (high_s - prev_close).abs(),
                (low_s - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr_s = tr.ewm(alpha=1.0 / float(self.atr_span), adjust=False, min_periods=self.atr_span).mean().replace(0.0, np.nan).ffill().fillna(close_s * 0.005)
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

        _tfs = float(getattr(self, "_tf_scale", 1.0) or 1.0)
        _slope_diff = max(1, int(round(3.0 / _tfs)))
        _vol_med_win = max(8, int(round(20.0 / _tfs)))
        _oi_chg_bars = max(1, int(round(4.0 / _tfs)))
        _ann_vol_win = max(10, int(round(30.0 / _tfs)))
        _btc_ema_span = max(10, int(round(40.0 / _tfs)))
        _btc_ret_bars = max(2, int(round(6.0 / _tfs)))
        mom_ema = close_s.ewm(span=self.bb_window, adjust=False, min_periods=1).mean()
        slope = mom_ema.diff(_slope_diff).fillna(0.0)
        vol_med = vol_s.shift(1).rolling(_vol_med_win, min_periods=max(3, _vol_med_win // 4)).median().replace(0.0, np.nan)
        vol_expand = (vol_s >= self.vol_mult * vol_med).fillna(True)
        bar_range = (high_s - low_s).abs().replace(0.0, np.nan)
        body_ratio = ((close_s - open_s).abs() / bar_range).fillna(0.0)
        strong_body = body_ratio >= self.min_body_ratio

        if "FUNDING_RATE" in out.columns:
            fr_s = pd.to_numeric(out["FUNDING_RATE"], errors="coerce").replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
        elif "funding_rate" in out.columns:
            fr_s = pd.to_numeric(out["funding_rate"], errors="coerce").replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
        else:
            fr_s = pd.Series(0.0, index=out.index, dtype=np.float64)

        fr_mean = fr_s.rolling(self.funding_z_window, min_periods=max(10, min(20, self.funding_z_window // 2))).mean().fillna(0.0)
        fr_std = fr_s.rolling(self.funding_z_window, min_periods=max(10, min(20, self.funding_z_window // 2))).std(ddof=0).replace(0.0, np.nan)
        fr_z = ((fr_s - fr_mean) / fr_std).fillna(0.0).clip(-5.0, 5.0)

        if "OPEN_INTEREST" in out.columns:
            oi_s = pd.to_numeric(out["OPEN_INTEREST"], errors="coerce").replace([np.inf, -np.inf], np.nan)
            oi_s = oi_s.where(oi_s > 0.0, np.nan).ffill()
            oi_chg = oi_s.pct_change(_oi_chg_bars).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-0.5, 0.5)
        elif "open_interest" in out.columns:
            oi_s = pd.to_numeric(out["open_interest"], errors="coerce").replace([np.inf, -np.inf], np.nan)
            oi_s = oi_s.where(oi_s > 0.0, np.nan).ffill()
            oi_chg = oi_s.pct_change(_oi_chg_bars).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-0.5, 0.5)
        else:
            oi_chg = pd.Series(0.0, index=out.index, dtype=np.float64)

        bpy = _BARS_PER_YEAR.get(self.timeframe, 8760.0)
        log_ret = np.log((close_s / prev_close.replace(0.0, np.nan)).clip(lower=1e-9)).fillna(0.0)
        ann_vol = (log_ret.rolling(_ann_vol_win, min_periods=max(5, _ann_vol_win // 3)).std(ddof=0).fillna(0.01) * math.sqrt(bpy)).clip(lower=0.05, upper=3.0)
        vol_lev = (self.target_ann_vol / ann_vol).clip(lower=self.min_leverage_scale, upper=self.max_leverage_scale)

        btc_ok_long = np.ones(n, dtype=bool)
        btc_ok_short = np.ones(n, dtype=bool)
        if btc_df is not None and len(btc_df) >= 20 and "Close" in btc_df.columns:
            try:
                btc_c = pd.to_numeric(btc_df["Close"], errors="coerce").reindex(out.index, method="ffill")
                btc_ema = btc_c.ewm(span=_btc_ema_span, adjust=False, min_periods=1).mean()
                btc_ret = btc_c.pct_change(_btc_ret_bars).fillna(0.0)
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
        vol_ok_arr = vol_expand.to_numpy(dtype=bool)
        body_ok_arr = strong_body.to_numpy(dtype=bool)
        fr_arr = fr_s.to_numpy(dtype=np.float64)
        fr_z_arr = fr_z.to_numpy(dtype=np.float64)
        oi_arr = oi_chg.to_numpy(dtype=np.float64)
        lev_arr = vol_lev.to_numpy(dtype=np.float64)

        signals = np.zeros(n, dtype=np.float64)
        raw_signals = np.zeros(n, dtype=np.float64)
        exit_signals = np.zeros(n, dtype=np.int8)
        entry_styles = np.full(n, "maker_pullback", dtype=object)

        body_arr = body_ratio.to_numpy(dtype=np.float64)
        warmup = max(self.bb_window, self.kc_window, _ann_vol_win)
        last_entry_i = -10**9
        held_dir = 0
        held_raw_mag = 0.0
        held_lev_mag = 0.0
        held_bars = 0
        for i in range(warmup, n):
            if close_arr[i] < mom_arr[i] and slope_arr[i] <= 0.0:
                exit_signals[i] = -1
            elif close_arr[i] > mom_arr[i] and slope_arr[i] >= 0.0:
                exit_signals[i] = 1

            fired_dir = 0
            fired_raw = 0.0
            fired_lev = 0.0
            can_check_entry = (
                (rel_arr[i] or (sq_arr[i - 1] and vol_ok_arr[i]))
                and ((i - last_entry_i) >= self.cooldown_bars)
                and (vol_ok_arr[i] and body_ok_arr[i])
            )
            if can_check_entry:
                long_brk = (close_arr[i] > bb_up_arr[i] - self.breakout_atr_mult * atr_arr[i]) and (slope_arr[i] > 0.0)
                short_brk = (close_arr[i] < bb_lo_arr[i] + self.breakout_atr_mult * atr_arr[i]) and (slope_arr[i] < 0.0)

                long_funding_ok = (fr_arr[i] < self.funding_long_cap) and (fr_z_arr[i] < self.funding_z_cap)
                short_funding_ok = (fr_arr[i] > self.funding_short_floor) and (fr_z_arr[i] > -self.funding_z_cap)

                if long_brk and long_funding_ok and btc_ok_long[i]:
                    fuel = 1.15 if fr_arr[i] < 0.0 else (0.85 if oi_arr[i] < -0.02 else 1.0)
                    fired_dir = 1
                    fired_raw = max(0.35, min(1.0, float(body_arr[i]) * 1.15 * fuel))
                    fired_lev = max(self.min_leverage_scale, min(self.max_leverage_scale, lev_arr[i] * fuel))
                    last_entry_i = i
                elif short_brk and short_funding_ok and btc_ok_short[i]:
                    fuel = 1.15 if fr_arr[i] > 0.0 else (0.85 if oi_arr[i] < -0.02 else 1.0)
                    fired_dir = -1
                    fired_raw = max(0.35, min(1.0, float(body_arr[i]) * 1.15 * fuel))
                    fired_lev = max(self.min_leverage_scale, min(self.max_leverage_scale, lev_arr[i] * fuel))
                    last_entry_i = i

            if self.stateful_hold:
                if fired_dir != 0:
                    held_dir = fired_dir
                    held_raw_mag = fired_raw
                    held_lev_mag = fired_lev
                    held_bars = 1
                elif held_dir != 0:
                    opposing_exit = (held_dir == 1 and exit_signals[i] == -1) or (held_dir == -1 and exit_signals[i] == 1)
                    if opposing_exit or held_bars >= self.max_hold_bars:
                        held_dir = 0
                        held_raw_mag = 0.0
                        held_lev_mag = 0.0
                        held_bars = 0
                    else:
                        held_bars += 1
                if held_dir != 0:
                    decay_mult = max(0.45, 1.0 - 0.025 * max(0, held_bars - 1))
                    raw_signals[i] = round(float(held_dir) * held_raw_mag * decay_mult, 6)
                    signals[i] = round(float(held_dir) * held_lev_mag * decay_mult, 6)
            else:
                if fired_dir != 0:
                    raw_signals[i] = round(float(fired_dir) * fired_raw, 6)
                    signals[i] = round(float(fired_dir) * fired_lev, 6)

        out["ATR"] = atr_arr
        out["ATR_PCT"] = atr_pct_s.to_numpy(dtype=np.float64)
        out["squeeze_on"] = sq_arr.astype(np.int8)
        out["squeeze_release"] = rel_arr.astype(np.int8)
        out["bb_width"] = bb_width.to_numpy(dtype=np.float64)
        out["funding_zscore"] = fr_z_arr
        out["oi_chg_4"] = oi_arr
        out["ann_vol"] = ann_vol.to_numpy(dtype=np.float64)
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
        out["raw_signal"] = raw_signals
        out["signal"] = raw_signals if self.decouple_vol_sizing else signals
        return out
