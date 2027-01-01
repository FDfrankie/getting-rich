from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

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


_P635_VOL_TARGET_TSMOM_HARDENING = True


def _safe_vt_float(val: Any, default: float, lo: float, hi: float | None = None) -> float:
    out = default
    if val is not None and not isinstance(val, bool):
        try:
            f = float(val)
            if math.isfinite(f):
                out = f
        except (TypeError, ValueError):
            out = default
    out = max(lo, out)
    if hi is not None:
        out = min(hi, out)
    return out


def _safe_vt_int(val: Any, default: int, lo: int, hi: int | None = None) -> int:
    out = default
    if val is not None and not isinstance(val, bool):
        try:
            f = float(val)
            if math.isfinite(f):
                out = int(f)
        except (TypeError, ValueError, OverflowError):
            out = default
    out = max(lo, out)
    if hi is not None:
        out = min(hi, out)
    return out


class VolTargetTSMOMStrategy(BaseStrategy):
    def __init__(
        self,
        timeframe: str = "4h",
        lookback_bars: int = 240,
        vol_window_bars: int = 90,
        target_ann_vol: float = 0.25,
        max_leverage_scale: float = 1.0,
        min_momentum_abs: float = 0.01,
        rebalance_deadband: float = 0.05,
        max_stop_loss_pct: float = 0.015,
        vol_estimator: str | None = None,
        fast_lookback_bars: int | None = None,
        counter_trend_threshold: float | None = None,
        hard_reversal_threshold: float | None = None,
        counter_trend_scale: float | None = None,
        counter_trend_vol_mult: float | None = None,
        hard_reversal_vol_mult: float | None = None,
        decouple_vol_sizing: bool = False,
        multi_horizon: bool = False,
        horizon_ratios: tuple[float, ...] = (0.20, 0.50, 1.0),
        horizon_weights: tuple[float, ...] = (0.20, 0.35, 0.45),
    ) -> None:
        import os as _os
        self.timeframe = str(timeframe or "4h").strip().lower()
        self.preferred_timeframe = self.timeframe
        self.name = f"vol_target_tsmom_{self.timeframe}"
        self.lookback_bars = _safe_vt_int(lookback_bars, 240, 5)
        self.vol_window_bars = _safe_vt_int(vol_window_bars, 90, 10)
        self.target_ann_vol = _safe_vt_float(target_ann_vol, 0.25, 0.05, 1.0)
        self.max_leverage_scale = _safe_vt_float(max_leverage_scale, 1.0, 0.1, 2.0)
        self.min_momentum_abs = _safe_vt_float(min_momentum_abs, 0.01, 0.0)
        self.rebalance_deadband = _safe_vt_float(rebalance_deadband, 0.05, 0.0, 0.5)
        self.max_stop_loss_pct = _safe_vt_float(max_stop_loss_pct, 0.015, 0.008, 0.015)
        _ve_raw = str(vol_estimator if vol_estimator is not None else _os.getenv("CRYPTO_VT_VOL_ESTIMATOR", "yz")).strip().lower()
        self.vol_estimator = _ve_raw if _ve_raw in ("c2c", "gk", "yz") else "yz"
        _fl_src = fast_lookback_bars if fast_lookback_bars is not None else (_os.getenv("CRYPTO_VT_FAST_LOOKBACK_BARS", "24") or "24")
        self.fast_lookback_bars = _safe_vt_int(_fl_src, 24, 4, self.lookback_bars)
        _ct_src = counter_trend_threshold if counter_trend_threshold is not None else (_os.getenv("CRYPTO_VT_COUNTER_TREND_THRESHOLD", "0.015") or "0.015")
        self.counter_trend_threshold = _safe_vt_float(_ct_src, 0.015, 0.002, 0.20)
        _hr_src = hard_reversal_threshold if hard_reversal_threshold is not None else (_os.getenv("CRYPTO_VT_HARD_REVERSAL_THRESHOLD", "0.040") or "0.040")
        self.hard_reversal_threshold = _safe_vt_float(_hr_src, 0.040, self.counter_trend_threshold, 0.30)
        _cs_src = counter_trend_scale if counter_trend_scale is not None else (_os.getenv("CRYPTO_VT_COUNTER_TREND_SCALE", "0.35") or "0.35")
        self.counter_trend_scale = _safe_vt_float(_cs_src, 0.35, 0.0, 1.0)
        _cv_src = counter_trend_vol_mult if counter_trend_vol_mult is not None else (_os.getenv("CRYPTO_VT_COUNTER_TREND_VOL_MULT", "0.95") or "0.95")
        self.counter_trend_vol_mult = _safe_vt_float(_cv_src, 0.95, 0.25, 5.0)
        _hv_src = hard_reversal_vol_mult if hard_reversal_vol_mult is not None else (_os.getenv("CRYPTO_VT_HARD_REVERSAL_VOL_MULT", "1.85") or "1.85")
        self.hard_reversal_vol_mult = _safe_vt_float(_hv_src, 1.85, self.counter_trend_vol_mult, 8.0)
        self.decouple_vol_sizing = bool(decouple_vol_sizing)
        self.multi_horizon = bool(multi_horizon)
        _hr_list = [_safe_vt_float(r, 1.0, 0.05, 2.0) for r in horizon_ratios] if horizon_ratios else [0.20, 0.50, 1.0]
        self.horizon_ratios = tuple(_hr_list) if _hr_list else (0.20, 0.50, 1.0)
        _hw_raw = [_safe_vt_float(w, 0.0, 0.0, 1e6) for w in horizon_weights] if horizon_weights else []
        if len(_hw_raw) != len(self.horizon_ratios):
            _hw = tuple(1.0 / len(self.horizon_ratios) for _ in self.horizon_ratios)
        else:
            _hw_sum = sum(_hw_raw)
            _hw = tuple(w / _hw_sum for w in _hw_raw) if (math.isfinite(_hw_sum) and _hw_sum > 1e-12) else tuple(1.0 / len(self.horizon_ratios) for _ in self.horizon_ratios)
        self.horizon_weights = _hw
        self.enable_pyramiding = False

    def generate_signals(
        self,
        df: pd.DataFrame,
        btc_df: pd.DataFrame | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        del btc_df, kwargs
        out = df.copy()
        if out.empty:
            out["signal"] = 0.0
            out["raw_signal"] = 0.0
            out["signal_dir"] = 0
            out["target_weight"] = 0.0
            out["ann_vol"] = 0.0
            out["momentum_ret"] = 0.0
            return out

        close_col = "Close" if "Close" in out.columns else ("close" if "close" in out.columns else "")
        if not close_col:
            out["signal"] = 0.0
            out["raw_signal"] = 0.0
            out["signal_dir"] = 0
            out["target_weight"] = 0.0
            out["ann_vol"] = 0.0
            out["momentum_ret"] = 0.0
            return out

        close = pd.to_numeric(out[close_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        close = close.where(close > 0.0, np.nan)
        ret = close.pct_change().replace([np.inf, -np.inf], np.nan)
        mom_ret = close.pct_change(self.lookback_bars).replace([np.inf, -np.inf], np.nan)

        ann_bars = float(_BARS_PER_YEAR.get(self.timeframe, 2190.0))
        min_p = max(10, self.vol_window_bars // 2)
        _open_col = "Open" if "Open" in out.columns else ("open" if "open" in out.columns else "")
        _high_c = "High" if "High" in out.columns else ("high" if "high" in out.columns else "")
        _low_c = "Low" if "Low" in out.columns else ("low" if "low" in out.columns else "")
        if self.vol_estimator in ("gk", "yz") and _open_col and _high_c and _low_c:
            _o_s = pd.to_numeric(out[_open_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            _o_s = _o_s.where(_o_s > 0.0, np.nan)
            _h_s = pd.to_numeric(out[_high_c], errors="coerce").replace([np.inf, -np.inf], np.nan)
            _h_s = _h_s.where(_h_s > 0.0, np.nan)
            _l_s = pd.to_numeric(out[_low_c], errors="coerce").replace([np.inf, -np.inf], np.nan)
            _l_s = _l_s.where(_l_s > 0.0, np.nan)
            _c_s = close.where(close > 0.0, np.nan)
            if self.vol_estimator == "gk":
                _v_gk = 0.5 * (np.log(_h_s / _l_s) ** 2) - (2.0 * math.log(2.0) - 1.0) * (np.log(_c_s / _o_s) ** 2)
                ann_vol = np.sqrt(_v_gk.rolling(self.vol_window_bars, min_periods=min_p).mean().clip(lower=1e-10) * ann_bars)
            else:
                _oc = np.log(_o_s / _c_s.shift(1))
                _co = np.log(_c_s / _o_s)
                _ho = np.log(_h_s / _o_s)
                _lo = np.log(_l_s / _o_s)
                _rs = _ho * (_ho - _co) + _lo * (_lo - _co)
                _k = 0.34 / (1.34 + (self.vol_window_bars + 1.0) / max(1.0, self.vol_window_bars - 1.0))
                _v_yz = (
                    _oc.rolling(self.vol_window_bars, min_periods=min_p).var()
                    + _k * _co.rolling(self.vol_window_bars, min_periods=min_p).var()
                    + (1.0 - _k) * _rs.rolling(self.vol_window_bars, min_periods=min_p).mean()
                )
                ann_vol = np.sqrt(_v_yz.clip(lower=1e-10) * ann_bars)
            ann_vol = ann_vol.replace([np.inf, -np.inf], np.nan)
        else:
            ann_vol = (ret.rolling(self.vol_window_bars, min_periods=min_p).std() * math.sqrt(ann_bars)).replace([np.inf, -np.inf], np.nan)

        direction = np.where(
            mom_ret > self.min_momentum_abs,
            1.0,
            np.where(mom_ret < -self.min_momentum_abs, -1.0, 0.0),
        )
        direction = np.where(np.isfinite(mom_ret.to_numpy(dtype=float)), direction, 0.0)

        ann_vol_arr = ann_vol.to_numpy(dtype=float)
        sigma_bar = np.where(
            np.isfinite(ann_vol_arr) & (ann_vol_arr > 0.0),
            ann_vol_arr / math.sqrt(max(1.0, ann_bars)),
            0.01,
        )
        sigma_bar = np.maximum(sigma_bar, 1e-4)
        multi_horizon_score = np.zeros(len(out), dtype=float)
        if self.multi_horizon and len(self.horizon_ratios) >= 2:
            w_sum = 0.0
            for _hr, _hw in zip(self.horizon_ratios, self.horizon_weights):
                _h = max(4, int(round(float(self.lookback_bars) * float(_hr))))
                _mh_ret = close.pct_change(_h).replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
                _z_h = _mh_ret / np.maximum(sigma_bar * math.sqrt(float(_h)), 1e-4)
                _sq_h = np.where(np.isfinite(_z_h), np.tanh(0.8 * _z_h), 0.0)
                multi_horizon_score += float(_hw) * _sq_h
                w_sum += float(_hw)
            if w_sum > 1e-12:
                multi_horizon_score /= w_sum
            _ens_thr = max(0.05, min(0.30, self.min_momentum_abs * 8.0))
            direction = np.where(
                multi_horizon_score > _ens_thr,
                1.0,
                np.where(multi_horizon_score < -_ens_thr, -1.0, 0.0),
            )
            direction = np.where(
                np.isfinite(ann_vol_arr) & (ann_vol_arr > 0.0) & np.isfinite(mom_ret.to_numpy(dtype=float)),
                direction,
                0.0,
            )

        fast_mom = close.pct_change(self.fast_lookback_bars).replace([np.inf, -np.inf], np.nan)
        fm_arr = fast_mom.to_numpy(dtype=float)
        fm_valid = np.isfinite(fm_arr)
        high_col = "High" if "High" in out.columns else ("high" if "high" in out.columns else "")
        low_col = "Low" if "Low" in out.columns else ("low" if "low" in out.columns else "")
        atr_s = None
        atr_pct_s = None
        if high_col and low_col:
            high_s = pd.to_numeric(out[high_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            low_s = pd.to_numeric(out[low_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            prev_c = close.shift(1)
            tr = pd.concat(
                [(high_s - low_s).abs(), (high_s - prev_c).abs(), (low_s - prev_c).abs()],
                axis=1,
            ).max(axis=1)
            atr_s = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean().replace([np.inf, -np.inf], np.nan)
            atr_pct_s = (atr_s / close.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)
        fast_horizon_scale = math.sqrt(max(1.0, float(self.fast_lookback_bars)) / max(1.0, ann_bars))
        sigma_fast = ann_vol_arr * fast_horizon_scale
        if atr_pct_s is not None:
            atr_fast = atr_pct_s.to_numpy(dtype=float) * math.sqrt(max(1.0, float(self.fast_lookback_bars)))
            sigma_fast = np.where(np.isfinite(sigma_fast) & (sigma_fast > 1e-6), sigma_fast, atr_fast)
        sigma_fast = np.where(np.isfinite(sigma_fast) & (sigma_fast > 0.0), np.maximum(0.005, sigma_fast), 0.005)
        soft_thr = np.maximum(self.counter_trend_threshold, self.counter_trend_vol_mult * sigma_fast)
        hard_thr = np.maximum(self.hard_reversal_threshold, np.maximum(soft_thr, self.hard_reversal_vol_mult * sigma_fast))
        contra_mag = np.where(fm_valid, np.maximum(0.0, -direction * fm_arr), 0.0)
        span_thr = np.maximum(hard_thr - soft_thr, 1e-6)
        agree_scale = np.where(
            direction == 0.0,
            0.0,
            np.clip((hard_thr - contra_mag) / span_thr, 0.0, 1.0),
        )
        slow_horizon_scale = math.sqrt(max(1.0, float(self.lookback_bars)) / max(1.0, ann_bars))
        sigma_slow = np.where(np.isfinite(ann_vol_arr) & (ann_vol_arr > 0.0), np.maximum(0.015, ann_vol_arr * slow_horizon_scale), 0.05)
        mom_arr = mom_ret.fillna(0.0).to_numpy(dtype=float)
        if self.multi_horizon and len(self.horizon_ratios) >= 2:
            raw_conviction = np.clip(multi_horizon_score * agree_scale, -1.0, 1.0)
            ens_mag = np.clip(np.abs(multi_horizon_score), 0.25, 1.0)
        else:
            mom_strength = np.tanh(np.abs(mom_arr) / sigma_slow)
            raw_conviction = np.clip(direction * agree_scale * np.maximum(0.25, mom_strength), -1.0, 1.0)
            ens_mag = np.ones(len(out), dtype=float)
        raw_conviction = np.where(direction == 0.0, 0.0, raw_conviction)
        scale = (self.target_ann_vol / ann_vol.replace(0.0, np.nan)).clip(0.0, self.max_leverage_scale).fillna(0.0)
        raw_w = direction * agree_scale * ens_mag * scale.to_numpy(dtype=float)

        n = len(raw_w)
        smoothed = np.zeros(n, dtype=float)
        smoothed_raw = np.zeros(n, dtype=float)
        prev = 0.0
        prev_raw = 0.0
        for i in range(n):
            val = float(raw_w[i])
            rval = float(raw_conviction[i])
            if not math.isfinite(val):
                val = 0.0
            if not math.isfinite(rval):
                rval = 0.0
            val = max(-self.max_leverage_scale, min(self.max_leverage_scale, val))
            rval = max(-1.0, min(1.0, rval))
            if (val == 0.0) or (val * prev < 0.0) or (abs(val - prev) >= self.rebalance_deadband):
                prev = val
            if (rval == 0.0) or (rval * prev_raw < 0.0) or (abs(rval - prev_raw) >= self.rebalance_deadband):
                prev_raw = rval
            smoothed[i] = prev
            smoothed_raw[i] = prev_raw

        out["momentum_ret"] = mom_arr
        out["multi_horizon_score"] = multi_horizon_score
        out["fast_momentum_ret"] = fast_mom.fillna(0.0).to_numpy(dtype=float)
        out["fast_sigma"] = sigma_fast
        out["soft_brake_threshold"] = soft_thr
        out["hard_brake_threshold"] = hard_thr
        out["trend_agreement_scale"] = agree_scale.astype(float)
        out["ann_vol"] = ann_vol.fillna(0.0).to_numpy(dtype=float)
        if atr_s is not None and atr_pct_s is not None:
            out["ATR"] = atr_s.fillna(0.0).to_numpy(dtype=float)
            out["ATR_PCT"] = atr_pct_s.fillna(0.0).to_numpy(dtype=float)
        out["raw_signal"] = smoothed_raw
        eff_sig = smoothed_raw if self.decouple_vol_sizing else smoothed
        out["target_weight"] = eff_sig
        out["signal"] = eff_sig
        out["signal_dir"] = np.where(eff_sig > 0.0, 1, np.where(eff_sig < 0.0, -1, 0)).astype(int)
        return out
