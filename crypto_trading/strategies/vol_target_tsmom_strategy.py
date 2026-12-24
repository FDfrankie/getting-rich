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
    ) -> None:
        import os as _os
        self.timeframe = str(timeframe or "4h").strip().lower()
        self.preferred_timeframe = self.timeframe
        self.name = f"vol_target_tsmom_{self.timeframe}"
        self.lookback_bars = max(5, int(lookback_bars))
        self.vol_window_bars = max(10, int(vol_window_bars))
        self.target_ann_vol = max(0.05, min(1.0, float(target_ann_vol)))
        self.max_leverage_scale = max(0.1, min(2.0, float(max_leverage_scale)))
        self.min_momentum_abs = max(0.0, float(min_momentum_abs))
        self.rebalance_deadband = max(0.0, min(0.5, float(rebalance_deadband)))
        self.max_stop_loss_pct = max(0.008, min(0.015, float(max_stop_loss_pct)))
        _ve_raw = str(vol_estimator if vol_estimator is not None else _os.getenv("CRYPTO_VT_VOL_ESTIMATOR", "c2c")).strip().lower()
        self.vol_estimator = _ve_raw if _ve_raw in ("c2c", "gk", "yz") else "c2c"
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
            out["signal_dir"] = 0
            out["target_weight"] = 0.0
            out["ann_vol"] = 0.0
            out["momentum_ret"] = 0.0
            return out

        close_col = "Close" if "Close" in out.columns else ("close" if "close" in out.columns else "")
        if not close_col:
            out["signal"] = 0.0
            out["signal_dir"] = 0
            out["target_weight"] = 0.0
            out["ann_vol"] = 0.0
            out["momentum_ret"] = 0.0
            return out

        close = pd.to_numeric(out[close_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        ret = close.pct_change().replace([np.inf, -np.inf], np.nan)
        mom_ret = close.pct_change(self.lookback_bars).replace([np.inf, -np.inf], np.nan)

        ann_bars = float(_BARS_PER_YEAR.get(self.timeframe, 2190.0))
        min_p = max(10, self.vol_window_bars // 2)
        _open_col = "Open" if "Open" in out.columns else ("open" if "open" in out.columns else "")
        _high_c = "High" if "High" in out.columns else ("high" if "high" in out.columns else "")
        _low_c = "Low" if "Low" in out.columns else ("low" if "low" in out.columns else "")
        if self.vol_estimator in ("gk", "yz") and _open_col and _high_c and _low_c:
            _o_s = pd.to_numeric(out[_open_col], errors="coerce").replace([0.0, np.inf, -np.inf], np.nan)
            _h_s = pd.to_numeric(out[_high_c], errors="coerce").replace([0.0, np.inf, -np.inf], np.nan)
            _l_s = pd.to_numeric(out[_low_c], errors="coerce").replace([0.0, np.inf, -np.inf], np.nan)
            _c_s = close.replace([0.0, np.inf, -np.inf], np.nan)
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

        scale = (self.target_ann_vol / ann_vol.replace(0.0, np.nan)).clip(0.0, self.max_leverage_scale).fillna(0.0)
        raw_w = direction * scale.to_numpy(dtype=float)

        n = len(raw_w)
        smoothed = np.zeros(n, dtype=float)
        prev = 0.0
        for i in range(n):
            val = float(raw_w[i])
            if not math.isfinite(val):
                val = 0.0
            val = max(-self.max_leverage_scale, min(self.max_leverage_scale, val))
            if (val == 0.0) or (val * prev < 0.0) or (abs(val - prev) >= self.rebalance_deadband):
                prev = val
            smoothed[i] = prev

        out["momentum_ret"] = mom_ret.fillna(0.0).to_numpy(dtype=float)
        out["ann_vol"] = ann_vol.fillna(0.0).to_numpy(dtype=float)
        high_col = "High" if "High" in out.columns else ("high" if "high" in out.columns else "")
        low_col = "Low" if "Low" in out.columns else ("low" if "low" in out.columns else "")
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
            out["ATR"] = atr_s.fillna(0.0).to_numpy(dtype=float)
            out["ATR_PCT"] = atr_pct_s.fillna(0.0).to_numpy(dtype=float)
        out["target_weight"] = smoothed
        out["signal"] = smoothed
        out["signal_dir"] = np.where(smoothed > 0.0, 1, np.where(smoothed < 0.0, -1, 0)).astype(int)
        return out
