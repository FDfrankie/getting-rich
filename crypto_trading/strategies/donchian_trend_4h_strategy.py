"""Zero-Overfit 4h CTA Trend-Breakout Engine (P78).

Implements a strictly causal multi-month CTA trend breakout & trailing-stop system:
  - Shifted Donchian(30/15) breakout entry & channel-exit channels
  - EMA(20/60) higher-structure trend alignment
  - Kaufman Efficiency Ratio ER(20) >= 0.20 chop filter
  - Realized annualized volatility targeting (25% target vol, [0.20x, 1.0x])
  - 3.0x ATR initial hard stop + 3.5x ATR Chandelier trailing stop, uncapped upside
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

try:
    from crypto_trading.strategies.momentum_breakout import BaseStrategy
except Exception:
    class BaseStrategy:  # type: ignore[no-redef]
        name = "base"


BARS_PER_YEAR_MAP: dict[str, float] = {
    "1m": 525600.0,
    "3m": 175200.0,
    "5m": 105120.0,
    "15m": 35040.0,
    "1h": 8760.0,
    "4h": 2190.0,
    "1d": 365.0,
}


class DonchianTrend4hStrategy(BaseStrategy):
    """P78 4h CTA Donchian Breakout + EMA Trend + Kaufman ER + Vol-Targeted Sizing."""

    def __init__(
        self,
        timeframe: str = "4h",
        fast_ema: int = 20,
        slow_ema: int = 60,
        entry_donchian: int = 30,
        exit_donchian: int = 15,
        er_window: int = 20,
        min_er: float = 0.20,
        atr_span: int = 14,
        sl_atr_mult: float = 3.0,
        trail_atr_mult: float = 3.5,
        target_ann_vol: float = 0.25,
        min_leverage_scale: float = 0.20,
        max_leverage_scale: float = 1.0,
    ) -> None:
        self.timeframe = str(timeframe or "4h").strip().lower()
        self.preferred_timeframe = self.timeframe
        self.name = f"cta_donchian_trend_{self.timeframe}"
        self.fast_ema = max(2, int(fast_ema))
        self.slow_ema = max(self.fast_ema + 1, int(slow_ema))
        self.entry_donchian = max(5, int(entry_donchian))
        self.exit_donchian = max(2, int(exit_donchian))
        self.er_window = max(2, int(er_window))
        self.min_er = float(min_er)
        self.atr_span = max(2, int(atr_span))
        self.sl_atr_mult = float(sl_atr_mult)
        self.trail_atr_mult = float(trail_atr_mult)
        self.max_stop_loss_pct = 0.12
        self.tp_atr_mult = 0.0  # Unlimited upside; exited via Chandelier trailing stop or 15-bar Donchian break
        self.partial_tp_atr_mult = 0.0
        self.target_ann_vol = float(target_ann_vol)
        self.min_leverage_scale = float(min_leverage_scale)
        self.max_leverage_scale = float(max_leverage_scale)
        self.hold_until_sl_tp = True
        self.max_hold_bars = 0  # No arbitrary timeout on multi-week trends
        self.enable_pyramiding = False
        self.bypass_external_regime_filter = True
        self.cost_gated = True
        self.min_history_bars = 250
        self.requires_derivatives = False
        self.direct_vol_sizing = True
        self.min_signal_threshold = 0.15
        self.max_bar_jump_pct = 0.25

    def generate_signals(
        self,
        df: pd.DataFrame,
        *,
        btc_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Strictly causal Donchian(30/15) + EMA(20/60) + ER(20) + Vol-Target signal generator."""
        del btc_df  # Unused; keeps multi-symbol / walkforward interface uniform
        out = df.copy()
        warmup = max(self.slow_ema, self.entry_donchian, self.er_window)
        if out.empty or len(out) <= warmup:
            n_rows = len(out)
            out["ATR"] = 0.0
            out["ATR_PCT"] = 0.005
            out["ema_fast"] = out["Close"] if "Close" in out.columns else 0.0
            out["ema_slow"] = out["Close"] if "Close" in out.columns else 0.0
            out["donchian_hi"] = np.nan
            out["donchian_lo"] = np.nan
            out["exit_don_hi"] = np.nan
            out["exit_don_lo"] = np.nan
            out["efficiency_ratio"] = np.zeros(n_rows, dtype=np.float64)
            out["vol_leverage"] = np.full(n_rows, self.min_leverage_scale, dtype=np.float64)
            out["exit_signal"] = np.zeros(n_rows, dtype=np.int8)
            out["signal"] = np.zeros(n_rows, dtype=np.float64)
            return out

        close_s = pd.to_numeric(out["Close"], errors="coerce").ffill().bfill()
        high_s = pd.to_numeric(out["High"], errors="coerce").ffill().bfill()
        low_s = pd.to_numeric(out["Low"], errors="coerce").ffill().bfill()

        close = close_s.to_numpy(dtype=np.float64)
        high = high_s.to_numpy(dtype=np.float64)
        low = low_s.to_numpy(dtype=np.float64)
        n = len(close)

        prev_c = close_s.shift(1).fillna(float(close[0]))
        tr = np.maximum(
            high - low,
            np.maximum(np.abs(high - prev_c.to_numpy(dtype=np.float64)), np.abs(low - prev_c.to_numpy(dtype=np.float64))),
        )
        atr = pd.Series(tr, index=out.index).ewm(span=self.atr_span, adjust=False).mean().to_numpy(dtype=np.float64)
        atr_pct = np.clip(atr / np.maximum(close, 1e-9), 0.001, 0.15)

        ema_fast = close_s.ewm(span=self.fast_ema, adjust=False).mean().to_numpy(dtype=np.float64)
        ema_slow = close_s.ewm(span=self.slow_ema, adjust=False).mean().to_numpy(dtype=np.float64)

        don_hi = high_s.shift(1).rolling(self.entry_donchian, min_periods=self.entry_donchian).max().to_numpy(dtype=np.float64)
        don_lo = low_s.shift(1).rolling(self.entry_donchian, min_periods=self.entry_donchian).min().to_numpy(dtype=np.float64)
        exit_hi = high_s.shift(1).rolling(self.exit_donchian, min_periods=self.exit_donchian).max().to_numpy(dtype=np.float64)
        exit_lo = low_s.shift(1).rolling(self.exit_donchian, min_periods=self.exit_donchian).min().to_numpy(dtype=np.float64)

        er_num = close_s.diff(self.er_window).abs()
        er_den = close_s.diff(1).abs().rolling(self.er_window, min_periods=self.er_window).sum().replace(0.0, np.nan)
        er = (er_num / er_den).fillna(0.0).clip(0.0, 1.0).to_numpy(dtype=np.float64)

        log_ret = np.log(np.maximum(close, 1e-9) / np.maximum(prev_c.to_numpy(dtype=np.float64), 1e-9))
        bars_per_year = BARS_PER_YEAR_MAP.get(self.timeframe, 2190.0)
        ann_vol = (
            pd.Series(log_ret, index=out.index).rolling(48, min_periods=14).std().fillna(0.01).to_numpy(dtype=np.float64)
            * math.sqrt(bars_per_year)
        )
        vol_lev = np.clip(
            self.target_ann_vol / np.maximum(ann_vol, 0.15),
            self.min_leverage_scale,
            self.max_leverage_scale,
        )

        signals = np.zeros(n, dtype=np.float64)
        exit_signals = np.zeros(n, dtype=np.int8)

        for i in range(warmup, n):
            if not np.isnan(exit_lo[i]) and close[i] < exit_lo[i]:
                exit_signals[i] = 1
            elif not np.isnan(exit_hi[i]) and close[i] > exit_hi[i]:
                exit_signals[i] = -1

            if np.isnan(don_hi[i]) or np.isnan(don_lo[i]):
                continue
            if er[i] < self.min_er:
                continue
            if close[i] > don_hi[i] and ema_fast[i] > ema_slow[i]:
                signals[i] = float(vol_lev[i])
            elif close[i] < don_lo[i] and ema_fast[i] < ema_slow[i]:
                signals[i] = -float(vol_lev[i])

        out["ATR"] = atr
        out["ATR_PCT"] = atr_pct
        out["ema_fast"] = ema_fast
        out["ema_slow"] = ema_slow
        out["donchian_hi"] = don_hi
        out["donchian_lo"] = don_lo
        out["exit_don_hi"] = exit_hi
        out["exit_don_lo"] = exit_lo
        out["efficiency_ratio"] = er
        out["vol_leverage"] = vol_lev
        out["exit_signal"] = exit_signals
        out["signal"] = signals
        return out
