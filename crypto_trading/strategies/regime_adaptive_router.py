"""P86 Strictly Causal Regime-Adaptive Dual-Engine Crypto Router.

Routes capital causally by higher-structure efficiency & persistence:
  - Trending regimes (`ER >= er_trend_min` & `Hurst >= hurst_trend_min`):
      route to `DonchianTrend4hStrategy` (multi-week breakout & Chandelier trail).
  - Chop / mean-reverting regimes (`ER < er_chop_max` or `Hurst < hurst_chop_max`):
      route to `FibCondProbKLineStrategy` Maker ambush (Golden Pocket / Shallow Pullback).
  - Transition zone: half-sized consensus signal when engines agree; flat on conflict.

Also exposes `compute_neutral_sleeve_weights()` combining `CrossSectionalCryptoAlpha`
and `PerpCarryBasisStrategy` across a 6-8 coin liquid USDT-M perpetual basket.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

try:
    from crypto_trading.strategies.momentum_breakout import BaseStrategy
except Exception:
    class BaseStrategy:  # type: ignore[no-redef]
        name = "base"


DEFAULT_LIQUID_UNIVERSE: tuple[str, ...] = (
    "BTC/USDT",
    "ETH/USDT",
    "SOL/USDT",
    "BNB/USDT",
    "XRP/USDT",
    "DOGE/USDT",
    "AVAX/USDT",
    "LINK/USDT",
)


class RegimeAdaptiveRouter(BaseStrategy):
    """Strictly causal Trend (`DonchianTrend4hStrategy`) + Chop (`FibCondProbKLineStrategy`) + Carry/CS Neutral Router."""
    ARCHIVED = True
    RESEARCH_ONLY = True
    DO_NOT_DEPLOY = True  # P91 quarantine: 4h chop Fib router failed OOS (-24% to -37%)

    def __init__(
        self,
        timeframe: str = "4h",
        *,
        er_trend_min: float = 0.24,
        hurst_trend_min: float = 0.50,
        er_chop_max: float = 0.20,
        hurst_chop_max: float = 0.48,
        er_window: int = 20,
        hurst_window: int = 64,
        trend_strategy: Any | None = None,
        chop_strategy: Any | None = None,
        enable_neutral_sleeve: bool = False,
        neutral_sleeve_weight: float = 0.20,
    ) -> None:
        from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy
        from crypto_trading.strategies.fib_condprob_kline_strategy import FibCondProbKLineStrategy

        self.timeframe = str(timeframe or "4h").strip().lower()
        self.preferred_timeframe = self.timeframe
        self.name = f"regime_adaptive_router_{self.timeframe}"
        self.er_trend_min = float(er_trend_min)
        self.hurst_trend_min = float(hurst_trend_min)
        self.er_chop_max = float(er_chop_max)
        self.hurst_chop_max = float(hurst_chop_max)
        self.er_window = max(4, int(er_window))
        self.hurst_window = max(16, int(hurst_window))

        self.trend_strategy = trend_strategy or DonchianTrend4hStrategy(timeframe=self.timeframe)
        self.chop_strategy = chop_strategy or FibCondProbKLineStrategy(
            timeframe=self.timeframe,
            fee_roundtrip=0.0004,
            maker_mode=True,
        )
        self.enable_neutral_sleeve = bool(enable_neutral_sleeve)
        self.neutral_sleeve_weight = float(neutral_sleeve_weight)

        self.sl_atr_mult = float(getattr(self.trend_strategy, "sl_atr_mult", 3.0))
        self.trail_atr_mult = float(getattr(self.trend_strategy, "trail_atr_mult", 3.5))
        self.tp_atr_mult = float(getattr(self.trend_strategy, "tp_atr_mult", 0.0))
        self.partial_tp_atr_mult = 0.0
        self.max_stop_loss_pct = float(getattr(self.trend_strategy, "max_stop_loss_pct", 0.12))
        self.max_leverage_scale = float(getattr(self.trend_strategy, "max_leverage_scale", 1.5))
        self.hold_until_sl_tp = True
        self.max_hold_bars = 0
        self.enable_pyramiding = False
        self.bypass_external_regime_filter = True
        self.cost_gated = True
        self.min_history_bars = max(
            int(getattr(self.trend_strategy, "min_history_bars", 120)),
            int(getattr(self.chop_strategy, "min_history_bars", 120)),
        )
        self.requires_derivatives = True
        self.direct_vol_sizing = True
        self.min_signal_threshold = 0.15
        self.max_bar_jump_pct = 0.25
        self.entry_style = "post_only_maker_pullback"
        self.pullback_atr_mult = float(getattr(self.trend_strategy, "pullback_atr_mult", 0.20))
        self.limit_timeout_minutes = int(getattr(self.trend_strategy, "limit_timeout_minutes", 45))
        self.last_neutral_weights: dict[str, float] = {}

    @staticmethod
    def compute_causal_er_and_hurst(
        close_s: pd.Series,
        *,
        er_window: int = 20,
        hurst_window: int = 64,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute strictly causal Kaufman ER and Variance-Ratio Hurst Exponent."""
        c = pd.to_numeric(close_s, errors="coerce").ffill().bfill()
        er_num = c.diff(er_window).abs()
        er_den = c.diff(1).abs().rolling(er_window, min_periods=er_window).sum().replace(0.0, np.nan)
        er = (er_num / er_den).fillna(0.0).clip(0.0, 1.0).to_numpy(dtype=np.float64)

        prev_c = c.shift(1).fillna(float(c.iloc[0]) if len(c) else 1.0)
        log_ret = np.log(np.maximum(c.to_numpy(dtype=np.float64), 1e-9) / np.maximum(prev_c.to_numpy(dtype=np.float64), 1e-9))
        r1 = pd.Series(log_ret, index=c.index)
        r4 = r1.rolling(4, min_periods=4).sum()
        var1 = r1.rolling(hurst_window, min_periods=16).var()
        var4 = r4.rolling(hurst_window, min_periods=16).var()
        vr = (var4 / (4.0 * np.maximum(var1, 1e-12))).replace([np.inf, -np.inf], np.nan)
        hurst = (0.5 + 0.25 * np.log2(np.maximum(vr, 1e-6))).fillna(0.5).clip(0.1, 0.9).to_numpy(dtype=np.float64)
        return er, hurst

    def compute_neutral_sleeve_weights(
        self,
        universe_dfs: Mapping[str, pd.DataFrame] | None,
    ) -> dict[str, float]:
        """Combine CrossSectionalCryptoAlpha and PerpCarryBasisStrategy across liquid perpetuals."""
        if not universe_dfs:
            return {}
        from crypto_trading.strategies.cross_sectional_crypto_alpha import CrossSectionalCryptoAlpha
        from crypto_trading.strategies.perp_carry_basis_strategy import PerpCarryBasisStrategy

        cs_engine = CrossSectionalCryptoAlpha()
        carry_engine = PerpCarryBasisStrategy()
        cs_weights = cs_engine.compute_target_weights(universe_dfs)
        carry_scores: dict[str, float] = {}
        for sym, df in universe_dfs.items():
            if df is None or len(df) < 30:
                continue
            try:
                cdf = carry_engine.generate_signals(df)
                if not cdf.empty and "perp_carry_z" in cdf.columns:
                    val = float(cdf["perp_carry_z"].iloc[-1])
                    if np.isfinite(val):
                        carry_scores[sym] = float(np.clip(val / 3.0, -0.25, 0.25))
            except Exception:
                continue

        if not cs_weights and not carry_scores:
            return {}
        syms = list(dict.fromkeys([*cs_weights.keys(), *carry_scores.keys()]))
        raw = {
            s: 0.65 * float(cs_weights.get(s, 0.0)) + 0.35 * float(carry_scores.get(s, 0.0))
            for s in syms
        }
        if len(raw) >= 2:
            mean_w = sum(raw.values()) / len(raw)
            raw = {s: w - mean_w for s, w in raw.items()}
        max_abs = max((abs(w) for w in raw.values()), default=0.0)
        cap = max(0.05, min(0.5, abs(self.neutral_sleeve_weight)))
        if max_abs > cap:
            scale = cap / max_abs
            raw = {s: w * scale for s, w in raw.items()}
        self.last_neutral_weights = {s: round(float(w), 4) for s, w in raw.items()}
        return dict(self.last_neutral_weights)

    def generate_signals(
        self,
        df: pd.DataFrame,
        *,
        btc_df: pd.DataFrame | None = None,
        dvol_zscore: float | None = None,
        htf_df: pd.DataFrame | None = None,
        universe_dfs: Mapping[str, pd.DataFrame] | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Route causally per bar across TREND / CHOP / TRANSITION regimes."""
        out = df.copy()
        n = len(out)
        if n == 0 or "Close" not in out.columns:
            out["router_regime"] = np.empty(n, dtype=object)
            out["router_er"] = np.zeros(n, dtype=np.float64)
            out["router_hurst"] = np.full(n, 0.5, dtype=np.float64)
            out["trend_signal"] = np.zeros(n, dtype=np.float64)
            out["chop_signal"] = np.zeros(n, dtype=np.float64)
            out["ATR"] = np.zeros(n, dtype=np.float64)
            out["ATR_PCT"] = np.full(n, 0.005, dtype=np.float64)
            out["exit_signal"] = np.zeros(n, dtype=np.int8)
            out["signal"] = np.zeros(n, dtype=np.float64)
            return out

        er, hurst = self.compute_causal_er_and_hurst(
            out["Close"],
            er_window=self.er_window,
            hurst_window=self.hurst_window,
        )

        trend_out = self.trend_strategy.generate_signals(
            out,
            btc_df=btc_df,
            dvol_zscore=dvol_zscore,
            htf_df=htf_df,
        )
        try:
            chop_out = self.chop_strategy.generate_signals(out, btc_df=btc_df)
        except TypeError:
            chop_out = self.chop_strategy.generate_signals(out)

        def _col_arr(frame: pd.DataFrame, col: str, default: float, dtype: Any) -> np.ndarray:
            ser = frame[col] if col in frame.columns else pd.Series(default, index=frame.index)
            return pd.to_numeric(ser, errors="coerce").fillna(default).to_numpy(dtype=dtype)

        t_sig = _col_arr(trend_out, "signal", 0.0, np.float64)
        c_sig = _col_arr(chop_out, "signal", 0.0, np.float64)
        t_exit = _col_arr(trend_out, "exit_signal", 0, np.int8)
        c_exit = _col_arr(chop_out, "exit_signal", 0, np.int8)

        if "pullback_limit_price" in trend_out.columns:
            t_pb_px = pd.to_numeric(trend_out["pullback_limit_price"], errors="coerce").to_numpy(dtype=np.float64)
        else:
            t_pb_px = np.full(n, np.nan, dtype=np.float64)
        c_amb_dir = _col_arr(chop_out, "ambush_dir", 0, np.int8)
        c_amb_px = _col_arr(chop_out, "ambush_limit_price", 0.0, np.float64)
        c_amb_sz = _col_arr(chop_out, "ambush_size", 0.0, np.float64)

        regimes: list[str] = ["TRANSITION"] * n
        signals = np.zeros(n, dtype=np.float64)
        exit_signals = np.zeros(n, dtype=np.int8)
        ambush_dir = np.zeros(n, dtype=np.int8)
        ambush_limit_price = np.zeros(n, dtype=np.float64)
        ambush_size = np.zeros(n, dtype=np.float64)
        pullback_limit_price = np.full(n, np.nan, dtype=np.float64)

        for i in range(n):
            if er[i] >= self.er_trend_min and hurst[i] >= self.hurst_trend_min:
                regimes[i] = "TREND"
                signals[i] = t_sig[i]
                exit_signals[i] = t_exit[i]
                pullback_limit_price[i] = t_pb_px[i]
            elif er[i] < self.er_chop_max or hurst[i] < self.hurst_chop_max:
                regimes[i] = "CHOP"
                signals[i] = c_sig[i]
                exit_signals[i] = c_exit[i]
                ambush_dir[i] = c_amb_dir[i]
                ambush_limit_price[i] = c_amb_px[i]
                ambush_size[i] = c_amb_sz[i]
            else:
                regimes[i] = "TRANSITION"
                if t_sig[i] * c_sig[i] >= 0.0:
                    signals[i] = 0.5 * (t_sig[i] + c_sig[i])
                else:
                    signals[i] = 0.0
                exit_signals[i] = t_exit[i] if t_exit[i] != 0 else c_exit[i]
                if t_sig[i] != 0.0 and signals[i] != 0.0:
                    pullback_limit_price[i] = t_pb_px[i]

        if self.enable_neutral_sleeve and universe_dfs is not None:
            self.compute_neutral_sleeve_weights(universe_dfs)

        out["router_regime"] = np.asarray(regimes, dtype=object)
        out["router_er"] = er
        out["router_hurst"] = hurst
        out["trend_signal"] = t_sig
        out["chop_signal"] = c_sig
        out["ATR"] = _col_arr(trend_out, "ATR", 0.0, np.float64) if "ATR" in trend_out.columns else _col_arr(chop_out, "ATR", 0.0, np.float64)
        out["ATR_PCT"] = _col_arr(trend_out, "ATR_PCT", 0.005, np.float64) if "ATR_PCT" in trend_out.columns else _col_arr(chop_out, "ATR_PCT", 0.005, np.float64)
        out["entry_style"] = self.entry_style
        out["pullback_atr_mult"] = self.pullback_atr_mult
        out["limit_timeout_minutes"] = self.limit_timeout_minutes
        out["pullback_limit_price"] = pullback_limit_price
        out["ambush_dir"] = ambush_dir
        out["ambush_limit_price"] = ambush_limit_price
        out["ambush_size"] = ambush_size
        out["exit_signal"] = exit_signals
        out["signal"] = signals
        return out
