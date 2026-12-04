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
    """P78/P83 4h CTA Donchian Breakout + Garman-Klass Vol + Taker Flow + Hurst/CUSUM + Weekend/Deribit Guards."""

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
        hurst_window: int = 64,
        enable_mtf_structure: bool = True,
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
        self.hurst_window = max(16, int(hurst_window))
        # P87: Strictly causal 1D HTF structure alignment (trend / anti-wall / RSI exhaustion)
        self.enable_mtf_structure = bool(enable_mtf_structure)
        self.hold_until_sl_tp = True
        self.max_hold_bars = 0  # No arbitrary timeout on multi-week trends
        self.enable_pyramiding = False
        self.bypass_external_regime_filter = True
        self.cost_gated = True
        self.min_history_bars = 250
        self.requires_derivatives = True
        self.direct_vol_sizing = True
        self.min_signal_threshold = 0.15
        self.max_bar_jump_pct = 0.25
        # P81/P86 KB v63 Post-Only Maker pullback execution hints
        self.entry_style = "post_only_maker_pullback"
        self.pullback_atr_mult = 0.20
        self.limit_timeout_minutes = 45 if self.timeframe == "4h" else 25

    def generate_signals(
        self,
        df: pd.DataFrame,
        *,
        btc_df: pd.DataFrame | None = None,
        dvol_zscore: float | None = None,
        htf_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Strictly causal Donchian(30/15) + EMA(20/60) + ER(20) + P83 Garman-Klass/Taker/Hurst/CUSUM/Weekend/Deribit."""
        from crypto_trading.deribit_vol_loader import is_friday_expiry_gamma_window
        from crypto_trading.derivatives_data_loader import normalize_derivative_columns
        from crypto_trading.meta_labeling import compute_4h_meta_label_probability
        from crypto_trading.mtf_structure import build_causal_htf_features, mtf_multiplier_at

        out = normalize_derivative_columns(df)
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
            out["btc_trend_align"] = np.zeros(n_rows, dtype=np.int8)
            out["meta_prob"] = np.ones(n_rows, dtype=np.float64)
            out["mtf_1d_dir"] = np.zeros(n_rows, dtype=np.int8)
            out["mtf_1d_rsi"] = np.full(n_rows, 50.0, dtype=np.float64)
            out["mtf_align_mult"] = np.ones(n_rows, dtype=np.float64)
            out["vol_squeeze_ratio"] = np.ones(n_rows, dtype=np.float64)
            out["entry_style"] = self.entry_style
            out["pullback_atr_mult"] = self.pullback_atr_mult
            out["limit_timeout_minutes"] = self.limit_timeout_minutes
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
        # P83: Garman-Klass range volatility (falls back gracefully to close-to-close if Open missing/invalid)
        if "Open" in out.columns:
            open_arr = pd.to_numeric(out["Open"], errors="coerce").fillna(close_s).to_numpy(dtype=np.float64)
            hl_log = np.log(np.maximum(high, 1e-9) / np.maximum(low, 1e-9))
            co_log = np.log(np.maximum(close, 1e-9) / np.maximum(open_arr, 1e-9))
            gk_var_bar = np.maximum(0.0, 0.5 * (hl_log ** 2) - (2.0 * math.log(2.0) - 1.0) * (co_log ** 2))
            gk_s = pd.Series(gk_var_bar, index=out.index)
            gk_short = gk_s.rolling(10, min_periods=5).mean().to_numpy(dtype=np.float64)
            gk_var_mean = gk_s.rolling(48, min_periods=14).mean().fillna(0.0001).to_numpy(dtype=np.float64)
            gk_baseline = gk_s.shift(5).rolling(48, min_periods=14).mean().fillna(0.0001).to_numpy(dtype=np.float64)
            gk_ann_vol = np.sqrt(np.maximum(gk_var_mean, 1e-10) * bars_per_year)
            vol_squeeze_ratio = np.sqrt(np.maximum(gk_short, 0.0) / np.maximum(gk_baseline, 1e-10))
            vol_squeeze_ratio = np.where(np.isfinite(vol_squeeze_ratio), vol_squeeze_ratio, 1.0)
        else:
            r_sq = pd.Series(log_ret ** 2, index=out.index)
            sq_short = r_sq.rolling(10, min_periods=5).mean().to_numpy(dtype=np.float64)
            sq_long = r_sq.shift(5).rolling(48, min_periods=14).mean().fillna(0.0001).to_numpy(dtype=np.float64)
            vol_squeeze_ratio = np.sqrt(np.maximum(sq_short, 0.0) / np.maximum(sq_long, 1e-10))
            vol_squeeze_ratio = np.where(np.isfinite(vol_squeeze_ratio), vol_squeeze_ratio, 1.0)
            gk_ann_vol = (
                pd.Series(log_ret, index=out.index).rolling(48, min_periods=14).std().fillna(0.01).to_numpy(dtype=np.float64)
                * math.sqrt(bars_per_year)
            )
        vol_lev = np.clip(
            self.target_ann_vol / np.maximum(gk_ann_vol, 0.15),
            self.min_leverage_scale,
            self.max_leverage_scale,
        )

        # P83: 4h native Taker Imbalance = 2 * (taker_buy / vol) - 1
        taker_col = "taker_buy_base_volume" if "taker_buy_base_volume" in out.columns else (
            "TakerBuyBaseVol" if "TakerBuyBaseVol" in out.columns else None
        )
        if taker_col is not None and "Volume" in out.columns:
            tbv = pd.to_numeric(out[taker_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            vol_arr = pd.to_numeric(out["Volume"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            taker_imbalance = np.where(
                vol_arr > 0.0,
                np.clip(2.0 * (tbv / np.maximum(vol_arr, 1e-9)) - 1.0, -1.0, 1.0),
                0.0,
            )
        else:
            taker_imbalance = np.zeros(n, dtype=np.float64)

        # P83: Causal Rolling Hurst Exponent (variance ratio over hurst_window) + Symmetric CUSUM
        r1_s = pd.Series(log_ret, index=out.index)
        r4_s = r1_s.rolling(4, min_periods=4).sum()
        var1 = r1_s.rolling(self.hurst_window, min_periods=16).var()
        var4 = r4_s.rolling(self.hurst_window, min_periods=16).var()
        vr = (var4 / (4.0 * np.maximum(var1, 1e-12))).replace([np.inf, -np.inf], np.nan)
        hurst_arr = (0.5 + 0.5 * np.log2(np.maximum(vr, 1e-6))).fillna(0.5).clip(0.1, 0.9).to_numpy(dtype=np.float64)

        r_std = r1_s.rolling(self.er_window, min_periods=10).std().fillna(0.01).to_numpy(dtype=np.float64)
        z_ret = log_ret / np.maximum(r_std, 1e-6)
        cusum_scores = np.zeros(n, dtype=np.float64)
        c_pos = 0.0
        c_neg = 0.0
        for idx in range(1, n):
            c_pos = max(0.0, c_pos + z_ret[idx] - 0.5)
            c_neg = min(0.0, c_neg + z_ret[idx] + 0.5)
            cusum_scores[idx] = max(c_pos, -c_neg)
            if cusum_scores[idx] > 3.0:
                c_pos = 0.0
                c_neg = 0.0

        # P83: UTC weekday & Friday expiry gamma window arrays
        if isinstance(out.index, pd.DatetimeIndex):
            dt_idx = out.index.tz_localize("UTC") if out.index.tz is None else out.index.tz_convert("UTC")
        elif "OpenTime" in out.columns:
            ot_num = pd.to_numeric(out["OpenTime"], errors="coerce").fillna(0.0)
            unit = "ms" if float(ot_num.max() or 0.0) > 1e12 else "s"
            dt_idx = pd.DatetimeIndex(pd.to_datetime(ot_num, unit=unit, utc=True, errors="coerce"))
        else:
            dt_idx = None

        if dt_idx is not None:
            is_weekend = np.asarray(dt_idx.weekday >= 5, dtype=bool)
            hour_arr = np.asarray(dt_idx.hour, dtype=np.float64) + np.asarray(dt_idx.minute, dtype=np.float64) / 60.0
            is_expiry_win = np.asarray((dt_idx.weekday == 4) & (hour_arr >= 6.0) & (hour_arr <= 10.0), dtype=bool)
        else:
            is_weekend = np.zeros(n, dtype=bool)
            is_expiry_win = np.zeros(n, dtype=bool)

        if dvol_zscore is not None:
            dvol_z_arr = np.full(n, float(dvol_zscore), dtype=np.float64)
        elif "DVOL_ZSCORE" in out.columns:
            dvol_z_arr = pd.to_numeric(out["DVOL_ZSCORE"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        else:
            dvol_z_arr = np.zeros(n, dtype=np.float64)

        # Causal derivatives columns (graceful neutral fallback if offline/absent)
        if "OI_QUADRANT" in out.columns:
            oi_quad = out["OI_QUADRANT"].fillna("NEUTRAL").astype(str).str.upper().to_numpy()
        else:
            oi_quad = np.full(n, "NEUTRAL", dtype=object)
        fr_arr = (
            pd.to_numeric(out["FUNDING_RATE_8H"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            if "FUNDING_RATE_8H" in out.columns
            else np.zeros(n, dtype=np.float64)
        )

        # Causal BTC 4h EMA(20/60) lead-lag direction (+1 bull, -1 bear, 0 neutral/self)
        btc_dir = np.zeros(n, dtype=np.int8)
        if btc_df is not None and not btc_df.empty and "Close" in btc_df.columns:
            b_work = btc_df
            if "OpenTime" in b_work.columns:
                b_ot = pd.to_numeric(b_work["OpenTime"], errors="coerce")
                if not b_ot.is_monotonic_increasing:
                    b_work = b_work.assign(_b_ot=b_ot).sort_values("_b_ot", kind="mergesort")
            b_close = pd.to_numeric(b_work["Close"], errors="coerce").ffill().bfill()
            is_same_series = len(b_close) == n and np.allclose(b_close.to_numpy(dtype=np.float64), close, rtol=1e-6, atol=1e-6)
            if not is_same_series and len(b_close) > self.slow_ema:
                b_fast = b_close.ewm(span=self.fast_ema, adjust=False).mean()
                b_slow = b_close.ewm(span=self.slow_ema, adjust=False).mean()
                b_sig = pd.Series(np.where(b_fast > b_slow, 1, np.where(b_fast < b_slow, -1, 0)), index=b_work.index, dtype=np.int8)
                if "OpenTime" in out.columns and "OpenTime" in b_work.columns:
                    left_t = pd.DataFrame(
                        {
                            "OpenTime": pd.to_numeric(out["OpenTime"], errors="coerce").fillna(0).astype("int64").to_numpy(),
                            "_pos": np.arange(n, dtype=np.int64),
                        }
                    ).sort_values("OpenTime", kind="mergesort")
                    right_t = pd.DataFrame(
                        {
                            "OpenTime": pd.to_numeric(b_work["OpenTime"], errors="coerce").fillna(0).astype("int64").to_numpy(),
                            "_btc_dir": b_sig.to_numpy(dtype=np.int8),
                        }
                    ).sort_values("OpenTime", kind="mergesort")
                    merged_b = pd.merge_asof(left_t, right_t, on="OpenTime", direction="backward")
                    btc_dir[merged_b["_pos"].to_numpy(dtype=np.int64)] = (
                        pd.to_numeric(merged_b["_btc_dir"], errors="coerce").fillna(0).to_numpy(dtype=np.int8)
                    )
                elif isinstance(out.index, pd.DatetimeIndex) and isinstance(b_work.index, pd.DatetimeIndex):
                    l_ts = out.index.tz_localize("UTC") if out.index.tz is None else out.index.tz_convert("UTC")
                    r_ts = b_work.index.tz_localize("UTC") if b_work.index.tz is None else b_work.index.tz_convert("UTC")
                    left_t = pd.DataFrame(
                        {"_ts": pd.to_datetime(l_ts, utc=True).as_unit("ns"), "_pos": np.arange(n, dtype=np.int64)}
                    ).sort_values("_ts", kind="mergesort")
                    right_t = pd.DataFrame(
                        {"_ts": pd.to_datetime(r_ts, utc=True).as_unit("ns"), "_btc_dir": b_sig.to_numpy(dtype=np.int8)}
                    ).sort_values("_ts", kind="mergesort")
                    merged_b = pd.merge_asof(left_t, right_t, on="_ts", direction="backward")
                    btc_dir[merged_b["_pos"].to_numpy(dtype=np.int64)] = (
                        pd.to_numeric(merged_b["_btc_dir"], errors="coerce").fillna(0).to_numpy(dtype=np.int8)
                    )
                elif len(b_sig) == n:
                    btc_dir = b_sig.to_numpy(dtype=np.int8)
                else:
                    btc_dir = b_sig.sort_index().reindex(out.index, method="ffill").fillna(0).to_numpy(dtype=np.int8)

        # P87: Strictly causal 1D HTF structure (shifted one completed day before backward merge_asof)
        htf_src = htf_df if (htf_df is not None and not htf_df.empty) else out
        try:
            mtf_1d = build_causal_htf_features(htf_src, "1D", target=out)
        except Exception:
            mtf_1d = build_causal_htf_features(out.iloc[0:0], "1D", target=out)
        mtf_feat = {c: mtf_1d[c].to_numpy() for c in mtf_1d.columns}
        mtf_align_mult = np.ones(n, dtype=np.float64)

        signals = np.zeros(n, dtype=np.float64)
        exit_signals = np.zeros(n, dtype=np.int8)
        btc_align = np.zeros(n, dtype=np.int8)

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
                scale = 1.0
                q_i = str(oi_quad[i])
                if q_i == "SHORT_COVER" or fr_arr[i] > 0.00025:
                    scale *= 0.5
                if btc_dir[i] < 0:
                    btc_align[i] = -1
                    scale *= 0.5
                elif btc_dir[i] > 0:
                    btc_align[i] = 1
                if taker_imbalance[i] < 0.0:
                    scale *= 0.5
                if hurst_arr[i] < 0.46:
                    scale *= 0.5
                if is_weekend[i] and not (taker_imbalance[i] > 0.0 and q_i == "FRESH_LONG"):
                    scale *= 0.5
                if dvol_z_arr[i] > 2.0 or is_expiry_win[i] or is_friday_expiry_gamma_window(out.index[i] if isinstance(out.index, pd.DatetimeIndex) else None):
                    scale *= 0.5
                if vol_squeeze_ratio[i] > 2.2:
                    scale *= 0.65
                if self.enable_mtf_structure:
                    m_mtf = mtf_multiplier_at(mtf_feat, i, 1, float(close[i]))
                    mtf_align_mult[i] = m_mtf
                    scale *= m_mtf
                signals[i] = float(np.clip(float(vol_lev[i]) * scale, -self.max_leverage_scale, self.max_leverage_scale))
            elif close[i] < don_lo[i] and ema_fast[i] < ema_slow[i]:
                scale = 1.0
                q_i = str(oi_quad[i])
                if q_i == "LIQ_FLUSH" or fr_arr[i] < -0.00025:
                    scale *= 0.5
                if btc_dir[i] > 0:
                    btc_align[i] = -1
                    scale *= 0.5
                elif btc_dir[i] < 0:
                    btc_align[i] = 1
                if taker_imbalance[i] > 0.0:
                    scale *= 0.5
                if hurst_arr[i] < 0.46:
                    scale *= 0.5
                if is_weekend[i] and not (taker_imbalance[i] < 0.0 and q_i == "FRESH_SHORT"):
                    scale *= 0.5
                if dvol_z_arr[i] > 2.0 or is_expiry_win[i] or is_friday_expiry_gamma_window(out.index[i] if isinstance(out.index, pd.DatetimeIndex) else None):
                    scale *= 0.5
                if vol_squeeze_ratio[i] > 2.2:
                    scale *= 0.65
                if self.enable_mtf_structure:
                    m_mtf = mtf_multiplier_at(mtf_feat, i, -1, float(close[i]))
                    mtf_align_mult[i] = m_mtf
                    scale *= m_mtf
                signals[i] = float(np.clip(-float(vol_lev[i]) * scale, -self.max_leverage_scale, self.max_leverage_scale))

        out["ATR"] = atr
        out["ATR_PCT"] = atr_pct
        out["ema_fast"] = ema_fast
        out["ema_slow"] = ema_slow
        out["donchian_hi"] = don_hi
        out["donchian_lo"] = don_lo
        out["exit_don_hi"] = exit_hi
        out["exit_don_lo"] = exit_lo
        out["efficiency_ratio"] = er
        out["gk_ann_vol"] = gk_ann_vol
        out["vol_squeeze_ratio"] = vol_squeeze_ratio
        out["taker_imbalance"] = taker_imbalance
        out["hurst_exp"] = hurst_arr
        out["cusum_score"] = cusum_scores
        out["is_utc_weekend"] = is_weekend
        out["dvol_zscore"] = dvol_z_arr
        out["vol_leverage"] = vol_lev
        out["btc_trend_align"] = btc_align
        out["mtf_1d_dir"] = mtf_feat["htf_trend_dir"].astype(np.int8)
        out["mtf_1d_rsi"] = mtf_feat["htf_rsi"].astype(np.float64)
        out["mtf_align_mult"] = mtf_align_mult

        meta_probs = compute_4h_meta_label_probability(out).to_numpy(dtype=np.float64)
        out["meta_prob"] = meta_probs
        signals = np.where(signals != 0.0, signals * meta_probs, 0.0)
        signals = np.clip(signals, -self.max_leverage_scale, self.max_leverage_scale)

        out["entry_style"] = self.entry_style
        out["pullback_atr_mult"] = self.pullback_atr_mult
        out["limit_timeout_minutes"] = self.limit_timeout_minutes
        out["pullback_limit_price"] = np.where(
            signals > 0.0,
            np.maximum(1e-9, close - self.pullback_atr_mult * atr),
            np.where(signals < 0.0, close + self.pullback_atr_mult * atr, np.nan),
        )
        out["exit_signal"] = exit_signals
        out["signal"] = signals
        return out
