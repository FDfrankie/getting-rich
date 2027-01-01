"""
Crypto Regime Filter (Hierarchical Regime Engine).
Provides high-level (1d/1h) trend and volatility regime classification
to govern and filter micro execution (15s/1m/5m).

Regime types:
- 'BULL_TREND': High-level bullish trend, allow long execution, restrict shorting.
- 'BEAR_TREND': High-level bearish trend, restrict long execution, allow defensive shorting / flat.
- 'CHOP_RANGE': High-level range-bound sideways, compress position sizing, require higher breakout hurdle.
- 'HIGH_VOL_SHOCK': High volatility spike regime, trigger circuit breaker caution.
"""

import math
from collections.abc import Mapping
from typing import Any

_P333_RISK_REGIME_FAIL_CLOSED = True
_P430_REGIME_FLASH_SHOCK_AND_CHOP_HURDLE = True
_P687_REGIME_FILTER_HARDENING = True

import numpy as np
import pandas as pd


def _extract_numeric_series(df: pd.DataFrame, col_name: Any) -> pd.Series:
    col = df[col_name]
    if isinstance(col, pd.DataFrame):
        col = col.iloc[:, 0]
    return pd.to_numeric(col, errors="coerce")


def _parse_permission_flag(val: Any, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes", "on"):
            return True
        if s in ("false", "0", "no", "off", ""):
            return False
        return False
    if isinstance(val, (int, float)):
        try:
            f = float(val)
        except (TypeError, ValueError, OverflowError):
            return False
        return bool(f) if math.isfinite(f) else False
    return False


class HierarchicalRegimeFilter:
    def __init__(self, high_tf: str = "1h", low_tf: str = "1m"):
        self.high_tf = high_tf
        self.low_tf = low_tf

    def detect_regime(self, df_high: pd.DataFrame) -> dict[str, Any]:
        """
        Input df_high: DataFrame of 1h or 1d OHLCV bars.
        Returns regime status, score (-100 to +100), and permission for micro trade direction.
        """
        if not isinstance(df_high, pd.DataFrame):
            return {
                "regime": "HIGH_VOL_SHOCK",
                "score": -20,
                "allow_long": False,
                "allow_short": False,
                "sizing_multiplier": 0.0,
                "edge_hurdle_multiplier": 2.0,
                "atr_pct": 0.0,
                "bar_ret_pct": 0.0,
                "bar_range_pct": 0.0,
                "reason": "Invalid high-timeframe input type, fail-closed.",
            }
        if len(df_high) < 30:
            return {
                "regime": "CHOP_RANGE",
                "score": 0,
                "allow_long": True,
                "allow_short": True,
                "sizing_multiplier": 0.5,
                "edge_hurdle_multiplier": 1.4,
                "atr_pct": 0.0,
                "bar_ret_pct": 0.0,
                "bar_range_pct": 0.0,
                "reason": "High-level data insufficient, fallback to conservative range sizing.",
            }

        col_map = {str(c).lower(): c for c in df_high.columns}
        if not {"close", "high", "low"}.issubset(col_map):
            return {
                "regime": "HIGH_VOL_SHOCK",
                "score": -20,
                "allow_long": False,
                "allow_short": False,
                "sizing_multiplier": 0.0,
                "edge_hurdle_multiplier": 2.0,
                "atr_pct": 0.0,
                "bar_ret_pct": 0.0,
                "bar_range_pct": 0.0,
                "reason": "P313_REGIME_NAN_GUARD: Missing OHLC columns, fail-closed.",
            }
        close = _extract_numeric_series(df_high, col_map["close"])
        high = _extract_numeric_series(df_high, col_map["high"])
        low = _extract_numeric_series(df_high, col_map["low"])

        ma10 = close.rolling(10).mean().iloc[-1]
        ma30 = close.rolling(30).mean().iloc[-1]
        latest_c = close.iloc[-1]

        trend_up = latest_c > ma10 > ma30
        trend_down = latest_c < ma10 < ma30

        tr = np.maximum(
            high - low,
            np.maximum((high - close.shift(1)).abs(), (low - close.shift(1)).abs()),
        )
        atr14 = tr.rolling(14).mean().iloc[-1]
        latest_h_chk = high.iloc[-1]
        latest_l_chk = low.iloc[-1]
        recent_close_positive = bool((close.iloc[-30:] > 0.0).all())
        if not (
            np.isfinite(latest_c)
            and latest_c > 0.0
            and recent_close_positive
            and np.isfinite(latest_h_chk)
            and np.isfinite(latest_l_chk)
            and latest_l_chk > 0.0
            and latest_h_chk >= latest_l_chk
            and np.isfinite(ma10)
            and np.isfinite(ma30)
            and np.isfinite(atr14)
            and atr14 >= 0.0
        ):
            return {
                "regime": "HIGH_VOL_SHOCK",
                "score": -20,
                "allow_long": False,
                "allow_short": False,
                "sizing_multiplier": 0.0,
                "edge_hurdle_multiplier": 2.0,
                "atr_pct": 0.0,
                "bar_ret_pct": 0.0,
                "bar_range_pct": 0.0,
                "reason": "Non-finite, non-positive, or inverted high-timeframe price data, fail-closed.",
            }
        atr_pct = (atr14 / latest_c) * 100

        prev20 = close.iloc[-20] if len(close) >= 20 else np.nan
        mom20 = (latest_c / prev20 - 1.0) * 100 if (np.isfinite(prev20) and prev20 > 0.0) else 0.0

        prev_c = close.iloc[-2] if len(close) >= 2 else np.nan
        bar_ret_pct = (latest_c / prev_c - 1.0) * 100 if (np.isfinite(prev_c) and prev_c > 0.0) else 0.0
        latest_h = high.iloc[-1]
        latest_l = low.iloc[-1]
        bar_range_pct = (
            ((latest_h - latest_l) / latest_c) * 100
            if (np.isfinite(latest_h) and np.isfinite(latest_l) and latest_h >= latest_l)
            else 0.0
        )

        if bar_ret_pct <= -3.5:
            regime = "CRASH_CASCADE"
            score = -90
            allow_long = False
            allow_short = True
            mult = 0.65
            edge_hurdle_multiplier = 1.5
            reason = f"單根閃崩急殺 (BarRet: {bar_ret_pct:.2f}%, Range: {bar_range_pct:.2f}%)，禁多並縮倉防禦做空 (CRASH_CASCADE)。"
        elif bar_range_pct >= 5.0:
            regime = "HIGH_VOL_SHOCK"
            score = -20
            allow_long = False
            allow_short = False
            mult = 0.0
            edge_hurdle_multiplier = 2.0
            reason = f"單根極端劇烈插針 (Range: {bar_range_pct:.2f}%)，熔斷觀望 (HIGH_VOL_SHOCK)。"
        elif atr_pct > 4.5:
            if (not trend_up) or mom20 < -1.0:
                regime = "CRASH_CASCADE"
                score = -90
                allow_long = False
                allow_short = True
                mult = 0.75
                edge_hurdle_multiplier = 1.5
                reason = f"極端暴跌瀑布 (ATR: {atr_pct:.2f}%)，禁多並解鎖順勢做空 (CRASH_CASCADE)。"
            else:
                regime = "HIGH_VOL_SHOCK"
                score = -20
                allow_long = False
                allow_short = False
                mult = 0.0
                edge_hurdle_multiplier = 2.0
                reason = f"高階市場雙向劇烈震盪 (ATR: {atr_pct:.2f}%)，暫停逆勢單。"
        elif trend_up and mom20 > 0.5:
            regime = "BULL_TREND"
            score = 80
            allow_long = True
            allow_short = False
            mult = 1.0
            edge_hurdle_multiplier = 1.0
            reason = "高階時框多頭格局確立，允許微觀時框順勢做多，禁止逆勢做空。"
        elif trend_down and mom20 < -0.5:
            regime = "BEAR_TREND"
            score = -80
            allow_long = False
            allow_short = True
            mult = 0.8
            edge_hurdle_multiplier = 1.0
            reason = "高階時框空頭防守格局，微觀時框禁止多頭追價，僅允許防禦性對沖或空手。"
        else:
            regime = "CHOP_RANGE"
            score = 0
            allow_long = True
            allow_short = True
            mult = 0.35
            edge_hurdle_multiplier = 1.4
            reason = "高階時框均線糾結震盪，微觀交易縮減至 35% 倉位並提高 1.4x 成本門檻。"

        return {
            "regime": regime,
            "score": score,
            "allow_long": allow_long,
            "allow_short": allow_short,
            "sizing_multiplier": mult,
            "edge_hurdle_multiplier": edge_hurdle_multiplier,
            "atr_pct": round(float(atr_pct), 2),
            "bar_ret_pct": round(float(bar_ret_pct), 2),
            "bar_range_pct": round(float(bar_range_pct), 2),
            "reason": reason,
        }

    def filter_micro_signal(self, raw_signal: int, regime_info: dict[str, Any]) -> int:
        """
        依據高階市場狀態濾波微觀交易信號 (1: Long, -1: Short, 0: Flat)
        """
        if isinstance(raw_signal, bool) or raw_signal not in (-1, 0, 1):
            return 0
        if not isinstance(regime_info, Mapping) or not regime_info:
            return 0
        regime_name = str(regime_info.get("regime", "")).strip().upper()
        is_shock = regime_name == "HIGH_VOL_SHOCK"
        perm_default = not is_shock
        if raw_signal == 1 and not _parse_permission_flag(regime_info.get("allow_long"), perm_default):
            return 0
        if raw_signal == -1 and not _parse_permission_flag(regime_info.get("allow_short"), perm_default):
            return 0
        raw_mult = regime_info.get("sizing_multiplier", 0.0 if is_shock else 1.0)
        if raw_mult is None or isinstance(raw_mult, bool):
            return 0
        try:
            mult_f = float(raw_mult)
        except (TypeError, ValueError, OverflowError):
            return 0
        if not math.isfinite(mult_f) or mult_f <= 0.0:
            return 0
        return int(raw_signal)
