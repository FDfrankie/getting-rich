"""
quant_core/cross_domain_signals.py (P137)
Unified BRAIN <-> Crypto bidirectional signal & operator bridge.

1. BRAIN -> Crypto:
   - `hump_deadband_weights`: BRAIN `hump(x, hump=0.01)` turnover deadband for Crypto position sizing.
   - `winsorize_series`: BRAIN `winsorize(x, std=4)` outlier clipping for Crypto funding/OI/ATR feeds.
   - `ts_rank_series` / `ts_zscore_series`: BRAIN time-series operators directly reusable on Crypto 4h OHLCV.
2. Crypto -> BRAIN:
   - `CRYPTO_MICROSTRUCTURE_FASTEXPR_TEMPLATES`: Power-Pool-safe (`<=8 ops, <=3 fields`) Gold BRAIN FastExpr
     templates translating Crypto Amihud illiquidity, realized skew, Vol-of-Vol, crash asymmetry, and
     Kaufman Efficiency Ratio (ER) into native WorldQuant BRAIN expressions.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Sequence

import numpy as np
import pandas as pd

_P677_CROSS_DOMAIN_OVERFLOW_AND_TYPE_GUARD = True


def _coerce_float_series(series: pd.Series | Sequence[float] | None) -> pd.Series:
    _p386_helper_marker = "P386_CROSS_DOMAIN_SERIES_COERCE_GUARD"
    if series is None or isinstance(series, (str, bytes, bytearray, Mapping, pd.DataFrame)):
        return pd.Series(dtype=float)
    if isinstance(series, pd.Series):
        raw = series
    else:
        try:
            raw = pd.Series(list(series), dtype=object)
        except TypeError:
            return pd.Series(dtype=float)
    return pd.to_numeric(raw, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)


def winsorize_series(series: pd.Series, std: float = 4.0) -> pd.Series:
    """BRAIN `winsorize(x, std=4)` equivalent for Crypto signal stabilization."""
    if isinstance(std, bool):
        std_mult = 4.0
    else:
        try:
            std_mult = float(std)
        except (TypeError, ValueError, OverflowError):
            std_mult = 4.0
    if not np.isfinite(std_mult) or std_mult < 0.0:
        std_mult = 4.0
    s = _coerce_float_series(series)
    valid = s.dropna()
    mu = float(valid.mean()) if len(valid) else 0.0
    sd = float(valid.std(ddof=0)) if len(valid) else 0.0
    if not np.isfinite(mu) or not np.isfinite(sd) or sd <= 1e-12:
        return s.fillna(mu if np.isfinite(mu) else 0.0)
    lo, hi = mu - std_mult * sd, mu + std_mult * sd
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return s
    return s.clip(lower=lo, upper=hi)


def _safe_window(window: int | float, default: int = 20) -> int:
    if isinstance(window, bool):
        return default
    try:
        w_f = float(window)
        if not np.isfinite(w_f):
            return default
        return max(2, int(w_f))
    except (TypeError, ValueError, OverflowError):
        return default


def ts_rank_series(series: pd.Series, window: int = 20) -> pd.Series:
    """BRAIN `ts_rank(x, d)` equivalent returning percentile rank in [0, 1]."""
    w = _safe_window(window, 20)
    s = _coerce_float_series(series)

    def _rank_last(a: np.ndarray) -> float:
        if len(a) == 0 or not np.isfinite(a[-1]):
            return float("nan")
        valid = a[np.isfinite(a)]
        if len(valid) == 0:
            return float("nan")
        return float(np.sum(valid <= a[-1])) / float(len(valid))

    return s.rolling(w, min_periods=max(2, w // 2)).apply(_rank_last, raw=True)


def ts_zscore_series(series: pd.Series, window: int = 20) -> pd.Series:
    """BRAIN `ts_zscore(x, d)` equivalent."""
    w = _safe_window(window, 20)
    s = _coerce_float_series(series)
    _p379_marker = "P379_CROSS_DOMAIN_ARRAY_AND_ZSCORE_EPS_GUARD"
    mu = s.rolling(w, min_periods=max(2, w // 2)).mean()
    sd_raw = s.rolling(w, min_periods=max(2, w // 2)).std(ddof=0)
    sd = sd_raw.where(sd_raw > 1e-12, np.nan)
    return ((s - mu) / sd).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def hump_deadband_weights(target_weights: Sequence[float], hump: float = 0.05) -> list[float]:
    """BRAIN `hump()` deadband applied to Crypto target leverage/weight sequence to cut fee bleed."""
    if isinstance(hump, bool):
        threshold = 0.05
    else:
        try:
            h_raw = float(hump)
            threshold = max(0.0, h_raw) if np.isfinite(h_raw) else 0.05
        except (TypeError, ValueError, OverflowError):
            threshold = 0.05
    _p338_marker = "P338_CROSS_DOMAIN_NONE_WEIGHTS_GUARD"
    out: list[float] = []
    prev = 0.0
    _p386_seq_marker = "P386_CROSS_DOMAIN_SCALAR_WEIGHTS_GUARD"
    if target_weights is None or isinstance(target_weights, (str, bytes, bytearray, Mapping)):
        seq = ()
    else:
        try:
            seq = list(target_weights)
        except TypeError:
            seq = ()
    for raw in seq:
        if isinstance(raw, bool):
            val = prev
        else:
            try:
                cand = float(raw)
                val = cand if np.isfinite(cand) else prev
            except (TypeError, ValueError, OverflowError):
                val = prev
        if not out:
            prev = val
        elif abs(val - prev) >= threshold or (val == 0.0 and prev != 0.0):
            prev = val
        out.append(prev)
    return out


CRYPTO_MICROSTRUCTURE_FASTEXPR_TEMPLATES: tuple[dict[str, str], ...] = (
    {
        "id": "xdom_amihud_illiquidity_rev",
        "origin": "crypto_signed_amihud",
        "expression": "-rank(ts_mean(divide(abs(returns), add(multiply(close, volume), 1.0)), 20))",
        "note": "Amihud illiquidity reversal (6 ops, 3 fields, Power-Pool safe)",
    },
    {
        "id": "xdom_realized_skew_crash_asymmetry",
        "origin": "crypto_realized_skewness",
        "expression": "-rank(ts_skewness(returns, 20))",
        "note": "Lottery/crash skewness reversal (2 ops, 1 field, Power-Pool safe)",
    },
    {
        "id": "xdom_vov_regime_penalty",
        "origin": "crypto_vol_of_vol",
        "expression": "-rank(ts_std_dev(ts_std_dev(returns, 10), 20))",
        "note": "Vol-of-Vol stability factor (3 ops, 1 field, Power-Pool safe)",
    },
    {
        "id": "xdom_kaufman_er_trend_efficiency",
        "origin": "crypto_donchian_er",
        "expression": "rank(divide(ts_delta(close, 20), add(ts_sum(abs(ts_delta(close, 1)), 20), 0.0001)))",
        "note": "Kaufman Efficiency Ratio trend quality (7 ops, 1 field, Power-Pool safe)",
    },
    {
        "id": "xdom_vwap_pressure_reversion",
        "origin": "crypto_vwap_imbalance",
        "expression": "-rank(ts_zscore(divide(subtract(close, vwap), add(vwap, 0.0001)), 15))",
        "note": "VWAP deviation mean-reversion (6 ops, 2 fields, Power-Pool safe)",
    },
)
