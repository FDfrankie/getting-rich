"""Causal volatility-scaled decay, regime damping, and MTF alignment (CKB-006/011)."""
from __future__ import annotations
import logging
_logger = logging.getLogger(__name__)

from collections.abc import Mapping
import math

import numpy as np
import pandas as pd

FrameOrSeries = pd.Series | pd.DataFrame
_P675_REGIME_OVERLAY_OVERFLOW_AND_MTF_GUARD = True


def _safe_pos_int(val: object, default: int, *, minimum: int = 1) -> int:
    if isinstance(val, bool):
        return default
    try:
        fv = float(val)
        if math.isfinite(fv):
            return max(minimum, int(fv))
    except (TypeError, ValueError, OverflowError) as _exc_l19:
        _logger.debug("Suppressed %s at regime_overlay.py:19: %s", type(_exc_l19).__name__, _exc_l19)
    return default


def _safe_nonneg_float(val: object, default: float) -> float:
    if isinstance(val, bool):
        return default
    try:
        fv = float(val)
        if math.isfinite(fv) and fv >= 0.0:
            return fv
    except (TypeError, ValueError, OverflowError) as _exc_l31:
        _logger.debug("Suppressed %s at regime_overlay.py:31: %s", type(_exc_l31).__name__, _exc_l31)
    return default


_P336_MARKER = "P336_REGIME_OVERLAY_DUP_LTF_COERCE_HARDENED"


def _coerce_numeric_frame_or_series(obj: FrameOrSeries) -> FrameOrSeries:
    _p383_marker = "P383_REGIME_OVERLAY_PANEL_DEDUP_AND_NONE_GUARD"
    if obj is None:
        return pd.Series(dtype=float)
    if isinstance(obj, pd.DataFrame):
        cleaned = obj.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        if not cleaned.index.is_unique:
            cleaned = cleaned[~cleaned.index.duplicated(keep="last")]
        if not cleaned.columns.is_unique:
            cleaned = cleaned.loc[:, ~cleaned.columns.duplicated(keep="last")]
        return cleaned
    _p402_coerce_marker = "P402_REGIME_OVERLAY_ARRAY_COERCE_GUARD"
    if isinstance(obj, pd.Series):
        raw_obj = obj
    elif isinstance(obj, (str, bytes, bytearray, Mapping)):
        return pd.Series(dtype=float)
    else:
        try:
            raw_obj = pd.Series(list(obj), dtype=object)
        except TypeError:
            return pd.Series(dtype=float)
    cleaned = pd.to_numeric(raw_obj, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if not cleaned.index.is_unique:
        cleaned = cleaned[~cleaned.index.duplicated(keep="last")]
    return cleaned


def ts_decay_linear(x: FrameOrSeries, window: int = 5) -> FrameOrSeries:
    """Strictly causal linear-weighted moving average matching BRAIN ts_decay_linear."""
    _p342_marker = "P342_REGIME_OVERLAY_NUMERIC_DUP_EMPTY_GUARD"
    x = _coerce_numeric_frame_or_series(x)
    w = min(100000, _safe_pos_int(window, 5, minimum=1))
    weights = np.arange(1, w + 1, dtype=float)
    weights /= weights.sum()
    def _decay_valid(s: np.ndarray) -> float:
        w_slice = weights[-len(s):]
        mask = np.isfinite(s)
        if not np.any(mask):
            return float("nan")
        return float(np.dot(s[mask], w_slice[mask]) / w_slice[mask].sum())

    return x.rolling(w, min_periods=1).apply(_decay_valid, raw=True)


def vol_scaled_decay(
    signal: FrameOrSeries,
    returns: FrameOrSeries,
    *,
    decay_window: int = 5,
    vol_window: int = 20,
    target_vol: float = 0.01,
    max_leverage: float = 2.0,
) -> FrameOrSeries:
    """Smooth signal with linear decay and scale inversely by realized volatility."""
    vw = _safe_pos_int(vol_window, 20, minimum=2)
    tv = _safe_nonneg_float(target_vol, 0.01)
    mlev = _safe_nonneg_float(max_leverage, 2.0)
    clean_sig = _coerce_numeric_frame_or_series(signal)
    if not clean_sig.index.is_unique:
        clean_sig = clean_sig[~clean_sig.index.duplicated(keep="last")]
    clean_ret = _coerce_numeric_frame_or_series(returns)
    if not clean_ret.index.is_unique:
        clean_ret = clean_ret[~clean_ret.index.duplicated(keep="last")]
    _p378_marker = "P378_REGIME_OVERLAY_PANEL_MUL_AND_DUP_GUARD"
    smoothed = ts_decay_linear(clean_sig, decay_window)
    vol = clean_ret.rolling(vw, min_periods=max(2, vw // 2)).std()
    scale = (tv / (vol + 1e-6)).clip(lower=0.0, upper=mlev)
    _p383_align_marker = "P383_REGIME_OVERLAY_ALIGN_GUARD"
    if isinstance(smoothed, pd.DataFrame) and isinstance(scale, pd.Series):
        scaled = smoothed.mul(scale.reindex(smoothed.index), axis=0)
    elif isinstance(smoothed, pd.Series) and isinstance(scale, pd.DataFrame):
        scaled = scale.mul(smoothed.reindex(scale.index), axis=0)
    else:
        scaled = smoothed * scale
    return scaled.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def causal_mtf_align(
    ltf_index: pd.DatetimeIndex,
    htf_features: pd.DataFrame,
    *,
    shift_bars: int = 1,
) -> pd.DataFrame:
    """Enforce CKB-006: shift completed higher-timeframe bars before forward-fill onto LTF."""
    if isinstance(shift_bars, bool) or not isinstance(shift_bars, int) or shift_bars < 1:
        raise ValueError("shift_bars must be an int >= 1 to guarantee zero HTF lookahead bias.")
    _p402_mtf_marker = "P402_REGIME_OVERLAY_MTF_NULL_DUP_COL_GUARD"
    if ltf_index is None or htf_features is None or not isinstance(htf_features, pd.DataFrame):
        return pd.DataFrame(index=ltf_index if isinstance(ltf_index, pd.Index) else pd.Index([]))
    if not isinstance(ltf_index, pd.Index):
        if isinstance(ltf_index, (str, bytes, bytearray, Mapping)):
            return pd.DataFrame(index=pd.Index([]))
        try:
            ltf_index = pd.Index(ltf_index)
        except TypeError:
            return pd.DataFrame(index=pd.Index([]))
    ordered = htf_features
    if hasattr(ordered.index, "notna"):
        ordered = ordered[ordered.index.notna()]
    if not ordered.index.is_monotonic_increasing:
        ordered = ordered.sort_index()
    if not ordered.index.is_unique:
        ordered = ordered[~ordered.index.duplicated(keep="last")]
    if not ordered.columns.is_unique:
        ordered = ordered.loc[:, ~ordered.columns.duplicated(keep="last")]
    ltf_tz = getattr(ltf_index, "tz", None)
    htf_tz = getattr(ordered.index, "tz", None)
    if ltf_tz is not None and htf_tz is None and isinstance(ordered.index, pd.DatetimeIndex):
        ordered = ordered.copy()
        ordered.index = ordered.index.tz_localize("UTC").tz_convert(ltf_tz)
    elif ltf_tz is not None and htf_tz is not None and str(htf_tz) != str(ltf_tz):
        ordered = ordered.copy()
        ordered.index = ordered.index.tz_convert(ltf_tz)
    elif ltf_tz is None and htf_tz is not None and isinstance(ordered.index, pd.DatetimeIndex):
        ordered = ordered.copy()
        ordered.index = ordered.index.tz_convert("UTC").tz_localize(None)
    if len(ltf_index) == 0:
        return ordered.iloc[0:0].reindex(ltf_index)
    if ordered.empty:
        return pd.DataFrame(np.nan, index=ltf_index, columns=ordered.columns)
    shifted = ordered.shift(int(shift_bars))
    unique_ltf = ltf_index[~ltf_index.duplicated(keep="last")].dropna().sort_values()
    if len(unique_ltf) == 0:
        return shifted.iloc[0:0].reindex(ltf_index)
    aligned = shifted.reindex(unique_ltf, method="ffill")
    return aligned.reindex(ltf_index)


def vol_regime_damper(
    returns: FrameOrSeries,
    *,
    vol_window: int = 20,
    rank_window: int = 252,
    floor: float = 0.25,
) -> FrameOrSeries:
    """Continuous causal high-vol regime damper in [floor, 1.0]."""
    vw = _safe_pos_int(vol_window, 20, minimum=2)
    rw = max(vw, _safe_pos_int(rank_window, 252, minimum=vw))
    fl = _safe_nonneg_float(floor, 0.25)
    fl = min(max(fl, 0.0), 1.0)
    clean_ret = _coerce_numeric_frame_or_series(returns)
    if not clean_ret.index.is_unique:
        clean_ret = clean_ret[~clean_ret.index.duplicated(keep="last")]
    vol = clean_ret.rolling(vw, min_periods=max(2, vw // 2)).std()
    vol_pct = vol.rolling(rw, min_periods=vw).rank(pct=True).fillna(0.5)
    return (1.0 - (1.0 - fl) * vol_pct).clip(lower=fl, upper=1.0)
