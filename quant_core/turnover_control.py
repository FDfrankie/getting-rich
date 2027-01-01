"""Shared turnover & fee-bleed control for Crypto USDT-M (1D) and BRAIN Panels (2D)."""
from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd

FrameOrSeries = pd.Series | pd.DataFrame
_P674_TURNOVER_CONTROL_OVERFLOW_AND_INF_GUARD = True


def hump_deadband(
    target_weights: FrameOrSeries,
    *,
    hump: float = 0.05,
) -> FrameOrSeries:
    """Strictly causal BRAIN-style hump() deadband eliminating micro-rebalance fee drag."""
    if isinstance(hump, bool):
        h_raw = 0.05
    else:
        try:
            h_raw = float(hump)
        except (TypeError, ValueError, OverflowError):
            h_raw = 0.05
    h = max(0.0, h_raw) if math.isfinite(h_raw) else 0.05
    _p383_hump_marker = "P383_TURNOVER_HUMP_NULL_AND_DUP_COL_GUARD"
    if target_weights is None:
        return pd.Series(dtype=float)
    if isinstance(target_weights, pd.DataFrame):
        coerced = target_weights.apply(pd.to_numeric, errors="coerce")
        if not coerced.index.is_unique:
            coerced = coerced[~coerced.index.duplicated(keep="last")]
        if not coerced.columns.is_unique:
            coerced = coerced.loc[:, ~coerced.columns.duplicated(keep="last")]
    else:
        _p402_hump_marker = "P402_TURNOVER_HUMP_ARRAY_GUARD"
        if isinstance(target_weights, pd.Series):
            raw_tw = target_weights
        elif isinstance(target_weights, (str, bytes, bytearray, Mapping)):
            return pd.Series(dtype=float)
        else:
            try:
                raw_tw = pd.Series(list(target_weights), dtype=object)
            except TypeError:
                return pd.Series(dtype=float)
        coerced = pd.to_numeric(raw_tw, errors="coerce")
        if not coerced.index.is_unique:
            coerced = coerced[~coerced.index.duplicated(keep="last")]
    arr = coerced.to_numpy(dtype=float, copy=True)
    is_1d = arr.ndim == 1
    mat = arr[:, None] if is_1d else arr

    out = np.zeros_like(mat)
    prev = np.zeros(mat.shape[1], dtype=float)
    for t in range(mat.shape[0]):
        cur = np.where(np.isfinite(mat[t]), mat[t], prev)
        delta = np.abs(cur - prev)
        update_mask = (delta >= h) | ((cur == 0.0) & (prev != 0.0))
        prev = np.where(update_mask, cur, prev)
        out[t] = prev

    if is_1d:
        return pd.Series(out[:, 0], index=coerced.index, name=getattr(coerced, "name", None))
    return pd.DataFrame(out, index=coerced.index, columns=coerced.columns)


def trade_when_mask(
    trigger: FrameOrSeries,
    signal: FrameOrSeries,
    exit_trigger: FrameOrSeries | None = None,
) -> FrameOrSeries:
    """Causal equivalent of BRAIN trade_when(trigger, signal, exit_trigger)."""
    _p383_tw_marker = "P383_TURNOVER_TRADE_WHEN_NULL_AND_PANEL_GUARD"
    if signal is None:
        return pd.Series(dtype=float)
    _p402_tw_marker = "P402_TURNOVER_TRADE_WHEN_ARRAY_GUARD"
    if isinstance(signal, pd.DataFrame):
        sig = signal.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    else:
        if isinstance(signal, pd.Series):
            raw_sig = signal
        elif isinstance(signal, (str, bytes, bytearray, Mapping)):
            return pd.Series(dtype=float)
        else:
            try:
                raw_sig = pd.Series(list(signal), dtype=object)
            except TypeError:
                return pd.Series(dtype=float)
        sig = pd.to_numeric(raw_sig, errors="coerce").replace([np.inf, -np.inf], np.nan)
    _p337_marker = "P337_TURNOVER_CONTROL_DUP_INDEX_GUARD"
    _p342_marker = "P342_TURNOVER_CONTROL_DUP_NONE_GUARD"
    _p378_marker = "P378_TURNOVER_CONTROL_BOOL_MASK_AND_DUP_COL_GUARD"
    if not sig.index.is_unique:
        sig = sig[~sig.index.duplicated(keep="last")]
    if isinstance(sig, pd.DataFrame) and not sig.columns.is_unique:
        sig = sig.loc[:, ~sig.columns.duplicated(keep="last")]
    if trigger is None:
        return sig.fillna(0.0) * 0.0
    def _to_bool_mask(obj: FrameOrSeries) -> FrameOrSeries:
        _p402_bool_marker = "P402_TURNOVER_BOOL_ARRAY_GUARD"
        if not isinstance(obj, (pd.Series, pd.DataFrame)):
            if isinstance(obj, (str, bytes, bytearray, Mapping)):
                obj = pd.Series(dtype=bool)
            else:
                try:
                    obj = pd.Series(list(obj), dtype=object)
                except TypeError:
                    obj = pd.Series(dtype=bool)
        try:
            res = obj.astype("boolean").fillna(False).astype(bool)
        except (TypeError, ValueError, AttributeError):
            if isinstance(obj, pd.DataFrame):
                num = obj.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
            else:
                num = pd.to_numeric(obj, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
            res = num != 0.0
        if not res.index.is_unique:
            res = res[~res.index.duplicated(keep="last")]
        if isinstance(res, pd.DataFrame) and not res.columns.is_unique:
            res = res.loc[:, ~res.columns.duplicated(keep="last")]
        return res
    trig = _to_bool_mask(trigger)
    if isinstance(sig, pd.DataFrame) and isinstance(trig, pd.DataFrame):
        if not trig.index.equals(sig.index) or not trig.columns.equals(sig.columns):
            trig = trig.reindex(index=sig.index, columns=sig.columns, fill_value=False)
    elif not trig.index.equals(sig.index):
        trig = trig.reindex(sig.index, fill_value=False)
    if isinstance(sig, pd.DataFrame) and isinstance(trig, pd.Series):
        out = sig.where(trig, axis=0)
    elif isinstance(sig, pd.Series) and isinstance(trig, pd.DataFrame):
        out = pd.DataFrame({c: sig for c in trig.columns}, index=sig.index).where(trig.reindex(index=sig.index, fill_value=False))
    else:
        out = sig.where(trig)
    if exit_trigger is not None:
        exit_mask = _to_bool_mask(exit_trigger)
        if not exit_mask.index.is_unique:
            exit_mask = exit_mask[~exit_mask.index.duplicated(keep="last")]
        if isinstance(out, pd.DataFrame) and isinstance(exit_mask, pd.DataFrame):
            if not exit_mask.index.equals(out.index) or not exit_mask.columns.equals(out.columns):
                exit_mask = exit_mask.reindex(index=out.index, columns=out.columns, fill_value=False)
        elif not exit_mask.index.equals(sig.index):
            exit_mask = exit_mask.reindex(sig.index, fill_value=False)
        if isinstance(out, pd.DataFrame) and isinstance(exit_mask, pd.Series):
            out = out.where(~exit_mask, 0.0, axis=0)
        elif isinstance(out, pd.Series) and isinstance(exit_mask, pd.DataFrame):
            out = pd.DataFrame({c: out for c in exit_mask.columns}, index=out.index).where(~exit_mask.reindex(index=out.index, fill_value=False), 0.0)
        else:
            out = out.where(~exit_mask, 0.0)
    return out.ffill().fillna(0.0)


def turnover_kink_penalty(turnover: float, *, low_kink: float = 0.125, high_kink: float = 0.30) -> float:
    """Unified BRAIN IPS / Crypto fee-drag kink penalty (0.125 floor per v212/v213)."""
    if any(isinstance(v, bool) for v in (turnover, low_kink, high_kink)):
        return 1.0
    try:
        tv_raw = float(turnover)
        lk_raw = float(low_kink)
        hk_raw = float(high_kink)
    except (TypeError, ValueError, OverflowError):
        return 1.0
    if not (math.isfinite(tv_raw) and math.isfinite(lk_raw) and math.isfinite(hk_raw)):
        return 1.0
    tv = max(0.0, tv_raw)
    lk = max(0.0, lk_raw)
    hk = max(lk + 1e-9, hk_raw)
    if tv < 0.01:
        return 0.50
    if tv <= lk:
        return 0.0
    if tv <= hk:
        pen = 0.85 * ((tv - lk) / max(1e-9, hk - lk))
        return pen if math.isfinite(pen) else 0.85
    pen = 0.85 + 2.20 * ((tv - hk) / 0.40)
    return pen if math.isfinite(pen) else 1e6


def emit_brain_cusum_trade_when(alpha_expr: str, *, z_window: int = 20, z_thresh: float = 2.0) -> str:
    """Emit Power-Pool-safe FastExpr gating an alpha on volatility-scaled return shocks."""
    expr = str(alpha_expr or "").strip()
    if not expr:
        raise ValueError("alpha_expr must be non-empty")
    if isinstance(z_window, bool):
        win = 20
    else:
        try:
            wf = float(z_window)
            win = max(2, int(wf)) if math.isfinite(wf) else 20
        except (TypeError, ValueError, OverflowError):
            win = 20
    if isinstance(z_thresh, bool):
        thresh_raw = 2.0
    else:
        try:
            thresh_raw = float(z_thresh)
        except (TypeError, ValueError, OverflowError):
            thresh_raw = 2.0
    thresh = max(0.0, thresh_raw) if math.isfinite(thresh_raw) else 2.0
    return f"trade_when(abs(ts_zscore(returns, {win})) > {thresh:.2f}, {expr}, -1)"
