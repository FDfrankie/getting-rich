"""P87 Strictly Causal Multi-Timeframe (MTF) Structure Engine.

Builds higher-timeframe (HTF) market structure from execution bars with ZERO lookahead:

  * HTF bars are resampled with ``closed="left", label="left"`` so the HTF row stamped ``T``
    aggregates execution bars in ``[T, T + rule)``.
  * EVERY HTF feature column is shifted forward by one completed HTF bar **before**
    ``pd.merge_asof(..., direction="backward")`` onto the execution timestamps.  An execution
    bar at ``12:15`` inside the open ``[12:00, 16:00)`` 4h bucket matches the row stamped
    ``12:00`` whose (shifted) values come strictly from ``[08:00, 12:00)`` and earlier.
    Hence mutating any execution bar at index ``>= t + 1`` can never alter outputs at ``<= t``.

Features: EMA trend direction, rolling S/R walls, Wilder ATR, Wilder RSI and a lightweight
causal 2-pivot RSI divergence detector (pivots are only used once fully confirmed).
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd

MTF_OUTPUT_COLUMNS: tuple[str, ...] = (
    "htf_trend_dir",
    "htf_sr_high",
    "htf_sr_low",
    "htf_atr",
    "htf_rsi",
    "htf_bear_div",
    "htf_bull_div",
    "htf_ready",
)

_P691_MTF_NAN_BOOL_AND_PRICE_GUARD = True
_RULE_RE = re.compile(r"^\s*(\d*)\s*([a-zA-Z]+)\s*$")
_UNIT_MAP: dict[str, str] = {
    "m": "min",
    "min": "min",
    "t": "min",
    "h": "h",
    "hr": "h",
    "d": "D",
    "day": "D",
    "w": "W",
}


def normalize_htf_rule(htf_rule: str) -> str:
    """Normalize ``"1d"/"1D"/"4H"/"4h"/"15m"`` into pandas 2.x/3.x-safe offset aliases."""
    raw = str(htf_rule or "").strip()
    m = _RULE_RE.match(raw)
    if not m:
        raise ValueError(f"Unsupported htf_rule: {htf_rule!r}")
    num = int(m.group(1) or 1)
    if num <= 0:
        raise ValueError(f"htf_rule multiplier must be positive: {htf_rule!r}")
    unit_key = m.group(2).lower()
    unit = _UNIT_MAP.get(unit_key)
    if unit is None:
        raise ValueError(f"Unsupported htf_rule unit: {htf_rule!r}")
    if unit == "W":
        return f"{7 * num}D"
    return f"{num}{unit}"


def extract_utc_timestamps(df: pd.DataFrame) -> pd.DatetimeIndex | None:
    """Return a UTC ``DatetimeIndex`` aligned positionally with ``df`` rows (or ``None``)."""
    if not isinstance(df, pd.DataFrame) or len(df) == 0:
        return None
    try:
        if isinstance(df.index, pd.DatetimeIndex):
            idx = df.index
            idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
            return pd.DatetimeIndex(idx).as_unit("ns")
        if "OpenTime" in df.columns:
            ot = pd.to_numeric(df["OpenTime"], errors="coerce").replace([np.inf, -np.inf], np.nan)
            fin = ot.to_numpy(dtype=np.float64)
            fin = fin[np.isfinite(fin)]
            mx = float(np.max(np.abs(fin))) if len(fin) > 0 else 0.0
            unit = "ms" if mx > 1e11 else "s"
            return pd.DatetimeIndex(pd.to_datetime(ot, unit=unit, utc=True, errors="coerce")).as_unit("ns")
        if "Timestamp" in df.columns:
            return pd.DatetimeIndex(pd.to_datetime(df["Timestamp"], utc=True, errors="coerce")).as_unit("ns")
    except Exception:
        return None
    return None


def _neutral_frame(index: pd.Index) -> pd.DataFrame:
    n = len(index)
    return pd.DataFrame(
        {
            "htf_trend_dir": np.zeros(n, dtype=np.int8),
            "htf_sr_high": np.full(n, np.nan, dtype=np.float64),
            "htf_sr_low": np.full(n, np.nan, dtype=np.float64),
            "htf_atr": np.full(n, np.nan, dtype=np.float64),
            "htf_rsi": np.full(n, 50.0, dtype=np.float64),
            "htf_bear_div": np.zeros(n, dtype=bool),
            "htf_bull_div": np.zeros(n, dtype=bool),
            "htf_ready": np.zeros(n, dtype=bool),
        },
        index=index,
    )


def _wilder_rsi(close: pd.Series, span: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    alpha = 1.0 / float(max(1, span))
    avg_g = gain.ewm(alpha=alpha, adjust=False, min_periods=span).mean()
    avg_l = loss.ewm(alpha=alpha, adjust=False, min_periods=span).mean()
    rs = avg_g / avg_l.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = rsi.where(~((avg_l == 0.0) & (avg_g > 0.0)), 100.0)
    rsi = rsi.where(~((avg_l == 0.0) & (avg_g == 0.0)), 50.0)
    return rsi


def _causal_pivot_divergence(
    high: np.ndarray,
    low: np.ndarray,
    rsi: np.ndarray,
    *,
    pivot_radius: int = 2,
    div_lookback: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal 2-pivot RSI divergence on completed HTF bars.

    Pivot at ``k`` (``high[k]`` is the max of ``high[k-R .. k+R]``) is only *confirmed* at bar
    ``k + R``; output at ``j`` uses pivots confirmed at ``<= j`` only.
    """
    n = len(high)
    bear = np.zeros(n, dtype=bool)
    bull = np.zeros(n, dtype=bool)
    r = int(max(1, pivot_radius))
    piv_h: list[int] = []
    piv_l: list[int] = []
    for j in range(n):
        k = j - r
        if k - r >= 0:
            win_h = high[k - r: j + 1]
            win_l = low[k - r: j + 1]
            if np.isfinite(high[k]) and np.all(np.isfinite(win_h)) and high[k] >= np.max(win_h):
                if not piv_h or piv_h[-1] != k:
                    piv_h.append(k)
            if np.isfinite(low[k]) and np.all(np.isfinite(win_l)) and low[k] <= np.min(win_l):
                if not piv_l or piv_l[-1] != k:
                    piv_l.append(k)
        if len(piv_h) >= 2:
            k1, k2 = piv_h[-2], piv_h[-1]
            if (j - k2) <= div_lookback and np.isfinite(rsi[k1]) and np.isfinite(rsi[k2]):
                bear[j] = bool(high[k2] > high[k1] and rsi[k2] < rsi[k1])
        if len(piv_l) >= 2:
            k1, k2 = piv_l[-2], piv_l[-1]
            if (j - k2) <= div_lookback and np.isfinite(rsi[k1]) and np.isfinite(rsi[k2]):
                bull[j] = bool(low[k2] < low[k1] and rsi[k2] > rsi[k1])
    return bear, bull


def build_htf_table(
    df: pd.DataFrame,
    htf_rule: str,
    *,
    ema_fast: int = 10,
    ema_slow: int = 30,
    sr_window: int = 20,
    rsi_span: int = 14,
    atr_span: int = 14,
    pivot_radius: int = 2,
    div_lookback: int = 10,
    min_htf_bars: int | None = None,
) -> pd.DataFrame | None:
    """Return the shifted (one-completed-bar-lagged) HTF feature table indexed by UTC bucket start."""
    ts = extract_utc_timestamps(df)
    if ts is None or len(df) == 0:
        return None
    if "Close" not in df.columns:
        return None
    rule = normalize_htf_rule(htf_rule)
    close = pd.to_numeric(df["Close"], errors="coerce").to_numpy(dtype=np.float64)
    high = pd.to_numeric(df["High"], errors="coerce").to_numpy(dtype=np.float64) if "High" in df.columns else close.copy()
    low = pd.to_numeric(df["Low"], errors="coerce").to_numpy(dtype=np.float64) if "Low" in df.columns else close.copy()
    open_ = pd.to_numeric(df["Open"], errors="coerce").to_numpy(dtype=np.float64) if "Open" in df.columns else close.copy()
    vol = (
        pd.to_numeric(df["Volume"], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float64)
        if "Volume" in df.columns
        else np.zeros(len(df), dtype=np.float64)
    )
    raw = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=pd.DatetimeIndex(ts),
    )
    c_arr = raw["Close"].to_numpy(dtype=np.float64)
    raw = raw[raw.index.notna() & np.isfinite(c_arr) & (c_arr > 0.0)]
    if raw.empty:
        return None
    raw = raw.sort_index(kind="mergesort")
    raw["High"] = raw["High"].where(np.isfinite(raw["High"]) & (raw["High"] > 0.0), raw["Close"])
    raw["Low"] = raw["Low"].where(np.isfinite(raw["Low"]) & (raw["Low"] > 0.0), raw["Close"])
    raw["Open"] = raw["Open"].where(np.isfinite(raw["Open"]) & (raw["Open"] > 0.0), raw["Close"])
    hi_arr = raw["High"].to_numpy(dtype=np.float64)
    lo_arr = raw["Low"].to_numpy(dtype=np.float64)
    raw["High"] = np.maximum(hi_arr, lo_arr)
    raw["Low"] = np.minimum(hi_arr, lo_arr)

    htf = raw.resample(rule, closed="left", label="left").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    )
    htf = htf.dropna(subset=["Close"])
    if htf.empty:
        return None

    h_close = htf["Close"].astype(np.float64)
    h_high = htf["High"].astype(np.float64)
    h_low = htf["Low"].astype(np.float64)

    e_fast = h_close.ewm(span=max(2, int(ema_fast)), adjust=False).mean()
    e_slow = h_close.ewm(span=max(2, int(ema_slow)), adjust=False).mean()
    trend = np.where(
        (e_fast > e_slow) & (h_close > e_slow),
        1,
        np.where((e_fast < e_slow) & (h_close < e_slow), -1, 0),
    ).astype(np.int8)

    sr_w = max(2, int(sr_window))
    sr_high = h_high.rolling(sr_w, min_periods=sr_w).max()
    sr_low = h_low.rolling(sr_w, min_periods=sr_w).min()

    prev_c = h_close.shift(1)
    tr = pd.concat([(h_high - h_low).abs(), (h_high - prev_c).abs(), (h_low - prev_c).abs()], axis=1).max(axis=1)
    tr = tr.replace([np.inf, -np.inf], np.nan)
    a_span = max(2, int(atr_span))
    atr = tr.ewm(alpha=1.0 / a_span, adjust=False, min_periods=a_span).mean()

    r_span = max(2, int(rsi_span))
    rsi = _wilder_rsi(h_close, r_span)

    bear, bull = _causal_pivot_divergence(
        h_high.to_numpy(dtype=np.float64),
        h_low.to_numpy(dtype=np.float64),
        rsi.to_numpy(dtype=np.float64),
        pivot_radius=pivot_radius,
        div_lookback=div_lookback,
    )

    feat = pd.DataFrame(
        {
            "htf_trend_dir": trend.astype(np.float64),
            "htf_sr_high": sr_high.to_numpy(dtype=np.float64),
            "htf_sr_low": sr_low.to_numpy(dtype=np.float64),
            "htf_atr": atr.to_numpy(dtype=np.float64),
            "htf_rsi": rsi.to_numpy(dtype=np.float64),
            "htf_bear_div": bear.astype(np.float64),
            "htf_bull_div": bull.astype(np.float64),
            "_completed": np.arange(1, len(htf) + 1, dtype=np.float64),
        },
        index=htf.index,
    )
    feat = feat.shift(1)

    need = int(min_htf_bars) if min_htf_bars is not None else max(int(ema_slow), sr_w, r_span + 1, a_span)
    ready = (feat["_completed"].fillna(0.0) >= float(need)) & np.isfinite(feat["htf_atr"]) & (feat["htf_atr"] > 0.0)
    ready &= np.isfinite(feat["htf_sr_high"]) & np.isfinite(feat["htf_sr_low"])
    feat["htf_ready"] = ready.astype(bool)
    feat.loc[~ready, "htf_trend_dir"] = 0.0
    feat.loc[~ready, ["htf_sr_high", "htf_sr_low", "htf_atr"]] = np.nan
    feat.loc[~ready, "htf_rsi"] = 50.0
    feat.loc[~ready, ["htf_bear_div", "htf_bull_div"]] = 0.0
    feat["htf_rsi"] = feat["htf_rsi"].fillna(50.0)
    return feat.drop(columns=["_completed"])


def build_causal_htf_features(
    df: pd.DataFrame,
    htf_rule: str,
    *,
    ema_fast: int = 10,
    ema_slow: int = 30,
    sr_window: int = 20,
    rsi_span: int = 14,
    atr_span: int = 14,
    pivot_radius: int = 2,
    div_lookback: int = 10,
    min_htf_bars: int | None = None,
    target: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Strictly causal HTF structure features merged backward onto execution bars.

    ``df`` is the HTF source (execution bars or native HTF bars). When ``target`` is given, the
    features are merged onto ``target`` timestamps (and indexed like ``target``), else onto ``df``.
    Returns neutral fallback (``0 / nan / 50.0 / False``) when timestamps are missing, the frame is
    empty, or HTF history is still in warmup.
    """
    tgt = df if target is None else target
    if not isinstance(tgt, pd.DataFrame):
        return _neutral_frame(pd.RangeIndex(0))
    out = _neutral_frame(tgt.index)
    if len(tgt) == 0:
        return out
    try:
        table = build_htf_table(
            df,
            htf_rule,
            ema_fast=ema_fast,
            ema_slow=ema_slow,
            sr_window=sr_window,
            rsi_span=rsi_span,
            atr_span=atr_span,
            pivot_radius=pivot_radius,
            div_lookback=div_lookback,
            min_htf_bars=min_htf_bars,
        )
    except ValueError:
        raise
    except Exception:
        table = None
    if table is None or table.empty:
        return out
    tgt_ts = extract_utc_timestamps(tgt)
    if tgt_ts is None:
        return out

    n = len(tgt)
    left = pd.DataFrame({"_ts": tgt_ts, "_pos": np.arange(n, dtype=np.int64)})
    left = left.dropna(subset=["_ts"]).sort_values("_ts", kind="mergesort")
    if left.empty:
        return out
    right = table.copy()
    right["htf_ready"] = right["htf_ready"].astype(np.float64)
    right.index = pd.DatetimeIndex(right.index).as_unit("ns")
    right = right.rename_axis("_ts").reset_index().sort_values("_ts", kind="mergesort")
    left["_ts"] = pd.DatetimeIndex(left["_ts"]).as_unit("ns")
    merged = pd.merge_asof(left, right, on="_ts", direction="backward")
    pos = merged["_pos"].to_numpy(dtype=np.int64)

    ready = merged["htf_ready"].fillna(0.0).to_numpy(dtype=np.float64) > 0.5
    trend = np.where(ready, merged["htf_trend_dir"].fillna(0.0).to_numpy(dtype=np.float64), 0.0).astype(np.int8)
    sr_h = np.where(ready, merged["htf_sr_high"].to_numpy(dtype=np.float64), np.nan)
    sr_l = np.where(ready, merged["htf_sr_low"].to_numpy(dtype=np.float64), np.nan)
    atr = np.where(ready, merged["htf_atr"].to_numpy(dtype=np.float64), np.nan)
    rsi = np.where(ready, merged["htf_rsi"].fillna(50.0).to_numpy(dtype=np.float64), 50.0)
    bear = ready & (merged["htf_bear_div"].fillna(0.0).to_numpy(dtype=np.float64) > 0.5)
    bull = ready & (merged["htf_bull_div"].fillna(0.0).to_numpy(dtype=np.float64) > 0.5)

    cols: dict[str, np.ndarray] = {
        "htf_trend_dir": out["htf_trend_dir"].to_numpy(dtype=np.int8).copy(),
        "htf_sr_high": out["htf_sr_high"].to_numpy(dtype=np.float64).copy(),
        "htf_sr_low": out["htf_sr_low"].to_numpy(dtype=np.float64).copy(),
        "htf_atr": out["htf_atr"].to_numpy(dtype=np.float64).copy(),
        "htf_rsi": out["htf_rsi"].to_numpy(dtype=np.float64).copy(),
        "htf_bear_div": out["htf_bear_div"].to_numpy(dtype=bool).copy(),
        "htf_bull_div": out["htf_bull_div"].to_numpy(dtype=bool).copy(),
        "htf_ready": out["htf_ready"].to_numpy(dtype=bool).copy(),
    }
    cols["htf_trend_dir"][pos] = trend
    cols["htf_sr_high"][pos] = sr_h
    cols["htf_sr_low"][pos] = sr_l
    cols["htf_atr"][pos] = atr
    cols["htf_rsi"][pos] = rsi
    cols["htf_bear_div"][pos] = bear
    cols["htf_bull_div"][pos] = bull
    cols["htf_ready"][pos] = ready
    return pd.DataFrame(cols, index=tgt.index)


def _finite(x: Any) -> bool:
    if isinstance(x, bool) or x is None:
        return False
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _mtf_float(x: Any, default: float) -> float:
    if isinstance(x, bool) or x is None:
        return float(default)
    try:
        v = float(x)
        return v if math.isfinite(v) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _mtf_bool(x: Any) -> bool:
    if x is None:
        return False
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, str):
        return x.strip().lower() in ("true", "1", "yes", "on")
    try:
        v = float(x)
        return bool(v) if math.isfinite(v) else False
    except (TypeError, ValueError):
        return False


def compute_mtf_alignment_multiplier(
    direction: int,
    close: float,
    *,
    htf_trend_dir: int,
    htf_sr_high: float,
    htf_sr_low: float,
    htf_atr: float,
    htf_rsi: float,
    htf_bear_div: bool,
    htf_bull_div: bool,
    counter_trend_mult: float = 0.50,
    aligned_trend_mult: float = 1.10,
    wall_atr_frac: float = 0.35,
    wall_mult: float = 0.60,
    overheat_rsi: float = 78.0,
    oversold_rsi: float = 22.0,
    exhaustion_mult: float = 0.60,
) -> float:
    """HTF alignment / anti-wall / exhaustion size multiplier (graceful ``1.0`` fallback)."""
    if not _finite(direction):
        return 1.0
    try:
        d = int(np.sign(float(direction)))
    except (TypeError, ValueError):
        return 1.0
    if d == 0 or not _finite(close) or float(close) <= 0.0 or not _finite(htf_atr) or float(htf_atr) <= 0.0:
        return 1.0
    c = float(close)
    atr = float(htf_atr)
    mult = 1.0

    bear_div = _mtf_bool(htf_bear_div)
    bull_div = _mtf_bool(htf_bull_div)
    tdir = int(np.sign(float(htf_trend_dir))) if _finite(htf_trend_dir) else 0
    has_rev_conf = (d > 0 and bull_div) or (d < 0 and bear_div)
    if d * tdir < 0:
        mult *= (0.80 if has_rev_conf else counter_trend_mult)
    elif d * tdir > 0:
        mult *= aligned_trend_mult

    band = wall_atr_frac * atr
    if d > 0 and _finite(htf_sr_high):
        res = float(htf_sr_high)
        if res - band <= c <= res:
            mult *= wall_mult
    elif d < 0 and _finite(htf_sr_low):
        sup = float(htf_sr_low)
        if sup <= c <= sup + band:
            mult *= wall_mult

    rsi = float(htf_rsi) if _finite(htf_rsi) else 50.0
    if d > 0 and (rsi > overheat_rsi or bear_div):
        mult *= exhaustion_mult
    elif d < 0 and (rsi < oversold_rsi or bull_div):
        mult *= exhaustion_mult
    return float(mult)


def mtf_multiplier_at(features: pd.DataFrame | dict[str, np.ndarray], idx: int, direction: int, close: float) -> float:
    """Convenience: evaluate ``compute_mtf_alignment_multiplier`` for row ``idx`` of a feature frame/arrays."""
    def _get(col: str, default: Any) -> Any:
        try:
            arr = features[col]
            return arr.iloc[idx] if hasattr(arr, "iloc") else arr[idx]
        except Exception:
            return default

    if not _mtf_bool(_get("htf_ready", False)):
        return 1.0
    raw_tdir = _get("htf_trend_dir", 0)
    tdir = int(float(raw_tdir)) if _finite(raw_tdir) else 0
    return compute_mtf_alignment_multiplier(
        direction,
        close,
        htf_trend_dir=tdir,
        htf_sr_high=_mtf_float(_get("htf_sr_high", np.nan), np.nan),
        htf_sr_low=_mtf_float(_get("htf_sr_low", np.nan), np.nan),
        htf_atr=_mtf_float(_get("htf_atr", np.nan), np.nan),
        htf_rsi=_mtf_float(_get("htf_rsi", 50.0), 50.0),
        htf_bear_div=_mtf_bool(_get("htf_bear_div", False)),
        htf_bull_div=_mtf_bool(_get("htf_bull_div", False)),
    )
