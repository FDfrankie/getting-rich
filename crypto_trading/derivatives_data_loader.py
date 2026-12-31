"""Causal Binance USDT-M Derivatives Data Loader (Funding Rate, Open Interest, Top Trader L/S Ratio).

All merges strictly use backward `merge_asof` on UTC timestamps (zero lookahead bias).
Gracefully falls back to neutral columns if offline or rate-limited.
"""
from __future__ import annotations

import json
import pathlib
import time
import urllib.parse
import urllib.request
from typing import Any

import numpy as np
import pandas as pd


def _normalize_epoch_ms_series(s: pd.Series) -> pd.Series:
    """Normalize numeric epoch timestamps (s/ms/us/ns) to millisecond floats, preserving NaNs."""
    num = pd.to_numeric(s, errors="coerce")
    arr = num.to_numpy(dtype=np.float64, copy=True)
    finite_mask = np.isfinite(arr)
    if np.any(finite_mask):
        ns_mask = finite_mask & (np.abs(arr) >= 1e17)
        us_mask = finite_mask & (np.abs(arr) >= 1e14) & (np.abs(arr) < 1e17)
        s_mask = finite_mask & (np.abs(arr) >= 1e9) & (np.abs(arr) < 1e11)
        if np.any(ns_mask):
            arr[ns_mask] = np.floor(arr[ns_mask] / 1_000_000.0)
        if np.any(us_mask):
            arr[us_mask] = np.floor(arr[us_mask] / 1_000.0)
        if np.any(s_mask):
            arr[s_mask] = np.floor(arr[s_mask] * 1_000.0)
    return pd.Series(arr, index=s.index)


def _extract_opentime_ms(df: pd.DataFrame) -> pd.Series | None:
    """Derive millisecond UTC OpenTime from OpenTime column, DatetimeIndex, or timestamp column."""
    if "OpenTime" in df.columns:
        return _normalize_epoch_ms_series(df["OpenTime"])
    if isinstance(df.index, pd.DatetimeIndex) or pd.api.types.is_datetime64_any_dtype(df.index):
        dt_idx = pd.to_datetime(df.index, utc=True, errors="coerce")
        ns_arr = dt_idx.as_unit("ns").asi8
        ms_vals = np.where(dt_idx.isna(), np.nan, (ns_arr // 1_000_000).astype(np.float64))
        return pd.Series(ms_vals, index=df.index)
    for col in ("timestamp", "datetime"):
        if col in df.columns:
            col_s = df[col]
            if pd.api.types.is_numeric_dtype(col_s):
                return _normalize_epoch_ms_series(col_s)
            dt_col = pd.to_datetime(col_s, utc=True, errors="coerce")
            if dt_col.notna().any():
                ns_arr = dt_col.dt.as_unit("ns").asi8
                ms_vals = np.where(dt_col.isna(), np.nan, (ns_arr // 1_000_000).astype(np.float64))
                return pd.Series(ms_vals, index=df.index)
    return None


def _prepare_deriv_frame(src_df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """Normalize OpenTime to ms int64, drop NaN timestamps before casting, and sort."""
    sub = src_df[["OpenTime", value_col]].copy()
    sub["OpenTime"] = _normalize_epoch_ms_series(sub["OpenTime"])
    sub = sub.dropna(subset=["OpenTime"])
    if sub.empty:
        return pd.DataFrame(columns=["OpenTime", value_col])
    sub["OpenTime"] = sub["OpenTime"].astype("int64")
    return sub.drop_duplicates("OpenTime", keep="last").sort_values("OpenTime").reset_index(drop=True)


def _normalize_rest_symbol(symbol: str) -> str:
    norm = str(symbol or "BTCUSDT").upper().replace("/", "").replace("-", "").replace("_", "").split(":")[0].strip()
    return norm or "BTCUSDT"


def _http_get_json(url: str, timeout: int = 15) -> list[dict[str, Any]]:
    req = urllib.request.Request(url, headers={"User-Agent": "AntigravityQuant-P54/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data if isinstance(data, list) else []


def fetch_funding_rate_history(
    symbol: str = "BTCUSDT",
    limit: int = 500,
    cache_dir: pathlib.Path | None = None,
) -> pd.DataFrame:
    """Fetch real Binance USDT-M 8h funding rate history."""
    raw_sym = _normalize_rest_symbol(symbol)
    eff_limit = max(1, min(1000, int(limit)))
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cf = cache_dir / f"{raw_sym}_funding_{eff_limit}.csv"
        if cf.exists() and (time.time() - cf.stat().st_mtime) < 3600:
            from crypto_trading.market_data_store import load_ohlcv_cached as _mds_load_cached
            return _mds_load_cached(cf, ttl_sec=60.0)
    try:
        url = "https://fapi.binance.com/fapi/v1/fundingRate?" + urllib.parse.urlencode(
            {"symbol": raw_sym, "limit": eff_limit}
        )
        rows = _http_get_json(url)
        df = pd.DataFrame(rows)
        if df.empty:
            return pd.DataFrame(columns=["OpenTime", "FUNDING_RATE_8H"])
        df["OpenTime"] = _normalize_epoch_ms_series(df["fundingTime"])
        df = df.dropna(subset=["OpenTime"])
        if df.empty:
            return pd.DataFrame(columns=["OpenTime", "FUNDING_RATE_8H"])
        df["OpenTime"] = df["OpenTime"].astype("int64")
        df["FUNDING_RATE_8H"] = pd.to_numeric(df["fundingRate"], errors="coerce").fillna(0.0)
        df = df[["OpenTime", "FUNDING_RATE_8H"]].drop_duplicates("OpenTime").sort_values("OpenTime").reset_index(drop=True)
        if cache_dir is not None:
            from crypto_trading.market_data_store import save_ohlcv as _mds_save
            _mds_save(cache_dir / f"{raw_sym}_funding_{eff_limit}.csv", df, columns=list(df.columns))
        return df
    except Exception:
        return pd.DataFrame(columns=["OpenTime", "FUNDING_RATE_8H"])


def fetch_open_interest_history(
    symbol: str = "BTCUSDT",
    period: str = "5m",
    limit: int = 500,
    cache_dir: pathlib.Path | None = None,
) -> pd.DataFrame:
    """Fetch real Binance USDT-M Open Interest history (period in 5m, 15m, 30m, 1h)."""
    raw_sym = _normalize_rest_symbol(symbol)
    eff_limit = max(1, min(500, int(limit)))
    valid_period = period if period in {"5m", "15m", "30m", "1h", "2h", "4h"} else "5m"
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cf = cache_dir / f"{raw_sym}_oi_{valid_period}_{eff_limit}.csv"
        if cf.exists() and (time.time() - cf.stat().st_mtime) < 1800:
            from crypto_trading.market_data_store import load_ohlcv_cached as _mds_load_cached
            return _mds_load_cached(cf, ttl_sec=60.0)
    try:
        url = "https://fapi.binance.com/futures/data/openInterestHist?" + urllib.parse.urlencode(
            {"symbol": raw_sym, "period": valid_period, "limit": eff_limit}
        )
        rows = _http_get_json(url)
        df = pd.DataFrame(rows)
        if df.empty:
            return pd.DataFrame(columns=["OpenTime", "OPEN_INTEREST"])
        df["OpenTime"] = _normalize_epoch_ms_series(df["timestamp"])
        df = df.dropna(subset=["OpenTime"])
        if df.empty:
            return pd.DataFrame(columns=["OpenTime", "OPEN_INTEREST"])
        df["OpenTime"] = df["OpenTime"].astype("int64")
        _oi_col = "sumOpenInterest" if "sumOpenInterest" in df.columns else "sumOpenInterestValue"
        df["OPEN_INTEREST"] = pd.to_numeric(df[_oi_col], errors="coerce").replace(0.0, np.nan)
        df = df[["OpenTime", "OPEN_INTEREST"]].drop_duplicates("OpenTime").sort_values("OpenTime").reset_index(drop=True)
        if cache_dir is not None:
            from crypto_trading.market_data_store import save_ohlcv as _mds_save
            _mds_save(cache_dir / f"{raw_sym}_oi_{valid_period}_{eff_limit}.csv", df, columns=list(df.columns))
        return df
    except Exception:
        return pd.DataFrame(columns=["OpenTime", "OPEN_INTEREST"])


def fetch_top_trader_ls_ratio(
    symbol: str = "BTCUSDT",
    period: str = "15m",
    limit: int = 500,
    cache_dir: pathlib.Path | None = None,
) -> pd.DataFrame:
    """Fetch Binance Top Trader Long/Short Position Ratio."""
    raw_sym = _normalize_rest_symbol(symbol)
    eff_limit = max(1, min(500, int(limit)))
    valid_period = period if period in {"5m", "15m", "30m", "1h", "2h", "4h"} else "15m"
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cf = cache_dir / f"{raw_sym}_topls_{valid_period}_{eff_limit}.csv"
        if cf.exists() and (time.time() - cf.stat().st_mtime) < 1800:
            from crypto_trading.market_data_store import load_ohlcv_cached as _mds_load_cached
            return _mds_load_cached(cf, ttl_sec=60.0)
    try:
        url = "https://fapi.binance.com/futures/data/topLongShortPositionRatio?" + urllib.parse.urlencode(
            {"symbol": raw_sym, "period": valid_period, "limit": eff_limit}
        )
        rows = _http_get_json(url)
        df = pd.DataFrame(rows)
        if df.empty:
            return pd.DataFrame(columns=["OpenTime", "TOP_LS_RATIO"])
        df["OpenTime"] = _normalize_epoch_ms_series(df["timestamp"])
        df = df.dropna(subset=["OpenTime"])
        if df.empty:
            return pd.DataFrame(columns=["OpenTime", "TOP_LS_RATIO"])
        df["OpenTime"] = df["OpenTime"].astype("int64")
        df["TOP_LS_RATIO"] = pd.to_numeric(df["longShortRatio"], errors="coerce").fillna(1.0)
        df = df[["OpenTime", "TOP_LS_RATIO"]].drop_duplicates("OpenTime").sort_values("OpenTime").reset_index(drop=True)
        if cache_dir is not None:
            from crypto_trading.market_data_store import save_ohlcv as _mds_save
            _mds_save(cache_dir / f"{raw_sym}_topls_{valid_period}_{eff_limit}.csv", df, columns=list(df.columns))
        return df
    except Exception:
        return pd.DataFrame(columns=["OpenTime", "TOP_LS_RATIO"])


def classify_oi_price_quadrant(price_ret: pd.Series, oi_change_pct: pd.Series) -> pd.Series:
    """Classify institutional OI-Price quadrant (strictly causal):
      - FRESH_LONG:  Price > 0 & OI > 0 (new long leverage entering -> strong trend)
      - SHORT_COVER: Price > 0 & OI < 0 (shorts closing -> weaker bounce)
      - FRESH_SHORT: Price < 0 & OI > 0 (new short leverage entering -> strong downtrend)
      - LIQ_FLUSH:   Price < 0 & OI < 0 (long liquidations -> exhaustion reversal zone)
    """
    p_up = price_ret > 0.0005
    p_dn = price_ret < -0.0005
    oi_up = oi_change_pct > 0.0005
    oi_dn = oi_change_pct < -0.0005
    q = np.where(
        p_up & oi_up,
        "FRESH_LONG",
        np.where(
            p_up & oi_dn,
            "SHORT_COVER",
            np.where(p_dn & oi_up, "FRESH_SHORT", np.where(p_dn & oi_dn, "LIQ_FLUSH", "NEUTRAL")),
        ),
    )
    return pd.Series(q, index=price_ret.index)


def normalize_derivative_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure bidirectional alias columns (`FUNDING_RATE_8H` <-> `funding_rate`, `OPEN_INTEREST` <-> `open_interest`)."""
    out = df.copy()
    alias_pairs = (
        ("FUNDING_RATE_8H", "funding_rate"),
        ("OPEN_INTEREST", "open_interest"),
        ("TOP_LS_RATIO", "top_ls_ratio"),
    )
    for upper_col, lower_col in alias_pairs:
        has_u = upper_col in out.columns
        has_l = lower_col in out.columns
        if has_u and not has_l:
            out[lower_col] = pd.to_numeric(out[upper_col], errors="coerce")
        elif has_l and not has_u:
            out[upper_col] = pd.to_numeric(out[lower_col], errors="coerce")
    return out


def enrich_ohlcv_with_derivatives(
    df: pd.DataFrame,
    funding_df: pd.DataFrame | None = None,
    oi_df: pd.DataFrame | None = None,
    ls_df: pd.DataFrame | None = None,
    *,
    funding_tolerance_ms: int = 12 * 3600 * 1000,
    oi_tolerance_ms: int = 8 * 3600 * 1000,
    ls_tolerance_ms: int = 8 * 3600 * 1000,
) -> pd.DataFrame:
    """Causally attach Funding Rate, Open Interest, OI-Price Quadrant & Top Trader L/S Z-score."""
    orig_index = df.index
    out = df.copy()
    ot_ms = _extract_opentime_ms(out)
    if ot_ms is None or out.empty or not ot_ms.notna().any():
        out["FUNDING_RATE_8H"] = 0.0001
        out["OI_CHANGE_PCT"] = 0.0
        out["OI_QUADRANT"] = "NEUTRAL"
        out["TOP_LS_ZSCORE"] = 0.0
        out.index = orig_index
        return normalize_derivative_columns(out)

    out["__orig_pos__"] = np.arange(len(out), dtype=np.int64)
    out["__ot_ms__"] = ot_ms.to_numpy(dtype=np.float64)

    valid = out[out["__ot_ms__"].notna()].copy()
    valid["OpenTime"] = valid["__ot_ms__"].astype("int64")
    valid = valid.sort_values("OpenTime").reset_index(drop=True)

    f_sorted = (
        _prepare_deriv_frame(funding_df, "FUNDING_RATE_8H")
        if (funding_df is not None and not funding_df.empty and "OpenTime" in funding_df.columns and "FUNDING_RATE_8H" in funding_df.columns)
        else pd.DataFrame(columns=["OpenTime", "FUNDING_RATE_8H"])
    )
    if not f_sorted.empty:
        valid = pd.merge_asof(
            valid,
            f_sorted,
            on="OpenTime",
            direction="backward",
            tolerance=int(funding_tolerance_ms),
        )
        valid["FUNDING_RATE_8H"] = pd.to_numeric(valid["FUNDING_RATE_8H"], errors="coerce").fillna(0.0001)
    else:
        valid["FUNDING_RATE_8H"] = 0.0001

    o_sorted = (
        _prepare_deriv_frame(oi_df, "OPEN_INTEREST")
        if (oi_df is not None and not oi_df.empty and "OpenTime" in oi_df.columns and "OPEN_INTEREST" in oi_df.columns)
        else pd.DataFrame(columns=["OpenTime", "OPEN_INTEREST"])
    )
    if not o_sorted.empty:
        valid = pd.merge_asof(
            valid,
            o_sorted,
            on="OpenTime",
            direction="backward",
            tolerance=int(oi_tolerance_ms),
        )
        oi_s = pd.to_numeric(valid["OPEN_INTEREST"], errors="coerce")
        valid["OI_CHANGE_PCT"] = oi_s.replace(0.0, np.nan).pct_change(5, fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    else:
        valid["OI_CHANGE_PCT"] = 0.0

    close_col = "Close" if "Close" in valid.columns else ("close" if "close" in valid.columns else None)
    if close_col is not None:
        close_s = pd.to_numeric(valid[close_col], errors="coerce").replace(0.0, np.nan)
        close_ret = close_s.pct_change(5, fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    else:
        close_ret = pd.Series(0.0, index=valid.index)
    valid["OI_QUADRANT"] = classify_oi_price_quadrant(close_ret, valid["OI_CHANGE_PCT"])

    l_sorted = (
        _prepare_deriv_frame(ls_df, "TOP_LS_RATIO")
        if (ls_df is not None and not ls_df.empty and "OpenTime" in ls_df.columns and "TOP_LS_RATIO" in ls_df.columns)
        else pd.DataFrame(columns=["OpenTime", "TOP_LS_RATIO"])
    )
    if not l_sorted.empty:
        valid = pd.merge_asof(
            valid,
            l_sorted,
            on="OpenTime",
            direction="backward",
            tolerance=int(ls_tolerance_ms),
        )
        ls_s = pd.to_numeric(valid["TOP_LS_RATIO"], errors="coerce").fillna(1.0)
        mu = ls_s.rolling(60, min_periods=10).mean()
        sd = ls_s.rolling(60, min_periods=10).std().replace(0, np.nan)
        valid["TOP_LS_ZSCORE"] = ((ls_s - mu) / sd).fillna(0.0).clip(-4.0, 4.0)
    else:
        valid["TOP_LS_ZSCORE"] = 0.0

    if len(valid) == len(out):
        valid = valid.sort_values("__orig_pos__")
        valid = valid.drop(columns=["__orig_pos__", "__ot_ms__"])
        valid.index = orig_index
        return normalize_derivative_columns(valid)

    attach_cols = ["__orig_pos__", "OpenTime", "FUNDING_RATE_8H", "OI_CHANGE_PCT", "OI_QUADRANT", "TOP_LS_ZSCORE"]
    for opt_col in ("OPEN_INTEREST", "TOP_LS_RATIO"):
        if opt_col in valid.columns:
            attach_cols.append(opt_col)
    merged_back = out.drop(columns=["__ot_ms__"]).merge(
        valid[attach_cols],
        on="__orig_pos__",
        how="left",
        suffixes=("_orig", ""),
    )
    if "OpenTime_orig" in merged_back.columns:
        merged_back["OpenTime"] = merged_back["OpenTime"].combine_first(merged_back["OpenTime_orig"])
        merged_back = merged_back.drop(columns=["OpenTime_orig"])
    merged_back["FUNDING_RATE_8H"] = merged_back["FUNDING_RATE_8H"].fillna(0.0001)
    merged_back["OI_CHANGE_PCT"] = merged_back["OI_CHANGE_PCT"].fillna(0.0)
    merged_back["OI_QUADRANT"] = merged_back["OI_QUADRANT"].fillna("NEUTRAL")
    merged_back["TOP_LS_ZSCORE"] = merged_back["TOP_LS_ZSCORE"].fillna(0.0)
    merged_back = merged_back.sort_values("__orig_pos__").drop(columns=["__orig_pos__"])
    merged_back.index = orig_index
    return normalize_derivative_columns(merged_back)


def compute_recent_oi_flush_pct(
    oi_series: pd.Series | Any,
    *,
    lookback: int = 12,
    hawkes_decay: float = 0.70,
) -> float:
    """Compute recent Open-Interest cascade flush ratio in [0.0, 1.0] using peak drop + Hawkes self-excitation."""
    import math

    if oi_series is None:
        return 0.0
    try:
        arr = pd.to_numeric(pd.Series(oi_series), errors="coerce").to_numpy(dtype=np.float64)
    except Exception:
        return 0.0
    arr = arr[np.isfinite(arr) & (arr > 0.0)]
    if arr.size < 2:
        return 0.0

    win = arr[-max(2, int(lookback)) :]
    peak_oi = float(np.max(win[:-1]))
    curr_oi = float(win[-1])
    raw_drop = max(0.0, (peak_oi - curr_oi) / max(peak_oi, 1e-12))

    try:
        decay_raw = float(hawkes_decay)
    except (TypeError, ValueError):
        decay_raw = 0.70
    decay = max(0.0, min(0.99, decay_raw)) if math.isfinite(decay_raw) else 0.70
    hawkes = 0.0
    for idx in range(1, len(win)):
        prev_v = float(win[idx - 1])
        cur_v = float(win[idx])
        step_drop = max(0.0, (prev_v - cur_v) / max(prev_v, 1e-12))
        hawkes = decay * hawkes + (step_drop if step_drop > 0.005 else 0.0)

    eff = max(raw_drop, min(1.0, hawkes))
    if not math.isfinite(eff):
        return 0.0
    return round(max(0.0, min(1.0, eff)), 6)


def compute_l2_imbalance(
    bids: Any,
    asks: Any,
    *,
    depth: int = 10,
    threshold: float = 0.80,
) -> dict[str, Any]:
    """Compute top-K L2 order-book volume imbalance in [-1.0, +1.0] with 80% extreme threshold."""
    import math

    def _sum_side(levels: Any) -> float:
        if levels is None:
            return 0.0
        if isinstance(levels, (int, float)):
            v = float(levels)
            return v if (math.isfinite(v) and v > 0.0) else 0.0
        if isinstance(levels, dict):
            seq = [levels]
        else:
            try:
                seq = list(levels)
            except TypeError:
                return 0.0
        total = 0.0
        for lvl in seq[: max(1, int(depth))]:
            qty_raw: Any = 0.0
            if isinstance(lvl, dict):
                qty_raw = lvl.get("qty", lvl.get("size", lvl.get("amount", 0.0)))
            elif isinstance(lvl, (list, tuple)) and len(lvl) >= 2:
                qty_raw = lvl[1]
            elif isinstance(lvl, (int, float)):
                qty_raw = lvl
            try:
                q = float(qty_raw)
            except (TypeError, ValueError):
                q = 0.0
            if math.isfinite(q) and q > 0.0:
                total += q
        return total

    bid_vol = _sum_side(bids)
    ask_vol = _sum_side(asks)
    tot_vol = bid_vol + ask_vol
    imb = ((bid_vol - ask_vol) / tot_vol) if tot_vol > 0.0 else 0.0
    try:
        thr_raw = float(threshold)
    except (TypeError, ValueError):
        thr_raw = 0.80
    thr = max(0.0, min(1.0, thr_raw)) if math.isfinite(thr_raw) else 0.80
    dominant = "BID" if imb > 0.0 else ("ASK" if imb < 0.0 else "NEUTRAL")
    return {
        "imbalance": round(imb, 6),
        "bid_volume": round(bid_vol, 6),
        "ask_volume": round(ask_vol, 6),
        "extreme": abs(imb) >= thr,
        "threshold": thr,
        "dominant_side": dominant,
    }
