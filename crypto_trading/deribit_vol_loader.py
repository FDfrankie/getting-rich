"""Free public Deribit DVOL & Friday 08:00 UTC option expiry dealer-gamma guard (read-only, no API key)."""
from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.request
from datetime import datetime, timezone
from typing import Any

_DERIBIT_DVOL_URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
_DERIBIT_BOOK_SUMMARY_URL = "https://www.deribit.com/api/v2/public/get_book_summary_by_currency"
_DVOL_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_SKEW_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CACHE_LOCK = threading.Lock()
_MAX_CACHE_ENTRIES = 64


def _safe_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _prune_cache(cache: dict[str, tuple[float, dict[str, Any]]], now_mono: float, ttl_sec: float) -> None:
    expired = [k for k, (ts_val, _) in cache.items() if (now_mono - ts_val) >= ttl_sec]
    for k in expired:
        cache.pop(k, None)
    while len(cache) >= _MAX_CACHE_ENTRIES:
        oldest_key = min(cache, key=lambda k: cache[k][0])
        cache.pop(oldest_key, None)


def _to_utc_datetime(ts: Any = None) -> datetime:
    if ts is None:
        return datetime.now(timezone.utc)
    if isinstance(ts, bool):
        raise ValueError("boolean timestamp")
    if isinstance(ts, datetime):
        return ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)
    if hasattr(ts, "to_pydatetime"):
        dt = ts.to_pydatetime()
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    if isinstance(ts, (int, float)):
        num = float(ts)
        if not math.isfinite(num):
            raise ValueError("non-finite timestamp")
        if num > 1e12:
            num /= 1000.0
        return datetime.fromtimestamp(num, tz=timezone.utc)
    s = str(ts).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _safe_utc_datetime(ts: Any = None) -> datetime:
    _p380_marker = "P380_DERIBIT_NOW_FALLBACK_GUARD"
    try:
        return _to_utc_datetime(ts)
    except Exception:
        return datetime.now(timezone.utc)


def is_friday_expiry_gamma_window(ts: Any = None, *, window_hours: float = 2.0) -> bool:
    """Return True when timestamp falls within ±window_hours of Friday 08:00 UTC Deribit expiry."""
    try:
        dt = _to_utc_datetime(ts)
    except Exception:
        return False
    if dt.weekday() != 4:
        return False
    hour_f = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
    w = max(0.0, float(window_hours))
    return (8.0 - w) <= hour_f <= (8.0 + w)


is_deribit_expiry_gamma_window = is_friday_expiry_gamma_window


def fetch_deribit_dvol_snapshot(
    currency: str = "BTC",
    *,
    ttl_sec: float = 900.0,
    allow_network: bool = True,
    timeout: float = 4.0,
    now: Any = None,
) -> dict[str, Any]:
    """Fetch read-only Deribit DVOL index snapshot (15-min TTL cache, graceful neutral fallback)."""
    ccy = str(currency or "BTC").strip().upper()
    if ccy not in ("BTC", "ETH"):
        ccy = "BTC"
    expiry_win = is_friday_expiry_gamma_window(now)
    _anchor_dt = _safe_utc_datetime(now)
    _hour_bucket = int(_anchor_dt.timestamp() // 3600)
    cache_key = f"{ccy}_{_hour_bucket}" 
    now_mono = time.monotonic()
    eff_ttl = max(1.0, float(ttl_sec))
    with _CACHE_LOCK:
        cached = _DVOL_CACHE.get(cache_key)
    if cached is not None and (now_mono - cached[0]) < eff_ttl:
        snap = dict(cached[1])
        snap["expiry_gamma_window"] = expiry_win
        snap["throttle_multiplier"] = 0.5 if (snap.get("extreme_spike") or expiry_win) else 1.0
        snap["from_cache"] = True
        return snap

    if not allow_network or os.getenv("DERIBIT_OFFLINE", "").strip().lower() in ("1", "true", "yes"):
        return {
            "currency": ccy,
            "dvol": None,
            "dvol_mean": None,
            "dvol_std": None,
            "dvol_zscore": 0.0,
            "extreme_spike": False,
            "expiry_gamma_window": expiry_win,
            "throttle_multiplier": 0.5 if expiry_win else 1.0,
            "offline_fallback": True,
            "from_cache": False,
        }

    _anchor_dt = _to_utc_datetime(now)
    end_ms = int(_anchor_dt.timestamp() * 1000)
    start_ms = end_ms - 14 * 24 * 3600 * 1000
    url = f"{_DERIBIT_DVOL_URL}?currency={ccy}&start_timestamp={start_ms}&end_timestamp={end_ms}&resolution=3600"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "AntigravityQuantEngine/P83"})
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        rows = (raw.get("result") or {}).get("data") or []
        closes: list[float] = []
        for r in rows:
            if isinstance(r, (list, tuple)) and len(r) >= 5:
                fv = _safe_finite_float(r[4])
                if fv is not None:
                    closes.append(fv)
        if not closes:
            raise ValueError("empty DVOL data")
        curr_dvol = float(closes[-1])
        hist = closes[:-1] if len(closes) > 10 else closes
        mean_val = sum(hist) / len(hist)
        var_val = sum((x - mean_val) ** 2 for x in hist) / max(1, len(hist) - 1)
        std_val = math.sqrt(max(var_val, 1e-9))
        zscore = (curr_dvol - mean_val) / max(std_val, 1e-6) if len(hist) >= 3 else 0.0
        extreme = zscore > 2.0
        snap = {
            "currency": ccy,
            "dvol": round(curr_dvol, 4),
            "dvol_mean": round(mean_val, 4),
            "dvol_std": round(std_val, 4),
            "dvol_zscore": round(zscore, 4),
            "extreme_spike": extreme,
            "expiry_gamma_window": expiry_win,
            "throttle_multiplier": 0.5 if (extreme or expiry_win) else 1.0,
            "offline_fallback": False,
            "from_cache": False,
        }
        with _CACHE_LOCK:
            _prune_cache(_DVOL_CACHE, now_mono, eff_ttl)
            _DVOL_CACHE[cache_key] = (now_mono, dict(snap))
        return snap
    except Exception as exc:
        return {
            "currency": ccy,
            "dvol": None,
            "dvol_mean": None,
            "dvol_std": None,
            "dvol_zscore": 0.0,
            "extreme_spike": False,
            "expiry_gamma_window": expiry_win,
            "throttle_multiplier": 0.5 if expiry_win else 1.0,
            "offline_fallback": True,
            "from_cache": False,
            "error": type(exc).__name__,
        }


def fetch_deribit_25d_skew_snapshot(
    currency: str = "BTC",
    *,
    ttl_sec: float = 900.0,
    allow_network: bool = True,
    timeout: float = 4.0,
    now: Any = None,
) -> dict[str, Any]:
    """Fetch read-only Deribit 25-delta option put-call IV skew snapshot (15-min TTL cache, safe offline fallback)."""
    ccy = str(currency or "BTC").strip().upper()
    if ccy not in ("BTC", "ETH"):
        ccy = "BTC"
    _hour_bucket = int(_safe_utc_datetime(now).timestamp() // 3600)
    cache_key = f"{ccy}_{_hour_bucket}"
    now_mono = time.monotonic()
    eff_ttl = max(1.0, float(ttl_sec))
    with _CACHE_LOCK:
        cached = _SKEW_CACHE.get(cache_key)
    if cached is not None and (now_mono - cached[0]) < eff_ttl:
        snap = dict(cached[1])
        snap["from_cache"] = True
        return snap

    if not allow_network or os.getenv("DERIBIT_OFFLINE", "").strip().lower() in ("1", "true", "yes"):
        return {
            "currency": ccy,
            "skew_25d": 0.0,
            "skew_25d_zscore": 0.0,
            "put_25d_iv": None,
            "call_25d_iv": None,
            "extreme_put_skew": False,
            "offline_fallback": True,
            "from_cache": False,
        }

    url = f"{_DERIBIT_BOOK_SUMMARY_URL}?currency={ccy}&kind=option"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "AntigravityQuantEngine/P107"})
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        rows = raw.get("result") or []
        put_all: list[float] = []
        call_all: list[float] = []
        put_liquid: list[float] = []
        call_liquid: list[float] = []
        for item in rows:
            if not isinstance(item, dict):
                continue
            name = str(item.get("instrument_name") or "")
            parts = name.split("-")
            if len(parts) < 4:
                continue
            opt_type = parts[-1].upper()
            strike = _safe_finite_float(parts[-2])
            spot = _safe_finite_float(item.get("underlying_price"))
            iv = _safe_finite_float(item.get("mark_iv"))
            if strike is None or spot is None or iv is None:
                continue
            if spot <= 0.0 or iv < 1.0 or iv > 500.0:
                continue
            oi = _safe_finite_float(item.get("open_interest"))
            is_liquid = oi is not None and oi > 0.0
            moneyness = strike / spot
            if opt_type == "P" and 0.85 <= moneyness <= 0.96:
                put_all.append(iv)
                if is_liquid:
                    put_liquid.append(iv)
            elif opt_type == "C" and 1.04 <= moneyness <= 1.15:
                call_all.append(iv)
                if is_liquid:
                    call_liquid.append(iv)
        put_ivs = put_liquid if put_liquid else put_all
        call_ivs = call_liquid if call_liquid else call_all
        if not put_ivs or not call_ivs:
            raise ValueError("insufficient OTM option quotes for 25d skew")
        put_iv = sum(put_ivs) / len(put_ivs)
        call_iv = sum(call_ivs) / len(call_ivs)
        skew_25d = put_iv - call_iv
        zscore = max(-4.0, min(4.0, (skew_25d - 3.0) / 4.0))
        snap = {
            "currency": ccy,
            "skew_25d": round(skew_25d, 4),
            "skew_25d_zscore": round(zscore, 4),
            "put_25d_iv": round(put_iv, 4),
            "call_25d_iv": round(call_iv, 4),
            "extreme_put_skew": zscore >= 2.0,
            "offline_fallback": False,
            "from_cache": False,
        }
        with _CACHE_LOCK:
            _prune_cache(_SKEW_CACHE, now_mono, eff_ttl)
            _SKEW_CACHE[cache_key] = (now_mono, dict(snap))
        return snap
    except Exception as exc:
        return {
            "currency": ccy,
            "skew_25d": 0.0,
            "skew_25d_zscore": 0.0,
            "put_25d_iv": None,
            "call_25d_iv": None,
            "extreme_put_skew": False,
            "offline_fallback": True,
            "from_cache": False,
            "error": type(exc).__name__,
        }
