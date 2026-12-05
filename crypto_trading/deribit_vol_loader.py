"""Free public Deribit DVOL & Friday 08:00 UTC option expiry dealer-gamma guard (read-only, no API key)."""
from __future__ import annotations

import json
import math
import os
import time
import urllib.request
from datetime import datetime, timezone
from typing import Any

_DERIBIT_DVOL_URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
_DVOL_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def _to_utc_datetime(ts: Any = None) -> datetime:
    if ts is None:
        return datetime.now(timezone.utc)
    if isinstance(ts, datetime):
        return ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)
    if hasattr(ts, "to_pydatetime"):
        dt = ts.to_pydatetime()
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    if isinstance(ts, (int, float)):
        num = float(ts)
        if num > 1e12:
            num /= 1000.0
        return datetime.fromtimestamp(num, tz=timezone.utc)
    s = str(ts).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def is_friday_expiry_gamma_window(ts: Any = None, *, window_hours: float = 2.0) -> bool:
    """Return True when timestamp falls within ±window_hours of Friday 08:00 UTC Deribit expiry."""
    try:
        dt = _to_utc_datetime(ts)
    except Exception:
        return False
    if dt.weekday() != 4:  # 4 == Friday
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
    _hour_bucket = int(_to_utc_datetime(now).timestamp() // 3600)
    cache_key = f"{ccy}_{_hour_bucket}" 
    now_mono = time.monotonic()
    cached = _DVOL_CACHE.get(cache_key)
    if cached is not None and (now_mono - cached[0]) < max(1.0, float(ttl_sec)):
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

    # P97 Fix: Anchor DVOL query end_ms to passed `now` timestamp (eliminates backtest lookahead leakage)
    _anchor_dt = _to_utc_datetime(now)
    end_ms = int(_anchor_dt.timestamp() * 1000)
    start_ms = end_ms - 14 * 24 * 3600 * 1000
    url = f"{_DERIBIT_DVOL_URL}?currency={ccy}&start_timestamp={start_ms}&end_timestamp={end_ms}&resolution=3600"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "AntigravityQuantEngine/P83"})
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        rows = (raw.get("result") or {}).get("data") or []
        closes = [float(r[4]) for r in rows if isinstance(r, (list, tuple)) and len(r) >= 5 and math.isfinite(float(r[4]))]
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
