"""
CryptoDataLoader: provides real and synthetic OHLCV data under explicit causal policies.
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

_logger = logging.getLogger(__name__)

try:
    import ccxt
except ImportError:
    ccxt = None

from crypto_trading.config import DEFAULT_SYMBOL, DEFAULT_TIMEFRAME
from crypto_trading.data_quality import (
    DataQualityError,
    parse_timeframe_delta,
    validate_ohlcv,
)


class DataSource(str, Enum):
    LIVE = "LIVE"
    CACHE = "CACHE"
    DELAYED = "DELAYED"
    SYNTHETIC = "SYNTHETIC"


class DataUnavailableError(Exception):
    """Raised when data cannot be retrieved and synthetic fallback is disallowed."""


@dataclass
class OHLCVResult:
    df: pd.DataFrame
    source: DataSource
    symbol: str
    timeframe: str
    is_synthetic: bool = False


_HTTP_SESSION_LOCAL = None


def _get_shared_http_session():
    import threading
    import requests
    from requests.adapters import HTTPAdapter
    global _HTTP_SESSION_LOCAL
    if _HTTP_SESSION_LOCAL is None:
        _HTTP_SESSION_LOCAL = threading.local()
    sess = getattr(_HTTP_SESSION_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _HTTP_SESSION_LOCAL.session = sess
    return sess


class CryptoDataLoader:
    """
    加密貨幣行情載入與快取模組
    遵循嚴格因果防護 (Causal OHLCV Policy)：
    1. 實盤交易與嚴謹行情預設 allow_synthetic=False，抓取失敗直接拋出 DataUnavailableError，禁止靜默合成。
    2. timestamp 一律為 UTC-aware，並嚴格排除未收盤的當前即時 candle。
    3. 合成數據 seed 改用 hashlib.sha256 具備確定性與統計可重現性。
    """

    def __init__(self, symbol: str = DEFAULT_SYMBOL, timeframe: str = DEFAULT_TIMEFRAME):
        self.symbol = symbol
        self.timeframe = timeframe
        self.cache_dir = os.path.join(os.path.dirname(__file__), "data_cache")
        os.makedirs(self.cache_dir, exist_ok=True)

    def fetch_ohlcv_result(
        self,
        limit: int = 500,
        symbol: str | None = None,
        timeframe: str | None = None,
        allow_synthetic: bool = False,
        validate: bool = False,
        allow_cache: bool = True,
    ) -> OHLCVResult:
        """獲取 OHLCVResult 包含結構與來源元資料"""
        target_symbol = symbol or self.symbol
        target_timeframe = timeframe or self.timeframe
        limit = max(1, int(limit))
        delta = parse_timeframe_delta(target_timeframe)
        now_utc = datetime.now(timezone.utc)

        if ccxt is not None and type(getattr(ccxt, "binance", None)).__name__ == "type":
            try:
                _http_s = _get_shared_http_session()
                fapi_sym = target_symbol.split(":", 1)[0].replace("/", "").upper()
                if limit <= 1500:
                    resp = _http_s.get(
                        "https://fapi.binance.com/fapi/v1/klines",
                        params={"symbol": fapi_sym, "interval": target_timeframe, "limit": min(1500, limit + 1)},
                        timeout=6.0,
                    )
                    raw_rows = resp.json() if resp.status_code == 200 else None
                else:
                    raw_rows = []
                    remaining = int(limit) + 1
                    end_time: int | None = None
                    max_pages = max(2, (remaining // 1500) + 3)
                    pages_fetched = 0
                    while remaining > 0 and pages_fetched < max_pages:
                        pages_fetched += 1
                        chunk_lim = min(1500, remaining)
                        q_params: dict[str, Any] = {
                            "symbol": fapi_sym,
                            "interval": target_timeframe,
                            "limit": chunk_lim,
                        }
                        if end_time is not None:
                            q_params["endTime"] = end_time
                        resp = _http_s.get(
                            "https://fapi.binance.com/fapi/v1/klines",
                            params=q_params,
                            timeout=8.0,
                        )
                        if resp.status_code != 200:
                            raw_rows = None
                            break
                        batch = resp.json()
                        if not isinstance(batch, list) or not batch:
                            break
                        next_end = int(batch[0][0]) - 1
                        if end_time is not None and next_end >= end_time:
                            break
                        raw_rows = batch + raw_rows
                        end_time = next_end
                        remaining -= len(batch)
                        if len(batch) < chunk_lim:
                            break
                if isinstance(raw_rows, list) and len(raw_rows) > 0:
                    rows = [
                        [
                            int(r[0]),
                            float(r[1]),
                            float(r[2]),
                            float(r[3]),
                            float(r[4]),
                            float(r[5]),
                            float(r[9]),
                        ]
                        for r in raw_rows
                        if isinstance(r, (list, tuple)) and len(r) >= 10
                    ]
                    df = pd.DataFrame(
                        rows,
                        columns=["timestamp", "Open", "High", "Low", "Close", "Volume", "TakerBuyBaseVol"],
                    )
                    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
                    df.set_index("timestamp", inplace=True)
                    df = df[~df.index.duplicated(keep="last")].sort_index()
                    if len(df) > 0:
                        last_open = df.index[-1].to_pydatetime()
                        if last_open.tzinfo is None:
                            last_open = last_open.replace(tzinfo=timezone.utc)
                        last_close = last_open + delta.to_pytimedelta()
                        if last_close > now_utc:
                            df = df.iloc[:-1]
                    if len(df) > limit:
                        df = df.iloc[-limit:]
                    if len(df) > 0:
                        if validate:
                            ok, reason = validate_ohlcv(df, timeframe=target_timeframe, now_utc=now_utc)
                            if not ok:
                                raise DataQualityError(f"Remote OHLCV failed data quality check: {reason}")
                        return OHLCVResult(
                            df=df,
                            source=DataSource.LIVE,
                            symbol=target_symbol,
                            timeframe=target_timeframe,
                            is_synthetic=False,
                        )
            except DataQualityError:
                raise
            except Exception as _fapi_exc:
                _logger.debug("Binance fapi klines fetch skipped for %s (%s): %s", target_symbol, target_timeframe, _fapi_exc)

        ccxt_err = None
        try:
            if ccxt is None:
                raise RuntimeError("ccxt is not installed")
            exchange_class = ccxt.binance({"enableRateLimit": True, "timeout": 5000})
            ohlcv = exchange_class.fetch_ohlcv(target_symbol, timeframe=target_timeframe, limit=limit + 1)
            if ohlcv and len(ohlcv) > 0:
                df = pd.DataFrame(
                    ohlcv,
                    columns=["timestamp", "Open", "High", "Low", "Close", "Volume"],
                )
                df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
                df.set_index("timestamp", inplace=True)
                df = df[~df.index.duplicated(keep="last")].sort_index()

                if len(df) > 0:
                    last_open = df.index[-1].to_pydatetime()
                    if last_open.tzinfo is None:
                        last_open = last_open.replace(tzinfo=timezone.utc)
                    last_close = last_open + delta.to_pytimedelta()
                    if last_close > now_utc:
                        df = df.iloc[:-1]

                if len(df) > limit:
                    df = df.iloc[-limit:]

                if len(df) > 0:
                    if validate:
                        ok, reason = validate_ohlcv(df, timeframe=target_timeframe, now_utc=now_utc)
                        if not ok:
                            raise DataQualityError(f"Remote OHLCV failed data quality check: {reason}")
                    return OHLCVResult(
                        df=df,
                        source=DataSource.LIVE,
                        symbol=target_symbol,
                        timeframe=target_timeframe,
                        is_synthetic=False,
                    )
        except DataQualityError:
            raise
        except Exception as e:
            ccxt_err = e

        if allow_cache:
            try:
                clean_sym = target_symbol.replace("/", "_").replace(":", "_").upper()
                fapi_sym = target_symbol.split(":", 1)[0].replace("/", "").upper()
                search_dirs = [self.cache_dir]
                local_state_dir = os.getenv("QUANT_LOCAL_STATE_DIR", "").strip() or (r"C:\quant_envs\state" if os.name == "nt" else "")
                if local_state_dir:
                    mc_dir = os.path.join(local_state_dir, "market_cache")
                    if os.path.isdir(mc_dir) and mc_dir not in search_dirs:
                        search_dirs.append(mc_dir)

                candidates: list[str] = []
                for cdir in search_dirs:
                    for fname in (
                        f"{clean_sym}_{target_timeframe}_180d.csv",
                        f"{clean_sym}_{target_timeframe}.csv",
                        f"{fapi_sym}_{target_timeframe}_180d.csv",
                        f"{fapi_sym}_{target_timeframe}.csv",
                    ):
                        fpath = os.path.join(cdir, fname)
                        if os.path.exists(fpath):
                            candidates.append(fpath)
                    if not candidates and os.path.isdir(cdir):
                        for prefix in (f"{clean_sym}_{target_timeframe}_", f"{fapi_sym}_{target_timeframe}_"):
                            for fname in sorted(os.listdir(cdir)):
                                if fname.startswith(prefix) and fname.endswith(".csv"):
                                    candidates.append(os.path.join(cdir, fname))
                                    break
                            if candidates:
                                break
                    if candidates:
                        break
                if candidates:
                    from crypto_trading.market_data_store import load_ohlcv_cached as _mds_load_cached
                    cdf = _mds_load_cached(candidates[0], ttl_sec=15.0).copy()
                    ts_col = "timestamp" if "timestamp" in cdf.columns else ("datetime" if "datetime" in cdf.columns else None)
                    if ts_col:
                        cdf[ts_col] = pd.to_datetime(cdf[ts_col], utc=True, errors="coerce")
                        cdf = cdf.dropna(subset=[ts_col])
                        cdf.set_index(ts_col, inplace=True)
                    elif "OpenTime" in cdf.columns and not isinstance(cdf.index, pd.DatetimeIndex):
                        ot_num = pd.to_numeric(cdf["OpenTime"], errors="coerce")
                        ot_unit = "s" if (ot_num.notna().any() and float(ot_num.dropna().abs().median()) < 1e11) else "ms"
                        cdf["__cache_ts__"] = pd.to_datetime(ot_num, unit=ot_unit, utc=True, errors="coerce")
                        cdf = cdf.dropna(subset=["__cache_ts__"]).set_index("__cache_ts__")
                        cdf.index.name = "timestamp"
                    if isinstance(cdf.index, pd.DatetimeIndex) and len(cdf) > 0:
                        cdf = cdf[~cdf.index.duplicated(keep="last")].sort_index()
                        last_open = cdf.index[-1].to_pydatetime()
                        if last_open.tzinfo is None:
                            last_open = last_open.replace(tzinfo=timezone.utc)
                        if (last_open + delta.to_pytimedelta()) > now_utc:
                            cdf = cdf.iloc[:-1]
                    cdf.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}, inplace=True)
                    req_cols = ["Open", "High", "Low", "Close", "Volume"]
                    opt_cols = [c for c in ("TakerBuyBaseVol", "taker_buy_base_volume", "OpenTime") if c in cdf.columns]
                    if all(c in cdf.columns for c in req_cols) and len(cdf) >= 20:
                        cdf = cdf[req_cols + opt_cols].tail(limit)
                        if validate:
                            ok, reason = validate_ohlcv(cdf, timeframe=target_timeframe, now_utc=now_utc)
                            if not ok:
                                raise DataQualityError(f"Cached OHLCV failed data quality check: {reason}")
                        return OHLCVResult(
                            df=cdf,
                            source=DataSource.CACHE,
                            symbol=target_symbol,
                            timeframe=target_timeframe,
                            is_synthetic=False,
                        )
            except DataQualityError:
                raise
            except Exception as _cache_exc:
                _logger.warning("Local OHLCV cache read failed for %s (%s): %s", target_symbol, target_timeframe, _cache_exc)

        if not allow_synthetic:
            err_msg = f"Failed to fetch live OHLCV for {target_symbol} ({target_timeframe}) and allow_synthetic=False."
            if ccxt_err is not None:
                err_msg += f" CCXT Error: {ccxt_err}"
            raise DataUnavailableError(err_msg)

        synth_df = self._generate_synthetic_ohlcv(
            limit=limit,
            symbol=target_symbol,
            timeframe=target_timeframe,
            now_utc=now_utc,
        )
        if validate:
            ok, reason = validate_ohlcv(synth_df, timeframe=target_timeframe, now_utc=now_utc)
            if not ok:
                raise DataQualityError(f"Synthetic OHLCV failed data quality check: {reason}")

        return OHLCVResult(
            df=synth_df,
            source=DataSource.SYNTHETIC,
            symbol=target_symbol,
            timeframe=target_timeframe,
            is_synthetic=True,
        )

    def fetch_ohlcv(
        self,
        limit: int = 500,
        symbol: str | None = None,
        timeframe: str | None = None,
        allow_synthetic: bool = True,
        allow_cache: bool = True,
    ) -> pd.DataFrame:
        """
        向後相容接口：預設 allow_synthetic=True (若回測/離線研究未特別要求)
        若需嚴格真實資料請使用 fetch_ohlcv_result 或傳入 allow_synthetic=False
        """
        res = self.fetch_ohlcv_result(
            limit=limit,
            symbol=symbol,
            timeframe=timeframe,
            allow_synthetic=allow_synthetic,
            allow_cache=allow_cache,
        )
        return res.df

    def _generate_synthetic_ohlcv(
        self,
        limit: int = 500,
        symbol: str | None = None,
        timeframe: str | None = None,
        now_utc: datetime | None = None,
    ) -> pd.DataFrame:
        """使用 hashlib.sha256 確定性 seed 生成幾何布朗運動 (GBM) 與厚尾特徵的量化測試數據"""
        target_symbol = symbol or self.symbol
        target_tf = timeframe or self.timeframe
        limit = max(1, int(limit))

        seed_str = f"{target_symbol}_{target_tf}"
        seed_hash = hashlib.sha256(seed_str.encode("utf-8")).hexdigest()
        seed_int = int(seed_hash[:8], 16)
        rng = np.random.RandomState(seed_int)

        if now_utc is None:
            now_utc = datetime.now(timezone.utc)
        elif now_utc.tzinfo is None:
            now_utc = now_utc.replace(tzinfo=timezone.utc)

        delta = parse_timeframe_delta(target_tf)
        if "s" in target_tf:
            dt = delta.total_seconds() / (365 * 24 * 3600)
        elif "m" in target_tf:
            dt = (delta.total_seconds() / 60) / (365 * 24 * 60)
        elif "d" in target_tf:
            dt = (delta.total_seconds() / 86400) / 365
        else:
            dt = (delta.total_seconds() / 3600) / (365 * 24)

        last_candle_open = now_utc - delta
        timestamps = [last_candle_open - delta * (limit - 1 - i) for i in range(limit)]

        if "BTC" in target_symbol:
            base_price = 68000.0
            sigma = 0.55
        elif "ETH" in target_symbol:
            base_price = 3500.0
            sigma = 0.65
        elif "SOL" in target_symbol:
            base_price = 180.0
            sigma = 0.85
        else:
            base_price = 100.0
            sigma = 0.70

        mu = 0.05
        prices = [base_price]
        for _ in range(limit - 1):
            shock = rng.normal(0, 1)
            if rng.rand() < 0.05:
                shock *= 2.5
            p = prices[-1] * np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * shock)
            prices.append(max(p, 0.01))

        df_list = []
        for i, p in enumerate(prices):
            bar_volatility = p * 0.008 * rng.uniform(0.5, 2.0)
            high = p + abs(rng.normal(0, bar_volatility))
            low = max(p - abs(rng.normal(0, bar_volatility)), 0.001)
            open_p = p + rng.normal(0, bar_volatility * 0.5)
            close_p = p + rng.normal(0, bar_volatility * 0.5)
            high = max(high, open_p, close_p)
            low = min(low, open_p, close_p)
            vol = rng.uniform(50, 500) * (p / 1000)

            df_list.append(
                {
                    "timestamp": timestamps[i],
                    "Open": round(open_p, 2),
                    "High": round(high, 2),
                    "Low": round(low, 2),
                    "Close": round(close_p, 2),
                    "Volume": round(vol, 2),
                }
            )

        df = pd.DataFrame(df_list)
        df.set_index("timestamp", inplace=True)
        return df


if __name__ == "__main__":
    loader = CryptoDataLoader()
    res = loader.fetch_ohlcv_result(limit=10, allow_synthetic=True, validate=True)
    print(f"=== 加密貨幣 K 線獲取測試 (Source: {res.source}) ===")
    print(res.df.tail())
