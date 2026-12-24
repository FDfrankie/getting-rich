from __future__ import annotations

import argparse
import itertools
import json
import math
import pathlib
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crypto_trading.continuous_rebalance_engine import (
    ContinuousRebalanceConfig,
    backtest_continuous_target_weight,
)
from crypto_trading.prejudge_gate import simulate_walkforward_oos
from crypto_trading.strategies.vol_squeeze_funding_strategy import VolSqueezeFundingStrategy
from crypto_trading.strategies.vol_target_tsmom_strategy import VolTargetTSMOMStrategy

SYMBOLS: list[str] = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "AVAXUSDT",
    "LINKUSDT",
    "DOGEUSDT",
    "SUIUSDT",
    "NEARUSDT",
    "LTCUSDT",
    "UNIUSDT",
]
ALTS_NO_BTC: list[str] = [s for s in SYMBOLS if s != "BTCUSDT"]
TOP4_SYMBOLS: list[str] = ["ETHUSDT", "BNBUSDT", "LINKUSDT", "SUIUSDT"]

BINANCE_FAPI = "https://fapi.binance.com"
CACHE_DIR = ROOT / "data_persistence" / "market_cache"
REPORT_PATH = ROOT / "data_persistence" / "CRYPTO_ORTHOGONAL_LEG3_RESEARCH.json"

BARS_PER_YEAR: dict[str, float] = {
    "1h": 8760.0,
    "4h": 2190.0,
    "1d": 365.0,
}
TF_MS: dict[str, int] = {
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}
TF_TARGET_BARS: dict[str, int] = {
    "1h": 18000,
    "4h": 7500,
    "1d": 1500,
}
TF_WINDOWS: dict[str, list[int]] = {
    "1h": [2000, 3500, 4400],
    "4h": [2000, 3500, 4400],
    "1d": [500, 800, 1100],
}
FEE_TIERS: dict[str, dict[str, float]] = {
    "M2": {"fee_bps": 2.0, "slip_bps": 0.5},
    "M4": {"fee_bps": 4.0, "slip_bps": 1.0},
    "T10_5": {"fee_bps": 10.0, "slip_bps": 5.0},
}


def _http_get_json(url: str, params: dict[str, Any] | None = None, *, retries: int = 4) -> Any:
    qs = f"?{urllib.parse.urlencode(params)}" if params else ""
    full_url = f"{url}{qs}"
    req = urllib.request.Request(full_url, headers={"User-Agent": "AntigravityQuantResearch/1.0"})
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 418, 500, 502, 503, 504):
                time.sleep(1.5 * (2 ** attempt))
                continue
            raise
        except Exception as exc:
            last_err = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed GET {full_url}: {last_err}")


def fetch_klines_backfill(
    symbol: str,
    timeframe: str,
    target_bars: int,
    *,
    server_now_ms: int,
    pace_sec: float = 0.10,
) -> pd.DataFrame:
    tf_ms = TF_MS[timeframe]
    end_ms = server_now_ms - 1
    chunks: list[list[Any]] = []
    collected = 0
    while collected < target_bars:
        batch_lim = min(1500, target_bars - collected + 2)
        rows = _http_get_json(
            f"{BINANCE_FAPI}/fapi/v1/klines",
            {"symbol": symbol, "interval": timeframe, "limit": batch_lim, "endTime": end_ms},
        )
        if not rows or not isinstance(rows, list):
            break
        chunks.append(rows)
        first_open = int(rows[0][0])
        if first_open >= end_ms:
            break
        end_ms = first_open - 1
        collected += len(rows)
        if len(rows) < batch_lim:
            break
        time.sleep(pace_sec)
    if not chunks:
        return pd.DataFrame()
    flat = [r for ch in reversed(chunks) for r in ch]
    cols = [
        "OpenTime",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "CloseTime",
        "QuoteVol",
        "Trades",
        "TakerBuyBaseVol",
        "TakerBuyQuoteVol",
        "Ignore",
    ]
    df = pd.DataFrame(flat, columns=cols)
    df["OpenTime"] = pd.to_numeric(df["OpenTime"], errors="coerce").astype("int64")
    df["CloseTime"] = pd.to_numeric(df["CloseTime"], errors="coerce").astype("int64")
    df = df.drop_duplicates(subset=["OpenTime"]).sort_values("OpenTime").reset_index(drop=True)
    df = df[df["CloseTime"] < server_now_ms].copy()
    if len(df) > target_bars:
        df = df.iloc[-target_bars:].copy()
    for c in ("Open", "High", "Low", "Close", "Volume", "QuoteVol", "TakerBuyBaseVol", "TakerBuyQuoteVol"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Trades"] = pd.to_numeric(df["Trades"], errors="coerce").fillna(0).astype("int64")
    df["Timestamp"] = pd.to_datetime(df["OpenTime"], unit="ms", utc=True).dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
    return df.reset_index(drop=True)


def fetch_funding_backfill(
    symbol: str,
    start_ms: int,
    server_now_ms: int,
    *,
    pace_sec: float = 0.12,
) -> pd.DataFrame:
    cursor = int(start_ms)
    all_rows: list[dict[str, Any]] = []
    while cursor < server_now_ms:
        rows = _http_get_json(
            f"{BINANCE_FAPI}/fapi/v1/fundingRate",
            {"symbol": symbol, "startTime": cursor, "endTime": server_now_ms, "limit": 1000},
        )
        if not rows or not isinstance(rows, list):
            break
        all_rows.extend(rows)
        last_ft = int(rows[-1]["fundingTime"])
        if last_ft <= cursor or len(rows) < 1000:
            break
        cursor = last_ft + 1
        time.sleep(pace_sec)
    if not all_rows:
        return pd.DataFrame(columns=["symbol", "fundingTime", "fundingRate", "markPrice", "rateType", "Timestamp"])
    df = pd.DataFrame(all_rows)
    df["fundingTime"] = pd.to_numeric(df["fundingTime"], errors="coerce").astype("int64")
    df["fundingRate"] = pd.to_numeric(df["fundingRate"], errors="coerce").fillna(0.0)
    if "markPrice" not in df.columns:
        df["markPrice"] = np.nan
    else:
        df["markPrice"] = pd.to_numeric(df["markPrice"], errors="coerce")
    if "rateType" not in df.columns:
        df["rateType"] = "Regular"
    df = df.drop_duplicates(subset=["fundingTime"]).sort_values("fundingTime").reset_index(drop=True)
    df["symbol"] = symbol
    df["Timestamp"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True).dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
    return df[["symbol", "fundingTime", "fundingRate", "markPrice", "rateType", "Timestamp"]]


def backfill_all_caches(cache_dir: pathlib.Path = CACHE_DIR, *, force: bool = False) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    srv = _http_get_json(f"{BINANCE_FAPI}/fapi/v1/time")
    server_now_ms = int(srv["serverTime"])
    start_fund_ms = int(datetime(2022, 11, 1, tzinfo=timezone.utc).timestamp() * 1000)
    audit: dict[str, Any] = {"server_time_ms": server_now_ms, "symbols": {}}
    for sym in SYMBOLS:
        sym_info: dict[str, Any] = {}
        for tf, target_n in TF_TARGET_BARS.items():
            out_p = cache_dir / f"{sym}_{tf}_{target_n}.csv"
            need_fetch = force or (not out_p.exists())
            if not need_fetch:
                try:
                    existing = pd.read_csv(out_p, usecols=["OpenTime"])
                    min_accept = int(target_n * 0.70) if sym == "SUIUSDT" and tf == "1d" else int(target_n * 0.85)
                    if len(existing) < min_accept:
                        need_fetch = True
                except Exception:
                    need_fetch = True
            if need_fetch:
                df = fetch_klines_backfill(sym, tf, target_n, server_now_ms=server_now_ms)
                if not df.empty:
                    df.to_csv(out_p, index=False, lineterminator="\n")
            cur = pd.read_csv(out_p, usecols=["OpenTime"])
            sym_info[tf] = {
                "file": out_p.name,
                "bars": int(len(cur)),
                "start": pd.to_datetime(cur["OpenTime"].min(), unit="ms", utc=True).strftime("%Y-%m-%d"),
                "end": pd.to_datetime(cur["OpenTime"].max(), unit="ms", utc=True).strftime("%Y-%m-%d"),
            }
        fund_p = cache_dir / f"{sym}_funding_full.csv"
        need_f = force or (not fund_p.exists())
        if not need_f:
            try:
                exf = pd.read_csv(fund_p, usecols=["fundingTime"])
                if len(exf) < 2500:
                    need_f = True
            except Exception:
                need_f = True
        if need_f:
            fdf = fetch_funding_backfill(sym, start_fund_ms, server_now_ms)
            if not fdf.empty:
                fdf.to_csv(fund_p, index=False, lineterminator="\n")
        cur_f = pd.read_csv(fund_p, usecols=["fundingTime", "fundingRate"])
        sym_info["funding"] = {
            "file": fund_p.name,
            "rows": int(len(cur_f)),
            "start": pd.to_datetime(cur_f["fundingTime"].min(), unit="ms", utc=True).strftime("%Y-%m-%d"),
            "end": pd.to_datetime(cur_f["fundingTime"].max(), unit="ms", utc=True).strftime("%Y-%m-%d"),
            "mean_rate_bps": round(float(cur_f["fundingRate"].mean()) * 10000.0, 4),
        }
        audit["symbols"][sym] = sym_info
        print(
            f"[CACHE] {sym:9s} | 1d={sym_info['1d']['bars']} | 4h={sym_info['4h']['bars']} | "
            f"1h={sym_info['1h']['bars']} | fund={sym_info['funding']['rows']} "
            f"({sym_info['funding']['start']}..{sym_info['funding']['end']})",
            flush=True,
        )
    return audit


def load_panel(timeframe: str, cache_dir: pathlib.Path = CACHE_DIR) -> dict[str, Any]:
    target_n = TF_TARGET_BARS[timeframe]
    ohlcv: dict[str, pd.DataFrame] = {}
    fund_raw: dict[str, pd.DataFrame] = {}
    for sym in SYMBOLS:
        p = cache_dir / f"{sym}_{timeframe}_{target_n}.csv"
        if not p.exists():
            cands = sorted(cache_dir.glob(f"{sym}_{timeframe}_*.csv"), key=lambda x: x.stat().st_size, reverse=True)
            if not cands:
                raise FileNotFoundError(f"Missing cache for {sym} {timeframe}")
            p = cands[0]
        df = pd.read_csv(p)
        df["OpenTime"] = pd.to_numeric(df["OpenTime"], errors="coerce").astype("int64")
        df = df.drop_duplicates(subset=["OpenTime"]).sort_values("OpenTime").reset_index(drop=True)
        idx = pd.DatetimeIndex(pd.to_datetime(df["OpenTime"], unit="ms", utc=True))
        df.index = idx
        for c in ("Open", "High", "Low", "Close", "Volume", "QuoteVol", "TakerBuyBaseVol", "TakerBuyQuoteVol"):
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        ohlcv[sym] = df
        fp = cache_dir / f"{sym}_funding_full.csv"
        if not fp.exists():
            fp = cache_dir / f"{sym}_funding_hist.csv"
        fdf = pd.read_csv(fp)
        fdf["fundingTime"] = pd.to_numeric(fdf["fundingTime"], errors="coerce").astype("int64")
        fdf["fundingRate"] = pd.to_numeric(fdf["fundingRate"], errors="coerce").fillna(0.0)
        fdf = fdf.drop_duplicates(subset=["fundingTime"]).sort_values("fundingTime").reset_index(drop=True)
        fund_raw[sym] = fdf

    common_idx = ohlcv[SYMBOLS[0]].index
    for sym in SYMBOLS[1:]:
        common_idx = common_idx.intersection(ohlcv[sym].index)
    common_idx = common_idx.sort_values()

    open_df = pd.DataFrame({s: ohlcv[s].loc[common_idx, "Open"].to_numpy(dtype=float) for s in SYMBOLS}, index=common_idx)
    high_df = pd.DataFrame({s: ohlcv[s].loc[common_idx, "High"].to_numpy(dtype=float) for s in SYMBOLS}, index=common_idx)
    low_df = pd.DataFrame({s: ohlcv[s].loc[common_idx, "Low"].to_numpy(dtype=float) for s in SYMBOLS}, index=common_idx)
    close_df = pd.DataFrame({s: ohlcv[s].loc[common_idx, "Close"].to_numpy(dtype=float) for s in SYMBOLS}, index=common_idx)
    vol_df = pd.DataFrame({s: ohlcv[s].loc[common_idx, "Volume"].to_numpy(dtype=float) for s in SYMBOLS}, index=common_idx)
    qvol_df = pd.DataFrame({s: ohlcv[s].loc[common_idx, "QuoteVol"].to_numpy(dtype=float) for s in SYMBOLS}, index=common_idx)
    tbv_df = pd.DataFrame({s: ohlcv[s].loc[common_idx, "TakerBuyBaseVol"].to_numpy(dtype=float) for s in SYMBOLS}, index=common_idx)

    open_ms = common_idx.as_unit("ms").asi8.astype("int64")
    close_ms = open_ms + TF_MS[timeframe]

    fund_bar_sum = pd.DataFrame(0.0, index=common_idx, columns=SYMBOLS)
    fund_last = pd.DataFrame(np.nan, index=common_idx, columns=SYMBOLS)

    for sym in SYMBOLS:
        fdf = fund_raw[sym]
        ft = fdf["fundingTime"].to_numpy(dtype="int64")
        fr = fdf["fundingRate"].to_numpy(dtype=float)
        if len(ft) == 0:
            continue
        pos = np.searchsorted(close_ms, ft, side="right")
        valid = (ft >= open_ms[0]) & (pos < len(common_idx))
        bar_sums = np.zeros(len(common_idx), dtype=float)
        np.add.at(bar_sums, pos[valid], fr[valid])
        fund_bar_sum[sym] = bar_sums
        last_idx = np.searchsorted(ft, close_ms, side="right") - 1
        vals = np.where(last_idx >= 0, fr[np.clip(last_idx, 0, len(fr) - 1)], np.nan)
        fund_last[sym] = vals

    fund_last = fund_last.ffill().fillna(0.0)
    ret_df = close_df.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return {
        "timeframe": timeframe,
        "index": common_idx,
        "open": open_df,
        "high": high_df,
        "low": low_df,
        "close": close_df,
        "volume": vol_df,
        "quote_vol": qvol_df,
        "taker_buy_vol": tbv_df,
        "ret": ret_df,
        "funding_bar_sum": fund_bar_sum,
        "funding_last": fund_last,
        "raw_ohlcv": ohlcv,
        "raw_funding": fund_raw,
    }


def apply_deadband_and_rebal(
    raw_weights: np.ndarray,
    *,
    rebal_every: int = 1,
    deadband: float = 0.0,
) -> np.ndarray:
    n, m = raw_weights.shape
    out = np.zeros((n, m), dtype=float)
    cur = np.zeros(m, dtype=float)
    step = max(1, int(rebal_every))
    db = max(0.0, float(deadband))
    for i in range(n):
        if i % step == 0:
            tgt = raw_weights[i]
            if db <= 0.0:
                cur = tgt.copy()
            else:
                delta = tgt - cur
                cross_or_flat = (np.abs(tgt) < 1e-9) & (np.abs(cur) >= 1e-9) | ((cur * tgt) < 0.0)
                mask = cross_or_flat | (np.abs(delta) >= db)
                cur = np.where(mask, tgt, cur)
        out[i] = cur
    return out


def simulate_portfolio_weights(
    panel: dict[str, Any],
    weights_df: pd.DataFrame,
    *,
    fee_bps: float = 4.0,
    slip_bps: float = 1.0,
    warmup_bars: int = 0,
    crash_shock_pct: float = 0.0,
    emergency_taker_bps: float = 15.0,
) -> dict[str, Any]:
    cols = list(weights_df.columns)
    ret_mat = panel["ret"][cols].to_numpy(dtype=float)
    fund_mat = panel["funding_bar_sum"][cols].to_numpy(dtype=float)
    w_mat = np.nan_to_num(weights_df.to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    idx = panel["index"]
    n, m = w_mat.shape

    cost_rate = (float(fee_bps) + float(slip_bps)) / 10000.0
    exec_w = np.zeros((n, m), dtype=float)
    if n > 1:
        exec_w[1:] = w_mat[:-1]

    start = max(1, int(warmup_bars))
    if start >= n - 5:
        start = 1

    bar_ret_net = np.zeros(n, dtype=float)
    bar_ret_gross = np.zeros(n, dtype=float)
    bar_ret_fund = np.zeros(n, dtype=float)
    bar_fee = np.zeros(n, dtype=float)
    trade_events = 0
    total_turnover = 0.0

    prev_w = np.zeros(m, dtype=float)
    shock_idx = -1
    if crash_shock_pct > 0.0 and (n - start) > 10:
        btc_r = panel["ret"]["BTCUSDT"].to_numpy(dtype=float)[start:]
        shock_idx = start + int(np.argmin(btc_r))

    for i in range(start, n):
        cur_w = exec_w[i]
        dw = np.abs(cur_w - prev_w)
        to_i = float(np.sum(dw))
        trades_i = int(np.sum(dw > 1e-4))
        trade_events += trades_i
        total_turnover += to_i

        r_vec = ret_mat[i].copy()
        extra_cost = 0.0
        if i == shock_idx and crash_shock_pct > 0.0:
            r_vec = np.clip(r_vec - crash_shock_pct, -0.95, 5.0)
            extra_cost = float(np.sum(np.abs(cur_w))) * (emergency_taker_bps / 10000.0)

        g_i = float(np.dot(cur_w, r_vec))
        f_i = float(-np.dot(cur_w, fund_mat[i]))
        c_i = to_i * cost_rate + extra_cost

        bar_ret_gross[i] = g_i
        bar_ret_fund[i] = f_i
        bar_fee[i] = c_i
        bar_ret_net[i] = g_i + f_i - c_i
        prev_w = cur_w

    oos_idx = idx[start:]
    daily_net = pd.Series(bar_ret_net[start:], index=oos_idx).resample("1D").sum()
    daily_gross = pd.Series(bar_ret_gross[start:], index=oos_idx).resample("1D").sum()
    daily_fund = pd.Series(bar_ret_fund[start:], index=oos_idx).resample("1D").sum()
    daily_fee = pd.Series(bar_fee[start:], index=oos_idx).resample("1D").sum()

    metrics = summarize_daily(daily_net)
    gross_eq = float((1.0 + daily_gross.clip(-0.95, 2.0)).cumprod().iloc[-1]) - 1.0 if len(daily_gross) else 0.0
    fund_sum_pct = float(daily_fund.sum()) * 100.0
    fee_sum_pct = float(daily_fee.sum()) * 100.0
    avg_gross_exp = float(np.mean(np.sum(np.abs(exec_w[start:]), axis=1))) if n > start else 0.0
    avg_net_exp = float(np.mean(np.sum(exec_w[start:], axis=1))) if n > start else 0.0

    folds = np.array_split(daily_net.to_numpy(dtype=float), 4)
    folds_pos = int(sum(1 for f in folds if len(f) >= 5 and float(np.sum(f)) > 0.0))

    metrics.update({
        "gross_return_pct": round(gross_eq * 100.0, 3),
        "funding_pnl_sum_pct": round(fund_sum_pct, 3),
        "fee_drag_sum_pct": round(fee_sum_pct, 3),
        "oos_trades": int(trade_events),
        "turnover": round(total_turnover, 3),
        "avg_gross_exposure": round(avg_gross_exp, 4),
        "avg_net_exposure": round(avg_net_exp, 4),
        "folds_positive": folds_pos,
        "folds_total": 4,
    })
    return {
        "metrics": metrics,
        "daily_net": daily_net,
        "daily_gross": daily_gross,
        "daily_fund": daily_fund,
        "bar_ret_net": pd.Series(bar_ret_net[start:], index=oos_idx),
    }


def summarize_daily(daily: pd.Series) -> dict[str, Any]:
    s = pd.to_numeric(daily, errors="coerce").dropna()
    if len(s) < 10:
        return {
            "net_return_pct": 0.0,
            "ann_return_pct": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_dd_pct": 0.0,
            "ann_vol_pct": 0.0,
            "worst_90d_pct": 0.0,
            "days": int(len(s)),
        }
    eq = (1.0 + s.clip(-0.95, 2.0)).cumprod()
    peak = eq.cummax()
    dd = float(((eq / peak) - 1.0).min())
    net_pct = (float(eq.iloc[-1]) - 1.0) * 100.0
    mu = float(s.mean())
    sd = float(s.std(ddof=1))
    sr = (mu / sd) * math.sqrt(365.0) if (math.isfinite(sd) and sd > 1e-12) else 0.0
    neg = s[s < 0.0]
    dn_sd = float(np.sqrt(np.mean(neg.to_numpy(dtype=float) ** 2))) if len(neg) >= 3 else sd
    sortino = (mu / dn_sd) * math.sqrt(365.0) if (math.isfinite(dn_sd) and dn_sd > 1e-12) else 0.0
    ann_ret = ((max(float(eq.iloc[-1]), 1e-6)) ** (365.0 / max(1.0, float(len(s)))) - 1.0) * 100.0
    worst90 = 0.0
    if len(s) >= 90:
        lr = np.log1p(np.clip(s.to_numpy(dtype=float), -0.99, 10.0))
        cs = np.concatenate([[0.0], np.cumsum(lr)])
        worst90 = float(np.min(np.expm1(cs[90:] - cs[:-90]))) * 100.0
    return {
        "net_return_pct": round(net_pct, 3),
        "ann_return_pct": round(ann_ret, 2),
        "sharpe": round(sr, 3),
        "sortino": round(sortino, 3),
        "max_dd_pct": round(abs(dd) * 100.0, 3),
        "ann_vol_pct": round(sd * math.sqrt(365.0) * 100.0, 2) if math.isfinite(sd) else 0.0,
        "worst_90d_pct": round(worst90, 3),
        "days": int(len(s)),
    }


def compute_cscv_pbo(daily_matrix: np.ndarray, *, n_blocks: int = 8) -> float:
    mat = np.asarray(daily_matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[0] < n_blocks * 5 or mat.shape[1] < 2:
        return 1.0
    s = int(n_blocks)
    if s % 2 != 0 or s < 4:
        s = 8
    t_len = (mat.shape[0] // s) * s
    mat = mat[-t_len:, :]
    blocks = np.array_split(mat, s, axis=0)
    half = s // 2
    combos = list(itertools.combinations(range(s), half))
    if not combos:
        return 1.0

    def _sr(arr: np.ndarray) -> np.ndarray:
        mu = np.nanmean(arr, axis=0)
        sd = np.nanstd(arr, axis=0, ddof=1)
        out = np.zeros_like(mu, dtype=float)
        valid = np.isfinite(mu) & np.isfinite(sd) & (sd > 1e-12)
        out[valid] = (mu[valid] / sd[valid]) * math.sqrt(365.0)
        return out

    overfit = 0
    for is_idx in combos:
        oos_idx = tuple(i for i in range(s) if i not in is_idx)
        is_sr = _sr(np.vstack([blocks[i] for i in is_idx]))
        oos_sr = _sr(np.vstack([blocks[i] for i in oos_idx]))
        best_j = int(np.argmax(is_sr))
        rank_oos = float(np.sum(oos_sr <= oos_sr[best_j])) / float(len(oos_sr))
        if rank_oos <= 0.5:
            overfit += 1
    return round(float(overfit) / float(len(combos)), 4)


def _norm_cs_long_short(
    score_mat: np.ndarray,
    inv_vol_mat: np.ndarray,
    k: int,
    *,
    direction: int = 1,
) -> np.ndarray:
    n, m = score_mat.shape
    w = np.zeros((n, m), dtype=float)
    kk = max(1, min(m // 2, int(k)))
    for i in range(n):
        row = score_mat[i]
        iv = inv_vol_mat[i]
        valid = np.isfinite(row) & np.isfinite(iv) & (iv > 0.0)
        if int(np.sum(valid)) < max(4, 2 * kk):
            continue
        v_idx = np.where(valid)[0]
        vals = row[v_idx] * float(direction)
        order = np.argsort(vals)
        short_idx = v_idx[order[:kk]]
        long_idx = v_idx[order[-kk:]]
        lw = iv[long_idx]
        sw = iv[short_idx]
        if float(np.sum(lw)) > 1e-12 and float(np.sum(sw)) > 1e-12:
            w[i, long_idx] = 0.5 * (lw / float(np.sum(lw)))
            w[i, short_idx] = -0.5 * (sw / float(np.sum(sw)))
    return w


def _causal_inv_vol(ret_df: pd.DataFrame, vol_win: int) -> np.ndarray:
    min_p = max(5, vol_win // 2)
    rv = ret_df.rolling(vol_win, min_periods=min_p).std().replace(0.0, np.nan)
    iv = (1.0 / rv).replace([np.inf, -np.inf], np.nan)
    med = iv.median(axis=1)
    iv_clipped = iv.clip(lower=med * 0.25, upper=med * 4.0, axis=0)
    return iv_clipped.to_numpy(dtype=float)


def _yang_zhang_vol(
    open_df: pd.DataFrame,
    high_df: pd.DataFrame,
    low_df: pd.DataFrame,
    close_df: pd.DataFrame,
    window: int,
    ann_bars: float,
) -> pd.DataFrame:
    min_p = max(6, window // 2)
    o = open_df.replace(0.0, np.nan)
    h = high_df.replace(0.0, np.nan)
    l = low_df.replace(0.0, np.nan)
    c = close_df.replace(0.0, np.nan)
    oc = np.log(o / c.shift(1))
    co = np.log(c / o)
    ho = np.log(h / o)
    lo = np.log(l / o)
    rs = ho * (ho - co) + lo * (lo - co)
    k = 0.34 / (1.34 + (window + 1.0) / max(1.0, float(window - 1)))
    var_yz = (
        oc.rolling(window, min_periods=min_p).var()
        + k * co.rolling(window, min_periods=min_p).var()
        + (1.0 - k) * rs.rolling(window, min_periods=min_p).mean()
    )
    return np.sqrt(var_yz.clip(lower=1e-12) * ann_bars)


def build_family_a_weights(panel: dict[str, Any], params: dict[str, Any]) -> tuple[pd.DataFrame, int]:
    tf = panel["timeframe"]
    scale_tf = {"1h": 6, "4h": 2, "1d": 1}[tf]
    mode = str(params["mode"])
    fr_win = max(10, int(params["fr_win"]) * scale_tf)
    z_thr = float(params["z_thr"])
    rebal = max(1, int(params["rebal"]) * (2 if tf == "1h" else 1))
    deadband = float(params["deadband"])
    vol_win = max(15, 30 * scale_tf)

    fl = panel["funding_last"]
    fr_mean = fl.rolling(fr_win, min_periods=max(8, fr_win // 3)).mean()
    fr_std = fl.rolling(fr_win, min_periods=max(8, fr_win // 3)).std().replace(0.0, np.nan)
    z = ((fl - fr_mean) / fr_std).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    fast_w = max(3, fr_win // 6)
    fr_mom = fl.rolling(fast_w, min_periods=1).mean() - fr_mean.fillna(0.0)
    iv_mat = _causal_inv_vol(panel["ret"], vol_win)

    if mode == "cs_carry":
        k = int(params.get("k", 3))
        score = fl.rolling(fast_w, min_periods=1).mean().to_numpy(dtype=float)
        raw_w = _norm_cs_long_short(score, iv_mat, k, direction=-1)
    elif mode == "cs_carry_z":
        k = int(params.get("k", 3))
        score = z.to_numpy(dtype=float)
        raw_w = _norm_cs_long_short(score, iv_mat, k, direction=-1)
    elif mode == "ts_extreme_z":
        z_arr = z.to_numpy(dtype=float)
        m_arr = fr_mom.to_numpy(dtype=float)
        n, m = z_arr.shape
        raw_w = np.zeros((n, m), dtype=float)
        cur = np.zeros(m, dtype=float)
        z_exit = z_thr * 0.35
        for i in range(n):
            for j in range(m):
                zv = z_arr[i, j]
                mv = m_arr[i, j]
                if cur[j] == 0.0:
                    if zv >= z_thr and mv >= 0.0:
                        cur[j] = -1.0
                    elif zv <= -z_thr and mv <= 0.0:
                        cur[j] = 1.0
                elif cur[j] < 0.0 and zv <= z_exit:
                    cur[j] = 0.0
                elif cur[j] > 0.0 and zv >= -z_exit:
                    cur[j] = 0.0
            row_iv = np.where(np.isfinite(iv_mat[i]) & (np.abs(cur) > 0.0), iv_mat[i], 0.0)
            s_iv = float(np.sum(row_iv))
            if s_iv > 1e-12:
                raw_w[i] = cur * (row_iv / s_iv) * min(1.0, float(np.sum(np.abs(cur))) / 4.0)
    else:
        fl_arr = fl.to_numpy(dtype=float)
        pct_hi = float(params.get("pct_hi", 0.90))
        pct_df = fl.rolling(fr_win, min_periods=max(10, fr_win // 2)).rank(pct=True).fillna(0.5)
        p_arr = pct_df.to_numpy(dtype=float)
        n, m = p_arr.shape
        raw_w = np.zeros((n, m), dtype=float)
        for i in range(n):
            sig = np.where(p_arr[i] >= pct_hi, -1.0, np.where(p_arr[i] <= (1.0 - pct_hi), 1.0, 0.0))
            row_iv = np.where(np.isfinite(iv_mat[i]) & (np.abs(sig) > 0.0), iv_mat[i], 0.0)
            s_iv = float(np.sum(row_iv))
            if s_iv > 1e-12 and np.isfinite(fl_arr[i]).all():
                raw_w[i] = sig * (row_iv / s_iv) * min(1.0, float(np.sum(np.abs(sig))) / 4.0)

    w_exec = apply_deadband_and_rebal(raw_w, rebal_every=rebal, deadband=deadband)
    return pd.DataFrame(w_exec, index=panel["index"], columns=SYMBOLS), fr_win + 5


def build_family_b_weights(panel: dict[str, Any], params: dict[str, Any]) -> tuple[pd.DataFrame, int]:
    tf = panel["timeframe"]
    scale_tf = {"1h": 6, "4h": 2, "1d": 1}[tf]
    lb = max(3, int(params["lookback"]) * scale_tf)
    vol_win = max(10, int(params["vol_win"]) * scale_tf)
    k = int(params["k"])
    direction = int(params["direction"])
    rebal = max(1, int(params["rebal"]) * (2 if tf == "1h" else 1))
    deadband = float(params["deadband"])
    use_sharpe = bool(params.get("use_sharpe", False))

    close = panel["close"]
    ret = panel["ret"]
    if use_sharpe:
        r_mu = ret.rolling(lb, min_periods=max(3, lb // 2)).mean()
        r_sd = ret.rolling(lb, min_periods=max(3, lb // 2)).std().replace(0.0, np.nan)
        score = (r_mu / r_sd).replace([np.inf, -np.inf], np.nan)
    else:
        skip = max(0, int(params.get("skip", 0)))
        if skip > 0:
            score = close.shift(skip).pct_change(lb)
        else:
            score = close.pct_change(lb)

    iv_mat = _causal_inv_vol(ret, vol_win)
    raw_w = _norm_cs_long_short(score.to_numpy(dtype=float), iv_mat, k, direction=direction)
    w_exec = apply_deadband_and_rebal(raw_w, rebal_every=rebal, deadband=deadband)
    return pd.DataFrame(w_exec, index=panel["index"], columns=SYMBOLS), max(lb, vol_win) + 5


def build_family_c_weights(panel: dict[str, Any], params: dict[str, Any]) -> tuple[pd.DataFrame, int]:
    tf = panel["timeframe"]
    scale_tf = {"1h": 6, "4h": 2, "1d": 1}[tf]
    beta_win = max(15, int(params["beta_win"]) * scale_tf)
    mom_win = max(5, int(params["mom_win"]) * scale_tf)
    vol_win = max(15, 30 * scale_tf)
    k = int(params["k"])
    direction = int(params["direction"])
    beta_hedge = bool(params.get("beta_hedge", True))
    rebal = max(1, int(params["rebal"]) * (2 if tf == "1h" else 1))
    deadband = float(params["deadband"])

    ret = panel["ret"]
    r_btc = ret["BTCUSDT"]
    var_btc = r_btc.rolling(beta_win, min_periods=max(10, beta_win // 2)).var().replace(0.0, np.nan)

    beta_df = pd.DataFrame(index=panel["index"], columns=ALTS_NO_BTC, dtype=float)
    resid_df = pd.DataFrame(index=panel["index"], columns=ALTS_NO_BTC, dtype=float)
    for sym in ALTS_NO_BTC:
        cov = ret[sym].rolling(beta_win, min_periods=max(10, beta_win // 2)).cov(r_btc)
        b_lag = (cov / var_btc).shift(1).clip(-1.0, 4.0)
        beta_df[sym] = b_lag
        resid_df[sym] = ret[sym] - b_lag.fillna(1.0) * r_btc

    r_mu = resid_df.rolling(mom_win, min_periods=max(4, mom_win // 2)).mean()
    r_sd = resid_df.rolling(mom_win, min_periods=max(4, mom_win // 2)).std().replace(0.0, np.nan)
    score = (r_mu / r_sd).replace([np.inf, -np.inf], np.nan)

    iv_mat = _causal_inv_vol(resid_df.fillna(0.0), vol_win)
    raw_alts = _norm_cs_long_short(score.to_numpy(dtype=float), iv_mat, k, direction=direction)
    exec_alts = apply_deadband_and_rebal(raw_alts, rebal_every=rebal, deadband=deadband)

    w_full = np.zeros((len(panel["index"]), len(SYMBOLS)), dtype=float)
    for j, sym in enumerate(ALTS_NO_BTC):
        col_idx = SYMBOLS.index(sym)
        w_full[:, col_idx] = exec_alts[:, j]

    if beta_hedge:
        b_mat = beta_df.fillna(1.0).to_numpy(dtype=float)
        port_beta = np.sum(exec_alts * b_mat, axis=1)
        btc_w = np.clip(-port_beta, -0.75, 0.75)
        w_full[:, 0] = btc_w
        gross = np.sum(np.abs(w_full), axis=1, keepdims=True)
        scale = np.where(gross > 1.0, 1.0 / np.maximum(gross, 1e-12), 1.0)
        w_full = w_full * scale

    return pd.DataFrame(w_full, index=panel["index"], columns=SYMBOLS), max(beta_win, mom_win) + 5


def build_family_d_weights(panel: dict[str, Any], params: dict[str, Any]) -> tuple[pd.DataFrame, int]:
    tf = panel["timeframe"]
    scale_tf = {"1h": 6, "4h": 2, "1d": 1}[tf]
    yz_win = max(8, int(params["yz_win"]) * (2 if tf == "1h" else 1))
    comp_lb = max(25, int(params["comp_lb"]) * (2 if tf == "1h" else 1))
    comp_pct = float(params["comp_pct"])
    brk_win = max(6, int(params["brk_win"]) * (2 if tf == "1h" else 1))
    vpd_mode = str(params.get("vpd_mode", "confirm"))
    hold_bars = max(4, int(params["hold_bars"]) * (2 if tf == "1h" else 1))
    target_vol = float(params.get("target_vol", 0.20))

    ann_b = BARS_PER_YEAR[tf]
    yz = _yang_zhang_vol(panel["open"], panel["high"], panel["low"], panel["close"], yz_win, ann_b)
    yz_pct = yz.rolling(comp_lb, min_periods=max(15, comp_lb // 2)).rank(pct=True).fillna(0.5)
    compressed = yz_pct <= comp_pct

    close = panel["close"]
    high = panel["high"]
    low = panel["low"]
    vol = panel["volume"].clip(lower=1e-12)
    tbv = panel["taker_buy_vol"].clip(lower=0.0)
    signed_flow = (2.0 * (tbv / vol) - 1.0).clip(-1.0, 1.0)
    flow_ma = signed_flow.rolling(brk_win, min_periods=max(3, brk_win // 2)).mean().fillna(0.0)

    hh = high.shift(1).rolling(brk_win, min_periods=max(3, brk_win // 2)).max()
    ll = low.shift(1).rolling(brk_win, min_periods=max(3, brk_win // 2)).min()

    prev_c = close.shift(1)
    tr = np.maximum(
        high - low,
        np.maximum((high - prev_c).abs(), (low - prev_c).abs()),
    )
    atr_pct = (tr.rolling(14, min_periods=5).mean() / close.replace(0.0, np.nan)).fillna(0.02)

    c_mat = close.to_numpy(dtype=float)
    hh_mat = hh.to_numpy(dtype=float)
    ll_mat = ll.to_numpy(dtype=float)
    comp_mat = compressed.rolling(max(2, brk_win // 2), min_periods=1).max().to_numpy(dtype=float) > 0.5
    flow_mat = flow_ma.to_numpy(dtype=float)
    yz_mat = yz.to_numpy(dtype=float)
    atr_mat = atr_pct.to_numpy(dtype=float)
    n, m = c_mat.shape

    raw_w = np.zeros((n, m), dtype=float)
    pos = np.zeros(m, dtype=float)
    entry_px = np.zeros(m, dtype=float)
    held = np.zeros(m, dtype=int)
    cool = np.zeros(m, dtype=int)

    for i in range(max(yz_win, brk_win) + 2, n):
        for j in range(m):
            px = c_mat[i, j]
            if not math.isfinite(px) or px <= 0.0:
                continue
            if pos[j] != 0.0:
                held[j] += 1
                unrl = ((entry_px[j] - px) / entry_px[j]) if pos[j] > 0.0 else ((px - entry_px[j]) / entry_px[j])
                stop_lim = min(0.08, 3.0 * max(0.004, atr_mat[i - 1, j]))
                if unrl >= stop_lim or held[j] >= hold_bars:
                    pos[j] = 0.0
                    held[j] = 0
                    cool[j] = 2
            elif cool[j] > 0:
                cool[j] -= 1
            elif comp_mat[i - 1, j]:
                up_brk = math.isfinite(hh_mat[i, j]) and px > hh_mat[i, j]
                dn_brk = math.isfinite(ll_mat[i, j]) and px < ll_mat[i, j]
                fm = flow_mat[i, j]
                if vpd_mode == "confirm":
                    if up_brk and fm > 0.02:
                        pos[j] = 1.0
                    elif dn_brk and fm < -0.02:
                        pos[j] = -1.0
                else:
                    if up_brk and fm < -0.02:
                        pos[j] = -1.0
                    elif dn_brk and fm > 0.02:
                        pos[j] = 1.0
                if pos[j] != 0.0:
                    entry_px[j] = px
                    held[j] = 0
            if pos[j] != 0.0:
                av = yz_mat[i, j]
                sz = (target_vol / av) if (math.isfinite(av) and av > 0.05) else 0.25
                raw_w[i, j] = pos[j] * min(1.0, max(0.05, sz)) / float(m)

    gross = np.sum(np.abs(raw_w), axis=1, keepdims=True)
    scale = np.where(gross > 1.0, 1.0 / np.maximum(gross, 1e-12), 1.0)
    raw_w = raw_w * scale
    return pd.DataFrame(raw_w, index=panel["index"], columns=SYMBOLS), comp_lb + 5


def build_param_grids() -> dict[str, list[dict[str, Any]]]:
    fam_a = [
        {"mode": "cs_carry", "fr_win": 60, "z_thr": 1.5, "k": 2, "rebal": 3, "deadband": 0.02},
        {"mode": "cs_carry", "fr_win": 60, "z_thr": 1.5, "k": 3, "rebal": 3, "deadband": 0.03},
        {"mode": "cs_carry", "fr_win": 90, "z_thr": 1.5, "k": 4, "rebal": 6, "deadband": 0.03},
        {"mode": "cs_carry_z", "fr_win": 90, "z_thr": 1.5, "k": 3, "rebal": 3, "deadband": 0.03},
        {"mode": "cs_carry_z", "fr_win": 180, "z_thr": 1.5, "k": 3, "rebal": 6, "deadband": 0.04},
        {"mode": "ts_extreme_z", "fr_win": 90, "z_thr": 1.75, "rebal": 1, "deadband": 0.0},
        {"mode": "ts_extreme_z", "fr_win": 120, "z_thr": 2.0, "rebal": 1, "deadband": 0.0},
        {"mode": "ts_extreme_z", "fr_win": 180, "z_thr": 2.25, "rebal": 1, "deadband": 0.0},
        {"mode": "pct_carry", "fr_win": 120, "z_thr": 1.5, "pct_hi": 0.85, "rebal": 3, "deadband": 0.02},
        {"mode": "pct_carry", "fr_win": 180, "z_thr": 1.5, "pct_hi": 0.90, "rebal": 3, "deadband": 0.02},
    ]
    fam_b = [
        {"lookback": 10, "vol_win": 20, "k": 3, "direction": 1, "rebal": 2, "deadband": 0.03, "use_sharpe": False},
        {"lookback": 20, "vol_win": 20, "k": 3, "direction": 1, "rebal": 3, "deadband": 0.04, "use_sharpe": False},
        {"lookback": 30, "vol_win": 30, "k": 3, "direction": 1, "rebal": 4, "deadband": 0.04, "use_sharpe": True},
        {"lookback": 45, "vol_win": 30, "k": 2, "direction": 1, "rebal": 5, "deadband": 0.04, "use_sharpe": True},
        {"lookback": 20, "vol_win": 30, "k": 4, "direction": 1, "rebal": 4, "deadband": 0.03, "use_sharpe": False, "skip": 1},
        {"lookback": 5, "vol_win": 20, "k": 3, "direction": -1, "rebal": 1, "deadband": 0.03, "use_sharpe": False},
        {"lookback": 7, "vol_win": 20, "k": 3, "direction": -1, "rebal": 2, "deadband": 0.03, "use_sharpe": False},
        {"lookback": 10, "vol_win": 30, "k": 3, "direction": -1, "rebal": 2, "deadband": 0.04, "use_sharpe": True},
        {"lookback": 14, "vol_win": 30, "k": 4, "direction": -1, "rebal": 3, "deadband": 0.04, "use_sharpe": False},
        {"lookback": 21, "vol_win": 30, "k": 2, "direction": -1, "rebal": 3, "deadband": 0.04, "use_sharpe": True},
    ]
    fam_c = [
        {"beta_win": 45, "mom_win": 14, "k": 3, "direction": 1, "beta_hedge": True, "rebal": 3, "deadband": 0.03},
        {"beta_win": 60, "mom_win": 20, "k": 3, "direction": 1, "beta_hedge": True, "rebal": 3, "deadband": 0.04},
        {"beta_win": 90, "mom_win": 30, "k": 3, "direction": 1, "beta_hedge": True, "rebal": 5, "deadband": 0.04},
        {"beta_win": 60, "mom_win": 20, "k": 2, "direction": 1, "beta_hedge": False, "rebal": 3, "deadband": 0.04},
        {"beta_win": 90, "mom_win": 45, "k": 3, "direction": 1, "beta_hedge": True, "rebal": 5, "deadband": 0.04},
        {"beta_win": 45, "mom_win": 7, "k": 3, "direction": -1, "beta_hedge": True, "rebal": 2, "deadband": 0.03},
        {"beta_win": 60, "mom_win": 10, "k": 3, "direction": -1, "beta_hedge": True, "rebal": 2, "deadband": 0.04},
        {"beta_win": 90, "mom_win": 14, "k": 3, "direction": -1, "beta_hedge": True, "rebal": 3, "deadband": 0.04},
        {"beta_win": 60, "mom_win": 10, "k": 4, "direction": -1, "beta_hedge": False, "rebal": 3, "deadband": 0.03},
        {"beta_win": 90, "mom_win": 20, "k": 2, "direction": -1, "beta_hedge": True, "rebal": 4, "deadband": 0.04},
    ]
    fam_d = [
        {"yz_win": 14, "comp_lb": 90, "comp_pct": 0.30, "brk_win": 10, "vpd_mode": "confirm", "hold_bars": 12, "target_vol": 0.25},
        {"yz_win": 20, "comp_lb": 120, "comp_pct": 0.25, "brk_win": 14, "vpd_mode": "confirm", "hold_bars": 18, "target_vol": 0.25},
        {"yz_win": 20, "comp_lb": 120, "comp_pct": 0.35, "brk_win": 20, "vpd_mode": "confirm", "hold_bars": 24, "target_vol": 0.25},
        {"yz_win": 30, "comp_lb": 180, "comp_pct": 0.30, "brk_win": 14, "vpd_mode": "confirm", "hold_bars": 18, "target_vol": 0.25},
        {"yz_win": 14, "comp_lb": 90, "comp_pct": 0.25, "brk_win": 10, "vpd_mode": "diverge", "hold_bars": 10, "target_vol": 0.25},
        {"yz_win": 20, "comp_lb": 120, "comp_pct": 0.30, "brk_win": 14, "vpd_mode": "diverge", "hold_bars": 12, "target_vol": 0.25},
        {"yz_win": 20, "comp_lb": 120, "comp_pct": 0.35, "brk_win": 10, "vpd_mode": "diverge", "hold_bars": 18, "target_vol": 0.25},
        {"yz_win": 30, "comp_lb": 180, "comp_pct": 0.25, "brk_win": 20, "vpd_mode": "diverge", "hold_bars": 16, "target_vol": 0.25},
        {"yz_win": 12, "comp_lb": 60, "comp_pct": 0.30, "brk_win": 8, "vpd_mode": "confirm", "hold_bars": 10, "target_vol": 0.25},
        {"yz_win": 24, "comp_lb": 150, "comp_pct": 0.20, "brk_win": 16, "vpd_mode": "confirm", "hold_bars": 24, "target_vol": 0.25},
    ]
    return {
        "A_funding_carry_contrarian": fam_a,
        "B_cs_momentum_reversal": fam_b,
        "C_btc_resid_momentum": fam_c,
        "D_yz_volcomp_vpd": fam_d,
    }


FAMILY_BUILDERS: dict[str, Callable[[dict[str, Any], dict[str, Any]], tuple[pd.DataFrame, int]]] = {
    "A_funding_carry_contrarian": build_family_a_weights,
    "B_cs_momentum_reversal": build_family_b_weights,
    "C_btc_resid_momentum": build_family_c_weights,
    "D_yz_volcomp_vpd": build_family_d_weights,
}


def build_reference_baselines(panel_4h: dict[str, Any]) -> dict[str, pd.Series]:
    cfg = ContinuousRebalanceConfig(
        deadband=0.05,
        emergency_atr_mult=4.5,
        maker_fee=0.0004,
        taker_fee=0.0005,
        slippage=0.0001,
        max_weight=1.0,
        emergency_exit_cooldown_bars=2,
    )
    btc_raw = panel_4h["raw_ohlcv"]["BTCUSDT"].copy()
    vt_daily: dict[str, pd.Series] = {}
    for sym in TOP4_SYMBOLS:
        df_s = panel_4h["raw_ohlcv"][sym].copy()
        strat = VolTargetTSMOMStrategy(
            timeframe="4h",
            lookback_bars=240,
            vol_window_bars=90,
            target_ann_vol=0.25,
            max_leverage_scale=1.0,
        )
        res = backtest_continuous_target_weight(df_s, strat, config=cfg, fee_multiplier=1.0, n_folds=4)
        vt_daily[sym] = res["daily_returns"]

    top4_df = pd.concat(vt_daily, axis=1, sort=True).dropna(how="all").fillna(0.0)
    top4_ew = top4_df.mean(axis=1)
    eth_vt = vt_daily["ETHUSDT"]

    xrp_df = panel_4h["raw_ohlcv"]["XRPUSDT"].copy()
    fl_xrp = panel_4h["funding_last"]["XRPUSDT"].reindex(xrp_df.index).ffill().fillna(0.0)
    xrp_df["fundingRate"] = fl_xrp.to_numpy(dtype=float)
    xrp_df["funding_rate"] = xrp_df["fundingRate"]
    xrp_strat = VolSqueezeFundingStrategy(timeframe="4h")
    xrp_wf = simulate_walkforward_oos(
        xrp_df,
        xrp_strat,
        label="xrp_vsf_4h_ref",
        symbol="XRPUSDT",
        timeframe="4h",
        fee_one_way=0.0004,
        slippage_one_way=0.0001,
        warmup_bars=250,
        execution_mode="MAKER_ENTRY_TAKER_SL",
    )
    sig_xrp = xrp_strat.generate_signals(xrp_df, btc_df=btc_raw)
    xrp_raw_sig = pd.to_numeric(sig_xrp.get("signal", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    xrp_close = pd.to_numeric(xrp_df["Close"], errors="coerce").to_numpy(dtype=float)
    xrp_bar_ret = np.zeros(len(xrp_df), dtype=float)
    prev_p = 0.0
    for i in range(1, len(xrp_df)):
        p = float(np.clip(xrp_raw_sig[i - 1], -1.0, 1.0))
        r = (xrp_close[i] / xrp_close[i - 1] - 1.0) if xrp_close[i - 1] > 0 else 0.0
        to = abs(p - prev_p)
        xrp_bar_ret[i] = p * r - to * 0.0005
        prev_p = p
    xrp_cont_res = backtest_continuous_target_weight(xrp_df, xrp_strat, config=cfg, fee_multiplier=1.0, btc_df=btc_raw, n_folds=4)
    xrp_daily = xrp_cont_res["daily_returns"]
    if float(xrp_daily.std(ddof=1)) < 1e-9:
        xrp_daily = pd.Series(xrp_bar_ret, index=xrp_df.index).resample("1D").sum()

    aligned = pd.concat([top4_ew.rename("top4"), xrp_daily.rename("xrp")], axis=1, sort=True).dropna()
    port_4c_xrp_ew = 0.5 * aligned["top4"] + 0.5 * aligned["xrp"]

    return {
        "eth_vt_tsmom": eth_vt,
        "xrp_vsf": xrp_daily,
        "top4_ew": top4_ew,
        "port_4c_top4_xrp_ew": port_4c_xrp_ew,
        "xrp_vsf_discrete_meta": pd.Series({
            "net_return_pct": float(xrp_wf.net_return_pct),
            "sharpe": float(xrp_wf.sharpe_annualized),
            "trades": float(xrp_wf.trades),
        }),
    }


def _safe_corr(a: pd.Series, b: pd.Series) -> float:
    df = pd.concat([pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")], axis=1, sort=True).dropna()
    if len(df) < 20:
        return 0.0
    s0 = float(df.iloc[:, 0].std(ddof=1))
    s1 = float(df.iloc[:, 1].std(ddof=1))
    if s0 <= 1e-12 or s1 <= 1e-12:
        return 0.0
    c = float(df.iloc[:, 0].corr(df.iloc[:, 1]))
    return round(c, 4) if math.isfinite(c) else 0.0


def _effective_breadth(returns_df: pd.DataFrame, weights: np.ndarray) -> dict[str, float]:
    w = np.asarray(weights, dtype=float)
    w = np.abs(w)
    ws = float(np.sum(w))
    if ws <= 1e-12:
        return {"herfindahl_eb": 1.0, "pca_effective_rank": 1.0}
    wn = w / ws
    h_eb = 1.0 / float(np.sum(wn ** 2))
    clean = returns_df.dropna()
    if len(clean) < 30 or clean.shape[1] < 2:
        return {"herfindahl_eb": round(h_eb, 3), "pca_effective_rank": 1.0}
    corr = clean.corr().fillna(0.0).to_numpy(dtype=float)
    eig = np.linalg.eigvalsh(corr)
    eig = np.clip(eig, 0.0, None)
    es = float(np.sum(eig))
    if es <= 1e-12:
        return {"herfindahl_eb": round(h_eb, 3), "pca_effective_rank": 1.0}
    p = eig / es
    p = p[p > 1e-12]
    pca_er = float(np.exp(-np.sum(p * np.log(p))))
    return {"herfindahl_eb": round(h_eb, 3), "pca_effective_rank": round(pca_er, 3)}


def _perturb_params(params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    neighbors: list[tuple[str, dict[str, Any]]] = []
    int_keys = {"fr_win", "lookback", "vol_win", "beta_win", "mom_win", "yz_win", "comp_lb", "brk_win", "hold_bars"}
    float_keys = {"z_thr", "comp_pct", "pct_hi"}
    for key, val in params.items():
        if key in int_keys and isinstance(val, int) and val >= 5:
            lo = max(3, int(round(val * 0.8)))
            hi = max(val + 1, int(round(val * 1.2)))
            p_lo = dict(params)
            p_lo[key] = lo
            p_hi = dict(params)
            p_hi[key] = hi
            neighbors.append((f"{key}-20%({lo})", p_lo))
            neighbors.append((f"{key}+20%({hi})", p_hi))
        elif key in float_keys and isinstance(val, (int, float)):
            lo = max(0.05, round(float(val) * 0.8, 4))
            hi = round(float(val) * 1.2, 4)
            if key in ("comp_pct", "pct_hi"):
                hi = min(0.97, hi)
                lo = max(0.10, lo)
            p_lo = dict(params)
            p_lo[key] = lo
            p_hi = dict(params)
            p_hi[key] = hi
            neighbors.append((f"{key}-20%({lo})", p_lo))
            neighbors.append((f"{key}+20%({hi})", p_hi))
    return neighbors


def _evaluate_marginal_contribution(
    candidate_daily: pd.Series,
    refs: dict[str, pd.Series],
) -> dict[str, Any]:
    base_top4 = refs["top4_ew"]
    base_xrp = refs["xrp_vsf"]
    df = pd.concat(
        [
            base_top4.rename("top4_ew"),
            base_xrp.rename("xrp_vsf"),
            candidate_daily.rename("leg3"),
        ],
        axis=1,
        sort=True,
    ).dropna()
    if len(df) < 30:
        return {"ok": False, "error": "insufficient_overlap", "days": int(len(df))}
    base_port = 0.5 * df["top4_ew"] + 0.5 * df["xrp_vsf"]
    base_m = summarize_daily(base_port)
    base_eb = _effective_breadth(df[["top4_ew", "xrp_vsf"]], np.array([0.5, 0.5]))

    allocs: dict[str, Any] = {}
    for w3 in (0.15, 0.25, 0.3333):
        rem = 1.0 - w3
        w_vec = np.array([0.5 * rem, 0.5 * rem, w3], dtype=float)
        comb = w_vec[0] * df["top4_ew"] + w_vec[1] * df["xrp_vsf"] + w_vec[2] * df["leg3"]
        cm = summarize_daily(comb)
        ceb = _effective_breadth(df[["top4_ew", "xrp_vsf", "leg3"]], w_vec)
        allocs[f"w3_{w3:.2f}"] = {
            "net_return_pct": cm["net_return_pct"],
            "sharpe": cm["sharpe"],
            "max_dd_pct": cm["max_dd_pct"],
            "delta_sharpe": round(cm["sharpe"] - base_m["sharpe"], 3),
            "delta_max_dd_pct": round(cm["max_dd_pct"] - base_m["max_dd_pct"], 3),
            "delta_net_pct": round(cm["net_return_pct"] - base_m["net_return_pct"], 3),
            "herfindahl_eb": ceb["herfindahl_eb"],
            "delta_herfindahl_eb": round(ceb["herfindahl_eb"] - base_eb["herfindahl_eb"], 3),
            "pca_effective_rank": ceb["pca_effective_rank"],
            "delta_pca_er": round(ceb["pca_effective_rank"] - base_eb["pca_effective_rank"], 3),
        }
    return {
        "ok": True,
        "overlap_days": int(len(df)),
        "base_4c_top4_xrp_ew": {
            **base_m,
            **base_eb,
        },
        "with_leg3": allocs,
    }


def _slice_panel(panel: dict[str, Any], n_bars: int) -> dict[str, Any]:
    total = len(panel["index"])
    if n_bars >= total:
        return panel
    sl = slice(total - n_bars, total)
    return {
        "timeframe": panel["timeframe"],
        "index": panel["index"][sl],
        "open": panel["open"].iloc[sl],
        "high": panel["high"].iloc[sl],
        "low": panel["low"].iloc[sl],
        "close": panel["close"].iloc[sl],
        "volume": panel["volume"].iloc[sl],
        "quote_vol": panel["quote_vol"].iloc[sl],
        "taker_buy_vol": panel["taker_buy_vol"].iloc[sl],
        "ret": panel["ret"].iloc[sl],
        "funding_bar_sum": panel["funding_bar_sum"].iloc[sl],
        "funding_last": panel["funding_last"].iloc[sl],
    }


def run_research(
    *,
    do_backfill: bool = False,
    timeframes: tuple[str, ...] = ("1h", "4h", "1d"),
    out_path: pathlib.Path = REPORT_PATH,
) -> dict[str, Any]:
    cache_audit: dict[str, Any] | None = None
    if do_backfill:
        cache_audit = backfill_all_caches(CACHE_DIR)
    else:
        cache_audit = {"symbols": {}}
        for sym in SYMBOLS:
            si: dict[str, Any] = {}
            for tf, tn in TF_TARGET_BARS.items():
                p = CACHE_DIR / f"{sym}_{tf}_{tn}.csv"
                if p.exists():
                    df = pd.read_csv(p, usecols=["OpenTime"])
                    si[tf] = {
                        "file": p.name,
                        "bars": int(len(df)),
                        "start": pd.to_datetime(df["OpenTime"].min(), unit="ms", utc=True).strftime("%Y-%m-%d"),
                        "end": pd.to_datetime(df["OpenTime"].max(), unit="ms", utc=True).strftime("%Y-%m-%d"),
                    }
            fp = CACHE_DIR / f"{sym}_funding_full.csv"
            if fp.exists():
                fdf = pd.read_csv(fp, usecols=["fundingTime", "fundingRate"])
                si["funding"] = {
                    "file": fp.name,
                    "rows": int(len(fdf)),
                    "start": pd.to_datetime(fdf["fundingTime"].min(), unit="ms", utc=True).strftime("%Y-%m-%d"),
                    "end": pd.to_datetime(fdf["fundingTime"].max(), unit="ms", utc=True).strftime("%Y-%m-%d"),
                    "mean_rate_bps": round(float(fdf["fundingRate"].mean()) * 10000.0, 4),
                }
            cache_audit["symbols"][sym] = si

    panels: dict[str, dict[str, Any]] = {}
    for tf in timeframes:
        panels[tf] = load_panel(tf, CACHE_DIR)
        print(
            f"[PANEL] {tf}: {len(panels[tf]['index'])} aligned bars "
            f"({panels[tf]['index'][0].strftime('%Y-%m-%d')}..{panels[tf]['index'][-1].strftime('%Y-%m-%d')}) | "
            f"nonzero_fund_cells={int((panels[tf]['funding_bar_sum'] != 0.0).to_numpy().sum())} | "
            f"mean_fund_bps={float(panels[tf]['funding_last'].to_numpy().mean()) * 10000.0:.4f}",
            flush=True,
        )

    panel_4h = panels["4h"] if "4h" in panels else load_panel("4h", CACHE_DIR)
    refs = build_reference_baselines(panel_4h)
    ref_summary = {
        "eth_vt_tsmom_4h_m4": summarize_daily(refs["eth_vt_tsmom"]),
        "xrp_vsf_4h_m4": summarize_daily(refs["xrp_vsf"]),
        "top4_ew_4h_m4": summarize_daily(refs["top4_ew"]),
        "port_4c_top4_xrp_ew_m4": summarize_daily(refs["port_4c_top4_xrp_ew"]),
        "corr_eth_vs_xrp": _safe_corr(refs["eth_vt_tsmom"], refs["xrp_vsf"]),
    }
    print(f"[REFS] {json.dumps(ref_summary)}", flush=True)

    btc_daily_4h = panel_4h["ret"]["BTCUSDT"].resample("1D").sum()
    crash_days_mask = btc_daily_4h <= -0.05

    grids = build_param_grids()
    family_results: dict[str, Any] = {}
    all_records: list[dict[str, Any]] = []
    passing_candidates: list[dict[str, Any]] = []
    best_per_family: dict[str, dict[str, Any]] = {}

    for fam_name, param_list in grids.items():
        builder = FAMILY_BUILDERS[fam_name]
        fam_tf_out: dict[str, Any] = {}
        fam_best_score = -1e9
        fam_best_rec: dict[str, Any] | None = None
        fam_best_daily: pd.Series | None = None

        for tf in timeframes:
            panel = panels[tf]
            windows = [w for w in TF_WINDOWS[tf] if w <= len(panel["index"])]
            if not windows or windows[-1] < len(panel["index"]):
                windows_eval = windows + [len(panel["index"])]
            else:
                windows_eval = windows

            pbo_cols_m4: list[pd.Series] = []
            pbo_cols_t10: list[pd.Series] = []
            cfg_rows: list[dict[str, Any]] = []

            for idx_p, params in enumerate(param_list):
                weights_df, warmup = builder(panel, params)
                fee_out: dict[str, Any] = {}
                daily_by_fee: dict[str, pd.Series] = {}
                for tier_name, tier_cfg in FEE_TIERS.items():
                    sim = simulate_portfolio_weights(
                        panel,
                        weights_df,
                        fee_bps=tier_cfg["fee_bps"],
                        slip_bps=tier_cfg["slip_bps"],
                        warmup_bars=warmup,
                    )
                    fee_out[tier_name] = sim["metrics"]
                    daily_by_fee[tier_name] = sim["daily_net"]

                crash_sim = simulate_portfolio_weights(
                    panel,
                    weights_df,
                    fee_bps=FEE_TIERS["T10_5"]["fee_bps"],
                    slip_bps=FEE_TIERS["T10_5"]["slip_bps"],
                    warmup_bars=warmup,
                    crash_shock_pct=0.10,
                    emergency_taker_bps=15.0,
                )
                d_t10 = daily_by_fee["T10_5"]
                aligned_c = pd.concat([d_t10.rename("s"), crash_days_mask.rename("c")], axis=1, sort=True).dropna()
                c_days = aligned_c[aligned_c["c"] == True]["s"]
                crash_days_mean_bps = round(float(c_days.mean()) * 10000.0, 2) if len(c_days) > 0 else 0.0
                crash_days_sum_pct = round(float(c_days.sum()) * 100.0, 3) if len(c_days) > 0 else 0.0

                d_m4 = daily_by_fee["M4"]
                pbo_cols_m4.append(d_m4.rename(f"c{idx_p}"))
                pbo_cols_t10.append(d_t10.rename(f"c{idx_p}"))

                win_metrics_m4: dict[str, Any] = {}
                win_metrics_t10: dict[str, Any] = {}
                win_ok_m4 = True
                win_ok_t10 = True
                for w_bars in windows_eval:
                    sub_panel = _slice_panel(panel, w_bars)
                    sub_w = weights_df.iloc[-w_bars:] if len(weights_df) > w_bars else weights_df
                    sub_warm = min(warmup, max(5, w_bars // 4))
                    sm4 = simulate_portfolio_weights(
                        sub_panel,
                        sub_w,
                        fee_bps=FEE_TIERS["M4"]["fee_bps"],
                        slip_bps=FEE_TIERS["M4"]["slip_bps"],
                        warmup_bars=sub_warm,
                    )["metrics"]
                    st10 = simulate_portfolio_weights(
                        sub_panel,
                        sub_w,
                        fee_bps=FEE_TIERS["T10_5"]["fee_bps"],
                        slip_bps=FEE_TIERS["T10_5"]["slip_bps"],
                        warmup_bars=sub_warm,
                    )["metrics"]
                    w_key = f"{w_bars}b"
                    win_metrics_m4[w_key] = {
                        "net_pct": sm4["net_return_pct"],
                        "sharpe": sm4["sharpe"],
                        "dd_pct": sm4["max_dd_pct"],
                        "trades": sm4["oos_trades"],
                        "folds_pos": f"{sm4['folds_positive']}/{sm4['folds_total']}",
                    }
                    win_metrics_t10[w_key] = {
                        "net_pct": st10["net_return_pct"],
                        "sharpe": st10["sharpe"],
                        "dd_pct": st10["max_dd_pct"],
                        "trades": st10["oos_trades"],
                        "folds_pos": f"{st10['folds_positive']}/{st10['folds_total']}",
                    }
                    if not (sm4["net_return_pct"] > 0.0 and sm4["sharpe"] >= 0.30 and sm4["folds_positive"] >= 3):
                        win_ok_m4 = False
                    if not (st10["net_return_pct"] > 0.0 and st10["sharpe"] >= 0.30 and st10["folds_positive"] >= 3):
                        win_ok_t10 = False

                corr_eth = _safe_corr(d_m4, refs["eth_vt_tsmom"])
                corr_xrp = _safe_corr(d_m4, refs["xrp_vsf"])
                oos_trades = int(fee_out["M4"]["oos_trades"])
                crash_ok = bool(crash_sim["metrics"]["net_return_pct"] > 0.0 and crash_sim["metrics"]["max_dd_pct"] < 35.0)
                corr_ok = bool(abs(corr_eth) < 0.25 and abs(corr_xrp) < 0.25)
                trades_ok = bool(oos_trades >= 80)

                rec = {
                    "family": fam_name,
                    "timeframe": tf,
                    "config_id": f"{fam_name}_{tf}_c{idx_p}",
                    "params": params,
                    "bars_total": int(len(panel["index"])),
                    "date_range": f"{panel['index'][0].strftime('%Y-%m-%d')}..{panel['index'][-1].strftime('%Y-%m-%d')}",
                    "fees": fee_out,
                    "crash10": {
                        "synthetic_t10_net_pct": crash_sim["metrics"]["net_return_pct"],
                        "synthetic_t10_sharpe": crash_sim["metrics"]["sharpe"],
                        "synthetic_t10_max_dd_pct": crash_sim["metrics"]["max_dd_pct"],
                        "hist_btc_le_5pct_days": int(len(c_days)),
                        "hist_btc_le_5pct_mean_bps": crash_days_mean_bps,
                        "hist_btc_le_5pct_sum_pct": crash_days_sum_pct,
                        "survived": crash_ok,
                    },
                    "corr_vs_eth_vt_tsmom": corr_eth,
                    "corr_vs_xrp_vsf": corr_xrp,
                    "windows_m4": win_metrics_m4,
                    "windows_t10": win_metrics_t10,
                    "gate_checks": {
                        "t10_positive": bool(fee_out["T10_5"]["net_return_pct"] > 0.0 and fee_out["T10_5"]["sharpe"] >= 0.40),
                        "m4_positive": bool(fee_out["M4"]["net_return_pct"] > 0.0 and fee_out["M4"]["sharpe"] >= 0.50),
                        "crash10_survived": crash_ok,
                        "dual_corr_lt_0_25": corr_ok,
                        "oos_trades_ge_80": trades_ok,
                        "multi_window_m4": win_ok_m4,
                        "multi_window_t10": win_ok_t10,
                    },
                }
                cfg_rows.append(rec)
                rank_score = float(fee_out["T10_5"]["sharpe"]) + (0.25 if corr_ok else -0.5) + (0.25 if win_ok_t10 else 0.0)
                if rank_score > fam_best_score:
                    fam_best_score = rank_score
                    fam_best_rec = rec
                    fam_best_daily = d_t10

            pbo_m4_df = pd.concat(pbo_cols_m4, axis=1, sort=True).dropna()
            pbo_t10_df = pd.concat(pbo_cols_t10, axis=1, sort=True).dropna()
            pbo_m4_s8 = compute_cscv_pbo(pbo_m4_df.to_numpy(dtype=float), n_blocks=8) if len(pbo_m4_df) >= 48 else 1.0
            pbo_t10_s8 = compute_cscv_pbo(pbo_t10_df.to_numpy(dtype=float), n_blocks=8) if len(pbo_t10_df) >= 48 else 1.0
            pbo_m4_s10 = compute_cscv_pbo(pbo_m4_df.to_numpy(dtype=float), n_blocks=10) if len(pbo_m4_df) >= 80 else 1.0
            pbo_t10_s10 = compute_cscv_pbo(pbo_t10_df.to_numpy(dtype=float), n_blocks=10) if len(pbo_t10_df) >= 80 else 1.0

            for rec in cfg_rows:
                rec["grid_cscv_pbo_m4_s8"] = pbo_m4_s8
                rec["grid_cscv_pbo_t10_s8"] = pbo_t10_s8
                rec["grid_cscv_pbo_m4_s10"] = pbo_m4_s10
                rec["grid_cscv_pbo_t10_s10"] = pbo_t10_s10
                gc = rec["gate_checks"]
                gc["pbo_m4_lt_0_15"] = bool(pbo_m4_s8 < 0.15)
                gc["pbo_t10_lt_0_15"] = bool(pbo_t10_s8 < 0.15)

                kills_t10: list[str] = []
                if not gc["t10_positive"]:
                    kills_t10.append(f"T10_WEAK(net={rec['fees']['T10_5']['net_return_pct']}%,sh={rec['fees']['T10_5']['sharpe']})")
                if not gc["crash10_survived"]:
                    kills_t10.append(f"CRASH10_FAIL(net={rec['crash10']['synthetic_t10_net_pct']}%,dd={rec['crash10']['synthetic_t10_max_dd_pct']}%)")
                if not gc["pbo_t10_lt_0_15"]:
                    kills_t10.append(f"PBO_T10({pbo_t10_s8}>=0.15)")
                if not gc["dual_corr_lt_0_25"]:
                    kills_t10.append(f"CORR(eth={rec['corr_vs_eth_vt_tsmom']},xrp={rec['corr_vs_xrp_vsf']})")
                if not gc["oos_trades_ge_80"]:
                    kills_t10.append(f"LOW_TRADES({rec['fees']['M4']['oos_trades']}<80)")
                if not gc["multi_window_t10"]:
                    kills_t10.append("MULTI_WINDOW_T10_FAIL")

                kills_m4: list[str] = []
                if not gc["m4_positive"]:
                    kills_m4.append(f"M4_WEAK(net={rec['fees']['M4']['net_return_pct']}%,sh={rec['fees']['M4']['sharpe']})")
                if not gc["pbo_m4_lt_0_15"]:
                    kills_m4.append(f"PBO_M4({pbo_m4_s8}>=0.15)")
                if not gc["dual_corr_lt_0_25"]:
                    kills_m4.append(f"CORR(eth={rec['corr_vs_eth_vt_tsmom']},xrp={rec['corr_vs_xrp_vsf']})")
                if not gc["oos_trades_ge_80"]:
                    kills_m4.append(f"LOW_TRADES({rec['fees']['M4']['oos_trades']}<80)")
                if not gc["multi_window_m4"]:
                    kills_m4.append("MULTI_WINDOW_M4_FAIL")

                if not kills_t10:
                    rec["verdict"] = "PASS_STRICT_T10"
                elif not kills_m4 and gc["crash10_survived"]:
                    rec["verdict"] = "PASS_MAKER_ONLY_M4"
                else:
                    rec["verdict"] = "REJECT"
                rec["kill_reasons_t10"] = kills_t10
                rec["kill_reasons_m4"] = kills_m4
                all_records.append(rec)
                if rec["verdict"] in ("PASS_STRICT_T10", "PASS_MAKER_ONLY_M4"):
                    passing_candidates.append(rec)

            best_tf = max(cfg_rows, key=lambda r: float(r["fees"]["T10_5"]["sharpe"]))
            fam_tf_out[tf] = {
                "grid_size": len(cfg_rows),
                "pbo_m4_s8": pbo_m4_s8,
                "pbo_t10_s8": pbo_t10_s8,
                "pbo_m4_s10": pbo_m4_s10,
                "pbo_t10_s10": pbo_t10_s10,
                "pass_strict_t10_count": sum(1 for r in cfg_rows if r["verdict"] == "PASS_STRICT_T10"),
                "pass_maker_m4_count": sum(1 for r in cfg_rows if r["verdict"] == "PASS_MAKER_ONLY_M4"),
                "best_config_id": best_tf["config_id"],
                "best_t10_sharpe": best_tf["fees"]["T10_5"]["sharpe"],
                "best_t10_net_pct": best_tf["fees"]["T10_5"]["net_return_pct"],
                "best_m4_sharpe": best_tf["fees"]["M4"]["sharpe"],
                "best_m4_net_pct": best_tf["fees"]["M4"]["net_return_pct"],
                "best_verdict": best_tf["verdict"],
                "configs": cfg_rows,
            }
            print(
                f"[EVAL] {fam_name:28s} | {tf} | PBO(M4/T10)={pbo_m4_s8:.3f}/{pbo_t10_s8:.3f} | "
                f"best={best_tf['config_id']} M4={best_tf['fees']['M4']['net_return_pct']:+.2f}%(sh={best_tf['fees']['M4']['sharpe']:.2f}) "
                f"T10={best_tf['fees']['T10_5']['net_return_pct']:+.2f}%(sh={best_tf['fees']['T10_5']['sharpe']:.2f}) "
                f"corr=({best_tf['corr_vs_eth_vt_tsmom']:+.2f},{best_tf['corr_vs_xrp_vsf']:+.2f}) -> {best_tf['verdict']}",
                flush=True,
            )

        if fam_best_rec is not None and fam_best_daily is not None:
            nb_panel = panels[fam_best_rec["timeframe"]]
            base_sr_t10 = float(fam_best_rec["fees"]["T10_5"]["sharpe"])
            base_sr_m4 = float(fam_best_rec["fees"]["M4"]["sharpe"])
            neighbors_out: list[dict[str, Any]] = []
            for lbl, n_params in _perturb_params(fam_best_rec["params"]):
                nw_df, n_warm = builder(nb_panel, n_params)
                ns_m4 = simulate_portfolio_weights(
                    nb_panel, nw_df, fee_bps=FEE_TIERS["M4"]["fee_bps"], slip_bps=FEE_TIERS["M4"]["slip_bps"], warmup_bars=n_warm
                )["metrics"]
                ns_t10 = simulate_portfolio_weights(
                    nb_panel, nw_df, fee_bps=FEE_TIERS["T10_5"]["fee_bps"], slip_bps=FEE_TIERS["T10_5"]["slip_bps"], warmup_bars=n_warm
                )["metrics"]
                neighbors_out.append({
                    "perturbation": lbl,
                    "m4_net_pct": ns_m4["net_return_pct"],
                    "m4_sharpe": ns_m4["sharpe"],
                    "t10_net_pct": ns_t10["net_return_pct"],
                    "t10_sharpe": ns_t10["sharpe"],
                })
            pos_t10_ratio = (
                round(sum(1 for x in neighbors_out if x["t10_sharpe"] > 0.0) / float(len(neighbors_out)), 3)
                if neighbors_out
                else 0.0
            )
            min_nb_t10_sr = min((x["t10_sharpe"] for x in neighbors_out), default=0.0)
            retention_t10 = round(min_nb_t10_sr / base_sr_t10, 3) if base_sr_t10 > 0.1 else 0.0
            pos_m4_ratio = (
                round(sum(1 for x in neighbors_out if x["m4_sharpe"] > 0.0) / float(len(neighbors_out)), 3)
                if neighbors_out
                else 0.0
            )
            min_nb_m4_sr = min((x["m4_sharpe"] for x in neighbors_out), default=0.0)
            retention_m4 = round(min_nb_m4_sr / base_sr_m4, 3) if base_sr_m4 > 0.1 else 0.0

            marg_t10 = _evaluate_marginal_contribution(fam_best_daily, refs)
            bw_df, bw_warm = builder(nb_panel, fam_best_rec["params"])
            bm4_daily = simulate_portfolio_weights(
                nb_panel, bw_df, fee_bps=FEE_TIERS["M4"]["fee_bps"], slip_bps=FEE_TIERS["M4"]["slip_bps"], warmup_bars=bw_warm
            )["daily_net"]
            marg_m4 = _evaluate_marginal_contribution(bm4_daily, refs)

            best_per_family[fam_name] = {
                "config_id": fam_best_rec["config_id"],
                "timeframe": fam_best_rec["timeframe"],
                "verdict": fam_best_rec["verdict"],
                "params": fam_best_rec["params"],
                "m4_metrics": fam_best_rec["fees"]["M4"],
                "t10_metrics": fam_best_rec["fees"]["T10_5"],
                "corr_vs_eth_vt_tsmom": fam_best_rec["corr_vs_eth_vt_tsmom"],
                "corr_vs_xrp_vsf": fam_best_rec["corr_vs_xrp_vsf"],
                "kill_reasons_t10": fam_best_rec["kill_reasons_t10"],
                "neighborhood_stability": {
                    "base_m4_sharpe": base_sr_m4,
                    "base_t10_sharpe": base_sr_t10,
                    "positive_m4_ratio": pos_m4_ratio,
                    "min_neighbor_m4_sharpe": round(min_nb_m4_sr, 3),
                    "retention_m4": retention_m4,
                    "positive_t10_ratio": pos_t10_ratio,
                    "min_neighbor_t10_sharpe": round(min_nb_t10_sr, 3),
                    "retention_t10": retention_t10,
                    "stable_no_collapse_t10": bool(pos_t10_ratio >= 0.75 and min_nb_t10_sr > 0.0),
                    "stable_no_collapse_m4": bool(pos_m4_ratio >= 0.75 and min_nb_m4_sr > 0.0),
                    "neighbors": neighbors_out,
                },
                "marginal_contribution_t10": marg_t10,
                "marginal_contribution_m4": marg_m4,
            }

        family_results[fam_name] = fam_tf_out

    strict_winners = [r for r in passing_candidates if r["verdict"] == "PASS_STRICT_T10"]
    maker_winners = [r for r in passing_candidates if r["verdict"] == "PASS_MAKER_ONLY_M4"]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "schema_version": "p561_crypto_leg3_v1",
        "live_order_entry_approved": False,
        "universe": SYMBOLS,
        "timeframes_evaluated": list(timeframes),
        "families_evaluated": list(grids.keys()),
        "fee_tiers_bps_per_side": FEE_TIERS,
        "acceptance_gates": {
            "fee_stress_t10": "10 bps fee + 5 bps slippage per side (net > 0, Sharpe >= 0.40)",
            "fee_stress_m4": "4 bps fee + 1 bps slippage per side (net > 0, Sharpe >= 0.50)",
            "crash10": "synthetic -10% BTC worst-day shock + 15bps taker exit (net > 0, MaxDD < 35%)",
            "cscv_pbo": "< 0.15 across family x timeframe parameter grid (S=8 blocks)",
            "dual_daily_corr": "|corr vs ETH VT_TSMOM| < 0.25 AND |corr vs XRP VSF| < 0.25",
            "oos_trades": ">= 80",
            "multi_window": "positive net, Sharpe >= 0.30, >= 3/4 folds positive on ALL windows",
        },
        "cache_audit": cache_audit,
        "reference_baselines": ref_summary,
        "summary": {
            "total_configs_evaluated": len(all_records),
            "pass_strict_t10_count": len(strict_winners),
            "pass_maker_only_m4_count": len(maker_winners),
            "strict_winner_ids": [r["config_id"] for r in strict_winners],
            "maker_winner_ids": [r["config_id"] for r in maker_winners],
            "final_verdict": (
                "PROMOTE_PAPER_ONLY_STRICT_WINNER"
                if strict_winners
                else ("MAKER_ONLY_CANDIDATE_FOUND" if maker_winners else "ALL_4_FAMILIES_REJECTED_RETAIN_2LEG_OR_4C")
            ),
        },
        "best_or_nearmiss_per_family": best_per_family,
        "family_matrix": family_results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[DONE] Wrote {out_path} ({out_path.stat().st_size} B) | summary={json.dumps(report['summary'])}", flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="P561 Crypto Leg-3 Orthogonal Strategy Research")
    parser.add_argument("--backfill", action="store_true")
    parser.add_argument("--timeframes", nargs="+", default=["1h", "4h", "1d"])
    parser.add_argument("--out", default=str(REPORT_PATH))
    args = parser.parse_args()
    run_research(do_backfill=bool(args.backfill), timeframes=tuple(args.timeframes), out_path=pathlib.Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
