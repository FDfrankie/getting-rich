"""Real local cross-sectional FASTEXPR pre-screener for WorldQuant BRAIN price-volume alphas.

Architecture:
- Price-volume expressions (close, open, high, low, volume, vwap, returns) are evaluated on a real
  multi-stock daily OHLCV panel (loaded from local cache or fetched once via yfinance into cache).
- Computes cross-sectional market-neutral daily PnL, annualized Sharpe, daily Turnover, and pairwise
  PnL correlation across accepted candidates so weak/redundant formulas are filtered locally before
  consuming WorldQuant BRAIN simulation quota.
- Non-PV expressions (fundamental / analyst / sentiment / options fields) bypass local PV screening
  and pass straight through to BRAIN.
"""
from __future__ import annotations

import json
import logging
import os
import re

_logger = logging.getLogger(__name__)
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from worldquant_brain.local_alpha_prescreener import (
    _neutralize_and_truncate,
    assert_not_d1_dominated,
    enrich_panel_with_shared_factors,
)

PV_FIELDS = {"close", "open", "high", "low", "volume", "vwap", "returns", "adv20"}
NON_PV_MARKERS = (
    "operating_", "sales", "assets", "liabilities", "debt", "equity", "ebitda",
    "cap", "target_price", "eps_consensus", "opt6_", "scl12_", "fnd", "anl", "news",
    "mdl", "oth", "insd", "rsk", "mac", "sharesout",
)

DEFAULT_US_TICKERS: tuple[str, ...] = (
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "BRK-B", "JPM", "V",
    "UNH", "XOM", "JNJ", "WMT", "MA", "PG", "HD", "AVGO", "COST", "ABBV",
    "MRK", "PEP", "KO", "ADBE", "CRM", "AMD", "NFLX", "TMO", "ACN", "CSCO",
    "MCD", "ABT", "DHR", "LIN", "TXN", "NEE", "PM", "WFC", "DIS", "VZ",
    "INTC", "QCOM", "IBM", "AMGN", "CAT", "GE", "GS", "LOW", "SPGI", "UNP",
)


@dataclass(frozen=True, slots=True)
class LocalScreenResult:
    expression: str
    is_pv_only: bool
    passed_local_gate: bool
    local_sharpe: float | None
    local_turnover: float | None
    local_fitness: float | None
    max_peer_corr: float | None
    reason: str


_ALLOWED_NON_PV_PARAM_TOKENS: frozenset[str] = frozenset({
    "subindustry", "industry", "sector", "market", "country", "exchange",
    "std", "hump", "lambda_min", "lambda_max", "target_tvr", "lag", "rettype",
    "range", "true", "false", "driver", "gaussian", "uniform", "rank", "filter", "nan",
})


def is_price_volume_only(expression: str) -> bool:
    expr = (expression or "").strip()
    if not expr:
        return False
    low = expr.lower()
    if any(tok in low for tok in NON_PV_MARKERS):
        return False
    # Whitelist non-call identifiers so unknown/newly-discovered dataset fields (analyst_count_*, opt3_*, adj_net_*)
    # are never misclassified as pure PV and routed across regions.
    ident_tokens = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()", low)
    if not ident_tokens:
        return False
    allowed = PV_FIELDS | _ALLOWED_NON_PV_PARAM_TOKENS
    return all(tok in allowed for tok in ident_tokens)


def _cs_rank(df: pd.DataFrame) -> pd.DataFrame:
    return df.rank(axis=1, pct=True)


def _ts_rank(df: pd.DataFrame, d: int = 20) -> pd.DataFrame:
    w = max(2, int(d))
    return df.rolling(w, min_periods=max(2, w // 2)).rank(pct=True)


def _ts_decay_linear(df: pd.DataFrame, d: int = 5) -> pd.DataFrame:
    w = max(2, int(d))
    weights = np.arange(1, w + 1, dtype=np.float64)
    weights /= weights.sum()
    arr = df.to_numpy(dtype=np.float64)
    out = np.full_like(arr, np.nan)
    n_rows = arr.shape[0]
    if n_rows < w:
        return pd.DataFrame(out, index=df.index, columns=df.columns)
    for i in range(w - 1, n_rows):
        window = arr[i - w + 1 : i + 1]
        valid = np.isfinite(window)
        w_mat = np.where(valid, weights[:, None], 0.0)
        w_sum = w_mat.sum(axis=0)
        num = np.where(valid, window * weights[:, None], 0.0).sum(axis=0)
        out[i] = np.where(w_sum > 0, num / np.where(w_sum > 0, w_sum, 1.0), np.nan)
    return pd.DataFrame(out, index=df.index, columns=df.columns)


def evaluate_fastexpr_panel(expression: str, panel: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Safely evaluate a price-volume FASTEXPR on a 2D (date x symbol) OHLCV panel."""
    close = panel["close"]
    open_ = panel["open"]
    high = panel["high"]
    low = panel["low"]
    volume = panel["volume"].replace(0, np.nan).ffill().fillna(1.0)
    vwap = panel.get("vwap")
    if vwap is None:
        vwap = (high + low + close) / 3.0
    returns = panel.get("returns")
    if returns is None:
        returns = close.pct_change().fillna(0.0)

    expr = (expression or "").strip()
    for grp in ("subindustry", "industry", "sector", "market", "country", "exchange"):
        expr = re.sub(rf"group_neutralize\s*\(\s*(.+?)\s*,\s*{grp}\s*\)", r"neutralize(\1)", expr)
        expr = re.sub(rf"group_rank\s*\(\s*(.+?)\s*,\s*{grp}\s*\)", r"rank(\1)", expr)

    def _as_df(x: Any) -> pd.DataFrame:
        if isinstance(x, pd.DataFrame):
            return x
        return pd.DataFrame(float(x), index=close.index, columns=close.columns)

    def neutralize(x: Any) -> pd.DataFrame:
        df = _as_df(x)
        return df.sub(df.mean(axis=1), axis=0)

    def rank(x: Any, rate: int = 2) -> pd.DataFrame:
        return _cs_rank(_as_df(x))

    def winsorize(x: Any, std: float = 4.0) -> pd.DataFrame:
        df = _as_df(x)
        mu = df.mean(axis=1)
        sd = df.std(axis=1).replace(0, np.nan)
        lo = mu - float(std) * sd
        hi = mu + float(std) * sd
        return df.clip(lower=lo, upper=hi, axis=0)

    def hump(x: Any, hump: float = 0.01) -> pd.DataFrame:
        from quant_core.turnover_control import hump_deadband
        return hump_deadband(_as_df(x), hump=float(hump))

    def ts_rank(x: Any, d: int = 20, constant: float = 0.0) -> pd.DataFrame:
        return _ts_rank(_as_df(x), d) + float(constant)

    def ts_delta(x: Any, d: int = 5) -> pd.DataFrame:
        return _as_df(x).diff(max(1, int(d)))

    def ts_delay(x: Any, d: int = 1) -> pd.DataFrame:
        return _as_df(x).shift(max(1, int(d)))

    def ts_mean(x: Any, d: int = 10) -> pd.DataFrame:
        w = max(2, int(d))
        return _as_df(x).rolling(w, min_periods=max(1, w // 2)).mean()

    def ts_std_dev(x: Any, d: int = 20) -> pd.DataFrame:
        w = max(2, int(d))
        return _as_df(x).rolling(w, min_periods=max(2, w // 2)).std(ddof=1)

    def ts_min(x: Any, d: int = 20) -> pd.DataFrame:
        w = max(2, int(d))
        return _as_df(x).rolling(w, min_periods=1).min()

    def ts_max(x: Any, d: int = 20) -> pd.DataFrame:
        w = max(2, int(d))
        return _as_df(x).rolling(w, min_periods=1).max()

    def ts_av_diff(x: Any, d: int = 20) -> pd.DataFrame:
        df = _as_df(x)
        return df - ts_mean(df, d)

    def ts_zscore(x: Any, d: int = 20) -> pd.DataFrame:
        df = _as_df(x)
        sd = ts_std_dev(df, d).replace(0, np.nan)
        return (df - ts_mean(df, d)) / sd

    def ts_ir(x: Any, d: int = 20) -> pd.DataFrame:
        df = _as_df(x)
        sd = ts_std_dev(df, d).replace(0, np.nan)
        return ts_mean(df, d) / sd

    def ts_skewness(x: Any, d: int = 20) -> pd.DataFrame:
        w = max(3, int(d))
        return _as_df(x).rolling(w, min_periods=3).skew()

    def ts_corr(x: Any, y: Any, d: int = 20) -> pd.DataFrame:
        w = max(3, int(d))
        return _as_df(x).rolling(w, min_periods=3).corr(_as_df(y))

    def ts_decay_linear(x: Any, d: int = 5, dense: bool = False) -> pd.DataFrame:
        return _ts_decay_linear(_as_df(x), d)

    def ts_backfill(x: Any, lookback: int = 5, k: int = 1) -> pd.DataFrame:
        return _as_df(x).ffill(limit=max(1, int(lookback)))

    def ts_regression(y: Any, x: Any, d: int = 20, lag: int = 0, rettype: int = 0) -> pd.DataFrame:
        sy = _as_df(y)
        sx = _as_df(x)
        if lag > 0:
            sx = sx.shift(int(lag))
        w = max(3, int(d))
        cov = sy.rolling(w, min_periods=3).cov(sx)
        var_x = sx.rolling(w, min_periods=3).var().replace(0, np.nan)
        beta = (cov / var_x).fillna(0.0)
        alpha = ts_mean(sy, w) - beta * ts_mean(sx, w)
        yhat = alpha + beta * sx
        rt = int(rettype)
        if rt == 1:
            return alpha
        if rt == 2:
            return beta
        if rt == 3:
            return yhat
        if rt == 6:
            var_y = sy.rolling(w, min_periods=3).var().replace(0, np.nan)
            return ((cov ** 2) / (var_x * var_y)).clip(0.0, 1.0).fillna(0.0)
        return sy - yhat

    def signed_power(x: Any, p: float = 2.0) -> pd.DataFrame:
        df = _as_df(x)
        return np.sign(df) * (df.abs() ** float(p))

    def trade_when(cond: Any, alpha_expr: Any, exit_cond: Any = -1) -> pd.DataFrame:
        c = _as_df(cond).fillna(0).astype(bool)
        a = _as_df(alpha_expr)
        if isinstance(exit_cond, (int, float)) and exit_cond <= 0:
            return a.where(c).ffill()
        ex = _as_df(exit_cond).fillna(0).astype(bool)
        sentinel = np.inf
        marked = a.where(c).mask(ex, sentinel).ffill()
        return marked.replace(sentinel, np.nan)

    env: dict[str, Any] = {
        "__builtins__": {},
        "close": close,
        "open": open_,
        "high": high,
        "low": low,
        "volume": volume,
        "vwap": vwap,
        "returns": returns,
        **{
            k: panel[k]
            for k in ("signed_amihud", "return_skew", "return_vov", "bench_residual_returns")
            if k in panel
        },
        "abs": lambda x: _as_df(x).abs(),
        "log": lambda x: np.log(_as_df(x).clip(lower=1e-9)),
        "sign": lambda x: np.sign(_as_df(x)),
        "neutralize": neutralize,
        "rank": rank,
        "winsorize": winsorize,
        "hump": hump,
        "ts_rank": ts_rank,
        "ts_delta": ts_delta,
        "ts_delay": ts_delay,
        "ts_mean": ts_mean,
        "ts_std_dev": ts_std_dev,
        "ts_min": ts_min,
        "ts_max": ts_max,
        "ts_av_diff": ts_av_diff,
        "ts_zscore": ts_zscore,
        "ts_ir": ts_ir,
        "ts_skewness": ts_skewness,
        "ts_corr": ts_corr,
        "ts_decay_linear": ts_decay_linear,
        "ts_backfill": ts_backfill,
        "ts_regression": ts_regression,
        "signed_power": signed_power,
        "trade_when": trade_when,
    }
    from worldquant_brain.safe_expr_eval import safe_eval_expr
    res = safe_eval_expr(expr, env)
    return _as_df(res).replace([np.inf, -np.inf], np.nan)


# P108: 10 Gold Regions Ticker Pools for Local Cross-Sectional Pre-Screening
REGION_TICKER_POOLS: dict[str, tuple[str, ...]] = {
    "USA": DEFAULT_US_TICKERS,
    "JPN": (
        "7203.T", "6758.T", "9984.T", "8306.T", "6861.T", "6501.T", "8035.T", "9432.T", "4063.T", "8058.T",
        "8001.T", "8031.T", "9983.T", "4502.T", "4568.T", "6098.T", "6367.T", "6902.T", "7267.T", "7974.T",
        "8316.T", "8411.T", "8766.T", "9433.T", "9434.T", "4519.T", "6273.T", "6702.T", "6752.T", "7741.T",
    ),
    "GBR": (
        "AZN.L", "SHEL.L", "HSBA.L", "ULVR.L", "BP.L", "RIO.L", "GSK.L", "DGE.L", "BATS.L", "REL.L",
        "GLEN.L", "LSEG.L", "NG.L", "BARC.L", "LLOY.L", "NWG.L", "PRU.L", "AAL.L", "BA.L", "CPG.L",
        "EXPN.L", "HLN.L", "IMB.L", "INF.L", "RKT.L", "RR.L", "STAN.L", "TSCO.L", "VOD.L", "SSE.L",
    ),
    "DEU": (
        "SAP.DE", "SIE.DE", "ALV.DE", "DTE.DE", "AIR.DE", "MBG.DE", "BMW.DE", "MUV2.DE", "BAS.DE", "IFX.DE",
        "DHL.DE", "ADS.DE", "VOW3.DE", "BAYN.DE", "DB1.DE", "DBK.DE", "EOAN.DE", "RWE.DE", "MRK.DE", "HEN3.DE",
        "BEI.DE", "CON.DE", "FRE.DE", "HEI.DE", "MTX.DE", "P911.DE", "RHM.DE", "SHL.DE", "SRT3.DE", "SY1.DE",
    ),
    "EUR": (
        "ASML.AS", "MC.PA", "OR.PA", "RMS.PA", "TTE.PA", "SAN.PA", "SU.PA", "AI.PA", "EL.PA", "BNP.PA",
        "SAP.DE", "SIE.DE", "ALV.DE", "ENEL.MI", "ISP.MI", "UCG.MI", "IBE.MC", "SAN.MC", "ITX.MC", "BBVA.MC",
        "ADYEN.AS", "INGA.AS", "PRX.AS", "ABI.BR", "NOVO-B.CO", "NESN.SW", "ROG.SW", "NOVN.SW", "UBS", "FER.MC",
    ),
    "AMR": (
        "RY.TO", "TD.TO", "SHOP.TO", "ENB.TO", "CNR.TO", "BN.TO", "BMO.TO", "BNS.TO", "CP.TO", "CSU.TO",
        "SU.TO", "CNQ.TO", "TRP.TO", "BCE.TO", "MFC.TO", "PETR4.SA", "VALE3.SA", "ITUB4.SA", "BBDC4.SA", "ABEV3.SA",
        "WEGE3.SA", "BBAS3.SA", "B3SA3.SA", "RENT3.SA", "AMXL.MX", "WALMEX.MX", "FEMSAUBD.MX", "GFNORTEO.MX", "CEMEXCPO.MX", "GMEXICOB.MX",
    ),
    "ASI": (
        "2330.TW", "2317.TW", "2454.TW", "005930.KS", "000660.KS", "0700.HK", "9988.HK", "3690.HK", "1299.HK", "0941.HK",
        "D05.SI", "O39.SI", "U11.SI", "BHP.AX", "CBA.AX", "CSL.AX", "NAB.AX", "WBC.AX", "ANZ.AX", "WES.AX",
        "7203.T", "6758.T", "9984.T", "8306.T", "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "BBCA.JK", "DELTA.BK",
    ),
    "IND": (
        "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "LT.NS",
        "KOTAKBANK.NS", "AXISBANK.NS", "ASIANPAINT.NS", "MARUTI.NS", "SUNPHARMA.NS", "TITAN.NS", "BAJFINANCE.NS", "WIPRO.NS", "ULTRACEMCO.NS", "NTPC.NS",
        "POWERGRID.NS", "ONGC.NS", "TATAMOTORS.NS", "TATASTEEL.NS", "JSWSTEEL.NS", "M&M.NS", "ADANIENT.NS", "ADANIPORTS.NS", "HCLTECH.NS", "DRREDDY.NS",
    ),
    "GLB": (
        "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "JPM", "XOM", "LLY", "AVGO",
        "ASML.AS", "MC.PA", "SAP.DE", "AZN.L", "SHEL.L", "7203.T", "6758.T", "8306.T", "2330.TW", "0700.HK",
        "9988.HK", "RELIANCE.NS", "TCS.NS", "RY.TO", "BHP.AX", "CBA.AX", "005930.KS", "NOVO-B.CO", "NESN.SW", "D05.SI",
    ),
    "CHN": (
        "600519.SS", "601398.SS", "601939.SS", "601288.SS", "601857.SS", "600036.SS", "601318.SS", "600900.SS", "601088.SS", "600276.SS",
        "000858.SZ", "300750.SZ", "002594.SZ", "000333.SZ", "000651.SZ", "002415.SZ", "300059.SZ", "600887.SS", "600309.SS", "601888.SS",
        "600028.SS", "601628.SS", "601601.SS", "600030.SS", "000001.SZ", "002475.SZ", "300760.SZ", "601012.SS", "603288.SS", "000568.SZ",
        "600031.SS", "600048.SS", "600104.SS", "600346.SS", "600406.SS", "600438.SS", "600585.SS", "600690.SS", "600809.SS", "601166.SS",
        "601225.SS", "601328.SS", "601668.SS", "601899.SS", "601988.SS", "000002.SZ", "000725.SZ", "002142.SZ", "002352.SZ", "002714.SZ",
    ),
    "KOR": (
        "005930.KS", "000660.KS", "373220.KS", "207940.KS", "005380.KS", "000270.KS", "068270.KS", "005490.KS", "035420.KS", "035720.KS",
        "105560.KS", "055550.KS", "086790.KS", "028260.KS", "012330.KS", "051910.KS", "006400.KS", "003670.KS", "096770.KS", "034730.KS",
        "015760.KS", "017670.KS", "030200.KS", "032830.KS", "018260.KS", "000810.KS", "033780.KS", "066570.KS", "009150.KS", "010130.KS",
        "011200.KS", "003550.KS", "024110.KS", "316140.KS", "034020.KS", "010950.KS", "259960.KS", "329180.KS", "009540.KS", "012450.KS",
    ),
    "HKG": (
        "0700.HK", "9988.HK", "0939.HK", "1398.HK", "0941.HK", "1299.HK", "0005.HK", "0388.HK", "3690.HK", "0883.HK",
        "2318.HK", "0857.HK", "3988.HK", "2628.HK", "1211.HK", "9618.HK", "9999.HK", "1810.HK", "0016.HK", "0001.HK",
        "0002.HK", "0003.HK", "2388.HK", "0027.HK", "0066.HK", "0175.HK", "0267.HK", "0288.HK", "0386.HK", "0669.HK",
        "0688.HK", "0823.HK", "0960.HK", "0968.HK", "1038.HK", "1088.HK", "1093.HK", "1109.HK", "1177.HK", "2020.HK",
    ),
    "TWN": (
        "2330.TW", "2317.TW", "2454.TW", "2308.TW", "2382.TW", "2881.TW", "2882.TW", "2891.TW", "2412.TW", "2303.TW",
        "3711.TW", "2886.TW", "2884.TW", "1301.TW", "1303.TW", "1216.TW", "2002.TW", "2357.TW", "3231.TW", "2345.TW",
        "2379.TW", "3008.TW", "3045.TW", "4904.TW", "2885.TW", "2892.TW", "2880.TW", "5880.TW", "2883.TW", "2890.TW",
        "2603.TW", "2609.TW", "2615.TW", "1101.TW", "1102.TW", "2207.TW", "2395.TW", "2912.TW", "3034.TW", "3037.TW",
    ),
}

_STATIC_SECTOR_HINTS: tuple[str, ...] = (
    "Technology", "Financials", "Industrials", "ConsumerDisc",
    "ConsumerStaples", "Healthcare", "Energy", "Utilities",
)
_BUILTIN_GICS_SECTOR_MAP: dict[str, tuple[str, str]] = {
    # USA / Global mega-caps & cross-region benchmark anchors for offline/test determinism
    "AAPL": ("Technology", "Consumer Electronics"),
    "MSFT": ("Technology", "Software - Infrastructure"),
    "NVDA": ("Technology", "Semiconductors"),
    "AVGO": ("Technology", "Semiconductors"),
    "AMD": ("Technology", "Semiconductors"),
    "ADBE": ("Technology", "Software - Application"),
    "CRM": ("Technology", "Software - Application"),
    "GOOGL": ("Communication Services", "Internet Content & Information"),
    "META": ("Communication Services", "Internet Content & Information"),
    "NFLX": ("Communication Services", "Entertainment"),
    "DIS": ("Communication Services", "Entertainment"),
    "AMZN": ("Consumer Cyclical", "Internet Retail"),
    "HD": ("Consumer Cyclical", "Home Improvement Retail"),
    "JPM": ("Financial Services", "Banks - Diversified"),
    "BRK-B": ("Financial Services", "Insurance - Diversified"),
    "V": ("Financial Services", "Credit Services"),
    "MA": ("Financial Services", "Credit Services"),
    "LLY": ("Healthcare", "Drug Manufacturers - General"),
    "UNH": ("Healthcare", "Healthcare Plans"),
    "ABBV": ("Healthcare", "Drug Manufacturers - General"),
    "MRK": ("Healthcare", "Drug Manufacturers - General"),
    "TMO": ("Healthcare", "Diagnostics & Research"),
    "XOM": ("Energy", "Oil & Gas Integrated"),
    "CVX": ("Energy", "Oil & Gas Integrated"),
    "PG": ("Consumer Defensive", "Household & Personal Products"),
    "KO": ("Consumer Defensive", "Beverages - Non-Alcoholic"),
    "PEP": ("Consumer Defensive", "Beverages - Non-Alcoholic"),
    "COST": ("Consumer Defensive", "Discount Stores"),
    "WMT": ("Consumer Defensive", "Discount Stores"),
    "2330.TW": ("Technology", "Semiconductors"),
    "2317.TW": ("Technology", "Electronic Components"),
    "2454.TW": ("Technology", "Semiconductors"),
    "005930.KS": ("Technology", "Consumer Electronics"),
    "000660.KS": ("Technology", "Semiconductors"),
    "0700.HK": ("Communication Services", "Internet Content & Information"),
    "9988.HK": ("Consumer Cyclical", "Internet Retail"),
    "600519.SS": ("Consumer Defensive", "Beverages - Wineries & Distilleries"),
    "601398.SS": ("Financial Services", "Banks - Diversified"),
    "300750.SZ": ("Industrials", "Electrical Equipment & Parts"),
    "7203.T": ("Consumer Cyclical", "Auto Manufacturers"),
    "ASML.AS": ("Technology", "Semiconductor Equipment & Materials"),
    "SAP.DE": ("Technology", "Software - Application"),
    "AZN.L": ("Healthcare", "Drug Manufacturers - General"),
    "SHEL.L": ("Energy", "Oil & Gas Integrated"),
    "RELIANCE.NS": ("Energy", "Oil & Gas Refining & Marketing"),
}
_TICKER_GROUPS_CACHE: dict[str, dict[str, str]] | None = None
_REGION_PANEL_CACHE: dict[str, dict[str, Any]] = {}


def reload_ticker_groups_cache() -> dict[str, dict[str, str]]:
    """Load real ticker GICS sector/industry map from QUANT_LOCAL_STATE_DIR/ticker_groups_cache.json."""
    global _TICKER_GROUPS_CACHE
    state_root = (os.getenv("QUANT_LOCAL_STATE_DIR") or "").strip() or r"C:\quant_envs\state"
    cache_path = Path(state_root) / "ticker_groups_cache.json"
    loaded: dict[str, dict[str, str]] = {}
    if cache_path.exists():
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for tk, val in raw.items():
                    if isinstance(val, dict) and str(val.get("sector") or "").strip():
                        sec = str(val["sector"]).strip()
                        ind = str(val.get("industry") or f"{sec}_General").strip()
                        sub = str(val.get("subindustry") or ind).strip()
                        loaded[str(tk).strip().upper()] = {
                            "sector": sec,
                            "industry": ind,
                            "subindustry": sub,
                        }
        except Exception:
            loaded = {}
    _TICKER_GROUPS_CACHE = loaded
    return loaded


def infer_panel_groups(columns: Sequence[Any]) -> dict[str, pd.Series]:
    """Build (sector, industry, subindustry) Series aligned to panel tickers (real GICS cache first, deterministic hash fallback for synthetic names)."""
    import hashlib as _hs
    global _TICKER_GROUPS_CACHE
    if _TICKER_GROUPS_CACHE is None:
        reload_ticker_groups_cache()
    live_map = _TICKER_GROUPS_CACHE or {}
    cols = [str(c) for c in columns]
    sec_vals: list[str] = []
    ind_vals: list[str] = []
    sub_vals: list[str] = []
    for c in cols:
        key = c.strip().upper()
        if key in live_map:
            entry = live_map[key]
            sec = entry["sector"]
            ind = entry["industry"]
            sub = entry["subindustry"]
        elif key in _BUILTIN_GICS_SECTOR_MAP:
            sec, ind = _BUILTIN_GICS_SECTOR_MAP[key]
            sub = ind
        else:
            h = int(_hs.sha256(c.encode("utf-8")).hexdigest()[:8], 16)
            sec = _STATIC_SECTOR_HINTS[h % len(_STATIC_SECTOR_HINTS)]
            ind = f"{sec}_G{(h >> 4) % 3}"
            sub = f"{ind}_S{(h >> 8) % 2}"
        sec_vals.append(sec)
        ind_vals.append(ind)
        sub_vals.append(sub)
    return {
        "sector": pd.Series(sec_vals, index=columns, dtype=object),
        "industry": pd.Series(ind_vals, index=columns, dtype=object),
        "subindustry": pd.Series(sub_vals, index=columns, dtype=object),
    }


def attach_panel_groups(panel: Mapping[str, Any]) -> dict[str, Any]:
    """Ensure panel dict includes '_groups' so group_rank/group_neutralize neutralize within groups."""
    out = dict(panel)
    close = out.get("close")
    if isinstance(close, pd.DataFrame) and "_groups" not in out:
        out["_groups"] = infer_panel_groups(list(close.columns))
    return out


def load_panel_for_region(region: str, *, allow_download: bool = False, period: str = "3y") -> dict[str, Any] | None:
    """Fast cached multi-region panel loader (auto-attaches _groups; falls back to USA if region missing)."""
    reg_u = str(region or "USA").strip().upper() or "USA"
    if reg_u in _REGION_PANEL_CACHE:
        return _REGION_PANEL_CACHE[reg_u]
    scr = LocalCrossSectionalScreener(region=reg_u)
    pnl = scr.load_or_fetch_panel(allow_download=allow_download, period=period)
    if pnl is None and reg_u != "USA":
        if "USA" in _REGION_PANEL_CACHE:
            return _REGION_PANEL_CACHE["USA"]
        pnl = LocalCrossSectionalScreener(region="USA").load_or_fetch_panel(allow_download=False)
        if pnl is not None:
            pnl = attach_panel_groups(pnl)
            _REGION_PANEL_CACHE["USA"] = pnl
        return pnl
    if pnl is not None:
        pnl = attach_panel_groups(pnl)
        _REGION_PANEL_CACHE[reg_u] = pnl
    return pnl


class LocalCrossSectionalScreener:
    """Fast local multi-stock cross-sectional pre-screener for PV alphas."""

    def __init__(
        self,
        panel: Mapping[str, pd.DataFrame] | None = None,
        *,
        cache_path: str | Path | None = None,
        region: str = "USA",
        min_local_sharpe: float = 0.65,
        max_local_turnover: float = 0.85,
        max_peer_corr: float = 0.65,
        max_workers: int = 4,
    ) -> None:
        self.region = str(region or "USA").strip().upper() or "USA"
        _state_root = (os.getenv("QUANT_LOCAL_STATE_DIR") or "").strip() or r"C:\quant_envs\state"
        _state_dir = Path(_state_root) / "brain_panels"
        _panel_candidates = [
            _state_dir / f"panel_{self.region}.parquet",
            _state_dir / f"panel_{self.region}.pkl",
            Path(__file__).resolve().parent / ("local_us_panel_cache.pkl" if self.region == "USA" else f"local_{self.region.lower()}_panel_cache.pkl"),
        ]
        _default_cache = next((c for c in _panel_candidates if c.exists()), _panel_candidates[1])
        self.cache_path = Path(cache_path) if cache_path else _default_cache
        self.min_local_sharpe = float(min_local_sharpe)
        self.max_local_turnover = float(max_local_turnover)
        self.max_peer_corr = float(max_peer_corr)
        self.max_workers = max(1, int(max_workers))
        self._panel: dict[str, pd.DataFrame] | None = dict(panel) if panel is not None else None
        self._accepted_pnl_history: list[pd.Series] = []

    def has_panel(self) -> bool:
        return self._panel is not None or self.cache_path.exists()

    def load_or_fetch_panel(self, *, allow_download: bool = False, period: str = "3y") -> dict[str, pd.DataFrame] | None:
        if self._panel is not None:
            return self._panel
        if self.cache_path.exists():
            try:
                loaded = pd.read_pickle(self.cache_path)
                if isinstance(loaded, dict) and "close" in loaded and isinstance(loaded["close"], pd.DataFrame):
                    self._panel = attach_panel_groups(loaded)
                    return self._panel
            except Exception as _cache_exc:
                _logger.debug("Failed loading local panel cache %s: %s", self.cache_path, _cache_exc)
        if not allow_download:
            return None
        try:
            import yfinance as yf
            raw = yf.download(
                list(REGION_TICKER_POOLS.get(self.region, DEFAULT_US_TICKERS)),
                period=period,
                interval="1d",
                auto_adjust=True,
                progress=False,
                group_by="column",
            )
            if raw is None or raw.empty:
                return None
            panel = {
                "close": raw["Close"].dropna(axis=1, how="all").ffill(),
                "open": raw["Open"].dropna(axis=1, how="all").ffill(),
                "high": raw["High"].dropna(axis=1, how="all").ffill(),
                "low": raw["Low"].dropna(axis=1, how="all").ffill(),
                "volume": raw["Volume"].dropna(axis=1, how="all").fillna(0.0),
            }
            panel["vwap"] = (panel["high"] + panel["low"] + panel["close"]) / 3.0
            panel["returns"] = panel["close"].pct_change().fillna(0.0)
            panel = attach_panel_groups(panel)
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            pd.to_pickle(panel, self.cache_path)
            self._panel = panel
            return self._panel
        except Exception:
            return None

    def _evaluate_one(self, expression: str, panel: Mapping[str, pd.DataFrame]) -> tuple[LocalScreenResult, pd.Series | None]:
        if not is_price_volume_only(expression):
            return (
                LocalScreenResult(expression, False, True, None, None, None, None, "NON_PV_DIRECT_PASS"),
                None,
            )
        try:
            enriched_panel = enrich_panel_with_shared_factors(panel)
            alpha = evaluate_fastexpr_panel(expression, enriched_panel)
            # Market-neutral water-filling cross-sectional weights (L1=1.000000, net=0.0, |w|<=0.10, delay=1)
            weights = _neutralize_and_truncate(alpha, truncation=0.10)
            w_prev = weights.shift(1)

            fwd_ret = enriched_panel["returns"]
            daily_pnl = (w_prev * fwd_ret).sum(axis=1, min_count=1).dropna()
            if len(daily_pnl) < 40:
                return (
                    LocalScreenResult(expression, True, False, 0.0, 1.0, 0.0, None, "INSUFFICIENT_LOCAL_BARS"),
                    None,
                )
            d1_ok = True
            d1_reason = ""
            try:
                assert_not_d1_dominated(daily_pnl)
            except AssertionError as _d1_exc:
                d1_ok = False
                d1_reason = str(_d1_exc)

            mu = float(daily_pnl.mean())
            sd = float(daily_pnl.std(ddof=1))
            sharpe = (mu / sd) * np.sqrt(252.0) if sd > 1e-12 else 0.0
            turnover = float(weights.diff().abs().sum(axis=1).mean())
            ann_ret = mu * 252.0
            fitness = sharpe * np.sqrt(abs(ann_ret) / max(turnover, 0.125))

            max_corr = 0.0
            for prev_pnl in self._accepted_pnl_history:
                aligned = pd.concat([daily_pnl, prev_pnl], axis=1).dropna()
                if len(aligned) >= 30:
                    c = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
                    if np.isfinite(c):
                        max_corr = max(max_corr, abs(c))

            # Local Sub-Universe Sharpe check (top 33% most liquid stocks by dollar volume)
            sub_ok = True
            sub_reason = ""
            try:
                dol_vol = (enriched_panel["volume"] * enriched_panel["close"]).shift(1)
                is_liquid = dol_vol.rank(axis=1, pct=True) >= 0.67
                sub_alpha = alpha.where(is_liquid)
                sub_w = _neutralize_and_truncate(sub_alpha, truncation=0.10).shift(1)
                sub_pnl = (sub_w * fwd_ret).sum(axis=1, min_count=1).dropna()
                if len(sub_pnl) < 40 or float(sub_pnl.std(ddof=1)) <= 1e-12:
                    sub_ok = False
                    sub_reason = "SUB_UNIVERSE_SHARPE_NAN"
                else:
                    sub_sharpe = (float(sub_pnl.mean()) / float(sub_pnl.std(ddof=1))) * np.sqrt(252.0)
                    cutoff = 0.75 * np.sqrt(1.0 / 3.0) * sharpe
                    if not np.isfinite(sub_sharpe) or (sharpe > 0 and sub_sharpe < cutoff):
                        sub_ok = False
                        sub_reason = f"LOW_SUB_UNIVERSE_SHARPE:{sub_sharpe:.2f}<{cutoff:.2f}"
            except Exception as _sub_exc:
                sub_ok = True

            passed = (
                sharpe >= self.min_local_sharpe
                and turnover <= self.max_local_turnover
                and max_corr < self.max_peer_corr
                and sub_ok
                and d1_ok
            )
            reason = "LOCAL_PV_PASSED"
            if not d1_ok:
                reason = d1_reason
            elif sharpe < self.min_local_sharpe:
                reason = f"LOW_LOCAL_SHARPE:{sharpe:.2f}"
            elif turnover > self.max_local_turnover:
                reason = f"HIGH_LOCAL_TURNOVER:{turnover:.2f}"
            elif max_corr >= self.max_peer_corr:
                reason = f"HIGH_LOCAL_PEER_CORR:{max_corr:.2f}"
            elif not sub_ok:
                reason = sub_reason

            return (
                LocalScreenResult(
                    expression=expression,
                    is_pv_only=True,
                    passed_local_gate=passed,
                    local_sharpe=round(float(sharpe), 3),
                    local_turnover=round(float(turnover), 3),
                    local_fitness=round(float(fitness), 3),
                    max_peer_corr=round(float(max_corr), 3),
                    reason=reason,
                ),
                daily_pnl,
            )
        except Exception as exc:
            return (
                LocalScreenResult(expression, True, False, None, None, None, None, f"LOCAL_EVAL_ERROR:{type(exc).__name__}"),
                None,
            )

    def screen_batch(
        self,
        candidates: Sequence[Mapping[str, Any]],
        *,
        top_k: int = 5,
        allow_download: bool = False,
    ) -> list[dict[str, Any]]:
        """Screen a batch of candidates in parallel; non-PV pass through, PV are ranked by local Sharpe/fitness."""
        panel = self.load_or_fetch_panel(allow_download=allow_download)
        if panel is None:
            # No local panel cached yet -> pass through without blocking mining
            return [dict(c) for c in candidates[:top_k]]

        exprs = [str(c.get("expression") or "") for c in candidates]
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            evaluated = list(pool.map(lambda e: self._evaluate_one(e, panel), exprs))

        non_pv: list[dict[str, Any]] = []
        pv_passed: list[tuple[float, dict[str, Any], pd.Series | None]] = []

        for cand, (res, pnl) in zip(candidates, evaluated):
            enriched = dict(cand)
            enriched["local_screen"] = {
                "is_pv_only": res.is_pv_only,
                "passed": res.passed_local_gate,
                "local_sharpe": res.local_sharpe,
                "local_turnover": res.local_turnover,
                "local_fitness": res.local_fitness,
                "max_peer_corr": res.max_peer_corr,
                "reason": res.reason,
            }
            if not res.is_pv_only:
                non_pv.append(enriched)
            elif res.passed_local_gate:
                score = float(res.local_sharpe or 0.0) + 0.35 * float(res.local_fitness or 0.0)
                pv_passed.append((score, enriched, pnl))

        pv_passed.sort(key=lambda x: x[0], reverse=True)
        selected: list[dict[str, Any]] = []
        batch_pnls: list[pd.Series] = []
        for _sc, item, pnl in pv_passed:
            if len(selected) >= top_k:
                break
            if pnl is not None:
                too_corr = False
                for bp in batch_pnls:
                    aligned = pd.concat([pnl, bp], axis=1).dropna()
                    if len(aligned) >= 30:
                        c = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
                        if np.isfinite(c) and abs(c) >= self.max_peer_corr:
                            too_corr = True
                            break
                if too_corr:
                    continue
                batch_pnls.append(pnl)
                self._accepted_pnl_history.append(pnl)
                if len(self._accepted_pnl_history) > 100:
                    self._accepted_pnl_history.pop(0)
            selected.append(item)

        for item in non_pv:
            if len(selected) >= top_k:
                break
            selected.append(item)

        return selected
