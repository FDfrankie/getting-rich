#!/usr/bin/env python3
"""Build 10-region local equity OHLCV panel caches for offline BRAIN prescreening.

Outputs to: C:\\quant_envs\\state\\brain_panels\\panel_{REGION}.pkl
(kept outside Google Drive sync folder).
"""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REGIONAL_TICKERS: dict[str, list[str]] = {
    "USA": ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "BRK-B", "LLY", "AVGO", "JPM", "XOM", "UNH", "V", "MA", "PG", "COST", "HD", "ABBV", "MRK", "CVX", "PEP", "KO", "ADBE", "CRM", "NFLX", "AMD", "TMO", "ACN", "WMT", "DIS"],
    "JPN": ["7203.T", "6758.T", "8306.T", "9984.T", "6861.T", "8035.T", "9432.T", "8316.T", "6098.T", "4063.T", "7974.T", "8058.T", "8001.T", "6501.T", "9983.T", "4502.T", "4568.T", "6367.T", "7267.T", "8766.T"],
    "GBR": ["AZN.L", "SHEL.L", "HSBA.L", "ULVR.L", "BP.L", "RIO.L", "GSK.L", "DGE.L", "BATS.L", "REL.L", "LSEG.L", "NG.L", "GLEN.L", "BARC.L", "LLOY.L", "VOD.L", "BA.L", "RKT.L", "CPG.L", "PRU.L"],
    "DEU": ["SAP.DE", "SIE.DE", "ALV.DE", "DTE.DE", "AIR.DE", "MBG.DE", "MUV2.DE", "BMW.DE", "BAS.DE", "IFX.DE", "DHL.DE", "VOW3.DE", "ADS.DE", "DB1.DE", "DBK.DE", "RWE.DE", "EOAN.DE", "BAYN.DE", "HEN3.DE", "MRK.DE"],
    "EUR": ["MC.PA", "OR.PA", "ASML.AS", "RMS.PA", "TTE.PA", "SAN.PA", "AI.PA", "SU.PA", "EL.PA", "BNP.PA", "SAP.DE", "SIE.DE", "NESN.SW", "ROG.SW", "NOVN.SW", "ITX.MC", "SAN.MC", "ENEL.MI", "ISP.MI", "INGA.AS"],
    "IND": ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS", "LT.NS", "AXISBANK.NS", "ASIANPAINT.NS", "MARUTI.NS", "SUNPHARMA.NS", "TITAN.NS", "BAJFINANCE.NS", "WIPRO.NS", "ULTRACEMCO.NS", "NTPC.NS"],
    "CHN": ["600519.SS", "601318.SS", "600036.SS", "601398.SS", "601939.SS", "601288.SS", "600900.SS", "601857.SS", "600028.SS", "601088.SS", "000858.SZ", "000333.SZ", "300750.SZ", "002594.SZ", "000651.SZ", "002415.SZ", "300059.SZ", "000001.SZ", "600276.SS", "601888.SS"],
    "ASI": ["0700.HK", "9988.HK", "1299.HK", "0005.HK", "0941.HK", "2330.TW", "2317.TW", "2454.TW", "005930.KS", "000660.KS", "BHP.AX", "CBA.AX", "CSL.AX", "NAB.AX", "WBC.AX", "D05.SI", "O39.SI", "U11.SI"],
    "AMR": ["AAPL", "MSFT", "NVDA", "JPM", "XOM", "RY.TO", "TD.TO", "SHOP.TO", "ENB.TO", "CNQ.TO", "VALE", "PBR", "ITUB", "NU", "AMX", "WALMEX.MX", "FEMSAUBD.MX", "BNS.TO", "BMO.TO", "CP.TO"],
}
REGIONAL_TICKERS["GLB"] = (
    REGIONAL_TICKERS["USA"][:8]
    + REGIONAL_TICKERS["JPN"][:5]
    + REGIONAL_TICKERS["EUR"][:5]
    + REGIONAL_TICKERS["GBR"][:4]
    + REGIONAL_TICKERS["IND"][:4]
    + REGIONAL_TICKERS["CHN"][:4]
)


def build_region_panel(region: str, tickers: list[str], period: str = "3y") -> dict[str, pd.DataFrame] | None:
    import yfinance as yf

    df = yf.download(tickers, period=period, interval="1d", auto_adjust=True, progress=False, threads=True)
    if df is None or df.empty:
        return None
    fields = {}
    for col_src, col_dst in [("Open", "open"), ("High", "high"), ("Low", "low"), ("Close", "close"), ("Volume", "volume")]:
        if isinstance(df.columns, pd.MultiIndex) and col_src in df.columns.get_level_values(0):
            sub = df[col_src].copy()
        elif col_src in df.columns:
            sub = df[[col_src]].copy()
        else:
            continue
        sub = sub.ffill(limit=2).dropna(axis=1, how="all")
        fields[col_dst] = sub.astype(np.float64)
    if "close" not in fields or fields["close"].shape[1] < 5:
        return None
    close = fields["close"]
    fields["returns"] = close.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if all(k in fields for k in ("high", "low", "close")):
        fields["vwap"] = (fields["high"] + fields["low"] + fields["close"]) / 3.0
    else:
        fields["vwap"] = close.copy()
    # P111: include adv20 field for 0-API local PV prescreening parity
    if "volume" in fields:
        fields["adv20"] = fields["volume"].rolling(20, min_periods=5).mean().ffill().fillna(0.0)
    return fields


def main() -> int:
    state_dir = Path(os.getenv("QUANT_LOCAL_STATE_DIR", r"C:\quant_envs\state"))
    out_dir = state_dir / "brain_panels"
    out_dir.mkdir(parents=True, exist_ok=True)
    built = 0
    for region, tickers in REGIONAL_TICKERS.items():
        try:
            panel = build_region_panel(region, tickers)
            if not panel:
                print(f"[WARN] {region}: empty panel skipped")
                continue
            out_path = out_dir / f"panel_{region}.pkl"
            with out_path.open("wb") as f:
                pickle.dump(panel, f, protocol=pickle.HIGHEST_PROTOCOL)
            rows, cols = panel["close"].shape
            print(f"[OK] {region}: shape=({rows}, {cols}) -> {out_path}")
            built += 1
        except Exception as exc:
            print(f"[ERR] {region}: {exc}", file=sys.stderr)
    print(f"DONE: built {built}/{len(REGIONAL_TICKERS)} regional panels")
    return 0 if built > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
