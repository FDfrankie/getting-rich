#!/usr/bin/env python3
"""Build per-region local OHLCV panel caches (worldquant_brain/local_{region}_panel_cache.pkl) for all 10 Gold regions."""
from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from worldquant_brain.local_cs_screener import DEFAULT_US_TICKERS

REGIONAL_TICKERS: dict[str, list[str]] = {
    "USA": list(DEFAULT_US_TICKERS),
    "JPN": ["7203.T", "6758.T", "9984.T", "8306.T", "6861.T", "8035.T", "9432.T", "6501.T", "4063.T", "7974.T", "6098.T", "4502.T", "6367.T", "7741.T", "8058.T"],
    "GBR": ["AZN.L", "SHEL.L", "HSBA.L", "ULVR.L", "BP.L", "GSK.L", "RIO.L", "DGE.L", "REL.L", "BARC.L", "LLOY.L", "NG.L", "BATS.L", "LSEG.L", "GLEN.L"],
    "DEU": ["SAP.DE", "SIE.DE", "ALV.DE", "DTE.DE", "AIR.DE", "MBG.DE", "BMW.DE", "BAS.DE", "IFX.DE", "MUV2.DE", "DHL.DE", "ADS.DE", "RHM.DE", "DB1.DE", "VOW3.DE"],
    "EUR": ["ASML.AS", "MC.PA", "OR.PA", "TTE.PA", "SAN.PA", "SU.PA", "SAP.DE", "SIE.DE", "ENEL.MI", "IBE.MC", "AIR.PA", "BNP.PA", "AI.PA", "INGA.AS", "ISP.MI"],
    "AMR": ["RY.TO", "TD.TO", "SHOP.TO", "ENB.TO", "CNQ.TO", "BMO.TO", "BNS.TO", "CP.TO", "ITUB", "VALE", "PBR", "MELI", "AMX", "NU", "ABEV"],
    "ASI": ["2330.TW", "005930.KS", "0700.HK", "9988.HK", "000660.KS", "1299.HK", "D05.SI", "BHP.AX", "CBA.AX", "CSL.AX", "2317.TW", "2454.TW", "0388.HK", "O39.SI", "NAB.AX"],
    "IND": ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS", "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "LT.NS", "KOTAKBANK.NS", "AXISBANK.NS", "BAJFINANCE.NS", "MARUTI.NS", "SUNPHARMA.NS"],
    "CHN": ["600519.SS", "601318.SS", "600036.SS", "000858.SZ", "300750.SZ", "002594.SZ", "601899.SS", "600900.SS", "000333.SZ", "601012.SS", "601398.SS", "600028.SS", "000001.SZ", "601857.SS", "002415.SZ"],
    "GLB": ["AAPL", "MSFT", "NVDA", "7203.T", "ASML.AS", "AZN.L", "SAP.DE", "2330.TW", "RELIANCE.NS", "RY.TO", "0700.HK", "MC.PA", "BHP.AX", "600519.SS", "MELI"],
}


def build_all(period: str = "3y") -> None:
    import yfinance as yf

    out_dir = BASE_DIR / "worldquant_brain"
    out_dir.mkdir(parents=True, exist_ok=True)
    for region, tickers in REGIONAL_TICKERS.items():
        raw = yf.download(tickers, period=period, interval="1d", auto_adjust=True, progress=False, group_by="column")
        if raw is None or raw.empty:
            print(f"[SKIP] {region}: empty download")
            continue
        panel = {
            "close": raw["Close"].dropna(axis=1, how="all").ffill(limit=2),
            "open": raw["Open"].dropna(axis=1, how="all").ffill(limit=2),
            "high": raw["High"].dropna(axis=1, how="all").ffill(limit=2),
            "low": raw["Low"].dropna(axis=1, how="all").ffill(limit=2),
            "volume": raw["Volume"].dropna(axis=1, how="all").fillna(0.0),
        }
        panel["vwap"] = (panel["high"] + panel["low"] + panel["close"]) / 3.0
        panel["returns"] = panel["close"].pct_change().fillna(0.0)
        fname = "local_us_panel_cache.pkl" if region == "USA" else f"local_{region.lower()}_panel_cache.pkl"
        out_path = out_dir / fname
        pd.to_pickle(panel, out_path)
        print(f"[OK] {region}: {panel['close'].shape} -> {out_path.name}")


if __name__ == "__main__":
    build_all()
