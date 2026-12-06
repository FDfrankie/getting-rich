"""Build 10-region liquid equity panel caches using yfinance.

Saves panel_{REGION}.pkl to C:\\quant_envs\\state\\brain_panels\\ for:
USA, JPN, AMR, GBR, EUR, DEU, ASI, IND, GLB, CHN.
"""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf

STATE_DIR = Path(os.environ.get("QUANT_LOCAL_STATE_DIR", r"C:\quant_envs\state"))
PANEL_DIR = STATE_DIR / "brain_panels"

REGION_TICKERS: dict[str, list[tuple[str, str]]] = {
    "USA": [
        ("AAPL", "Technology"), ("MSFT", "Technology"), ("NVDA", "Technology"), ("GOOGL", "Communication"),
        ("AMZN", "Consumer"), ("META", "Communication"), ("BRK-B", "Financials"), ("LLY", "Healthcare"),
        ("AVGO", "Technology"), ("JPM", "Financials"), ("V", "Financials"), ("UNH", "Healthcare"),
        ("XOM", "Energy"), ("MA", "Financials"), ("PG", "Consumer"), ("COST", "Consumer"),
        ("HD", "Consumer"), ("JNJ", "Healthcare"), ("MRK", "Healthcare"), ("ABBV", "Healthcare"),
        ("CVX", "Energy"), ("BAC", "Financials"), ("KO", "Consumer"), ("PEP", "Consumer"),
        ("ORCL", "Technology"), ("AMD", "Technology"), ("ADBE", "Technology"), ("CRM", "Technology"),
        ("CSCO", "Technology"), ("ACN", "Technology"), ("TMO", "Healthcare"), ("ABT", "Healthcare"),
        ("WMT", "Consumer"), ("MCD", "Consumer"), ("DIS", "Communication"), ("NFLX", "Communication"),
        ("VZ", "Communication"), ("T", "Communication"), ("INTC", "Technology"), ("QCOM", "Technology"),
        ("TXN", "Technology"), ("CAT", "Industrials"), ("GE", "Industrials"), ("HON", "Industrials"),
        ("UPS", "Industrials"), ("BA", "Industrials"), ("NEE", "Utilities"), ("LOW", "Consumer"),
    ],
    "JPN": [
        ("7203.T", "Consumer"), ("6758.T", "Technology"), ("9984.T", "Communication"), ("8306.T", "Financials"),
        ("6861.T", "Technology"), ("8035.T", "Technology"), ("9432.T", "Communication"), ("6501.T", "Industrials"),
        ("7974.T", "Communication"), ("4063.T", "Materials"), ("8316.T", "Financials"), ("8411.T", "Financials"),
        ("7267.T", "Consumer"), ("6367.T", "Industrials"), ("4502.T", "Healthcare"), ("4503.T", "Healthcare"),
        ("4568.T", "Healthcare"), ("6098.T", "Industrials"), ("8058.T", "Industrials"), ("8001.T", "Industrials"),
        ("8031.T", "Industrials"), ("9983.T", "Consumer"), ("2914.T", "Consumer"), ("3382.T", "Consumer"),
        ("4452.T", "Consumer"), ("4901.T", "Technology"), ("5108.T", "Consumer"), ("5401.T", "Materials"),
        ("6273.T", "Industrials"), ("6594.T", "Industrials"), ("6702.T", "Technology"), ("6752.T", "Technology"),
        ("6902.T", "Consumer"), ("6954.T", "Industrials"), ("6981.T", "Technology"), ("7741.T", "Healthcare"),
        ("7751.T", "Technology"), ("8766.T", "Financials"), ("8801.T", "RealEstate"), ("9020.T", "Industrials"),
        ("9022.T", "Industrials"), ("9433.T", "Communication"), ("9434.T", "Communication"), ("4661.T", "Consumer"),
    ],
    "AMR": [
        ("RY.TO", "Financials"), ("TD.TO", "Financials"), ("SHOP.TO", "Technology"), ("ENB.TO", "Energy"),
        ("CP.TO", "Industrials"), ("CNR.TO", "Industrials"), ("BMO.TO", "Financials"), ("BNS.TO", "Financials"),
        ("CNQ.TO", "Energy"), ("SU.TO", "Energy"), ("TRP.TO", "Energy"), ("BCE.TO", "Communication"),
        ("CM.TO", "Financials"), ("MFC.TO", "Financials"), ("ATD.TO", "Consumer"), ("CSU.TO", "Technology"),
        ("ABX.TO", "Materials"), ("NEM", "Materials"), ("VALE", "Materials"), ("PBR", "Energy"),
        ("ITUB", "Financials"), ("BBD", "Industrials"), ("NU", "Financials"), ("MELI", "Consumer"),
        ("AMX", "Communication"), ("FMX", "Consumer"), ("WALMEX.MX", "Consumer"), ("GFNORTEO.MX", "Financials"),
        ("GMEXICOB.MX", "Materials"), ("CEMEXCPO.MX", "Materials"), ("SQM", "Materials"), ("BSBR", "Financials"),
        ("EC", "Energy"), ("BAP", "Financials"), ("GGAL", "Financials"), ("YPF", "Energy"),
        ("TRI.TO", "Industrials"), ("WCN.TO", "Industrials"), ("FTS.TO", "Utilities"), ("SLF.TO", "Financials"),
    ],
    "GBR": [
        ("AZN.L", "Healthcare"), ("SHEL.L", "Energy"), ("HSBA.L", "Financials"), ("ULVR.L", "Consumer"),
        ("BP.L", "Energy"), ("GSK.L", "Healthcare"), ("RIO.L", "Materials"), ("BATS.L", "Consumer"),
        ("DGE.L", "Consumer"), ("REL.L", "Industrials"), ("LSEG.L", "Financials"), ("NG.L", "Utilities"),
        ("BA.L", "Industrials"), ("GLEN.L", "Materials"), ("BARC.L", "Financials"), ("LLOY.L", "Financials"),
        ("NWG.L", "Financials"), ("PRU.L", "Financials"), ("STAN.L", "Financials"), ("VOD.L", "Communication"),
        ("BT-A.L", "Communication"), ("TSCO.L", "Consumer"), ("SBRY.L", "Consumer"), ("RKT.L", "Consumer"),
        ("CPG.L", "Consumer"), ("EXPN.L", "Industrials"), ("AHT.L", "Industrials"), ("CRH.L", "Materials"),
        ("FERG.L", "Industrials"), ("AAL.L", "Materials"), ("ANTO.L", "Materials"), ("IMB.L", "Consumer"),
        ("SSE.L", "Utilities"), ("CNA.L", "Utilities"), ("AV.L", "Financials"), ("LGEN.L", "Financials"),
        ("III.L", "Financials"), ("SMIN.L", "Industrials"), ("HLMA.L", "Technology"), ("SGE.L", "Technology"),
    ],
    "EUR": [
        ("ASML.AS", "Technology"), ("MC.PA", "Consumer"), ("OR.PA", "Consumer"), ("TTE.PA", "Energy"),
        ("SAN.PA", "Healthcare"), ("AIR.PA", "Industrials"), ("SU.PA", "Industrials"), ("AI.PA", "Materials"),
        ("BNP.PA", "Financials"), ("ACA.PA", "Financials"), ("CS.PA", "Financials"), ("RMS.PA", "Consumer"),
        ("KER.PA", "Consumer"), ("EL.PA", "Healthcare"), ("DG.PA", "Industrials"), ("SGO.PA", "Industrials"),
        ("RI.PA", "Consumer"), ("CAP.PA", "Technology"), ("DSY.PA", "Technology"), ("ORA.PA", "Communication"),
        ("ENEL.MI", "Utilities"), ("ENI.MI", "Energy"), ("ISP.MI", "Financials"), ("UCG.MI", "Financials"),
        ("RACE.MI", "Consumer"), ("IBE.MC", "Utilities"), ("SAN.MC", "Financials"), ("BBVA.MC", "Financials"),
        ("ITX.MC", "Consumer"), ("TEF.MC", "Communication"), ("INGA.AS", "Financials"), ("PHIA.AS", "Healthcare"),
        ("AD.AS", "Consumer"), ("HEIA.AS", "Consumer"), ("UNA.AS", "Consumer"), ("ABI.BR", "Consumer"),
        ("UCB.BR", "Healthcare"), ("SOLB.BR", "Materials"), ("NOKIA.HE", "Technology"), ("KNEBV.HE", "Industrials"),
    ],
    "DEU": [
        ("SAP.DE", "Technology"), ("SIE.DE", "Industrials"), ("ALV.DE", "Financials"), ("DTE.DE", "Communication"),
        ("AIR.DE", "Industrials"), ("MBG.DE", "Consumer"), ("BMW.DE", "Consumer"), ("VOW3.DE", "Consumer"),
        ("BAS.DE", "Materials"), ("BAYN.DE", "Healthcare"), ("MUV2.DE", "Financials"), ("DBK.DE", "Financials"),
        ("CBK.DE", "Financials"), ("IFX.DE", "Technology"), ("ADS.DE", "Consumer"), ("DHL.DE", "Industrials"),
        ("EOAN.DE", "Utilities"), ("RWE.DE", "Utilities"), ("HEN3.DE", "Consumer"), ("BEI.DE", "Consumer"),
        ("MRK.DE", "Healthcare"), ("FRE.DE", "Healthcare"), ("FME.DE", "Healthcare"), ("SHL.DE", "Healthcare"),
        ("HEI.DE", "Materials"), ("LIN.DE", "Materials"), ("CON.DE", "Consumer"), ("PAH3.DE", "Consumer"),
        ("P911.DE", "Consumer"), ("RHM.DE", "Industrials"), ("MTX.DE", "Industrials"), ("DTG.DE", "Industrials"),
        ("VNA.DE", "RealEstate"), ("ZAL.DE", "Consumer"), ("QIA.DE", "Healthcare"), ("SRT3.DE", "Healthcare"),
        ("SY1.DE", "Materials"), ("BNR.DE", "Industrials"), ("HNR1.DE", "Financials"), ("1COV.DE", "Materials"),
    ],
    "ASI": [
        ("2330.TW", "Technology"), ("2317.TW", "Technology"), ("2454.TW", "Technology"), ("2412.TW", "Communication"),
        ("2308.TW", "Technology"), ("2881.TW", "Financials"), ("2882.TW", "Financials"), ("1301.TW", "Materials"),
        ("005930.KS", "Technology"), ("000660.KS", "Technology"), ("005380.KS", "Consumer"), ("035420.KS", "Communication"),
        ("051910.KS", "Materials"), ("006400.KS", "Technology"), ("105560.KS", "Financials"), ("055550.KS", "Financials"),
        ("0700.HK", "Communication"), ("9988.HK", "Consumer"), ("1299.HK", "Financials"), ("0005.HK", "Financials"),
        ("0941.HK", "Communication"), ("0388.HK", "Financials"), ("2318.HK", "Financials"), ("3690.HK", "Consumer"),
        ("D05.SI", "Financials"), ("O39.SI", "Financials"), ("U11.SI", "Financials"), ("Z74.SI", "Communication"),
        ("C6L.SI", "Industrials"), ("BN4.SI", "Industrials"), ("BHP.AX", "Materials"), ("CBA.AX", "Financials"),
        ("CSL.AX", "Healthcare"), ("NAB.AX", "Financials"), ("WBC.AX", "Financials"), ("ANZ.AX", "Financials"),
        ("WES.AX", "Consumer"), ("WOW.AX", "Consumer"), ("FMG.AX", "Materials"), ("RIO.AX", "Materials"),
    ],
    "IND": [
        ("RELIANCE.NS", "Energy"), ("TCS.NS", "Technology"), ("HDFCBANK.NS", "Financials"), ("ICICIBANK.NS", "Financials"),
        ("INFY.NS", "Technology"), ("HINDUNILVR.NS", "Consumer"), ("ITC.NS", "Consumer"), ("SBIN.NS", "Financials"),
        ("BHARTIARTL.NS", "Communication"), ("KOTAKBANK.NS", "Financials"), ("LT.NS", "Industrials"), ("AXISBANK.NS", "Financials"),
        ("ASIANPAINT.NS", "Materials"), ("MARUTI.NS", "Consumer"), ("SUNPHARMA.NS", "Healthcare"), ("TITAN.NS", "Consumer"),
        ("ULTRACEMCO.NS", "Materials"), ("BAJFINANCE.NS", "Financials"), ("WIPRO.NS", "Technology"), ("HCLTECH.NS", "Technology"),
        ("ONGC.NS", "Energy"), ("NTPC.NS", "Utilities"), ("POWERGRID.NS", "Utilities"), ("TATAMOTORS.NS", "Consumer"),
        ("TATASTEEL.NS", "Materials"), ("JSWSTEEL.NS", "Materials"), ("ADANIENT.NS", "Industrials"), ("ADANIPORTS.NS", "Industrials"),
        ("COALINDIA.NS", "Energy"), ("BPCL.NS", "Energy"), ("DRREDDY.NS", "Healthcare"), ("CIPLA.NS", "Healthcare"),
        ("DIVISLAB.NS", "Healthcare"), ("TECHM.NS", "Technology"), ("GRASIM.NS", "Materials"), ("NESTLEIND.NS", "Consumer"),
        ("BRITANNIA.NS", "Consumer"), ("HEROMOTOCO.NS", "Consumer"), ("EICHERMOT.NS", "Consumer"), ("INDUSINDBK.NS", "Financials"),
    ],
    "GLB": [
        ("AAPL", "Technology"), ("MSFT", "Technology"), ("NVDA", "Technology"), ("GOOGL", "Communication"),
        ("AMZN", "Consumer"), ("JPM", "Financials"), ("XOM", "Energy"), ("LLY", "Healthcare"),
        ("7203.T", "Consumer"), ("6758.T", "Technology"), ("8306.T", "Financials"), ("9984.T", "Communication"),
        ("ASML.AS", "Technology"), ("MC.PA", "Consumer"), ("SAP.DE", "Technology"), ("SIE.DE", "Industrials"),
        ("AZN.L", "Healthcare"), ("SHEL.L", "Energy"), ("HSBA.L", "Financials"), ("ULVR.L", "Consumer"),
        ("2330.TW", "Technology"), ("005930.KS", "Technology"), ("0700.HK", "Communication"), ("9988.HK", "Consumer"),
        ("RELIANCE.NS", "Energy"), ("TCS.NS", "Technology"), ("HDFCBANK.NS", "Financials"), ("BHP.AX", "Materials"),
        ("CBA.AX", "Financials"), ("RY.TO", "Financials"), ("TD.TO", "Financials"), ("SHOP.TO", "Technology"),
        ("VALE", "Materials"), ("PBR", "Energy"), ("600519.SS", "Consumer"), ("601318.SS", "Financials"),
        ("000858.SZ", "Consumer"), ("300750.SZ", "Industrials"), ("TTE.PA", "Energy"), ("SAN.PA", "Healthcare"),
    ],
    "CHN": [
        ("600519.SS", "Consumer"), ("601318.SS", "Financials"), ("600036.SS", "Financials"), ("601398.SS", "Financials"),
        ("601939.SS", "Financials"), ("601288.SS", "Financials"), ("601988.SS", "Financials"), ("600900.SS", "Utilities"),
        ("601857.SS", "Energy"), ("600028.SS", "Energy"), ("601088.SS", "Energy"), ("600276.SS", "Healthcare"),
        ("603259.SS", "Healthcare"), ("600887.SS", "Consumer"), ("601888.SS", "Consumer"), ("600309.SS", "Materials"),
        ("601899.SS", "Materials"), ("600030.SS", "Financials"), ("601166.SS", "Financials"), ("600000.SS", "Financials"),
        ("000858.SZ", "Consumer"), ("300750.SZ", "Industrials"), ("000333.SZ", "Consumer"), ("002594.SZ", "Consumer"),
        ("000651.SZ", "Consumer"), ("002415.SZ", "Technology"), ("000001.SZ", "Financials"), ("000002.SZ", "RealEstate"),
        ("002475.SZ", "Technology"), ("300760.SZ", "Healthcare"), ("300059.SZ", "Financials"), ("002304.SZ", "Consumer"),
        ("000568.SZ", "Consumer"), ("002714.SZ", "Consumer"), ("000725.SZ", "Technology"), ("002230.SZ", "Technology"),
        ("601012.SS", "Technology"), ("600438.SS", "Technology"), ("601668.SS", "Industrials"), ("601390.SS", "Industrials"),
    ],
}


def build_region_panel(region: str, period: str = "2y") -> dict[str, Any]:
    pairs = REGION_TICKERS[region]
    tickers = [t for t, _ in pairs]
    sector_map = {t: s for t, s in pairs}

    df = yf.download(tickers, period=period, interval="1d", auto_adjust=True, progress=False, threads=True)
    if df.empty:
        raise RuntimeError(f"yfinance returned empty DataFrame for {region}")

    if isinstance(df.columns, pd.MultiIndex):
        close = df["Close"].ffill(limit=2)
        volume = df["Volume"].ffill(limit=2) if "Volume" in df.columns.get_level_values(0) else pd.DataFrame(index=close.index, columns=close.columns)
        high = df["High"].ffill(limit=2) if "High" in df.columns.get_level_values(0) else close
        low = df["Low"].ffill(limit=2) if "Low" in df.columns.get_level_values(0) else close
        open_ = df["Open"].ffill(limit=2) if "Open" in df.columns.get_level_values(0) else close
    else:
        close = df[["Close"]].ffill(limit=2)
        volume = df[["Volume"]].ffill(limit=2)
        high = df[["High"]].ffill(limit=2)
        low = df[["Low"]].ffill(limit=2)
        open_ = df[["Open"]].ffill(limit=2)

    valid_cols = [c for c in close.columns if close[c].notna().sum() >= 30]
    close = close[valid_cols].ffill(limit=2)
    volume = volume[valid_cols].ffill(limit=2)
    high = high[valid_cols].ffill(limit=2)
    low = low[valid_cols].ffill(limit=2)
    open_ = open_[valid_cols].ffill(limit=2)
    returns = close.pct_change().fillna(0.0)

    return {
        "region": region,
        "tickers": valid_cols,
        "sector_map": {t: sector_map.get(t, "Unknown") for t in valid_cols},
        "close": close,
        "open": open_,
        "high": high,
        "low": low,
        "volume": volume,
        "returns": returns,
    }


def main() -> int:
    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    for region in REGION_TICKERS:
        try:
            panel = build_region_panel(region)
            out_path = PANEL_DIR / f"panel_{region}.pkl"
            with out_path.open("wb") as fh:
                pickle.dump(panel, fh, protocol=pickle.HIGHEST_PROTOCOL)
            summary[region] = {
                "tickers": len(panel["tickers"]),
                "rows": len(panel["close"]),
                "path": str(out_path),
            }
            print(f"[panel] {region}: {len(panel['tickers'])} tickers, {len(panel['close'])} rows -> {out_path}")
        except Exception as exc:
            summary[region] = {"error": str(exc)}
            print(f"[panel] {region} FAILED: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
