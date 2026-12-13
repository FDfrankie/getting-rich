#!/usr/bin/env python3
"""Build 12-region local equity OHLCV panel caches with real GICS sector/industry groups.

Outputs to:
- C:\\quant_envs\\state\\brain_panels\\panel_{REGION}.pkl
- C:\\quant_envs\\state\\ticker_groups_cache.json
(kept outside Google Drive sync folder).
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldquant_brain.local_cs_screener import (  # noqa: E402
    REGION_TICKER_POOLS,
    infer_panel_groups,
    reload_ticker_groups_cache,
)
from quant_core.io_utils import atomic_write_bytes, atomic_write_json  # noqa: E402

# Active accessible Consultant + Grand Master unlocked regions (excluding dormant AMR)
ACTIVE_PANEL_REGIONS: tuple[str, ...] = (
    "USA", "CHN", "ASI", "KOR", "TWN", "HKG", "EUR", "JPN", "IND", "GBR", "DEU", "GLB",
)
REGIONAL_TICKERS: dict[str, list[str]] = {
    reg: list(REGION_TICKER_POOLS[reg])
    for reg in ACTIVE_PANEL_REGIONS
    if reg in REGION_TICKER_POOLS
}


def hydrate_ticker_groups_cache(tickers: list[str], state_dir: Path, max_workers: int = 6) -> dict[str, dict[str, str]]:
    """Fetch & cache real Yahoo GICS sector/industry metadata for unseen tickers."""
    cache_path = state_dir / "ticker_groups_cache.json"
    existing: dict[str, dict[str, str]] = {}
    if cache_path.exists():
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                existing = {str(k).strip().upper(): v for k, v in raw.items() if isinstance(v, dict)}
        except Exception:
            existing = {}

    missing = sorted({str(t).strip().upper() for t in tickers if str(t).strip() and str(t).strip().upper() not in existing})
    if not missing:
        return existing

    import yfinance as yf

    def _fetch_one(tk: str) -> tuple[str, dict[str, str] | None]:
        try:
            info = yf.Ticker(tk).info or {}
            sec = str(info.get("sector") or info.get("sectorDisp") or "").strip()
            ind = str(info.get("industry") or info.get("industryDisp") or "").strip()
            if not sec:
                return tk, None
            if not ind:
                ind = f"{sec}_General"
            return tk, {"sector": sec, "industry": ind, "subindustry": ind}
        except Exception:
            return tk, None

    added = 0
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        futures = [pool.submit(_fetch_one, tk) for tk in missing]
        for fut in as_completed(futures):
            tk, meta = fut.result()
            if meta:
                existing[tk] = meta
                added += 1

    if added > 0 or not cache_path.exists():
        atomic_write_json(cache_path, existing, indent=2, sort_keys=True)
        reload_ticker_groups_cache()
    print(f"[GROUPS] cached={len(existing)} added={added} missing={len(missing) - added}")
    return existing


def build_region_panel(region: str, tickers: list[str], period: str = "3y") -> dict[str, Any] | None:
    import yfinance as yf

    df = yf.download(tickers, period=period, interval="1d", auto_adjust=True, progress=False, threads=True)
    if df is None or df.empty:
        return None
    fields: dict[str, Any] = {}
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
    # P132: attach real GICS sector/industry/subindustry mapping aligned to panel columns
    fields["_groups"] = infer_panel_groups(list(close.columns))
    return fields


def main() -> int:
    default_state = r"C:\quant_envs\state" if os.name == "nt" else str(Path.home() / ".quant_envs" / "state")
    state_dir = Path((os.getenv("QUANT_LOCAL_STATE_DIR") or "").strip() or default_state)
    out_dir = state_dir / "brain_panels"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_tickers = [tk for tks in REGIONAL_TICKERS.values() for tk in tks]
    hydrate_ticker_groups_cache(all_tickers, state_dir)
    reload_ticker_groups_cache()
    built = 0
    for region, tickers in REGIONAL_TICKERS.items():
        try:
            panel = build_region_panel(region, tickers)
            if not panel:
                print(f"[WARN] {region}: empty panel skipped")
                continue
            out_path = out_dir / f"panel_{region}.pkl"
            atomic_write_bytes(out_path, pickle.dumps(panel, protocol=pickle.HIGHEST_PROTOCOL), fsync=True)
            rows, cols = panel["close"].shape
            n_sec = int(panel["_groups"]["sector"].nunique()) if "_groups" in panel else 0
            print(f"[OK] {region}: shape=({rows}, {cols}) sectors={n_sec} -> {out_path}")
            built += 1
        except Exception as exc:
            print(f"[ERR] {region}: {exc}", file=sys.stderr)
    print(f"DONE: built {built}/{len(REGIONAL_TICKERS)} regional panels")
    return 0 if built > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
