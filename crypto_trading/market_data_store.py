from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

_CACHE_LOCK = threading.Lock()
_OHLCV_MEM_CACHE: dict[str, tuple[float, float, pd.DataFrame]] = {}

OHLCV_CANONICAL_COLS: tuple[str, ...] = (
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
    "Timestamp",
)

EXTRA_COLS: tuple[str, ...] = (
    "QuoteVol",
    "Trades",
    "TakerBuyBaseVol",
    "TakerBuyQuoteVol",
    "Ignore",
)


def backfill_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "OpenTime" not in df.columns:
        return df
    out = df.copy()
    if "Timestamp" not in out.columns:
        ot_num = pd.to_numeric(out["OpenTime"], errors="coerce")
        out["Timestamp"] = pd.to_datetime(ot_num, unit="ms", utc=True).dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
        return out
    ts_str = out["Timestamp"].astype(str).str.strip()
    ts_blank = out["Timestamp"].isna() | ts_str.isin(["", "nan", "NaN", "None", "NaT"])
    if bool(ts_blank.any()):
        ot_num = pd.to_numeric(out.loc[ts_blank, "OpenTime"], errors="coerce").replace([float("inf"), float("-inf")], pd.NA)
        out["Timestamp"] = out["Timestamp"].astype("object")
        out.loc[ts_blank, "Timestamp"] = pd.to_datetime(ot_num, unit="ms", utc=True).dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
    return out


def normalize_ohlcv_df(df: pd.DataFrame, *, columns: Sequence[str] | None = None) -> pd.DataFrame:
    target_cols = tuple(columns) if columns else OHLCV_CANONICAL_COLS
    out = df.copy()
    if "OpenTime" in out.columns:
        out["OpenTime"] = pd.to_numeric(out["OpenTime"], errors="coerce").replace([float("inf"), float("-inf")], pd.NA)
        out = out.dropna(subset=["OpenTime"])
        out["OpenTime"] = out["OpenTime"].astype("int64")
        out = out.drop_duplicates(subset=["OpenTime"], keep="last").sort_values("OpenTime").reset_index(drop=True)
    out = backfill_timestamps(out)
    for col in target_cols:
        if col not in out.columns:
            out[col] = pd.NA
    return out.loc[:, list(target_cols)]


def load_ohlcv(path: Path | str, *, normalize: bool = False) -> pd.DataFrame:
    csv_p = Path(path)
    df = pd.read_csv(csv_p)
    return normalize_ohlcv_df(df, columns=list(df.columns) if len(df.columns) else OHLCV_CANONICAL_COLS) if normalize else df


def load_ohlcv_cached(
    path: Path | str,
    *,
    ttl_sec: float = 15.0,
    normalize: bool = False,
) -> pd.DataFrame:
    csv_p = Path(path)
    key = str(csv_p.resolve()) if csv_p.exists() else str(csv_p)
    now = time.monotonic()
    try:
        mtime = float(csv_p.stat().st_mtime)
    except OSError:
        mtime = -1.0
    with _CACHE_LOCK:
        hit = _OHLCV_MEM_CACHE.get(key)
        if hit is not None and hit[1] == mtime and (now - hit[0]) <= max(0.0, float(ttl_sec)):
            return hit[2]
    df = load_ohlcv(csv_p, normalize=normalize)
    with _CACHE_LOCK:
        if len(_OHLCV_MEM_CACHE) > 256:
            _OHLCV_MEM_CACHE.clear()
        _OHLCV_MEM_CACHE[key] = (now, mtime, df)
    return df


def save_ohlcv(path: Path | str, df: pd.DataFrame, *, columns: Sequence[str] | None = None) -> Path:
    csv_p = Path(path)
    csv_p.parent.mkdir(parents=True, exist_ok=True)
    out = normalize_ohlcv_df(df, columns=columns)
    tmp_csv = csv_p.with_suffix(csv_p.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        out.to_csv(tmp_csv, index=False, lineterminator="\n")
        os.replace(tmp_csv, csv_p)
    except Exception:
        try:
            if tmp_csv.exists():
                tmp_csv.unlink()
        except OSError:
            pass
        raise
    return csv_p


def merge_and_save_ohlcv(
    path: Path | str,
    df_old: pd.DataFrame,
    new_rows: Sequence[Mapping[str, Any]],
) -> int:
    if not new_rows:
        return 0
    df_new = pd.DataFrame(list(new_rows))
    cols_keep = list(df_old.columns) if len(df_old.columns) else list(OHLCV_CANONICAL_COLS)
    merged = pd.concat([df_old, df_new.reindex(columns=cols_keep)], ignore_index=True)
    save_ohlcv(path, merged, columns=cols_keep)
    return len(new_rows)


NON_OHLCV_MARKERS: tuple[str, ...] = ("_funding_", "_oi_", "_topls_")


def validate_cache_dir(
    cache_dir: Path | str,
    *,
    pattern: str = "*.csv",
    ohlcv_only: bool = True,
) -> dict[str, Any]:
    root = Path(cache_dir)
    issues: list[dict[str, Any]] = []
    files = sorted(root.glob(pattern)) if root.is_dir() else []
    if ohlcv_only:
        files = [f for f in files if not any(m in f.name.lower() for m in NON_OHLCV_MARKERS)]
    for f in files:
        try:
            df = pd.read_csv(f)
        except (OSError, ValueError) as exc:
            issues.append({"file": f.name, "error": str(exc)})
            continue
        missing_cols = [c for c in OHLCV_CANONICAL_COLS if c not in df.columns]
        ts_nan = int(df["Timestamp"].isna().sum()) if "Timestamp" in df.columns else -1
        ot_mono = bool(df["OpenTime"].is_monotonic_increasing) if "OpenTime" in df.columns else False
        ot_unique = bool(df["OpenTime"].is_unique) if "OpenTime" in df.columns else False
        extra_nans = {c: int(df[c].isna().sum()) for c in EXTRA_COLS if c in df.columns and int(df[c].isna().sum()) > 0}
        if missing_cols or ts_nan > 0 or not ot_mono or not ot_unique or extra_nans:
            issues.append({
                "file": f.name,
                "rows": int(len(df)),
                "missing_cols": missing_cols,
                "ts_nan": ts_nan,
                "ot_monotonic": ot_mono,
                "ot_unique": ot_unique,
                "extra_nans": extra_nans,
            })
    return {"checked": len(files), "ok": len(issues) == 0, "issues": issues}
