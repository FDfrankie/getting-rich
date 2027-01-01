from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

_CACHE_LOCK = threading.Lock()
_OHLCV_MEM_CACHE: dict[tuple[str, bool], tuple[float, tuple[int, int], pd.DataFrame]] = {}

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


_MIN_VALID_OPENTIME_MS = -9_000_000_000_000
_MAX_VALID_OPENTIME_MS = 9_000_000_000_000


def backfill_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "OpenTime" not in df.columns:
        return df
    out = df.copy()
    if "Timestamp" not in out.columns:
        ot_num = pd.to_numeric(out["OpenTime"], errors="coerce").replace([float("inf"), float("-inf")], pd.NA)
        ot_safe = ot_num.where((ot_num >= _MIN_VALID_OPENTIME_MS) & (ot_num <= _MAX_VALID_OPENTIME_MS), pd.NA)
        out["Timestamp"] = pd.to_datetime(ot_safe, unit="ms", utc=True, errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
        return out
    ts_str = out["Timestamp"].astype(str).str.strip()
    ts_blank = out["Timestamp"].isna() | ts_str.isin(["", "nan", "NaN", "None", "NaT"])
    if bool(ts_blank.any()):
        ot_num = pd.to_numeric(out.loc[ts_blank, "OpenTime"], errors="coerce").replace([float("inf"), float("-inf")], pd.NA)
        ot_safe = ot_num.where((ot_num >= _MIN_VALID_OPENTIME_MS) & (ot_num <= _MAX_VALID_OPENTIME_MS), pd.NA)
        out["Timestamp"] = out["Timestamp"].astype("object")
        out.loc[ts_blank, "Timestamp"] = pd.to_datetime(ot_safe, unit="ms", utc=True, errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
    return out


def normalize_ohlcv_df(df: pd.DataFrame, *, columns: Sequence[str] | None = None) -> pd.DataFrame:
    target_cols = tuple(columns) if columns else OHLCV_CANONICAL_COLS
    out = df.copy()
    if "OpenTime" in out.columns:
        ot_num = pd.to_numeric(out["OpenTime"], errors="coerce").replace([float("inf"), float("-inf")], pd.NA)
        valid_mask = ot_num.notna() & (ot_num >= _MIN_VALID_OPENTIME_MS) & (ot_num <= _MAX_VALID_OPENTIME_MS)
        out = out.loc[valid_mask].copy()
        out["OpenTime"] = ot_num.loc[valid_mask].astype("int64")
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


def _invalidate_ohlcv_cache(path: Path) -> None:
    raw_k = str(path)
    try:
        res_k = str(path.resolve())
    except OSError:
        res_k = raw_k
    with _CACHE_LOCK:
        for p_k in (raw_k, res_k):
            _OHLCV_MEM_CACHE.pop((p_k, False), None)
            _OHLCV_MEM_CACHE.pop((p_k, True), None)


def load_ohlcv_cached(
    path: Path | str,
    *,
    ttl_sec: float = 15.0,
    normalize: bool = False,
) -> pd.DataFrame:
    csv_p = Path(path)
    norm_flag = bool(normalize)
    base_key = str(csv_p.resolve()) if csv_p.exists() else str(csv_p)
    key = (base_key, norm_flag)
    now = time.monotonic()
    if isinstance(ttl_sec, bool):
        eff_ttl = 15.0
    else:
        try:
            _tf = float(ttl_sec)
            eff_ttl = max(0.0, _tf) if math.isfinite(_tf) else 15.0
        except (TypeError, ValueError, OverflowError):
            eff_ttl = 15.0
    try:
        st = csv_p.stat()
        file_sig = (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        file_sig = (-1, -1)
    if eff_ttl > 0.0 and file_sig != (-1, -1):
        with _CACHE_LOCK:
            hit = _OHLCV_MEM_CACHE.get(key)
            if hit is not None and hit[1] == file_sig and (now - hit[0]) <= eff_ttl:
                return hit[2].copy(deep=True)
    df = load_ohlcv(csv_p, normalize=norm_flag)
    with _CACHE_LOCK:
        if len(_OHLCV_MEM_CACHE) > 256:
            _OHLCV_MEM_CACHE.clear()
        _OHLCV_MEM_CACHE[key] = (now, file_sig, df.copy(deep=True))
    return df


def save_ohlcv(path: Path | str, df: pd.DataFrame, *, columns: Sequence[str] | None = None) -> Path:
    csv_p = Path(path)
    csv_p.parent.mkdir(parents=True, exist_ok=True)
    out = normalize_ohlcv_df(df, columns=columns)
    tmp_csv = csv_p.with_suffix(csv_p.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        out.to_csv(tmp_csv, index=False, lineterminator="\n")
        for _attempt in range(5):
            try:
                os.replace(tmp_csv, csv_p)
                break
            except PermissionError:
                if _attempt >= 4:
                    raise
                time.sleep(0.05 * (2 ** _attempt))
        _invalidate_ohlcv_cache(csv_p)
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
    if df_old.empty:
        merged = df_new.reindex(columns=cols_keep)
    else:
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
        except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            issues.append({"file": f.name, "error": str(exc)})
            continue
        missing_cols = [c for c in OHLCV_CANONICAL_COLS if c not in df.columns]
        if "Timestamp" in df.columns:
            _ts_s = df["Timestamp"].astype(str).str.strip()
            ts_nan = int((df["Timestamp"].isna() | _ts_s.isin(["", "nan", "NaN", "None", "NaT"])).sum())
        else:
            ts_nan = -1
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
