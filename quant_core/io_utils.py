"""Shared atomic file I/O helpers (BOM-free UTF-8 + strict LF + Windows retry safety)."""
from __future__ import annotations

import json
import logging
import math
import os
import random
import threading
import time
import uuid
from pathlib import Path
from typing import Any

_logger = logging.getLogger(__name__)


_P655_IO_UTILS_RETRY_AND_PATH_GUARD = True


def _safe_retries(val: Any, default: int) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        rf = float(val)
        if math.isfinite(rf):
            return max(1, min(50, int(rf)))
    except (TypeError, ValueError, OverflowError):
        pass
    return default


def _safe_delay(val: Any, default: float, *, max_delay: float = 1.5) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        df = float(val)
        if math.isfinite(df) and df >= 0.0:
            return min(max_delay, df)
    except (TypeError, ValueError, OverflowError):
        pass
    return default


def _require_path(path: Path | str, label: str) -> Path:
    if path is None or (isinstance(path, str) and not path.strip()):
        raise ValueError(f"{label} must be a non-empty Path or str")
    return Path(path)


def _is_transient_win_lock_error(exc: BaseException) -> bool:
    if isinstance(exc, PermissionError):
        return True
    if isinstance(exc, OSError) and getattr(exc, "winerror", None) in (5, 32, 33):
        return True
    return False


def atomic_replace_with_retry(
    src: Path | str,
    dst: Path | str,
    *,
    max_retries: int = 8,
    base_delay: float = 0.05,
) -> Path:
    src_p = _require_path(src, "src")
    dst_p = _require_path(dst, "dst")
    retries = _safe_retries(max_retries, 8)
    safe_base = _safe_delay(base_delay, 0.05, max_delay=1.5)
    for attempt in range(retries):
        try:
            os.replace(src_p, dst_p)
            return dst_p
        except Exception as exc:
            if (not _is_transient_win_lock_error(exc)) or attempt >= (retries - 1):
                raise
            delay_s = min(1.5, safe_base * (1.7 ** attempt) + random.uniform(0.0, 0.03))
            time.sleep(delay_s)
    return dst_p


def atomic_read_bytes(
    path: Path | str,
    *,
    max_retries: int = 5,
    base_delay: float = 0.03,
) -> bytes:
    target = _require_path(path, "path")
    retries = _safe_retries(max_retries, 5)
    safe_base = _safe_delay(base_delay, 0.03, max_delay=0.8)
    for attempt in range(retries):
        try:
            with target.open("rb") as fh:
                return fh.read()
        except Exception as exc:
            if (not _is_transient_win_lock_error(exc)) or attempt >= (retries - 1):
                raise
            delay_s = min(0.8, safe_base * (1.7 ** attempt) + random.uniform(0.0, 0.02))
            time.sleep(delay_s)
    raise RuntimeError(f"Unreachable retry loop for {target}")


def atomic_write_bytes(
    path: Path | str,
    data: bytes,
    *,
    fsync: bool = False,
    max_retries: int = 5,
) -> Path:
    """Atomically write raw bytes to ``path`` using a unique temp file and Windows retry."""
    _p385_io_marker = "P385_IO_UTILS_NULL_PATH_AND_PAYLOAD_GUARD"
    if path is None or (isinstance(path, str) and not path.strip()):
        raise ValueError("path must be a non-empty Path or str")
    if data is None:
        raw_bytes = b""
    elif isinstance(data, str):
        raw_bytes = data.encode("utf-8")
    elif isinstance(data, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(data)
    else:
        raise TypeError(f"data must be bytes-like or str, got {type(data).__name__}")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
    retries = 5
    if not isinstance(max_retries, bool):
        try:
            rf = float(max_retries)
            if rf == rf and rf not in (float("inf"), float("-inf")):
                retries = max(1, min(50, int(rf)))
        except (TypeError, ValueError, OverflowError):
            retries = 5
    try:
        with tmp.open("wb") as fh:
            fh.write(raw_bytes)
            fh.flush()
            if fsync:
                os.fsync(fh.fileno())
        atomic_replace_with_retry(tmp, target, max_retries=retries)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError as exc:
                _logger.debug("Temp file cleanup skipped for %s: %s", tmp, exc)
    return target


def atomic_write_text(
    path: Path | str,
    text: str,
    *,
    encoding: str = "utf-8",
    normalize_lf: bool = True,
    fsync: bool = False,
    max_retries: int = 5,
) -> Path:
    """Atomically write text to ``path`` with normalized LF endings."""
    safe_text = "" if text is None else str(text)
    payload = safe_text.replace("\r\n", "\n").replace("\r", "\n") if normalize_lf else safe_text
    return atomic_write_bytes(path, payload.encode(encoding), fsync=fsync, max_retries=max_retries)


def atomic_write_json(
    path: Path | str,
    payload: Any,
    *,
    indent: int | None = 2,
    ensure_ascii: bool = False,
    sort_keys: bool = False,
    allow_nan: bool = True,
    trailing_newline: bool = True,
    default: Any = None,
    fsync: bool = False,
    max_retries: int = 5,
) -> Path:
    """Atomically serialize ``payload`` as UTF-8 LF JSON to ``path``."""
    rendered = json.dumps(
        payload,
        indent=indent,
        ensure_ascii=ensure_ascii,
        sort_keys=sort_keys,
        allow_nan=allow_nan,
        default=default,
    )
    if trailing_newline and not rendered.endswith("\n"):
        rendered += "\n"
    return atomic_write_text(path, rendered, encoding="utf-8", normalize_lf=True, fsync=fsync, max_retries=max_retries)
