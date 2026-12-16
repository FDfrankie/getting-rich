"""Shared atomic file I/O helpers (BOM-free UTF-8 + strict LF + Windows retry safety)."""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

_logger = logging.getLogger(__name__)


def atomic_write_bytes(
    path: Path | str,
    data: bytes,
    *,
    fsync: bool = False,
    max_retries: int = 5,
) -> Path:
    """Atomically write raw bytes to ``path`` using a unique temp file and Windows retry."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
    # P288: guard max_retries against bool/NaN/Inf/OverflowError and cap at 50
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
            fh.write(data)
            fh.flush()
            if fsync:
                os.fsync(fh.fileno())
        for attempt in range(retries):
            try:
                os.replace(tmp, target)
                break
            except PermissionError:
                if attempt >= retries - 1:
                    raise
                time.sleep(0.05 * (2**attempt))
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
    payload = text.replace("\r\n", "\n").replace("\r", "\n") if normalize_lf else text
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
