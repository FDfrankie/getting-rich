"""Unified SQLite connection management for Antigravity Quant Engine.

Provides ``managed_connection`` with:
- Automatic local vs cloud-sync path detection (including ``my drive`` / Google Drive)
- WAL mode for local drives (DELETE journal + mmap=0 for cloud-synced paths)
- ``PRAGMA busy_timeout`` + ``PRAGMA synchronous = NORMAL``
- Exponential backoff retries on transient lock/disk-I/O errors
"""
from __future__ import annotations

import logging
import math
import os
import random
import sqlite3
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, TypeVar

_UNSET = object()


def _safe_timeout_seconds(timeout: Any, *, default: float = 15.0) -> float:
    try:
        val = float(timeout)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(val):
        return default
    return max(0.1, val)

_logger = logging.getLogger(__name__)
T = TypeVar("T")

_CLOUD_SYNC_TOKENS: tuple[str, ...] = (
    "google drive", "gdrive",
    "my drive",
    "我的雲端硬碟",
    "googledrive",
    "onedrive",
    "dropbox",
)

_TRANSIENT_SQLITE_TOKENS: tuple[str, ...] = (
    "disk i/o error",
    "database is locked",
    "database table is locked",
    "database is busy",
    "busy",
    "unable to open database file",
    "attempt to write a readonly database",
)


def is_cloud_sync_path(db_path: str) -> bool:
    if not db_path or db_path == ":memory:":
        return False
    low = os.path.abspath(str(db_path)).lower()
    return any(tok in low for tok in _CLOUD_SYNC_TOKENS)


def is_transient_sqlite_error(exc: BaseException) -> bool:
    if not isinstance(exc, sqlite3.OperationalError):
        return False
    msg = str(exc).lower()
    return any(tok in msg for tok in _TRANSIENT_SQLITE_TOKENS)


def configure_sqlite_connection(
    conn: sqlite3.Connection,
    db_path: str,
    timeout: float = 15.0,
    journal_mode: str | None = None,
    *,
    readonly: bool = False,
) -> None:
    is_cloud = bool(db_path and db_path != ":memory:" and is_cloud_sync_path(db_path))
    pragmas = [
        f"PRAGMA busy_timeout = {int(max(1.0, _safe_timeout_seconds(timeout, default=15.0)) * 1000)}",
        "PRAGMA temp_store = MEMORY",
    ]
    if not readonly:
        mode = (journal_mode or os.getenv("SQLITE_JOURNAL_MODE", "")).strip().upper()
        if not mode:
            mode = "DELETE" if is_cloud else "WAL"
        if db_path != ":memory:" and mode in {"DELETE", "WAL", "TRUNCATE", "PERSIST", "MEMORY", "OFF"}:
            pragmas.append(f"PRAGMA journal_mode = {mode}")
        pragmas.extend(
            [
                "PRAGMA synchronous = NORMAL",
                "PRAGMA wal_autocheckpoint = 1000",
                "PRAGMA cache_size = -64000",
                "PRAGMA journal_size_limit = 67108864",
                f"PRAGMA mmap_size = {0 if is_cloud else 134217728}",
            ]
        )
    for sql in pragmas:
        try:
            conn.execute(sql)
        except sqlite3.OperationalError as exc:
            _logger.debug("quant_core.db pragma skipped (%s): %s", sql, exc)


def open_managed_connection(
    db_path: str,
    *,
    timeout: float = 15.0,
    journal_mode: str | None = None,
    max_retries: int = 5,
    base_delay: float = 0.08,
    check_same_thread: bool = True,
    isolation_level: Any = _UNSET,
    row_factory: Any = None,
    readonly: bool = False,
) -> sqlite3.Connection:
    """Open and configure a SQLite connection with WAL + busy_timeout + retry protection."""
    target = str(db_path or ":memory:")
    uri = False
    if readonly and target != ":memory:":
        if target.startswith("file:"):
            uri = True
        else:
            from urllib.parse import quote
            norm = os.path.abspath(target).replace("\\", "/")
            encoded = quote(norm, safe="/:")
            prefix = "file:///" if (len(norm) >= 2 and norm[1] == ":") else "file:"
            target = f"{prefix}{encoded}?mode=ro"
            uri = True
    elif target != ":memory:":
        parent = os.path.dirname(os.path.abspath(target))
        if parent:
            os.makedirs(parent, exist_ok=True)

    safe_timeout = _safe_timeout_seconds(timeout, default=15.0)
    last_exc: Exception | None = None
    attempts = max(1, int(max_retries))
    for attempt in range(attempts):
        conn: sqlite3.Connection | None = None
        try:
            kwargs: dict[str, Any] = {
                "timeout": safe_timeout,
                "check_same_thread": bool(check_same_thread),
                "uri": uri,
            }
            if isolation_level is not _UNSET:
                kwargs["isolation_level"] = isolation_level
            conn = sqlite3.connect(target, **kwargs)
            try:
                conn.execute("PRAGMA foreign_keys = ON")
            except sqlite3.Error as _fk_exc:
                _logger.debug("quant_core.db foreign_keys pragma skipped: %s", _fk_exc)
            if row_factory is not None:
                conn.row_factory = row_factory
            configure_sqlite_connection(
                conn,
                db_path,
                timeout=safe_timeout,
                journal_mode=journal_mode,
                readonly=readonly,
            )
            return conn
        except sqlite3.OperationalError as exc:
            last_exc = exc
            if conn is not None:
                try:
                    conn.close()
                except Exception as close_exc:
                    _logger.debug("quant_core.db failed-open close skipped: %s", close_exc)
            if not is_transient_sqlite_error(exc) or attempt >= attempts - 1:
                raise
            sleep_s = base_delay * (2 ** attempt) + random.uniform(0.0, 0.03)
            time.sleep(sleep_s)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("open_managed_connection failed without exception")


@contextmanager
def managed_connection(
    db_path: str,
    *,
    timeout: float = 15.0,
    journal_mode: str | None = None,
    immediate_write: bool = False,
    max_retries: int = 5,
    base_delay: float = 0.08,
    check_same_thread: bool = True,
    row_factory: Any = None,
    readonly: bool = False,
    isolation_level: Any = None,
) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a retry-hardened, WAL-configured SQLite connection."""
    conn = open_managed_connection(
        db_path,
        timeout=timeout,
        journal_mode=journal_mode,
        max_retries=max_retries,
        base_delay=base_delay,
        check_same_thread=check_same_thread,
        isolation_level=isolation_level,
        row_factory=row_factory,
        readonly=readonly,
    )
    try:
        if not readonly:
            _begin_sql = "BEGIN IMMEDIATE" if immediate_write else "BEGIN"
            for _attempt in range(max(1, int(max_retries))):
                try:
                    conn.execute(_begin_sql)
                    break
                except sqlite3.OperationalError as _op_err:
                    _msg_l = str(_op_err).lower()
                    if not is_transient_sqlite_error(_op_err) and "locked" not in _msg_l and "busy" not in _msg_l:
                        raise
                    if _attempt >= max(1, int(max_retries)) - 1:
                        raise
                    time.sleep(base_delay * (2 ** _attempt) + random.uniform(0.0, 0.03))
        yield conn
        if not readonly and conn.in_transaction:
            for _c_attempt in range(max(1, int(max_retries))):
                try:
                    conn.execute("COMMIT")
                    break
                except sqlite3.OperationalError as _commit_err:
                    _msg_l = str(_commit_err).lower()
                    if not is_transient_sqlite_error(_commit_err) and "locked" not in _msg_l and "busy" not in _msg_l:
                        raise
                    if _c_attempt >= max(1, int(max_retries)) - 1:
                        raise
                    time.sleep(base_delay * (2 ** _c_attempt) + random.uniform(0.0, 0.03))
    except Exception:
        if not readonly and conn.in_transaction:
            try:
                conn.execute("ROLLBACK")
            except Exception as rb_exc:
                _logger.debug("quant_core.db rollback exception: %s", rb_exc)
        raise
    finally:
        try:
            conn.close()
        except Exception as cl_exc:
            _logger.debug("quant_core.db close exception: %s", cl_exc)


def execute_with_retry(
    db_path: str,
    fn: Callable[[sqlite3.Connection], T],
    *,
    max_retries: int = 5,
    base_delay: float = 0.08,
    timeout: float = 15.0,
    immediate_write: bool = False,
    row_factory: Any = None,
) -> T:
    """Execute ``fn(conn)`` inside ``managed_connection`` with transient SQLite retry."""
    last_exc: Exception | None = None
    attempts = max(1, int(max_retries))
    for attempt in range(attempts):
        try:
            with managed_connection(
                db_path,
                timeout=timeout,
                immediate_write=immediate_write,
                max_retries=1,
                row_factory=row_factory,
            ) as conn:
                return fn(conn)
        except sqlite3.OperationalError as exc:
            last_exc = exc
            if not is_transient_sqlite_error(exc) or attempt >= attempts - 1:
                raise
            sleep_s = base_delay * (2 ** attempt) + random.uniform(0.0, 0.03)
            time.sleep(sleep_s)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("execute_with_retry exhausted without result")


__all__ = [
    "configure_sqlite_connection",
    "execute_with_retry",
    "is_cloud_sync_path",
    "is_transient_sqlite_error",
    "managed_connection",
    "open_managed_connection",
]
