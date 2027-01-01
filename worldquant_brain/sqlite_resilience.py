"""SQLite resilience helpers for cloud-synced folders (e.g. Google Drive) to prevent disk I/O crashes."""
from __future__ import annotations

import logging
import math
import os
import re
import random
import sqlite3
import time
from contextlib import contextmanager
from collections.abc import Mapping
from pathlib import Path
from typing import Callable, Iterator, TypeVar

_logger = logging.getLogger(__name__)


T = TypeVar("T")

_TRANSIENT_SQLITE_TOKENS = (
    "disk i/o error",
    "database is locked",
    "database table is locked",
    "unable to open database file",
    "attempt to write a readonly database",
)


def _safe_retry_params(
    max_retries: object,
    base_delay: object,
    timeout: object,
    *,
    default_timeout: float = 15.0,
) -> tuple[int, float, float]:
    _p387_sqlite_marker = "P387_SQLITE_RETRY_PARAM_SANITIZE_GUARD"
    retries = 5
    if not isinstance(max_retries, bool):
        try:
            rf = float(max_retries)
            if math.isfinite(rf):
                retries = max(1, min(20, int(rf)))
        except (TypeError, ValueError, OverflowError):
            retries = 5
    delay = 0.08
    if not isinstance(base_delay, bool):
        try:
            df = float(base_delay)
            if math.isfinite(df) and df >= 0.0:
                delay = min(5.0, df)
        except (TypeError, ValueError, OverflowError):
            delay = 0.08
    tout = default_timeout
    if not isinstance(timeout, bool):
        try:
            tf = float(timeout)
            if math.isfinite(tf) and tf > 0.0:
                tout = min(300.0, tf)
        except (TypeError, ValueError, OverflowError):
            tout = default_timeout
    return retries, delay, tout


def is_transient_sqlite_error(exc: BaseException) -> bool:
    if not isinstance(exc, sqlite3.OperationalError):
        return False
    msg = str(exc).lower()
    return any(tok in msg for tok in _TRANSIENT_SQLITE_TOKENS)


def execute_with_sqlite_retry(
    db_path: str,
    fn: Callable[[sqlite3.Connection], T],
    *,
    max_retries: int = 5,
    base_delay: float = 0.08,
    timeout: float = 15.0,
) -> T:
    """Run a SQLite unit-of-work with exponential backoff on transient Google Drive / lock I/O errors."""
    db_str = str(db_path) if db_path is not None else ":memory:"
    retries, delay, tout = _safe_retry_params(max_retries, base_delay, timeout, default_timeout=15.0)
    if db_str and db_str != ":memory:":
        parent = os.path.dirname(os.path.abspath(db_str))
        if parent:
            os.makedirs(parent, exist_ok=True)

    last_exc: Exception | None = None
    for attempt in range(retries):
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(db_str, timeout=tout)
            try:
                conn.execute(f"PRAGMA busy_timeout = {int(tout * 1000)}")
                conn.execute("PRAGMA synchronous = NORMAL")
                conn.execute("PRAGMA cache_size = -65536")
                conn.execute("PRAGMA mmap_size = 268435456")
            except sqlite3.OperationalError as _pragma_exc:
                _logger.debug("SQLite pragma setup skipped: %s", _pragma_exc)
            with conn:
                return fn(conn)
        except sqlite3.OperationalError as exc:
            last_exc = exc
            if not is_transient_sqlite_error(exc) or attempt >= retries - 1:
                raise
            sleep_s = delay * (2 ** attempt) + random.uniform(0.0, 0.03)
            time.sleep(sleep_s)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception as _exc:
                    _logger.debug("sqlite_resilience suppressed exception: %s", _exc)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("execute_with_sqlite_retry exhausted without result")


_CLOUD_SYNC_TOKENS = ("google drive", "my drive", "我的雲端硬碟", "googledrive", "onedrive", "dropbox")


def _is_cloud_synced_path(db_path: str) -> bool:
    low = os.path.abspath(db_path).lower()
    return any(tok in low for tok in _CLOUD_SYNC_TOKENS)


def _configure_connection(
    conn: sqlite3.Connection,
    db_path: str,
    timeout: float,
    journal_mode: str | None = None,
) -> None:
    _, _, safe_tout = _safe_retry_params(1, 0.0, timeout, default_timeout=15.0)
    is_cloud = bool(db_path and db_path != ":memory:" and _is_cloud_synced_path(db_path))
    mode = (journal_mode or os.getenv("SQLITE_JOURNAL_MODE", "")).strip().upper()
    if not mode:
        mode = "DELETE" if is_cloud else "WAL"
    pragmas = [
        f"PRAGMA busy_timeout = {int(safe_tout * 1000)}",
        "PRAGMA synchronous = NORMAL",
        "PRAGMA wal_autocheckpoint = 1000",
        "PRAGMA cache_size = -64000",
        "PRAGMA temp_store = MEMORY",
        "PRAGMA journal_size_limit = 67108864",
        f"PRAGMA mmap_size = {0 if is_cloud else 134217728}",
    ]
    if db_path != ":memory:" and mode in {"DELETE", "WAL", "TRUNCATE", "PERSIST", "MEMORY", "OFF"}:
        pragmas.insert(1, f"PRAGMA journal_mode = {mode}")
    for sql in pragmas:
        try:
            conn.execute(sql)
        except sqlite3.OperationalError as _exc:
            _logger.debug("sqlite pragma skipped (%s): %s", sql, _exc)


@contextmanager
def managed_connection(
    db_path: str,
    *,
    timeout: float = 15.0,
    journal_mode: str | None = None,
    immediate_write: bool = False,
    max_retries: int = 5,
    base_delay: float = 0.08,
) -> Iterator[sqlite3.Connection]:
    """Safe SQLite connection with guaranteed close(), retry on lock, and optional BEGIN IMMEDIATE."""
    _p345_tag = "P345_SQLITE_LOCK_RETRY_HARDENING"
    db_str = str(db_path) if db_path is not None else ":memory:"
    attempts, safe_delay, safe_tout = _safe_retry_params(max_retries, base_delay, timeout, default_timeout=15.0)
    if db_str and db_str != ":memory:":
        parent = os.path.dirname(os.path.abspath(db_str))
        if parent:
            os.makedirs(parent, exist_ok=True)
    conn: sqlite3.Connection | None = None
    for attempt in range(attempts):
        cand: sqlite3.Connection | None = None
        try:
            cand = sqlite3.connect(db_str, timeout=safe_tout, isolation_level=None)
            _configure_connection(cand, db_str, safe_tout, journal_mode=journal_mode)
            cand.execute("BEGIN IMMEDIATE" if immediate_write else "BEGIN")
            conn = cand
            break
        except sqlite3.OperationalError as exc:
            if cand is not None:
                try:
                    if cand.in_transaction:
                        cand.execute("ROLLBACK")
                except Exception as _rb_exc:
                    _logger.debug("sqlite rollback ignored: %s", _rb_exc)
                try:
                    cand.close()
                except Exception as _close_exc:
                    _logger.debug("sqlite close ignored: %s", _close_exc)
            if not is_transient_sqlite_error(exc) or attempt >= attempts - 1:
                raise
            time.sleep(safe_delay * (2 ** attempt) + random.uniform(0.0, 0.03))
    if conn is None:
        raise RuntimeError("managed_connection failed to open SQLite connection")
    try:
        yield conn
        if conn.in_transaction:
            for c_attempt in range(attempts):
                try:
                    conn.execute("COMMIT")
                    break
                except sqlite3.OperationalError as exc:
                    if not is_transient_sqlite_error(exc) or c_attempt >= attempts - 1:
                        raise
                    time.sleep(safe_delay * (2 ** c_attempt) + random.uniform(0.0, 0.03))
    except Exception:
        if conn.in_transaction:
            try:
                conn.execute("ROLLBACK")
            except Exception as _exc:
                _logger.debug("sqlite_resilience rollback exception: %s", _exc)
        raise
    finally:
        try:
            conn.close()
        except Exception as _exc:
            _logger.debug("sqlite_resilience close exception: %s", _exc)

_SQL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DDL_TABLE_RE = re.compile(
    r'CREATE\s+TABLE\s+IF\s+NOT\s+EXISTS\s+["`\[]?([A-Za-z_][A-Za-z0-9_]*)["`\]]?\s*\(',
    re.IGNORECASE,
)

_TABLE_CONSTRAINT_STARTS = (
    "PRIMARY",
    "FOREIGN",
    "UNIQUE",
    "CHECK",
    "CONSTRAINT",
)


def _split_top_level_commas(body: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_single = False
    in_double = False
    for ch in body:
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif ch == "," and depth == 0:
                parts.append("".join(buf).strip())
                buf = []
                continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _sanitize_add_column_def(col_def: str) -> str:
    """Make a column definition safe for SQLite ALTER TABLE ADD COLUMN."""
    cleaned = re.sub(r"\bPRIMARY\s+KEY\b", "", col_def, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bAUTOINCREMENT\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bUNIQUE\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"\bDEFAULT\s+(?:CURRENT_TIMESTAMP|CURRENT_DATE|CURRENT_TIME)\b",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    m_def = re.search(r"\bDEFAULT\s*\(", cleaned, flags=re.IGNORECASE)
    while m_def:
        start = m_def.start()
        idx = m_def.end()
        depth = 1
        while idx < len(cleaned) and depth > 0:
            if cleaned[idx] == "(":
                depth += 1
            elif cleaned[idx] == ")":
                depth -= 1
            idx += 1
        cleaned = f"{cleaned[:start]} {cleaned[idx:]}"
        m_def = re.search(r"\bDEFAULT\s*\(", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return "TEXT"
    if re.search(r"\bNOT\s+NULL\b", cleaned, flags=re.IGNORECASE) and not re.search(
        r"\bDEFAULT\b", cleaned, flags=re.IGNORECASE
    ):
        upper = cleaned.upper()
        if any(tok in upper for tok in ("INT", "REAL", "NUM", "FLOAT", "DOUBLE")):
            cleaned = f"{cleaned} DEFAULT 0"
        else:
            cleaned = f"{cleaned} DEFAULT ''"
    return cleaned


def _extract_tables_from_ddl(ddl_sql: str) -> dict[str, dict[str, str]]:
    """Parse CREATE TABLE IF NOT EXISTS blocks into {table: {col: col_def}}."""
    tables: dict[str, dict[str, str]] = {}
    for match in _DDL_TABLE_RE.finditer(ddl_sql):
        table_name = match.group(1)
        start = match.end()
        depth = 1
        in_single = False
        in_double = False
        end = start
        while end < len(ddl_sql) and depth > 0:
            ch = ddl_sql[end]
            if ch == "'" and not in_double:
                in_single = not in_single
            elif ch == '"' and not in_single:
                in_double = not in_double
            elif not in_single and not in_double:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
            end += 1
        if depth != 0:
            continue
        body = ddl_sql[start : end - 1]
        body_no_comments = re.sub(r"--[^\n]*", "", body)
        cols: dict[str, str] = {}
        for item in _split_top_level_commas(body_no_comments):
            if not item:
                continue
            first_tok = item.split(None, 1)[0].strip('"`[]').upper()
            if first_tok in _TABLE_CONSTRAINT_STARTS:
                continue
            parts = item.split(None, 1)
            col_name = parts[0].strip('"`[]')
            if not _SQL_IDENT_RE.match(col_name):
                continue
            col_def = parts[1].strip() if len(parts) > 1 else "TEXT"
            cols[col_name] = _sanitize_add_column_def(col_def)
        if cols:
            tables.setdefault(table_name, {}).update(cols)
    return tables


def ensure_table_columns(
    conn: sqlite3.Connection,
    table_name: str,
    expected_columns: dict[str, str],
) -> list[str]:
    """Auto-migrate missing columns onto an existing SQLite table without failing on legacy DBs."""
    if not isinstance(table_name, str) or not _SQL_IDENT_RE.match(table_name):
        raise ValueError(f"Invalid SQLite table name: {table_name!r}")
    if not isinstance(expected_columns, Mapping):
        raise ValueError("expected_columns must be a mapping")
    for col_name in expected_columns:
        if not isinstance(col_name, str) or not _SQL_IDENT_RE.match(col_name):
            raise ValueError(f"Invalid SQLite column name: {col_name!r}")
    cur = conn.execute(f"PRAGMA table_info({table_name})")
    existing = {str(row[1]) for row in cur.fetchall()}
    if not existing:
        return []
    added: list[str] = []
    for col_name, col_def in expected_columns.items():
        if col_name in existing:
            continue
        safe_def = _sanitize_add_column_def(col_def)
        try:
            conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {safe_def}")
            existing.add(col_name)
            added.append(col_name)
            _logger.warning(
                "Auto-migrated legacy SQLite table %s: added missing column %s (%s)",
                table_name,
                col_name,
                safe_def,
            )
        except sqlite3.OperationalError as exc:
            if "duplicate column name" not in str(exc).lower():
                _logger.warning(
                    "Could not auto-migrate column %s.%s (%s): %s",
                    table_name,
                    col_name,
                    safe_def,
                    exc,
                )
    return added


def ensure_schema_from_ddl(
    conn: sqlite3.Connection,
    ddl_sql: str,
) -> dict[str, list[str]]:
    """Verify every CREATE TABLE IF NOT EXISTS in ddl_sql has all declared columns on legacy DBs."""
    _p387_ddl_marker = "P387_SQLITE_DDL_NULL_GUARD"
    if not isinstance(ddl_sql, str) or not ddl_sql.strip():
        return {}
    migrated: dict[str, list[str]] = {}
    for table_name, cols in _extract_tables_from_ddl(ddl_sql).items():
        added = ensure_table_columns(conn, table_name, cols)
        if added:
            migrated[table_name] = added
    return migrated


def open_sqlite_wal(
    db_path: str | Path,
    *,
    timeout: float = 30.0,
    max_retries: int = 5,
    base_delay: float = 0.08,
) -> sqlite3.Connection:
    """Open a SQLite connection configured with WAL mode, NORMAL sync, and busy_timeout."""
    db_str = str(db_path) if db_path is not None else ":memory:"
    attempts, safe_delay, safe_tout = _safe_retry_params(max_retries, base_delay, timeout, default_timeout=30.0)
    if db_str and db_str != ":memory:":
        parent = os.path.dirname(os.path.abspath(db_str))
        if parent:
            os.makedirs(parent, exist_ok=True)
    for attempt in range(attempts):
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(db_str, timeout=safe_tout)
            conn.row_factory = sqlite3.Row
            _configure_connection(conn, db_str, timeout=safe_tout)
            return conn
        except sqlite3.OperationalError as exc:
            if conn is not None:
                try:
                    conn.close()
                except Exception as _close_exc:
                    _logger.debug("sqlite close ignored: %s", _close_exc)
            if not is_transient_sqlite_error(exc) or attempt >= attempts - 1:
                raise
            time.sleep(safe_delay * (2 ** attempt) + random.uniform(0.0, 0.03))
    raise RuntimeError("open_sqlite_wal exhausted retries")
