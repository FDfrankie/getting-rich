"""Unified SQLite & PostgreSQL repository interfaces with transactional advisory locks (Phase 2)."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from contextlib import closing
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, TypeVar

from data_persistence.migrations import REQUIRED_TABLES, apply_sqlite_migrations

_T = TypeVar("_T")
_repo_logger = logging.getLogger(__name__)
_TRANSIENT_SQLITE_ERRORS = ("database is locked", "database table is locked", "database schema is locked", "busy")


def _safe_db_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError, OverflowError):
        return None


_P394_REPOSITORIES_GUARD = True
_P415_REPOSITORIES_GUARD = True


def _sanitize_json_payload(value: Any) -> Any:
    if type(value).__module__ == "numpy" and hasattr(value, "item") and getattr(value, "ndim", 0) == 0:
        value = value.item()
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json_payload(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_sanitize_json_payload(v) for v in value]
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def advisory_lock_key(namespace: str, key: str) -> int:
    """Compute a deterministic 64-bit signed integer key for PostgreSQL pg_try_advisory_lock."""
    digest = hashlib.sha256(f"{namespace}:{key}".encode("utf-8")).digest()[:8]
    val = int.from_bytes(digest, byteorder="big", signed=False)
    return val - (1 << 63) if val >= (1 << 63) else val


class DurableRepositoryProtocol(Protocol):
    def acquire_advisory_lock(self, namespace: str, key: str, owner: str) -> bool: ...
    def release_advisory_lock(self, namespace: str, key: str, owner: str) -> None: ...
    def upsert_alpha(self, alpha: Mapping[str, Any]) -> dict[str, Any]: ...
    def record_audit_event(self, event_type: str, actor: str, entity_id: str | None, previous_state: str | None, next_state: str | None, reason: str, payload: Mapping[str, Any] | None = None) -> str: ...
    def claim_daily_scheduler_run(self, taipei_date: str, worker_id: str, scheduled_at: str) -> tuple[bool, str | None]: ...


class SQLiteRepository:
    """Local single-process SQLite repository implementing all 9 domain repository contracts."""

    _lock_guard = threading.Lock()

    def __init__(self, db_path: str | Path) -> None:
        if db_path is None:
            raise ValueError("db_path must not be empty")
        cleaned_path = str(db_path).strip()
        if not cleaned_path:
            raise ValueError("db_path must not be empty")
        self.db_path = cleaned_path
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as conn, conn:
            conn.execute("CREATE TABLE IF NOT EXISTS advisory_locks (lock_id INTEGER PRIMARY KEY, owner TEXT NOT NULL, acquired_at TEXT NOT NULL)")
            apply_sqlite_migrations(conn)

    def connect(self) -> sqlite3.Connection:
        try:
            from quant_core.db import open_managed_connection
            return open_managed_connection(self.db_path, timeout=30.0, row_factory=sqlite3.Row)
        except Exception:
            conn = sqlite3.connect(self.db_path, timeout=30.0)
            try:
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA foreign_keys=ON")
                conn.execute("PRAGMA busy_timeout=30000")
                conn.execute("PRAGMA synchronous=NORMAL")
                return conn
            except Exception:
                conn.close()
                raise

    def _run_write_tx(self, op_name: str, fn: Callable[[sqlite3.Connection], _T], *, max_retries: int = 3) -> _T:
        # P288: guard max_retries against bool/NaN/Inf/OverflowError
        attempts = 3
        if not isinstance(max_retries, bool):
            try:
                rf = float(max_retries)
                if math.isfinite(rf):
                    attempts = max(1, min(20, int(rf)))
            except (TypeError, ValueError, OverflowError):
                attempts = 3
        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                with closing(self.connect()) as conn, conn:
                    conn.execute("BEGIN IMMEDIATE")
                    return fn(conn)
            except sqlite3.OperationalError as exc:
                last_exc = exc
                msg = str(exc).lower()
                if not any(tok in msg for tok in _TRANSIENT_SQLITE_ERRORS) or attempt >= attempts - 1:
                    raise
                _repo_logger.debug("SQLiteRepository.%s retry %d/%d after lock: %s", op_name, attempt + 1, attempts, exc)
                time.sleep(0.05 * (2 ** attempt))
        assert last_exc is not None
        raise last_exc

    def acquire_advisory_lock(self, namespace: str, key: str, owner: str, ttl_seconds: int = 1800) -> bool:
        clean_owner = str(owner).strip() if owner is not None else ""
        if not clean_owner:
            raise ValueError("owner must not be empty")
        owner = clean_owner
        lock_id = advisory_lock_key(namespace, key)
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat(timespec="microseconds")
        # P288: guard ttl_seconds against bool/NaN/Inf/OverflowError
        safe_ttl = 1800
        if not isinstance(ttl_seconds, bool):
            try:
                tf = float(ttl_seconds)
                if math.isfinite(tf):
                    safe_ttl = max(1, min(86400 * 30, int(tf)))
            except (TypeError, ValueError, OverflowError):
                safe_ttl = 1800
        cutoff = (now_dt - timedelta(seconds=safe_ttl)).isoformat(timespec="microseconds")

        def _tx(conn: sqlite3.Connection) -> bool:
            conn.execute("DELETE FROM advisory_locks WHERE lock_id=? AND acquired_at < ?", (lock_id, cutoff))
            try:
                conn.execute(
                    "INSERT INTO advisory_locks (lock_id, owner, acquired_at) VALUES (?, ?, ?)",
                    (lock_id, owner, now),
                )
                return True
            except sqlite3.IntegrityError:
                return False

        with self._lock_guard:
            return self._run_write_tx("acquire_advisory_lock", _tx)

    def release_advisory_lock(self, namespace: str, key: str, owner: str) -> None:
        lock_id = advisory_lock_key(namespace, key)

        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute("DELETE FROM advisory_locks WHERE lock_id=? AND owner=?", (lock_id, owner))

        with self._lock_guard:
            self._run_write_tx("release_advisory_lock", _tx)

    def upsert_alpha(self, alpha: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(alpha, Mapping):
            raise ValueError("alpha must be a mapping")
        expr = str(alpha.get("expression") or "").strip()
        if not expr:
            raise ValueError("alpha expression must not be empty")
        expr_hash = str(alpha.get("expression_hash") or hashlib.sha256(expr.encode("utf-8")).hexdigest())
        alpha_id = str(alpha.get("alpha_id") or alpha.get("name") or f"alpha_{expr_hash[:12]}")
        now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        raw_uc = alpha.get("utility_components")
        safe_uc = dict(raw_uc) if isinstance(raw_uc, Mapping) else {}
        utility_json = json.dumps(
            _sanitize_json_payload(safe_uc),
            sort_keys=True,
            default=str,
            allow_nan=False,
        )

        def _tx(conn: sqlite3.Connection) -> dict[str, Any]:
            existing = conn.execute("SELECT * FROM alphas WHERE expression_hash=?", (expr_hash,)).fetchone()
            if existing:
                return dict(existing) | {"idempotent_duplicate": True}
            conn.execute(
                """
                INSERT INTO alphas (
                    alpha_id, name, expression, expression_hash, ast_family_hash, status,
                    brain_simulation_id, brain_alpha_id, sharpe, fitness, turnover, margin_bps,
                    drawdown, is_check_status, self_correlation, submission_utility,
                    utility_components_json, submitted_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alpha_id,
                    str(alpha.get("name") or alpha_id),
                    expr,
                    expr_hash,
                    alpha.get("ast_family_hash"),
                    str(alpha.get("status") or "GENERATED"),
                    alpha.get("brain_simulation_id"),
                    alpha.get("brain_alpha_id"),
                    _safe_db_float(alpha.get("sharpe")),
                    _safe_db_float(alpha.get("fitness")),
                    _safe_db_float(alpha.get("turnover")),
                    _safe_db_float(alpha.get("margin_bps")),
                    _safe_db_float(alpha.get("drawdown")),
                    alpha.get("is_check_status"),
                    _safe_db_float(alpha.get("self_correlation")),
                    _safe_db_float(alpha.get("submission_utility")),
                    utility_json,
                    alpha.get("submitted_at"),
                    str(alpha.get("created_at") or now),
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM alphas WHERE expression_hash=?", (expr_hash,)).fetchone()
            return dict(row) | {"idempotent_duplicate": False}

        return self._run_write_tx("upsert_alpha", _tx)

    def claim_daily_scheduler_run(self, taipei_date: str, worker_id: str, scheduled_at: str) -> tuple[bool, str | None]:
        if not self.acquire_advisory_lock("scheduler_daily", taipei_date, worker_id):
            return False, None
        run_id = uuid.uuid4().hex
        now = datetime.now(timezone.utc).isoformat(timespec="microseconds")

        def _tx(conn: sqlite3.Connection) -> tuple[bool, str | None]:
            try:
                conn.execute(
                    """
                    INSERT INTO brain_scheduler_runs (taipei_date, run_id, scheduled_at, claimed_at, claimed_by, status)
                    VALUES (?, ?, ?, ?, ?, 'CLAIMED')
                    """,
                    (taipei_date, run_id, scheduled_at, now, worker_id),
                )
                return True, run_id
            except sqlite3.IntegrityError:
                return False, None

        try:
            return self._run_write_tx("claim_daily_scheduler_run", _tx)
        finally:
            try:
                self.release_advisory_lock("scheduler_daily", taipei_date, worker_id)
            except Exception as rel_exc:
                _repo_logger.warning(
                    "claim_daily_scheduler_run release_advisory_lock failed (%s/%s): %s",
                    taipei_date,
                    worker_id,
                    rel_exc,
                )

    def record_audit_event(
        self,
        event_type: str,
        actor: str,
        entity_id: str | None,
        previous_state: str | None,
        next_state: str | None,
        reason: str,
        payload: Mapping[str, Any] | None = None,
    ) -> str:
        event_id = uuid.uuid4().hex
        now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        safe_payload = dict(payload) if isinstance(payload, Mapping) else ({"raw": payload} if payload is not None else {})
        payload_json = json.dumps(
            _sanitize_json_payload(safe_payload),
            ensure_ascii=False,
            sort_keys=True,
            default=str,
            allow_nan=False,
        )

        def _tx(conn: sqlite3.Connection) -> str:
            conn.execute(
                """
                INSERT INTO audit_events (event_id, event_type, actor, entity_id, previous_state, next_state, reason, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    event_type,
                    actor,
                    entity_id,
                    previous_state,
                    next_state,
                    reason,
                    payload_json,
                    now,
                ),
            )
            return event_id

        return self._run_write_tx("record_audit_event", _tx)


_repo_logger = logging.getLogger(__name__)


class PostgresRepository(SQLiteRepository):
    """PostgreSQL compatibility adapter. Currently persists to a local SQLite fallback until native psycopg driver is enabled."""

    def __init__(self, database_url: str | None = None, fallback_sqlite_path: str | Path | None = None) -> None:
        self.database_url = database_url or os.getenv("DATABASE_URL", "")
        self.is_sqlite_fallback = True
        from data_persistence.state_paths import resolve_sqlite_path
        fallback = fallback_sqlite_path or resolve_sqlite_path(
            "POSTGRES_COMPAT_DB_PATH",
            "postgres_compat.db",
            Path(__file__).resolve().parent / "postgres_compat.db",
        )
        if self.database_url:
            _repo_logger.warning(
                "PostgresRepository: DATABASE_URL is configured, but native PostgreSQL driver is not enabled; "
                "falling back to local SQLite at %s",
                fallback,
            )
        super().__init__(fallback)

    def pg_advisory_lock_sql(self, namespace: str, key: str) -> tuple[str, int]:
        return "SELECT pg_try_advisory_lock(%s);", advisory_lock_key(namespace, key)
