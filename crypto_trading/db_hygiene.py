"""Safe cleanup helper for synthetic unit-test rows that polluted the live state DB."""
from __future__ import annotations

import logging
import os
import sqlite3
import time
import uuid
from contextlib import closing
from datetime import datetime, timezone

_logger = logging.getLogger(__name__)

SYNTHETIC_REASONS = ("Open Long", "Close Long", "Open Short", "Close Short", "unit_test")
SYNTHETIC_EXCHANGE_IDS = ("987654321",)
_WAL_CHECKPOINT_MODES = frozenset({"PASSIVE", "FULL", "RESTART", "TRUNCATE"})


def _replace_with_retry(src_path: str, dst_path: str, *, attempts: int = 5, base_delay: float = 0.05) -> None:
    """Atomically replace dst_path with retry on transient Windows PermissionError."""
    for attempt in range(max(1, attempts)):
        try:
            os.replace(src_path, dst_path)
            return
        except PermissionError:
            if attempt >= attempts - 1:
                raise
            time.sleep(base_delay * (2 ** attempt))


def checkpoint_wal(db_path: str | None = None, *, mode: str = "TRUNCATE") -> dict:
    """Run a safe SQLite WAL checkpoint with guaranteed connection close()."""
    if db_path is None:
        from data_persistence.gdrive_sync import STATE_DB_PATH

        db_path = STATE_DB_PATH
    norm_mode = str(mode or "TRUNCATE").strip().upper()
    if norm_mode not in _WAL_CHECKPOINT_MODES:
        raise ValueError(f"Unsupported WAL checkpoint mode: {mode!r}")
    with closing(sqlite3.connect(db_path, timeout=30.0)) as conn:
        conn.execute("PRAGMA busy_timeout=30000")
        row = conn.execute(f"PRAGMA wal_checkpoint({norm_mode})").fetchone()
    busy, log_frames, checkpointed_frames = (int(row[0]), int(row[1]), int(row[2])) if row else (0, 0, 0)
    return {
        "db_path": db_path,
        "mode": norm_mode,
        "busy": busy,
        "log_frames": log_frames,
        "checkpointed_frames": checkpointed_frames,
    }


def purge_synthetic_test_rows(db_path: str | None = None, *, dry_run: bool = True, backup_dir: str | None = None) -> dict:
    """Delete synthetic test rows from `trade_logs` and `orders` (never touches real BOT/TESTNET rows).

    dry_run=True only counts. Otherwise takes a sqlite3.backup() snapshot first, deletes in one IMMEDIATE txn,
    and checkpoints WAL (TRUNCATE) so deleted test rows are flushed from the WAL file.
    """
    if db_path is None:
        from data_persistence.gdrive_sync import STATE_DB_PATH

        db_path = STATE_DB_PATH
    ph = ",".join("?" * len(SYNTHETIC_REASONS))
    ph_ids = ",".join("?" * len(SYNTHETIC_EXCHANGE_IDS))
    where_tl = f"reason IN ({ph})"
    where_ord = f"(reason IN ({ph}) OR exchange_order_id IN ({ph_ids}))"
    params_tl = SYNTHETIC_REASONS
    params_ord = SYNTHETIC_REASONS + SYNTHETIC_EXCHANGE_IDS
    result: dict = {"db_path": db_path, "dry_run": dry_run}
    with closing(sqlite3.connect(db_path, timeout=30.0)) as conn:
        conn.execute("PRAGMA busy_timeout=30000")
        result["trade_logs_matched"] = conn.execute(f"SELECT COUNT(*) FROM trade_logs WHERE {where_tl}", params_tl).fetchone()[0]
        result["orders_matched"] = conn.execute(f"SELECT COUNT(*) FROM orders WHERE {where_ord}", params_ord).fetchone()[0]
        if dry_run:
            return result
        bdir = backup_dir or os.path.join(os.path.dirname(os.path.abspath(db_path)), "backups")
        os.makedirs(bdir, exist_ok=True)
        bfile = os.path.join(bdir, f"pre_purge_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.db")
        tmp_bfile = os.path.join(bdir, f".{os.path.basename(bfile)}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            with closing(sqlite3.connect(tmp_bfile, timeout=30.0)) as dst:
                conn.backup(dst)
            _replace_with_retry(tmp_bfile, bfile)
        finally:
            if os.path.exists(tmp_bfile):
                try:
                    os.unlink(tmp_bfile)
                except OSError as _unlink_exc:
                    _logger.warning("Failed removing temp backup %s: %s", tmp_bfile, _unlink_exc)
        result["backup"] = bfile
        conn.execute("BEGIN IMMEDIATE")
        try:
            result["trade_logs_deleted"] = conn.execute(f"DELETE FROM trade_logs WHERE {where_tl}", params_tl).rowcount
            result["orders_deleted"] = conn.execute(f"DELETE FROM orders WHERE {where_ord}", params_ord).rowcount
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        try:
            row = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            if row:
                result["wal_checkpoint"] = {
                    "busy": int(row[0]),
                    "log_frames": int(row[1]),
                    "checkpointed_frames": int(row[2]),
                }
        except sqlite3.OperationalError as _wal_exc:
            _logger.debug("WAL checkpoint skipped on %s: %s", db_path, _wal_exc)
    return result
