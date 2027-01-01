import logging
_logger = logging.getLogger(__name__)
import math
import os
import re
import sqlite3
import time
import uuid
from contextlib import closing
from datetime import datetime, timezone
from typing import Any

import data_persistence.gdrive_sync as _gdrive_sync
from data_persistence.gdrive_sync import _DB_LOCK, BACKUP_DIR, STATE_DB_PATH
from data_persistence.migrations import apply_sqlite_migrations
from data_persistence.state_paths import is_cloud_synced_path, resolve_sqlite_path
from worldquant_brain.sqlite_resilience import ensure_schema_from_ddl


_P323_AUTH_STATE_HARDENED = True
_P415_DB_MIGRATION_GUARD = True


def _replace_with_retry(src_path: str, dst_path: str, *, attempts: int = 5, base_delay: float = 0.05) -> None:
    """Atomically replace dst_path with retry on transient Windows PermissionError."""
    safe_attempts = 5
    if not isinstance(attempts, bool):
        try:
            af = float(attempts)
            if math.isfinite(af):
                safe_attempts = max(1, min(20, int(af)))
        except (TypeError, ValueError, OverflowError):
            safe_attempts = 5
    safe_delay = 0.05
    if not isinstance(base_delay, bool):
        try:
            df = float(base_delay)
            if math.isfinite(df) and df >= 0.0:
                safe_delay = min(df, 5.0)
        except (TypeError, ValueError, OverflowError):
            safe_delay = 0.05
    for attempt in range(safe_attempts):
        try:
            os.replace(src_path, dst_path)
            return
        except PermissionError:
            if attempt >= safe_attempts - 1:
                raise
            time.sleep(safe_delay * (2 ** attempt))


class DatabaseMigrationManager:
    """
    SQLite 持久化資料庫遷移管理
    支援：
    1. 啟用 WAL (Write-Ahead Logging)、synchronous=FULL、foreign_keys=ON、busy_timeout=15000
    2. 建立完整資料表與版本控制表 schema_migrations
    3. 可重跑 migration 腳本
    4. 升級前自動執行 sqlite3.backup() 建立還原快照，並可執行 restore
    """

    def __init__(self, db_path: str | None = None, backup_dir: str | None = None):
        if db_path is None:
            from data_persistence.state_paths import resolve_canonical_system_state_db
            resolved = str(resolve_canonical_system_state_db(os.path.join(_gdrive_sync.DATA_DIR, "system_state.db")))
            self.db_path = resolved or _gdrive_sync.STATE_DB_PATH
        else:
            cleaned_db = str(db_path).strip()
            if not cleaned_db:
                raise ValueError("db_path must not be empty")
            self.db_path = cleaned_db
        self.backup_dir = str(backup_dir).strip() if backup_dir is not None else _gdrive_sync.BACKUP_DIR
        if str(self.db_path) != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        os.makedirs(self.backup_dir, exist_ok=True)

    def get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        try:
            conn.execute("PRAGMA busy_timeout = 15000;")
            is_cloud = bool(str(self.db_path) != ":memory:" and is_cloud_synced_path(self.db_path))
            if is_cloud:
                conn.execute("PRAGMA journal_mode = DELETE;")
            else:
                conn.execute("PRAGMA journal_mode = WAL;")
                conn.execute("PRAGMA wal_autocheckpoint = 1000;")
            conn.execute("PRAGMA synchronous = FULL;")
            conn.execute("PRAGMA foreign_keys = ON;")
            return conn
        except Exception:
            conn.close()
            raise

    def backup_database(self, prefix: str = "migration") -> str:
        """升級前線上熱備份 (sqlite3.backup())"""
        safe_prefix = re.sub(r"[^A-Za-z0-9._-]+", "_", str(prefix or "migration")).strip("._") or "migration"
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        backup_file = os.path.join(self.backup_dir, f"{safe_prefix}_backup_{ts}.db")
        tmp_file = os.path.join(
            self.backup_dir, f".{safe_prefix}_backup_{ts}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        )
        with _DB_LOCK:
            if isinstance(self.db_path, str) and self.db_path != ":memory:" and os.path.isfile(self.db_path):
                try:
                    with closing(sqlite3.connect(self.db_path, timeout=15.0)) as src_conn:
                        src_conn.execute("PRAGMA busy_timeout = 15000;")
                        with closing(sqlite3.connect(tmp_file, timeout=15.0)) as dst_conn:
                            src_conn.backup(dst_conn)
                    _replace_with_retry(tmp_file, backup_file)
                finally:
                    if os.path.exists(tmp_file):
                        try:
                            os.unlink(tmp_file)
                        except OSError as _exc_l115:
                            _logger.debug("Suppressed %s at database_migration.py:115: %s", type(_exc_l115).__name__, _exc_l115)
            else:
                return ""
        return backup_file

    def restore_database(self, backup_file: str | os.PathLike[str]) -> bool:
        """從備份檔案線上復原主資料庫 (sqlite3.backup())"""
        if backup_file is None or not isinstance(backup_file, (str, os.PathLike)):
            return False
        backup_path = str(backup_file).strip()
        if not backup_path:
            return False
        if not os.path.isfile(backup_path):
            raise FileNotFoundError(f"Backup file not found: {backup_path}")
        if self.db_path != ":memory:" and os.path.abspath(backup_path) == os.path.abspath(self.db_path):
            return True
        with _DB_LOCK:
            with closing(sqlite3.connect(backup_path, timeout=15.0)) as src_conn:
                with closing(sqlite3.connect(self.db_path, timeout=15.0)) as dst_conn:
                    dst_conn.execute("PRAGMA busy_timeout = 15000;")
                    src_conn.backup(dst_conn)
        return True

    def init_migration_table(self, conn: sqlite3.Connection):
        cols = conn.execute("PRAGMA table_info(schema_migrations)").fetchall()
        if cols:
            ver_col = next((c for c in cols if str(c[1]).lower() == "version"), None)
            if ver_col is not None and str(ver_col[2] or "").strip().upper() != "TEXT":
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS schema_migrations_v2 (
                        version TEXT PRIMARY KEY,
                        description TEXT NOT NULL,
                        applied_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO schema_migrations_v2 (version, description, applied_at)
                    SELECT CAST(version AS TEXT), description, applied_at FROM schema_migrations
                    """
                )
                conn.execute("DROP TABLE schema_migrations")
                conn.execute("ALTER TABLE schema_migrations_v2 RENAME TO schema_migrations")
        else:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version TEXT PRIMARY KEY,
                    description TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                )
            """)
        conn.commit()

    def get_applied_versions(self, conn: sqlite3.Connection) -> list[int]:
        """Return integer migration versions safely even if string versions from migrations.py exist."""
        self.init_migration_table(conn)
        cur = conn.cursor()
        cur.execute("SELECT version FROM schema_migrations")
        versions: list[int] = []
        for (raw_ver,) in cur.fetchall():
            try:
                versions.append(int(raw_ver))
            except (TypeError, ValueError):
                continue
        return sorted(set(versions))

    def run_migrations(self) -> dict[str, Any]:
        """
        執行資料庫遷移
        每筆 migration 前先 backup，遇錯可安全還原
        """
        backup_file = self.backup_database(prefix="pre_migration")
        migrations = [
            (1, "Create core trading tables", self._migration_v1),
            (2, "Create idempotency and manual control tables", self._migration_v2),
            (3, "Add reconciliation indices and constraints", self._migration_v3),
        ]

        newly_applied: list[int] = []
        try:
            with closing(self.get_connection()) as conn:
                if not conn.in_transaction:
                    conn.execute("BEGIN IMMEDIATE")
                self.init_migration_table(conn)
                applied = set(self.get_applied_versions(conn))

                for ver, desc, func in migrations:
                    if ver not in applied:
                        if not conn.in_transaction:
                            conn.execute("BEGIN IMMEDIATE")
                        func(conn)
                        conn.execute(
                            "INSERT INTO schema_migrations (version, description, applied_at) VALUES (?, ?, ?)",
                            (str(ver), desc, datetime.now(timezone.utc).isoformat()),
                        )
                        conn.commit()
                        newly_applied.append(ver)
                if conn.in_transaction:
                    conn.commit()
                gov_res = apply_sqlite_migrations(conn)
            return {
                "success": True,
                "backup_file": backup_file,
                "newly_applied": newly_applied,
                "current_version": max(applied.union(newly_applied)) if (applied or newly_applied) else 0,
                "governance_sql_migrations": gov_res.get("sql_migrations_applied", []),
            }
        except Exception as e:
            restore_error = ""
            if backup_file:
                try:
                    self.restore_database(backup_file)
                except Exception as r_exc:
                    restore_error = str(r_exc)
            out = {"success": False, "error": str(e), "restored_from": backup_file}
            if restore_error:
                out["restore_error"] = restore_error
            return out

    def _migration_v1(self, conn: sqlite3.Connection):
        ddl = """
            CREATE TABLE IF NOT EXISTS bot_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                message TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS bot_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
            );
            CREATE TABLE IF NOT EXISTS post_mortems (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                symbol TEXT NOT NULL,
                entry_price REAL,
                exit_price REAL,
                loss_amount REAL,
                loss_pct REAL,
                cause_analysis TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS orders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                exchange_order_id TEXT,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                order_type TEXT NOT NULL,
                price REAL NOT NULL,
                amount REAL NOT NULL,
                cost REAL,
                fee REAL,
                status TEXT NOT NULL,
                reason TEXT,
                timestamp TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS positions (
                symbol TEXT PRIMARY KEY,
                side TEXT NOT NULL,
                contracts REAL NOT NULL,
                entry_price REAL NOT NULL,
                unrealized_pnl REAL,
                leverage INTEGER DEFAULT 1,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS trade_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                action TEXT NOT NULL,
                side TEXT NOT NULL,
                price REAL NOT NULL,
                amount REAL NOT NULL,
                pnl REAL,
                pnl_pct REAL,
                reason TEXT,
                timestamp TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS account_equity (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                total_equity REAL NOT NULL,
                balance_usdt REAL NOT NULL,
                unrealized_pnl REAL NOT NULL,
                timestamp TEXT NOT NULL
            );
        """
        cur = conn.cursor()
        for stmt in (s.strip() for s in ddl.split(";") if s.strip()):
            cur.execute(stmt)
        ensure_schema_from_ddl(conn, ddl)

    def _migration_v2(self, conn: sqlite3.Connection):
        ddl = """
            CREATE TABLE IF NOT EXISTS idempotent_orders (
                client_order_id TEXT PRIMARY KEY,
                idempotency_key TEXT UNIQUE NOT NULL,
                exchange_order_id TEXT,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                order_type TEXT NOT NULL,
                amount REAL NOT NULL,
                price REAL,
                state TEXT NOT NULL,
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS manual_overrides (
                symbol TEXT PRIMARY KEY,
                is_locked INTEGER NOT NULL DEFAULT 1,
                lock_reason TEXT,
                locked_at TEXT NOT NULL,
                ttl_seconds INTEGER NOT NULL DEFAULT 3600,
                stop_loss_price REAL,
                take_profit_price REAL,
                updated_at TEXT NOT NULL
            );
        """
        cur = conn.cursor()
        for stmt in (s.strip() for s in ddl.split(";") if s.strip()):
            cur.execute(stmt)
        ensure_schema_from_ddl(conn, ddl)

    def _migration_v3(self, conn: sqlite3.Connection):
        cur = conn.cursor()
        cur.execute("CREATE INDEX IF NOT EXISTS idx_idempotent_orders_key ON idempotent_orders(idempotency_key)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_orders_symbol ON orders(symbol)")
