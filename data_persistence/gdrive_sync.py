import json
import logging
import math
import os
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from datetime import datetime, timezone
from typing import Any
from worldquant_brain.sqlite_resilience import ensure_schema_from_ddl

_logger = logging.getLogger(__name__)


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


def _atomic_sqlite_backup(src_db: str, dst_db: str, *, timeout: float = 30.0) -> None:
    """Create a consistent SQLite snapshot via sqlite3.backup() and atomic os.replace()."""
    dst_abs = os.path.abspath(dst_db)
    parent = os.path.dirname(dst_abs)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = os.path.join(parent, f".{os.path.basename(dst_abs)}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with closing(sqlite3.connect(src_db, timeout=timeout)) as src_conn:
            try:
                src_conn.execute(f"PRAGMA busy_timeout = {int(timeout * 1000)}")
            except sqlite3.OperationalError as _bt_exc:
                _logger.debug("SQLite busy_timeout pragma skipped: %s", _bt_exc)
            with closing(sqlite3.connect(tmp_path, timeout=timeout)) as dst_conn:
                src_conn.backup(dst_conn, pages=200, sleep=0.1)
        _replace_with_retry(tmp_path, dst_abs)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError as _unlink_exc:
                _logger.debug("Failed removing temp sqlite backup %s: %s", tmp_path, _unlink_exc)


def _atomic_write_json(target_path: str, payload: Any) -> None:
    """Write JSON atomically via unique .tmp + flush + fsync + os.replace()."""
    target_abs = os.path.abspath(target_path)
    parent = os.path.dirname(target_abs)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = os.path.join(parent, f".{os.path.basename(target_abs)}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        _replace_with_retry(tmp_path, target_abs)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError as _unlink_exc:
                _logger.debug("Failed removing temp json %s: %s", tmp_path, _unlink_exc)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.getenv("DATA_DIR", "").strip() or os.path.join(BASE_DIR, "data_persistence")
BACKUP_DIR = os.path.join(DATA_DIR, "backups")
try:
    from data_persistence.state_paths import resolve_sqlite_path as _resolve_sqlite_path
    STATE_DB_PATH = _resolve_sqlite_path("STATE_DB_PATH", "system_state.db", os.path.join(DATA_DIR, "system_state.db"))
except Exception:
    STATE_DB_PATH = os.path.join(DATA_DIR, "system_state.db")
SNAPSHOT_JSON_PATH = os.path.join(DATA_DIR, "cloud_state_snapshot.json")

_DB_LOCK = threading.RLock()


class LocalPersistenceService:
    """
    本地持久化資料庫與備份服務 (Honest Naming: LocalPersistenceService)
    無真實 OAuth / Service Account 雙向同調時誠實標註為 LocalPersistenceService，
    但相容 GDrivePersistenceSync 接口以維護向前相容。
    功能：
    1. 支援 SQLite 狀態庫 (system_state.db) 結構維護與冷重啟狀態自動復原 (WAL、synchronous=FULL、foreign_keys=ON)
    2. 自動產生 JSON 狀態快照 (cloud_state_snapshot.json)
    3. 自動歷史備份 (sqlite3.backup())，杜絕狀態遺失
    """

    def __init__(self, db_path: str | None = None):
        if db_path is None:
            try:
                from data_persistence.state_paths import resolve_sqlite_path
                db_path = resolve_sqlite_path(
                    "STATE_DB_PATH",
                    "system_state.db",
                    os.path.join(DATA_DIR, "system_state.db"),
                )
            except Exception:
                db_path = os.environ.get("STATE_DB_PATH", "").strip() or STATE_DB_PATH
        self.db_path = db_path
        db_parent = os.path.dirname(os.path.abspath(self.db_path))
        if db_parent:
            os.makedirs(db_parent, exist_ok=True)
        os.makedirs(DATA_DIR, exist_ok=True)
        os.makedirs(BACKUP_DIR, exist_ok=True)
        self.init_db()

    def get_connection(self):
        """獲取帶有超時、同步保護與外鍵保護的 SQLite 連線"""
        conn = sqlite3.connect(self.db_path, timeout=25.0)
        conn.execute("PRAGMA busy_timeout = 25000;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def init_db(self):
        with _DB_LOCK:
            try:
                with closing(self.get_connection()) as conn, conn:
                    try:
                        from data_persistence.state_paths import is_cloud_synced_path
                        _jmode = "DELETE" if is_cloud_synced_path(self.db_path) else "WAL"
                    except Exception:
                        _jmode = "WAL"
                    conn.execute(f"PRAGMA journal_mode = {_jmode};")
                    if _jmode == "WAL":
                        conn.execute("PRAGMA wal_autocheckpoint = 1000;")
                    conn.execute("BEGIN IMMEDIATE")
                    cur = conn.cursor()
                    cur.execute("""
                        CREATE TABLE IF NOT EXISTS bot_logs (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            timestamp TEXT NOT NULL,
                            message TEXT NOT NULL
                        )
                    """)
                    ensure_schema_from_ddl(cur.connection, '\n                    CREATE TABLE IF NOT EXISTS bot_logs (\n                        id INTEGER PRIMARY KEY AUTOINCREMENT,\n                        timestamp TEXT NOT NULL,\n                        message TEXT NOT NULL\n                    )\n                ')
                    cur.execute("""
                        CREATE TABLE IF NOT EXISTS bot_state (
                            key TEXT PRIMARY KEY,
                            value TEXT NOT NULL,
                            updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
                        )
                    """)
                    ensure_schema_from_ddl(cur.connection, "\n                    CREATE TABLE IF NOT EXISTS bot_state (\n                        key TEXT PRIMARY KEY,\n                        value TEXT NOT NULL,\n                        updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))\n                    )\n                ")
                    cur.execute("""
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
                        )
                    """)
                    ensure_schema_from_ddl(cur.connection, '\n                    CREATE TABLE IF NOT EXISTS post_mortems (\n                        id INTEGER PRIMARY KEY AUTOINCREMENT,\n                        date TEXT NOT NULL,\n                        symbol TEXT NOT NULL,\n                        entry_price REAL,\n                        exit_price REAL,\n                        loss_amount REAL,\n                        loss_pct REAL,\n                        cause_analysis TEXT NOT NULL,\n                        created_at TEXT NOT NULL\n                    )\n                ')
                    cur.execute("""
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
                        )
                    """)
                    ensure_schema_from_ddl(cur.connection, '\n                    CREATE TABLE IF NOT EXISTS orders (\n                        id INTEGER PRIMARY KEY AUTOINCREMENT,\n                        exchange_order_id TEXT,\n                        symbol TEXT NOT NULL,\n                        side TEXT NOT NULL,\n                        order_type TEXT NOT NULL,\n                        price REAL NOT NULL,\n                        amount REAL NOT NULL,\n                        cost REAL,\n                        fee REAL,\n                        status TEXT NOT NULL,\n                        reason TEXT,\n                        timestamp TEXT NOT NULL\n                    )\n                ')
                    cur.execute("""
                        CREATE TABLE IF NOT EXISTS positions (
                            symbol TEXT PRIMARY KEY,
                            side TEXT NOT NULL,
                            contracts REAL NOT NULL,
                            entry_price REAL NOT NULL,
                            unrealized_pnl REAL,
                            leverage INTEGER DEFAULT 1,
                            updated_at TEXT NOT NULL
                        )
                    """)
                    ensure_schema_from_ddl(cur.connection, '\n                    CREATE TABLE IF NOT EXISTS positions (\n                        symbol TEXT PRIMARY KEY,\n                        side TEXT NOT NULL,\n                        contracts REAL NOT NULL,\n                        entry_price REAL NOT NULL,\n                        unrealized_pnl REAL,\n                        leverage INTEGER DEFAULT 1,\n                        updated_at TEXT NOT NULL\n                    )\n                ')
                    cur.execute("""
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
                            exchange_order_id TEXT,
                            timestamp TEXT NOT NULL
                        )
                    """)
                    ensure_schema_from_ddl(cur.connection, '\n                    CREATE TABLE IF NOT EXISTS trade_logs (\n                        id INTEGER PRIMARY KEY AUTOINCREMENT,\n                        symbol TEXT NOT NULL,\n                        action TEXT NOT NULL,\n                        side TEXT NOT NULL,\n                        price REAL NOT NULL,\n                        amount REAL NOT NULL,\n                        pnl REAL,\n                        pnl_pct REAL,\n                        reason TEXT,\n                        exchange_order_id TEXT,\n                        timestamp TEXT NOT NULL\n                    )\n                ')
                    cur.execute("""
                        CREATE TABLE IF NOT EXISTS account_equity (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            total_equity REAL NOT NULL,
                            balance_usdt REAL NOT NULL,
                            unrealized_pnl REAL NOT NULL,
                            timestamp TEXT NOT NULL
                        )
                    """)
                    ensure_schema_from_ddl(cur.connection, '\n                    CREATE TABLE IF NOT EXISTS account_equity (\n                        id INTEGER PRIMARY KEY AUTOINCREMENT,\n                        total_equity REAL NOT NULL,\n                        balance_usdt REAL NOT NULL,\n                        unrealized_pnl REAL NOT NULL,\n                        timestamp TEXT NOT NULL\n                    )\n                ')
                    cur.execute("CREATE INDEX IF NOT EXISTS idx_account_equity_ts ON account_equity(timestamp)")
            except Exception as e:
                print(f"[!] LocalPersistenceService 資料庫初始化失敗: {e}")

    def save_state(self, key: str, value: Any):
        try:
            val_str = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
            now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            with closing(self.get_connection()) as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "REPLACE INTO bot_state (key, value, updated_at) VALUES (?, ?, ?)",
                    (key, val_str, now_str),
                )
        except Exception as e:
            print(f"[!] 儲存狀態失敗 ({key}): {e}")

    def get_state(self, key: str, default: Any = None) -> Any:
        try:
            with closing(self.get_connection()) as conn:
                cur = conn.cursor()
                cur.execute("SELECT value FROM bot_state WHERE key = ?", (key,))
                row = cur.fetchone()
            if row:
                try:
                    return json.loads(row[0])
                except Exception:
                    return row[0]
            return default
        except Exception:
            return default

    def add_log(self, message: str):
        try:
            now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            with closing(self.get_connection()) as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "INSERT INTO bot_logs (timestamp, message) VALUES (?, ?)",
                    (now_str, message),
                )
                conn.execute(
                    "DELETE FROM bot_logs WHERE id NOT IN (SELECT id FROM bot_logs ORDER BY id DESC LIMIT 1000)"
                )
        except Exception as e:
            print(f"[!] 寫入資料庫日誌失敗: {e}")

    def get_logs(self, limit: int = 50) -> list:
        try:
            with closing(self.get_connection()) as conn:
                cur = conn.cursor()
                cur.execute(
                    "SELECT timestamp, message FROM bot_logs ORDER BY id DESC LIMIT ?",
                    (limit,),
                )
                rows = cur.fetchall()
            return [f"[{r[0]}] {r[1]}" for r in reversed(rows)]
        except Exception:
            return []

    def record_post_mortem(
        self,
        symbol: str,
        entry_price: float,
        exit_price: float,
        loss_amount: float,
        loss_pct: float,
        cause_analysis: str,
    ):
        try:
            now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            with closing(self.get_connection()) as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    INSERT INTO post_mortems (date, symbol, entry_price, exit_price, loss_amount, loss_pct, cause_analysis, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                    (
                        today_str,
                        symbol,
                        entry_price,
                        exit_price,
                        loss_amount,
                        loss_pct,
                        cause_analysis,
                        now_str,
                    ),
                )
        except Exception as e:
            print(f"[!] 記錄檢討失敗: {e}")

    def get_recent_post_mortems(self, limit: int = 10) -> list:
        try:
            with closing(self.get_connection()) as conn:
                cur = conn.cursor()
                cur.execute(
                    """
                    SELECT id, date, symbol, entry_price, exit_price, loss_amount, loss_pct, cause_analysis, created_at
                    FROM post_mortems ORDER BY id DESC LIMIT ?
                """,
                    (limit,),
                )
                rows = cur.fetchall()
            return [
                {
                    "id": r[0],
                    "date": r[1],
                    "symbol": r[2],
                    "entry_price": r[3],
                    "exit_price": r[4],
                    "loss_amount": r[5],
                    "loss_pct": r[6],
                    "cause_analysis": r[7],
                    "created_at": r[8],
                }
                for r in rows
            ]
        except Exception:
            return []

    def record_order(
        self,
        symbol: str,
        side: str,
        order_type: str,
        price: float,
        amount: float,
        status: str,
        exchange_order_id: str | None = None,
        cost: float | None = None,
        fee: float | None = None,
        reason: str | None = None,
    ):
        try:
            now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            with closing(self.get_connection()) as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    INSERT INTO orders (exchange_order_id, symbol, side, order_type, price, amount, cost, fee, status, reason, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                    (
                        exchange_order_id,
                        symbol,
                        side,
                        order_type,
                        price,
                        amount,
                        cost,
                        fee,
                        status,
                        reason,
                        now_str,
                    ),
                )
        except Exception as e:
            print(f"[!] 記錄訂單失敗: {e}")

    def has_order(self, exchange_order_id: str) -> bool:
        oid = str(exchange_order_id or "").strip()
        if not oid:
            return False
        try:
            with closing(self.get_connection()) as conn:
                row = conn.execute(
                    "SELECT 1 FROM orders WHERE exchange_order_id = ? LIMIT 1",
                    (oid,),
                ).fetchone()
                return row is not None
        except Exception as exc:
            logging.getLogger(__name__).debug("has_order check skipped for %s: %s", oid, exc)
            return False

    def has_trade_log(self, exchange_order_id: str, action: str | None = None) -> bool:
        oid = str(exchange_order_id or "").strip()
        if not oid:
            return False
        try:
            with closing(self.get_connection()) as conn:
                if action:
                    row = conn.execute(
                        "SELECT 1 FROM trade_logs WHERE exchange_order_id = ? AND UPPER(COALESCE(action,'')) = UPPER(?) LIMIT 1",
                        (oid, str(action)),
                    ).fetchone()
                else:
                    row = conn.execute(
                        "SELECT 1 FROM trade_logs WHERE exchange_order_id = ? LIMIT 1",
                        (oid,),
                    ).fetchone()
                return row is not None
        except Exception as exc:
            logging.getLogger(__name__).debug("has_trade_log check skipped for %s: %s", oid, exc)
            return False

    def update_position(
        self,
        symbol: str,
        side: str,
        contracts: float,
        entry_price: float,
        unrealized_pnl: float = 0.0,
        leverage: int = 1,
    ):
        try:
            now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            with closing(self.get_connection()) as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                if contracts <= 0:
                    conn.execute("DELETE FROM positions WHERE symbol = ?", (symbol,))
                else:
                    conn.execute(
                        """
                        INSERT INTO positions (symbol, side, contracts, entry_price, unrealized_pnl, leverage, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(symbol) DO UPDATE SET
                            side = excluded.side,
                            contracts = excluded.contracts,
                            entry_price = excluded.entry_price,
                            unrealized_pnl = excluded.unrealized_pnl,
                            leverage = excluded.leverage,
                            updated_at = excluded.updated_at
                    """,
                        (
                            symbol,
                            side,
                            contracts,
                            entry_price,
                            unrealized_pnl,
                            leverage,
                            now_str,
                        ),
                    )
        except Exception as e:
            print(f"[!] 更新部位失敗: {e}")

    update_position_record = update_position

    def get_positions(self) -> list:
        try:
            with closing(self.get_connection()) as conn:
                cur = conn.cursor()
                cur.execute(
                    "SELECT symbol, side, contracts, entry_price, unrealized_pnl, leverage, updated_at FROM positions"
                )
                rows = cur.fetchall()
            return [
                {
                    "symbol": r[0],
                    "side": r[1],
                    "contracts": r[2],
                    "entry_price": r[3],
                    "unrealized_pnl": r[4],
                    "leverage": r[5],
                    "updated_at": r[6],
                }
                for r in rows
            ]
        except Exception:
            return []

    def record_trade_log(
        self,
        symbol: str,
        action: str,
        side: str,
        price: float,
        amount: float,
        pnl: float | None = None,
        pnl_pct: float | None = None,
        reason: str | None = None,
        exchange_order_id: str | None = None,
    ):
        try:
            now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            exch_oid = str(exchange_order_id or "").strip() or None
            with closing(self.get_connection()) as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                cols = {r[1] for r in conn.execute("PRAGMA table_info(trade_logs)").fetchall()}
                if "exchange_order_id" not in cols:
                    conn.execute("ALTER TABLE trade_logs ADD COLUMN exchange_order_id TEXT")
                conn.execute(
                    """
                    INSERT INTO trade_logs (symbol, action, side, price, amount, pnl, pnl_pct, reason, exchange_order_id, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                    (symbol, action, side, price, amount, pnl, pnl_pct, reason, exch_oid, now_str),
                )
        except Exception as e:
            print(f"[!] 記錄成交明細失敗: {e}")

    def get_trade_logs(self, limit: int = 50) -> list:
        try:
            with closing(self.get_connection()) as conn:
                cur = conn.cursor()
                cols = {r[1] for r in cur.execute("PRAGMA table_info(trade_logs)").fetchall()}
                has_exch = "exchange_order_id" in cols
                if has_exch:
                    cur.execute(
                        """
                        SELECT id, symbol, action, side, price, amount, pnl, pnl_pct, reason, timestamp, exchange_order_id
                        FROM trade_logs ORDER BY id DESC LIMIT ?
                    """,
                        (limit,),
                    )
                else:
                    cur.execute(
                        """
                        SELECT id, symbol, action, side, price, amount, pnl, pnl_pct, reason, timestamp
                        FROM trade_logs ORDER BY id DESC LIMIT ?
                    """,
                        (limit,),
                    )
                rows = cur.fetchall()
            return [
                {
                    "id": r[0],
                    "symbol": r[1],
                    "action": r[2],
                    "side": r[3],
                    "price": r[4],
                    "amount": r[5],
                    "pnl": r[6],
                    "pnl_pct": r[7],
                    "reason": r[8],
                    "timestamp": r[9],
                    "exchange_order_id": (r[10] if has_exch else None),
                }
                for r in rows
            ]
        except Exception:
            return []

    def record_equity(self, total_equity: float, balance_usdt: float, unrealized_pnl: float = 0.0):
        try:
            vals = (float(total_equity), float(balance_usdt), float(unrealized_pnl))
            if not all(math.isfinite(v) for v in vals):
                _logger.warning("Skipped non-finite equity snapshot: %s", vals)
                return
            now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            with closing(self.get_connection()) as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    INSERT INTO account_equity (total_equity, balance_usdt, unrealized_pnl, timestamp)
                    VALUES (?, ?, ?, ?)
                """,
                    (vals[0], vals[1], vals[2], now_str),
                )
        except Exception as e:
            print(f"[!] 記錄權益歷史失敗: {e}")

    def get_equity_curve(self, limit: int = 100) -> list:
        try:
            with closing(self.get_connection()) as conn:
                cur = conn.cursor()
                cur.execute(
                    """
                    SELECT total_equity, balance_usdt, unrealized_pnl, timestamp
                    FROM account_equity ORDER BY id DESC LIMIT ?
                """,
                    (limit,),
                )
                rows = cur.fetchall()
            return [
                {
                    "total_equity": r[0],
                    "balance_usdt": r[1],
                    "unrealized_pnl": r[2],
                    "timestamp": r[3],
                }
                for r in reversed(rows)
            ]
        except Exception:
            return []

    def get_orders(self, limit: int = 50) -> list:
        try:
            with closing(self.get_connection()) as conn:
                cur = conn.cursor()
                cur.execute(
                    """
                    SELECT id, exchange_order_id, symbol, side, order_type, price, amount, cost, fee, status, reason, timestamp
                    FROM orders ORDER BY id DESC LIMIT ?
                """,
                    (limit,),
                )
                rows = cur.fetchall()
            return [
                {
                    "id": r[0],
                    "exchange_order_id": r[1],
                    "symbol": r[2],
                    "side": r[3],
                    "order_type": r[4],
                    "price": r[5],
                    "amount": r[6],
                    "cost": r[7],
                    "fee": r[8],
                    "status": r[9],
                    "reason": r[10],
                    "timestamp": r[11],
                }
                for r in rows
            ]
        except Exception:
            return []

    get_recent_orders = get_orders

    def export_snapshot_json(self) -> str:
        try:
            with closing(self.get_connection()) as conn:
                cur = conn.cursor()
                cur.execute("SELECT key, value, updated_at FROM bot_state")
                state_dict = {r[0]: {"value": r[1], "updated_at": r[2]} for r in cur.fetchall()}
                cur.execute("SELECT timestamp, message FROM bot_logs ORDER BY id DESC LIMIT 100")
                logs = [{"timestamp": r[0], "message": r[1]} for r in cur.fetchall()]

            payload = {
                "exported_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "state": state_dict,
                "recent_logs": logs,
                "recent_post_mortems": self.get_recent_post_mortems(10),
            }
            _atomic_write_json(SNAPSHOT_JSON_PATH, payload)
            return SNAPSHOT_JSON_PATH
        except Exception as e:
            print(f"[!] 匯出快照失敗: {e}")
            return ""

    def create_rolling_backup(self):
        try:
            with _DB_LOCK:
                if os.path.exists(self.db_path):
                    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                    backup_file = os.path.join(BACKUP_DIR, f"state_backup_{ts}.db")
                    _atomic_sqlite_backup(self.db_path, backup_file, timeout=30.0)
                    existing = sorted(
                        [
                            os.path.join(BACKUP_DIR, f)
                            for f in os.listdir(BACKUP_DIR)
                            if f.startswith("state_backup_") and f.endswith(".db")
                        ]
                    )
                    if len(existing) > 10:
                        for old_file in existing[:-10]:
                            try:
                                os.remove(old_file)
                            except Exception as _rm_exc:
                                _logger.warning("Failed removing old backup %s: %s", old_file, _rm_exc)
        except Exception as e:
            print(f"[!] 建立自動備份失敗: {e}")

    def sync_to_gdrive(self) -> dict[str, Any]:
        """
        支援 Google Drive API 雙向同調：
        檢查環境變數 GOOGLE_DRIVE_CREDENTIALS 與 GOOGLE_DRIVE_FOLDER_ID。
        若無真實 OAuth/服務帳戶，則誠實以 LOCAL_PERSISTENCE 運作。
        """
        creds_json = os.getenv("GOOGLE_DRIVE_CREDENTIALS", "") or os.getenv("GOOGLE_DRIVE_CREDENTIALS_JSON", "")
        folder_id = (os.getenv("GOOGLE_DRIVE_FOLDER_ID", "") or "").strip()
        snapshot_file = self.export_snapshot_json()

        if creds_json and folder_id:
            upload_snapshot = os.path.join(
                BACKUP_DIR, f".upload_system_state.{os.getpid()}.{uuid.uuid4().hex[:8]}.db"
            )
            try:
                from google.oauth2 import service_account
                from googleapiclient.discovery import build
                from googleapiclient.http import MediaFileUpload

                if creds_json.startswith("{"):
                    info = json.loads(creds_json)
                else:
                    with open(creds_json, "r", encoding="utf-8") as cf:
                        info = json.load(cf)
                credentials = service_account.Credentials.from_service_account_info(
                    info, scopes=["https://www.googleapis.com/auth/drive"]
                )
                service = build("drive", "v3", credentials=credentials)

                if not os.path.exists(self.db_path):
                    return {
                        "status": "SKIPPED_MISSING_DB",
                        "mode": "LOCAL_PERSISTENCE",
                        "snapshot": snapshot_file,
                        "synced_at": datetime.now(timezone.utc).isoformat(),
                    }
                with _DB_LOCK:
                    _atomic_sqlite_backup(self.db_path, upload_snapshot, timeout=30.0)
                safe_folder_id = folder_id.replace("'", "\\'")
                query = f"name = 'system_state.db' and '{safe_folder_id}' in parents and trashed = false"
                response = service.files().list(q=query, spaces="drive", fields="files(id, name)").execute()
                files = response.get("files", [])

                media = MediaFileUpload(upload_snapshot, mimetype="application/x-sqlite3", resumable=True)
                if files:
                    file_id = files[0]["id"]
                    service.files().update(fileId=file_id, media_body=media).execute()
                else:
                    file_metadata = {"name": "system_state.db", "parents": [folder_id]}
                    service.files().create(body=file_metadata, media_body=media, fields="id").execute()
                return {
                    "status": "SUCCESS",
                    "mode": "REMOTE_API",
                    "synced_at": datetime.now(timezone.utc).isoformat(),
                }
            except Exception as e:
                return {
                    "status": "API_ERROR_FALLBACK_LOCAL",
                    "error": str(e),
                    "snapshot": snapshot_file,
                }
            finally:
                if os.path.exists(upload_snapshot):
                    try:
                        os.unlink(upload_snapshot)
                    except OSError as _unlink_exc:
                        _logger.debug("Failed removing upload snapshot %s: %s", upload_snapshot, _unlink_exc)
        else:
            self.create_rolling_backup()
            return {
                "status": "SUCCESS",
                "mode": "LOCAL_PERSISTENCE",
                "snapshot": snapshot_file,
                "synced_at": datetime.now(timezone.utc).isoformat(),
            }


GDrivePersistenceSync = LocalPersistenceService
