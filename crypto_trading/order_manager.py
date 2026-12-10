from decimal import Decimal
import logging
import hashlib
from contextlib import closing
import sqlite3
import time
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from data_persistence.gdrive_sync import _DB_LOCK, STATE_DB_PATH
from worldquant_brain.sqlite_resilience import ensure_schema_from_ddl

logger = logging.getLogger(__name__)


class OrderState(str, Enum):
    CREATED = "CREATED"
    SUBMITTING = "SUBMITTING"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCEL_PENDING = "CANCEL_PENDING"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    UNKNOWN = "UNKNOWN"


def generate_idempotency_key(
    symbol: str,
    side: str,
    order_type: str,
    amount: float | Decimal,
    price: float | Decimal | None,
    client_tag: str = "",
    reduce_only: bool = False,
) -> str:
    norm_amt = Decimal(str(amount)).normalize()
    norm_prc = Decimal(str(price if price is not None else 0)).normalize()
    bucket = client_tag or f"bucket_{int(time.time() // 5)}"
    ro_flag = "RO1" if reduce_only else "RO0"
    raw = f"{symbol}_{side.upper()}_{order_type.upper()}_{norm_amt:f}_{norm_prc:f}_{ro_flag}_{bucket}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class OrderManager:
    """
    訂單冪等管理與狀態機
    保證 client_order_id / idempotency_key 唯一，杜絕重複下單
    狀態轉換：CREATED -> SUBMITTING -> exchange -> ACK/FILLED
    若遇到網路超時則轉入 UNKNOWN，先查遠端狀態，嚴禁盲目重送
    """

    def __init__(self, db_path: str = STATE_DB_PATH):
        self.db_path = db_path
        self._mem_conn: sqlite3.Connection | None = None
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        from quant_core.db import open_managed_connection

        if str(self.db_path) == ":memory:":
            if self._mem_conn is None:
                self._mem_conn = open_managed_connection(
                    ":memory:",
                    timeout=15.0,
                    check_same_thread=False,
                )
            return self._mem_conn
        return open_managed_connection(self.db_path, timeout=15.0)

    def _close_conn(self, conn: sqlite3.Connection | None) -> None:
        if conn is not None and conn is not self._mem_conn:
            conn.close()

    def _init_db(self):
        with _DB_LOCK:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute("""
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
                    )
                """)
                ensure_schema_from_ddl(cur.connection, '\n                CREATE TABLE IF NOT EXISTS idempotent_orders (\n                    client_order_id TEXT PRIMARY KEY,\n                    idempotency_key TEXT UNIQUE NOT NULL,\n                    exchange_order_id TEXT,\n                    symbol TEXT NOT NULL,\n                    side TEXT NOT NULL,\n                    order_type TEXT NOT NULL,\n                    amount REAL NOT NULL,\n                    price REAL,\n                    state TEXT NOT NULL,\n                    error_message TEXT,\n                    created_at TEXT NOT NULL,\n                    updated_at TEXT NOT NULL\n                )\n            ')
                conn.commit()
            finally:
                self._close_conn(conn)

    def claim_order(
        self,
        symbol: str,
        side: str,
        order_type: str,
        amount: float,
        price: float | None = None,
        client_order_id: str | None = None,
        client_tag: str = "",
        reduce_only: bool = False,
        post_only: bool = False,
        time_in_force: str | None = None,
    ) -> dict[str, Any]:
        """
        在 DB 登記並宣稱該筆訂單 (claim -> SUBMITTING)
        若 idempotency_key 或 client_order_id 已存在，直接拒絕重複下單
        """
        now = datetime.now(timezone.utc).isoformat()
        cid = (
            client_order_id
            or f"ord_{int(time.time() * 1000)}_{hashlib.md5(f'{symbol}_{amount}_{time.time()}'.encode()).hexdigest()[:8]}"
        )
        ikey = generate_idempotency_key(symbol, side, order_type, amount, price, client_tag, reduce_only=reduce_only)

        with _DB_LOCK:
            conn = self._connect()
            cur = conn.cursor()
            try:
                cur.execute(
                    """
                    INSERT INTO idempotent_orders
                    (client_order_id, idempotency_key, exchange_order_id, symbol, side, order_type, amount, price, state, error_message, created_at, updated_at)
                    VALUES (?, ?, NULL, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                    """,
                    (
                        cid,
                        ikey,
                        symbol,
                        side.upper(),
                        order_type.upper(),
                        amount,
                        price or 0.0,
                        OrderState.SUBMITTING.value,
                        now,
                        now,
                    ),
                )
                conn.commit()
                return {
                    "claimed": True,
                    "client_order_id": cid,
                    "idempotency_key": ikey,
                    "state": OrderState.SUBMITTING.value,
                }
            except sqlite3.IntegrityError:
                # 衝突：已存在相同的 client_order_id 或 idempotency_key
                cur.execute(
                    "SELECT client_order_id, state, exchange_order_id FROM idempotent_orders WHERE client_order_id = ? OR idempotency_key = ?",
                    (cid, ikey),
                )
                row = cur.fetchone()
                existing_cid, existing_state, ex_oid = row if row else (cid, OrderState.UNKNOWN.value, None)
                return {
                    "claimed": False,
                    "error": "DUPLICATE_ORDER_REJECTED",
                    "client_order_id": existing_cid,
                    "state": existing_state,
                    "exchange_order_id": ex_oid,
                    "message": f"冪等攔截：重複的訂單請求 (idempotency_key={ikey})",
                }
            finally:
                self._close_conn(conn)

    def update_order_state(
        self,
        client_order_id: str,
        state: OrderState,
        exchange_order_id: str | None = None,
        error_message: str | None = None,
    ) -> bool:
        now = datetime.now(timezone.utc).isoformat()
        with _DB_LOCK:
            conn = self._connect()
            cur = conn.cursor()
            try:
                cur.execute(
                    """
                    UPDATE idempotent_orders
                    SET state = ?, exchange_order_id = COALESCE(?, exchange_order_id), error_message = ?, updated_at = ?
                    WHERE client_order_id = ?
                    """,
                    (
                        state.value,
                        exchange_order_id,
                        error_message,
                        now,
                        client_order_id,
                    ),
                )
                conn.commit()
                return cur.rowcount > 0
            finally:
                self._close_conn(conn)

    def get_order(self, client_order_id: str) -> dict[str, Any] | None:
        with _DB_LOCK:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(
                    "SELECT client_order_id, idempotency_key, exchange_order_id, symbol, side, order_type, amount, price, state, error_message, created_at, updated_at FROM idempotent_orders WHERE client_order_id = ?",
                    (client_order_id,),
                )
                row = cur.fetchone()
            finally:
                self._close_conn(conn)
            if not row:
                return None
            return {
                "client_order_id": row[0],
                "idempotency_key": row[1],
                "exchange_order_id": row[2],
                "symbol": row[3],
                "side": row[4],
                "order_type": row[5],
                "amount": row[6],
                "price": row[7],
                "state": row[8],
                "error_message": row[9],
                "created_at": row[10],
                "updated_at": row[11],
            }

    def execute_with_idempotency(
        self,
        client,
        symbol: str,
        side: str,
        order_type: str,
        amount: float,
        price: float | None = None,
        client_tag: str = "",
        reduce_only: bool = False,
        post_only: bool = False,
        time_in_force: str | None = None,
    ) -> dict[str, Any]:
        if str(time_in_force or "").strip().upper() == "IOC":
            post_only = False
        """
        執行安全冪等下單流程：
        1. DB Claim -> SUBMITTING
        2. 若重複下單直接返回已存在紀錄
        3. 呼叫 client 下單
        4. 成功更新為 ACKNOWLEDGED / FILLED
        5. 逾時或異常轉入 UNKNOWN 並先查詢遠端狀態，嚴禁重送
        """
        import math
        if not math.isfinite(float(amount)) or float(amount) <= 0.0:
            err_msg = f"INVALID_ORDER_QUANTITY: amount={amount} must be strictly positive (prevents -4003)"
            return {
                "success": False,
                "client_order_id": None,
                "state": OrderState.REJECTED.value,
                "error": err_msg,
                "message": err_msg,
            }
        claim_res = self.claim_order(
            symbol,
            side,
            order_type,
            amount,
            price,
            client_tag=client_tag,
            reduce_only=reduce_only,
        )
        if not claim_res["claimed"]:
            return {"success": False, **claim_res}

        cid = claim_res["client_order_id"]
        try:
            # 呼叫交易所或客戶端下單
            import inspect
            if hasattr(client, "create_order"):
                fn = client.create_order
                params = inspect.signature(fn).parameters
                has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                kwargs = {"symbol": symbol, "side": side, "order_type": order_type, "amount": amount, "price": price}
                if has_varkw or "reduce_only" in params:
                    kwargs["reduce_only"] = bool(reduce_only)
                if has_varkw or "client_order_id" in params:
                    kwargs["client_order_id"] = cid
                if post_only and str(order_type).upper() == "LIMIT":
                    if has_varkw or "post_only" in params:
                        kwargs["post_only"] = True
                    if has_varkw or "time_in_force" in params:
                        kwargs["time_in_force"] = time_in_force or "GTX"
                elif time_in_force and (has_varkw or "time_in_force" in params):
                    kwargs["time_in_force"] = time_in_force
                res = fn(**kwargs)
            elif hasattr(client, "place_order"):
                fn = client.place_order
                params = inspect.signature(fn).parameters
                has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                kwargs = {"symbol": symbol, "side": side, "amount": amount, "order_type": order_type, "price": price}
                if has_varkw or "reduce_only" in params:
                    kwargs["reduce_only"] = bool(reduce_only)
                if has_varkw or "client_order_id" in params:
                    kwargs["client_order_id"] = cid
                if post_only and str(order_type).upper() == "LIMIT":
                    if has_varkw or "post_only" in params:
                        kwargs["post_only"] = True
                    if has_varkw or "time_in_force" in params:
                        kwargs["time_in_force"] = time_in_force or "GTX"
                elif time_in_force and (has_varkw or "time_in_force" in params):
                    kwargs["time_in_force"] = time_in_force
                res = fn(**kwargs)
            else:
                raise AttributeError("Client does not have create_order or place_order method")

            if res.get("success"):
                _nested = res.get("order") if isinstance(res.get("order"), dict) else {}
                ex_oid = str(
                    res.get("exchange_order_id")
                    or _nested.get("orderId")
                    or _nested.get("id")
                    or res.get("order_id")
                    or ""
                )
                _st_raw = str(_nested.get("status") or "").strip().lower()
                if _st_raw in ("expired", "rejected", "canceled", "cancelled"):
                    err_msg = f"Order ended immediately with status={_st_raw.upper()}"
                    self.update_order_state(cid, OrderState.REJECTED, exchange_order_id=ex_oid, error_message=err_msg)
                    return {
                        "success": False,
                        "client_order_id": cid,
                        "exchange_order_id": ex_oid,
                        "state": OrderState.REJECTED.value,
                        "error": err_msg,
                        "raw": res,
                    }
                new_state = (
                    OrderState.FILLED
                    if (_st_raw in ("closed", "filled") or order_type.upper() == "MARKET")
                    else OrderState.ACKNOWLEDGED
                )
                self.update_order_state(cid, new_state, exchange_order_id=ex_oid)
                return {
                    "success": True,
                    "client_order_id": cid,
                    "exchange_order_id": ex_oid,
                    "state": new_state.value,
                    "raw": res,
                }
            else:
                err_msg = res.get("message") or res.get("error") or "Order rejected"
                if res.get("ambiguous_timeout"):
                    self.update_order_state(cid, OrderState.UNKNOWN, error_message=err_msg)
                    return {
                        "success": False,
                        "client_order_id": cid,
                        "state": OrderState.UNKNOWN.value,
                        "error": err_msg,
                        "message": "下單呼叫超時或網路異常，已鎖定 UNKNOWN 狀態，請向遠端交易所對帳確認，切勿盲目重送",
                    }
                self.update_order_state(cid, OrderState.REJECTED, error_message=err_msg)
                return {
                    "success": False,
                    "client_order_id": cid,
                    "state": OrderState.REJECTED.value,
                    "error": err_msg,
                }
        except Exception as e:
            # 發生連線逾時或其他例外，進入 UNKNOWN 狀態
            self.update_order_state(cid, OrderState.UNKNOWN, error_message=str(e))
            return {
                "success": False,
                "client_order_id": cid,
                "state": OrderState.UNKNOWN.value,
                "error": str(e),
                "message": "下單呼叫超時或異常，已鎖定 UNKNOWN 狀態，請向遠端交易所對帳確認，切勿盲目重送",
            }

    def has_unknown_orders(self, symbol: str | None = None, *, stale_ack_seconds: float = 300.0) -> bool:
        """Return True if any persisted order is UNKNOWN or has been stuck in ACKNOWLEDGED past stale_ack_seconds."""
        try:
            with _DB_LOCK:
                conn = self._connect()
                try:
                    states = (OrderState.UNKNOWN.value, OrderState.ACKNOWLEDGED.value)
                    if symbol:
                        rows = conn.execute(
                            "SELECT state, updated_at, created_at FROM idempotent_orders WHERE symbol = ? AND state IN (?, ?)",
                            (str(symbol), states[0], states[1]),
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            "SELECT state, updated_at, created_at FROM idempotent_orders WHERE state IN (?, ?)",
                            states,
                        ).fetchall()
                    now_utc = datetime.now(timezone.utc)
                    stale_sec = max(0.0, float(stale_ack_seconds))
                    for st, upd_at, crt_at in rows:
                        if st == OrderState.UNKNOWN.value:
                            return True
                        if st == OrderState.ACKNOWLEDGED.value:
                            raw_ts = str(upd_at or crt_at or "").strip()
                            if not raw_ts:
                                return True
                            try:
                                if raw_ts.endswith("Z"):
                                    raw_ts = raw_ts[:-1] + "+00:00"
                                dt = datetime.fromisoformat(raw_ts)
                                if dt.tzinfo is None:
                                    dt = dt.replace(tzinfo=timezone.utc)
                                if (now_utc - dt.astimezone(timezone.utc)).total_seconds() >= stale_sec:
                                    return True
                            except Exception:
                                return True
                    return False
                finally:
                    self._close_conn(conn)
        except Exception as exc:
            logger.error("has_unknown_orders DB error (Fail-Closed -> True): %s", exc)
            return True
