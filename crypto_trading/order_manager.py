from decimal import Decimal
import logging
import hashlib
import math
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
    post_only: bool = False,
    time_in_force: str | None = None,
) -> str:
    try:
        d_amt = Decimal(str(amount))
        norm_amt_s = f"{d_amt.normalize():f}" if d_amt.is_finite() else str(amount)
    except Exception:
        norm_amt_s = str(amount)
    try:
        d_prc = Decimal(str(price if price is not None else 0))
        norm_prc_s = f"{d_prc.normalize():f}" if d_prc.is_finite() else str(price)
    except Exception:
        norm_prc_s = str(price)
    bucket = client_tag or f"bucket_{int(time.time() // 5)}"
    ro_flag = "RO1" if reduce_only else "RO0"
    po_flag = "PO1" if post_only else "PO0"
    tif_flag = str(time_in_force or "").strip().upper() or "DEFAULT"
    raw = (
        f"{symbol}_{side.upper()}_{order_type.upper()}_{norm_amt_s}_"
        f"{norm_prc_s}_{ro_flag}_{po_flag}_{tif_flag}_{bucket}"
    )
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
                arrival_mid REAL,
                state TEXT NOT NULL,
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """
        with _DB_LOCK:
            conn = self._connect()
            try:
                conn.execute(ddl)
                ensure_schema_from_ddl(conn, ddl)
                cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(idempotent_orders)").fetchall() if len(r) > 1}
                if "arrival_mid" not in cols:
                    conn.execute("ALTER TABLE idempotent_orders ADD COLUMN arrival_mid REAL")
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
        arrival_mid: float | None = None,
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
        ikey = generate_idempotency_key(
            symbol,
            side,
            order_type,
            amount,
            price,
            client_tag,
            reduce_only=reduce_only,
            post_only=post_only,
            time_in_force=time_in_force,
        )

        with _DB_LOCK:
            conn = self._connect()
            cur = conn.cursor()
            try:
                safe_arrival_mid = None
                if arrival_mid is not None and not isinstance(arrival_mid, bool):
                    try:
                        _am_f = float(arrival_mid)
                        if math.isfinite(_am_f) and _am_f > 0.0:
                            safe_arrival_mid = _am_f
                    except (TypeError, ValueError, OverflowError):
                        safe_arrival_mid = None
                cur.execute(
                    """
                    INSERT INTO idempotent_orders
                    (client_order_id, idempotency_key, exchange_order_id, symbol, side, order_type, amount, price, arrival_mid, state, error_message, created_at, updated_at)
                    VALUES (?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                    """,
                    (
                        cid,
                        ikey,
                        symbol,
                        side.upper(),
                        order_type.upper(),
                        amount,
                        price or 0.0,
                        safe_arrival_mid,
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
                cur.execute(
                    "SELECT client_order_id, state, exchange_order_id FROM idempotent_orders WHERE client_order_id = ? OR idempotency_key = ?",
                    (cid, ikey),
                )
                row = cur.fetchone()
                existing_cid, existing_state, ex_oid = row if row else (cid, OrderState.UNKNOWN.value, None)
                if row and existing_state == OrderState.REJECTED.value and existing_cid != cid:
                    cur.execute(
                        """
                        UPDATE idempotent_orders
                        SET client_order_id = ?, exchange_order_id = NULL, state = ?, error_message = NULL, updated_at = ?
                        WHERE idempotency_key = ? AND state = ?
                        """,
                        (cid, OrderState.SUBMITTING.value, now, ikey, OrderState.REJECTED.value),
                    )
                    if cur.rowcount == 1:
                        conn.commit()
                        return {
                            "claimed": True,
                            "client_order_id": cid,
                            "idempotency_key": ikey,
                            "state": OrderState.SUBMITTING.value,
                        }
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
                    "SELECT client_order_id, idempotency_key, exchange_order_id, symbol, side, order_type, amount, price, arrival_mid, state, error_message, created_at, updated_at FROM idempotent_orders WHERE client_order_id = ?",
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
                "arrival_mid": row[8],
                "state": row[9],
                "error_message": row[10],
                "created_at": row[11],
                "updated_at": row[12],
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
        arrival_mid: float | None = None,
    ) -> dict[str, Any]:
        """
        執行安全冪等下單流程：
        1. DB Claim -> SUBMITTING
        2. 若重複下單直接返回已存在紀錄
        3. 呼叫 client 下單
        4. 成功更新為 ACKNOWLEDGED / FILLED
        5. 逾時或異常轉入 UNKNOWN 並先查詢遠端狀態，嚴禁重送
        """
        if str(time_in_force or "").strip().upper() in ("IOC", "FOK") or str(order_type or "").strip().upper() == "MARKET":
            post_only = False
        try:
            amt_f = float("nan") if isinstance(amount, bool) else float(amount)
        except (TypeError, ValueError, OverflowError):
            amt_f = float("nan")
        if not math.isfinite(amt_f) or amt_f <= 0.0:
            err_msg = f"INVALID_ORDER_QUANTITY: amount={amount} must be strictly positive (prevents -4003)"
            return {
                "success": False,
                "client_order_id": None,
                "state": OrderState.REJECTED.value,
                "error": err_msg,
                "message": err_msg,
            }
        if price is not None:
            try:
                prc_f = float("nan") if isinstance(price, bool) else float(price)
            except (TypeError, ValueError, OverflowError):
                prc_f = float("nan")
            if not math.isfinite(prc_f) or prc_f < 0.0:
                err_msg = f"INVALID_ORDER_PRICE: price={price} must be finite and non-negative"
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
            post_only=post_only,
            time_in_force=time_in_force,
            arrival_mid=arrival_mid,
        )
        if not claim_res["claimed"]:
            return {"success": False, **claim_res}

        cid = claim_res["client_order_id"]
        try:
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
                    if (_st_raw in ("closed", "filled", "part_filled_canceled", "partially_canceled") or order_type.upper() == "MARKET")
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
            err_s = str(e)
            err_lo = err_s.lower()
            is_det_reject = any(
                tok in err_lo
                for tok in (
                    "-5022",
                    "post only",
                    "-2022",
                    "reduceonly",
                    "-2019",
                    "margin is insufficient",
                    "-4003",
                    "-4164",
                    "-1111",
                    "-1013",
                )
            )
            if is_det_reject:
                self.update_order_state(cid, OrderState.REJECTED, error_message=err_s)
                return {
                    "success": False,
                    "client_order_id": cid,
                    "state": OrderState.REJECTED.value,
                    "error": err_s,
                    "message": "交易所確定性拒絕下單 (未進簿)，已標記 REJECTED",
                }
            self.update_order_state(cid, OrderState.UNKNOWN, error_message=err_s)
            return {
                "success": False,
                "client_order_id": cid,
                "state": OrderState.UNKNOWN.value,
                "error": str(e),
                "message": "下單呼叫超時或異常，已鎖定 UNKNOWN 狀態，請向遠端交易所對帳確認，切勿盲目重送",
            }

    def has_unknown_orders(self, symbol: str | None = None, *, stale_ack_seconds: float = 300.0) -> bool:
        """Return True if any persisted order is UNKNOWN, or stuck in ACKNOWLEDGED / SUBMITTING past timeout."""
        try:
            with _DB_LOCK:
                conn = self._connect()
                try:
                    states = (OrderState.UNKNOWN.value, OrderState.ACKNOWLEDGED.value, OrderState.SUBMITTING.value)
                    if symbol:
                        rows = conn.execute(
                            "SELECT state, updated_at, created_at FROM idempotent_orders WHERE symbol = ? AND state IN (?, ?, ?)",
                            (str(symbol), *states),
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            "SELECT state, updated_at, created_at FROM idempotent_orders WHERE state IN (?, ?, ?)",
                            states,
                        ).fetchall()
                    now_utc = datetime.now(timezone.utc)
                    try:
                        _raw_stale = float("nan") if isinstance(stale_ack_seconds, bool) else float(stale_ack_seconds)
                    except (TypeError, ValueError, OverflowError):
                        _raw_stale = 300.0
                    stale_sec = max(0.0, _raw_stale) if math.isfinite(_raw_stale) else 300.0
                    submitting_stale_sec = min(30.0, stale_sec)
                    for st, upd_at, crt_at in rows:
                        if st == OrderState.UNKNOWN.value:
                            return True
                        if st in (OrderState.ACKNOWLEDGED.value, OrderState.SUBMITTING.value):
                            raw_ts = str(upd_at or crt_at or "").strip()
                            if not raw_ts:
                                return True
                            try:
                                if raw_ts.endswith("Z"):
                                    raw_ts = raw_ts[:-1] + "+00:00"
                                dt = datetime.fromisoformat(raw_ts)
                                if dt.tzinfo is None:
                                    dt = dt.replace(tzinfo=timezone.utc)
                                limit_s = submitting_stale_sec if st == OrderState.SUBMITTING.value else stale_sec
                                if (now_utc - dt.astimezone(timezone.utc)).total_seconds() >= limit_s:
                                    return True
                            except Exception:
                                return True
                    return False
                finally:
                    self._close_conn(conn)
        except Exception as exc:
            logger.error("has_unknown_orders DB error (Fail-Closed -> True): %s", exc)
            return True

    def reconcile_open_orders(
        self,
        remote_open_orders: list[dict[str, Any]],
        *,
        symbol: str | None = None,
        fetch_order_fn: Any = None,
        stale_ack_seconds: float = 300.0,
    ) -> dict[str, int]:
        """Reconcile persisted UNKNOWN / stale ACKNOWLEDGED / stale SUBMITTING locks against exchange state.

        Any order not present in remote_open_orders whose age exceeds stale_ack_seconds (or whose
        state is UNKNOWN and confirmed terminal/absent via fetch_order_fn or error payload) is transitioned
        to FILLED / CANCELLED / REJECTED so transient/historical rows never deadlock trading forever.
        """
        summary = {"resolved_filled": 0, "resolved_cancelled": 0, "resolved_rejected": 0, "still_open": 0}
        open_by_eid: set[str] = set()
        open_by_cid: set[str] = set()
        for ro in remote_open_orders or []:
            if not isinstance(ro, dict):
                continue
            eid = str(ro.get("id") or ro.get("orderId") or "").strip()
            cid = str(ro.get("clientOrderId") or ro.get("client_order_id") or ro.get("origClientOrderId") or "").strip()
            if eid:
                open_by_eid.add(eid)
            if cid:
                open_by_cid.add(cid)

        candidates: list[tuple[str, str | None, str, str, str | None, str | None, str | None]] = []
        try:
            with _DB_LOCK:
                conn = self._connect()
                try:
                    target_states = (
                        OrderState.UNKNOWN.value,
                        OrderState.ACKNOWLEDGED.value,
                        OrderState.SUBMITTING.value,
                    )
                    if symbol:
                        candidates = conn.execute(
                            "SELECT client_order_id, exchange_order_id, symbol, state, error_message, updated_at, created_at "
                            "FROM idempotent_orders WHERE symbol = ? AND state IN (?, ?, ?)",
                            (str(symbol), *target_states),
                        ).fetchall()
                    else:
                        candidates = conn.execute(
                            "SELECT client_order_id, exchange_order_id, symbol, state, error_message, updated_at, created_at "
                            "FROM idempotent_orders WHERE state IN (?, ?, ?)",
                            target_states,
                        ).fetchall()
                finally:
                    self._close_conn(conn)
        except Exception as exc:
            logger.warning("reconcile_open_orders query failed: %s", exc)
            return summary

        now_utc = datetime.now(timezone.utc)
        try:
            _raw_stale = float("nan") if isinstance(stale_ack_seconds, bool) else float(stale_ack_seconds)
        except (TypeError, ValueError, OverflowError):
            _raw_stale = 300.0
        stale_sec = max(0.0, _raw_stale) if math.isfinite(_raw_stale) else 300.0
        for cid, eid, sym, st, err_msg, upd_at, crt_at in candidates:
            cid_s = str(cid or "")
            eid_s = str(eid or "")
            if (eid_s and eid_s in open_by_eid) or (cid_s and cid_s in open_by_cid):
                summary["still_open"] += 1
                continue

            age_sec = stale_sec + 1.0
            raw_ts = str(upd_at or crt_at or "").strip()
            if raw_ts:
                try:
                    if raw_ts.endswith("Z"):
                        raw_ts = raw_ts[:-1] + "+00:00"
                    dt = datetime.fromisoformat(raw_ts)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    age_sec = (now_utc - dt.astimezone(timezone.utc)).total_seconds()
                except Exception:
                    age_sec = stale_sec + 1.0

            err_low = str(err_msg or "").lower()
            is_known_reject = any(tok in err_low for tok in ("-5022", "post only", "-2022", "-2019", "-4003", "-4164", "-1111"))
            if st == OrderState.UNKNOWN.value and is_known_reject:
                self.update_order_state(cid_s, OrderState.REJECTED, error_message=f"RECONCILED_REJECT:{err_msg or ''}")
                summary["resolved_rejected"] += 1
                continue

            submitting_stale_sec = min(30.0, stale_sec)
            effective_stale_sec = submitting_stale_sec if st == OrderState.SUBMITTING.value else stale_sec
            if age_sec < effective_stale_sec and st != OrderState.UNKNOWN.value:
                continue

            new_state = OrderState.CANCELLED
            note = f"RECONCILED_NOT_IN_OPEN_ORDERS (was={st})"
            resolved_eid: str | None = None
            if callable(fetch_order_fn) and (eid_s or cid_s):
                try:
                    remote_info = fetch_order_fn(eid_s or cid_s, sym)
                    if isinstance(remote_info, dict) and not eid_s:
                        _reid = str(remote_info.get("id") or remote_info.get("orderId") or "").strip()
                        if _reid:
                            resolved_eid = _reid
                    rst = str(remote_info.get("status") or "").strip().lower() if isinstance(remote_info, dict) else ""
                    if rst in ("open", "partially_filled", "part_filled", "new"):
                        summary["still_open"] += 1
                        continue
                    if rst in ("closed", "filled", "part_filled_canceled", "partially_canceled"):
                        new_state = OrderState.FILLED
                        note = f"RECONCILED_REMOTE_{rst.upper()}"
                    elif rst in ("rejected", "failed"):
                        new_state = OrderState.REJECTED
                        note = f"RECONCILED_REMOTE_{rst.upper()}"
                    elif rst in ("canceled", "cancelled", "expired"):
                        new_state = OrderState.CANCELLED
                        note = f"RECONCILED_REMOTE_{rst.upper()}"
                    elif st == OrderState.UNKNOWN.value and age_sec < min(60.0, stale_sec):
                        continue
                except Exception as _fe_exc:
                    if st == OrderState.UNKNOWN.value and age_sec < min(60.0, stale_sec):
                        _fe_low = str(_fe_exc).lower()
                        if "-2013" not in _fe_low and "order does not exist" not in _fe_low:
                            continue
                    note = f"RECONCILED_ABSENT ({_fe_exc})"
            elif st == OrderState.UNKNOWN.value and age_sec < min(60.0, stale_sec):
                continue

            self.update_order_state(cid_s, new_state, exchange_order_id=resolved_eid, error_message=note)
            if new_state == OrderState.FILLED:
                summary["resolved_filled"] += 1
            elif new_state == OrderState.REJECTED:
                summary["resolved_rejected"] += 1
            else:
                summary["resolved_cancelled"] += 1
        return summary
