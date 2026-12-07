import logging
import sqlite3
from datetime import datetime, timezone
from typing import Any

from data_persistence.gdrive_sync import _DB_LOCK, STATE_DB_PATH
from worldquant_brain.sqlite_resilience import ensure_schema_from_ddl

_logger = logging.getLogger(__name__)


class ManualPositionController:
    """
    合約人工手動控盤 (manual_override) 控制器
    支援：
    1. 單筆全平 (close position)
    2. 部分減倉 (partial reduction)
    3. 設定/修改 SL/TP 保護單 (set / update Stop-Loss & Take-Profit)
    4. 鎖定 manual_override（含 TTL 到期機制）
    5. Bot cycle 不得覆蓋被人工接管的倉位
    6. 所有手動操作走結構化事件與風控檢驗
    """

    def __init__(self, db_path: str = STATE_DB_PATH, risk_manager: Any | None = None):
        self.db_path = db_path
        self.risk_manager = risk_manager
        self._init_db()

    def _init_db(self):
        with _DB_LOCK:
            conn = sqlite3.connect(self.db_path, timeout=15.0)
            cur = conn.cursor()
            cur.execute("""
                CREATE TABLE IF NOT EXISTS manual_overrides (
                    symbol TEXT PRIMARY KEY,
                    is_locked INTEGER NOT NULL DEFAULT 1,
                    lock_reason TEXT,
                    locked_at TEXT NOT NULL,
                    ttl_seconds INTEGER NOT NULL DEFAULT 3600,
                    stop_loss_price REAL,
                    take_profit_price REAL,
                    updated_at TEXT NOT NULL
                )
            """)
            ensure_schema_from_ddl(cur.connection, '\n                CREATE TABLE IF NOT EXISTS manual_overrides (\n                    symbol TEXT PRIMARY KEY,\n                    is_locked INTEGER NOT NULL DEFAULT 1,\n                    lock_reason TEXT,\n                    locked_at TEXT NOT NULL,\n                    ttl_seconds INTEGER NOT NULL DEFAULT 3600,\n                    stop_loss_price REAL,\n                    take_profit_price REAL,\n                    updated_at TEXT NOT NULL\n                )\n            ')
            cur.execute("""
                CREATE TABLE IF NOT EXISTS manual_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    action TEXT NOT NULL,
                    amount REAL,
                    price REAL,
                    metadata TEXT,
                    timestamp TEXT NOT NULL
                )
            """)
            ensure_schema_from_ddl(cur.connection, '\n                CREATE TABLE IF NOT EXISTS manual_events (\n                    id INTEGER PRIMARY KEY AUTOINCREMENT,\n                    symbol TEXT NOT NULL,\n                    action TEXT NOT NULL,\n                    amount REAL,\n                    price REAL,\n                    metadata TEXT,\n                    timestamp TEXT NOT NULL\n                )\n            ')
            conn.commit()
            conn.close()

    def lock_symbol(
        self,
        symbol: str,
        reason: str = "manual_intervention",
        ttl_seconds: int = 3600,
        sl_price: float | None = None,
        tp_price: float | None = None,
    ) -> dict[str, Any]:
        """鎖定幣種倉位為手動接管"""
        now = datetime.now(timezone.utc).isoformat()
        with _DB_LOCK:
            conn = sqlite3.connect(self.db_path, timeout=15.0)
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO manual_overrides (symbol, is_locked, lock_reason, locked_at, ttl_seconds, stop_loss_price, take_profit_price, updated_at)
                VALUES (?, 1, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    is_locked = 1,
                    lock_reason = excluded.lock_reason,
                    locked_at = excluded.locked_at,
                    ttl_seconds = excluded.ttl_seconds,
                    stop_loss_price = COALESCE(excluded.stop_loss_price, manual_overrides.stop_loss_price),
                    take_profit_price = COALESCE(excluded.take_profit_price, manual_overrides.take_profit_price),
                    updated_at = excluded.updated_at
            """,
                (symbol, reason, now, ttl_seconds, sl_price, tp_price, now),
            )

            # 記錄結構化事件
            cur.execute(
                "INSERT INTO manual_events (symbol, action, amount, price, metadata, timestamp) VALUES (?, 'LOCK', NULL, NULL, ?, ?)",
                (symbol, f"Locked with reason: {reason}, TTL: {ttl_seconds}", now),
            )
            conn.commit()
            conn.close()

        return {
            "success": True,
            "symbol": symbol,
            "is_locked": True,
            "ttl_seconds": ttl_seconds,
            "reason": reason,
        }

    def unlock_symbol(self, symbol: str) -> dict[str, Any]:
        """解除手動鎖定，交還給 Bot 自動交易"""
        now = datetime.now(timezone.utc).isoformat()
        with _DB_LOCK:
            conn = sqlite3.connect(self.db_path, timeout=15.0)
            cur = conn.cursor()
            cur.execute(
                "UPDATE manual_overrides SET is_locked = 0, updated_at = ? WHERE symbol = ?",
                (now, symbol),
            )
            cur.execute(
                "INSERT INTO manual_events (symbol, action, amount, price, metadata, timestamp) VALUES (?, 'UNLOCK', NULL, NULL, 'Manual unlock', ?)",
                (symbol, now),
            )
            conn.commit()
            conn.close()

        return {"success": True, "symbol": symbol, "is_locked": False}

    def is_symbol_locked(self, symbol: str) -> bool:
        """檢查是否處於人工手動鎖定狀態 (含 TTL 到期檢驗)"""
        with _DB_LOCK:
            conn = sqlite3.connect(self.db_path, timeout=15.0)
            cur = conn.cursor()
            cur.execute(
                "SELECT is_locked, locked_at, ttl_seconds FROM manual_overrides WHERE symbol = ?",
                (symbol,),
            )
            row = cur.fetchone()
            if not row:
                conn.close()
                return False

            is_locked, locked_at_str, ttl = row
            if not is_locked:
                conn.close()
                return False

            # 檢查 TTL
            try:
                locked_dt = datetime.fromisoformat(locked_at_str)
                if locked_dt.tzinfo is None:
                    locked_dt = locked_dt.replace(tzinfo=timezone.utc)
                elapsed = (datetime.now(timezone.utc) - locked_dt).total_seconds()
                if elapsed > ttl:
                    # TTL 已過期，自動解鎖
                    cur.execute(
                        "UPDATE manual_overrides SET is_locked = 0, updated_at = ? WHERE symbol = ?",
                        (datetime.now(timezone.utc).isoformat(), symbol),
                    )
                    conn.commit()
                    conn.close()
                    return False
            except Exception as _ttl_exc:
                _logger.warning("Failed evaluating manual override TTL for %s: %s", symbol, _ttl_exc)

            conn.close()
            return True

    def set_sl_tp(
        self,
        symbol: str,
        stop_loss: float | None = None,
        take_profit: float | None = None,
    ) -> dict[str, Any]:
        """設定或更新停損停利保護單"""
        now = datetime.now(timezone.utc).isoformat()
        with _DB_LOCK:
            conn = sqlite3.connect(self.db_path, timeout=15.0)
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO manual_overrides (symbol, is_locked, lock_reason, locked_at, ttl_seconds, stop_loss_price, take_profit_price, updated_at)
                VALUES (?, 1, 'sl_tp_updated', ?, 3600, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    stop_loss_price = excluded.stop_loss_price,
                    take_profit_price = excluded.take_profit_price,
                    updated_at = excluded.updated_at
            """,
                (symbol, now, stop_loss, take_profit, now),
            )

            cur.execute(
                "INSERT INTO manual_events (symbol, action, amount, price, metadata, timestamp) VALUES (?, 'SET_SL_TP', NULL, NULL, ?, ?)",
                (symbol, f"SL={stop_loss}, TP={take_profit}", now),
            )
            conn.commit()
            conn.close()

        return {
            "success": True,
            "symbol": symbol,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
        }

    def _execute_reduce_only(
        self,
        client,
        symbol: str,
        current_position: dict[str, Any],
        amount: float,
        *,
        action: str,
        lock_reason: str,
        qty_key: str,
    ) -> dict[str, Any]:
        """Route manual close/reduce through RiskManager(is_reduce_only=True) with strict reduce_only=True."""
        from crypto_trading.risk_manager import RiskManager

        now = datetime.now(timezone.utc).isoformat()
        side = str(current_position.get("side", "LONG")).strip().upper()
        close_side = "SELL" if side in ("LONG", "BUY") else "BUY"

        ref_price: float | None = None
        for pkey in ("mark_price", "entry_price", "price"):
            if pkey in current_position and current_position[pkey] is not None:
                ref_price = float(current_position[pkey])
                break
        if ref_price is None and client is not None and hasattr(client, "fetch_ticker"):
            try:
                ticker = client.fetch_ticker(symbol)
                if isinstance(ticker, dict):
                    raw_px = ticker.get("last") if ticker.get("last") is not None else ticker.get("price")
                    if raw_px is not None:
                        ref_price = float(raw_px)
            except Exception:
                ref_price = None
        if ref_price is None:
            ref_price = 1.0

        step_size = 0.001
        tick_size = 0.01
        try:
            from crypto_trading.instrument_registry import get_instrument_spec

            spec = get_instrument_spec(symbol)
            step_size = float(spec.quantity_step)
            tick_size = float(spec.price_tick)
        except Exception as _spec_exc:
            _logger.debug("Falling back to default instrument spec for %s: %s", symbol, _spec_exc)

        exchange_connected = True
        if client is not None and not getattr(client, "mock_mode", False):
            exchange_connected = bool(getattr(client, "is_connected", True))

        rm = self.risk_manager if self.risk_manager is not None else RiskManager(db_path=self.db_path)
        decision = rm.evaluate_order(
            symbol=symbol,
            side=close_side,
            order_type="MARKET",
            amount=float(amount),
            price=ref_price,
            is_reduce_only=True,
            context={
                "data_source": "MANUAL_CONTROLLER",
                "data_timestamp": now,
                "data_quality_passed": True,
                "reconciliation_fresh": True,
                "has_unknown_orders": False,
                "exchange_connected": exchange_connected,
                "step_size": step_size,
                "tick_size": tick_size,
                "min_notional": 0.0,
            },
        )
        if not decision.allowed:
            return {
                "success": False,
                "symbol": symbol,
                qty_key: 0.0,
                "error": "RISK_REJECTED",
                "reasons": decision.reasons,
            }

        if hasattr(client, "create_order"):
            try:
                res = client.create_order(
                    symbol=symbol,
                    side=close_side,
                    order_type="MARKET",
                    amount=float(amount),
                    reduce_only=True,
                )
            except Exception as exc:
                return {
                    "success": False,
                    "symbol": symbol,
                    qty_key: 0.0,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        else:
            res = {"success": True, "message": f"Simulated {action.lower()}"}

        if not isinstance(res, dict) or not bool(res.get("success")):
            return {
                "success": False,
                "symbol": symbol,
                qty_key: 0.0,
                "error": (res.get("error") or res.get("message") or "ORDER_FAILED")
                if isinstance(res, dict)
                else "INVALID_RESPONSE",
                "raw_response": res,
            }

        meta = (
            f"Full close of {side} {float(amount)}"
            if action == "CLOSE_POSITION"
            else f"Partial reduce of {side} by {float(amount)}"
        )
        with _DB_LOCK:
            conn = sqlite3.connect(self.db_path, timeout=15.0)
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO manual_events (symbol, action, amount, price, metadata, timestamp) VALUES (?, ?, ?, NULL, ?, ?)",
                (symbol, action, float(amount), meta, now),
            )
            conn.commit()
            conn.close()

        # 鎖定手動接管以防 Bot 立即反向開倉
        self.lock_symbol(symbol, reason=lock_reason, ttl_seconds=1800)
        return {
            "success": True,
            "symbol": symbol,
            qty_key: float(amount),
            "raw_response": res,
        }

    def manual_close_position(self, client, symbol: str, current_position: dict[str, Any]) -> dict[str, Any]:
        """單筆全平"""
        contracts = float(current_position.get("contracts", 0.0))
        return self._execute_reduce_only(
            client,
            symbol,
            current_position,
            contracts,
            action="CLOSE_POSITION",
            lock_reason="manual_full_close",
            qty_key="closed_contracts",
        )

    def manual_reduce_position(
        self,
        client,
        symbol: str,
        current_position: dict[str, Any],
        reduce_amount: float,
    ) -> dict[str, Any]:
        """部分減倉"""
        return self._execute_reduce_only(
            client,
            symbol,
            current_position,
            float(reduce_amount),
            action="REDUCE_POSITION",
            lock_reason="manual_partial_reduce",
            qty_key="reduced_amount",
        )
