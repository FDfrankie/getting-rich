import logging
import math
import threading
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Mapping
from typing import Any

from crypto_trading.order_execution_service import is_exchange_risk_event_order
from crypto_trading.order_manager import OrderManager, OrderState
from crypto_trading.execution_core import CancelResult as _CoreCancelResult

_logger = logging.getLogger(__name__)


def _safe_finite_float(raw_val: Any, default: float = 0.0) -> float:
    if raw_val is None or isinstance(raw_val, bool):
        return float(default)
    try:
        val = float(raw_val)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    return val if math.isfinite(val) else float(default)


def _safe_nonneg_int(raw_val: Any, default: int = 0) -> int:
    if raw_val is None or isinstance(raw_val, bool):
        return max(0, int(default))
    try:
        val = float(raw_val)
    except (TypeError, ValueError, OverflowError):
        return max(0, int(default))
    if not math.isfinite(val):
        return max(0, int(default))
    return max(0, int(val))


def _norm_order_state_str(raw_state: Any) -> str:
    if raw_state is None:
        return ""
    val = getattr(raw_state, "value", raw_state)
    return str(val or "").strip().upper()


def _parse_bool_flag(raw_val: Any, default: bool = False) -> bool:
    if isinstance(raw_val, bool):
        return raw_val
    if raw_val is None:
        return default
    if isinstance(raw_val, (int, float)):
        num = float(raw_val)
        return math.isfinite(num) and num != 0.0
    if isinstance(raw_val, str):
        tok = raw_val.strip().lower()
        if tok in {"1", "true", "yes", "on", "y", "t"}:
            return True
        if tok in {"", "0", "false", "no", "off", "n", "f", "none", "null"}:
            return False
        return default
    return default


def _normalize_recon_symbol(symbol: str) -> str:
    s = (symbol or "").strip().upper()
    if ":" in s:
        s = s.split(":", 1)[0]
    s = s.replace("_", "/").replace("-", "/")
    if "/" not in s and s.endswith("USDT") and len(s) > 4:
        return f"{s[:-4]}/USDT"
    if "/" not in s and s.endswith("USDC") and len(s) > 4:
        return f"{s[:-4]}/USDC"
    return s


class ReconciliationService:
    """
    對帳生命週期服務
    比對 orders、fills、positions、balances、partial fills、pending cancels。
    Restart 後先執行對帳，對帳未完成前只允許 reduce-only 操作。
    """

    def __init__(self, order_manager: OrderManager | None = None):
        self.order_manager = order_manager or OrderManager()
        self._lock = threading.Lock()
        self.is_reconciled = False
        self.last_reconciled_time: str | None = None
        self.reconciliation_report: dict[str, Any] = {}

    def get_latest_result(self) -> dict[str, Any] | None:
        with self._lock:
            if not self.reconciliation_report:
                return None
            return {
                "in_sync": bool(self.is_reconciled),
                "discrepancy_count": int(self.reconciliation_report.get("discrepancy_count", 0)),
                "completed_at": self.last_reconciled_time,
                "unknown_order_count": int(self.reconciliation_report.get("unknown_order_count", 0)),
                "exchange_risk_event_count": int(self.reconciliation_report.get("exchange_risk_event_count", 0)),
            }

    def is_ready_for_trading(self) -> bool:
        """重啟後是否已完成對帳"""
        with self._lock:
            return self.is_reconciled

    def reconcile(
        self,
        local_positions: dict[str, float],
        remote_positions: list[dict[str, Any]],
        local_orders: list[dict[str, Any]],
        remote_orders: list[dict[str, Any]],
        local_balance: float,
        remote_balance: float,
    ) -> dict[str, Any]:
        """
        執行全方位對帳：
        1. 持倉對帳 (Positions)
        2. 未完成訂單對帳 (Open/Pending Orders, Partial fills)
        3. 資產餘額對帳 (Balances)
        """
        discrepancies = []

        norm_local_positions: dict[str, float] = {}
        if local_positions is not None and not isinstance(local_positions, Mapping):
            discrepancies.append(f"Malformed local_positions container: {type(local_positions).__name__}")
            _loc_items = ()
        else:
            _loc_items = (local_positions or {}).items()
        for k, v in _loc_items:
            nk = _normalize_recon_symbol(str(k))
            if not nk:
                continue
            if isinstance(v, bool):
                discrepancies.append(f"Non-numeric local position on {nk}: {v!r}")
                continue
            try:
                fv = float(v if v is not None else 0.0)
            except (TypeError, ValueError, OverflowError):
                discrepancies.append(f"Non-numeric local position on {nk}: {v!r}")
                continue
            if not math.isfinite(fv):
                discrepancies.append(f"Non-finite local position on {nk}")
                continue
            norm_local_positions[nk] = norm_local_positions.get(nk, 0.0) + fv

        remote_pos_map: dict[str, float] = {}
        for rp in (remote_positions or []):
            if not isinstance(rp, dict):
                discrepancies.append(f"Malformed remote position entry: {type(rp).__name__}")
                continue
            sym = _normalize_recon_symbol(str(rp.get("symbol", "")))
            raw_amt = rp.get("contracts")
            if raw_amt is None:
                raw_amt = rp.get("qty")
            if raw_amt is None:
                raw_amt = rp.get("positionAmt")
            if raw_amt is None:
                raw_amt = rp.get("amount")
            if raw_amt is None:
                raw_amt = rp.get("size")
            if isinstance(raw_amt, bool):
                discrepancies.append(f"Non-numeric remote position on {sym or 'UNKNOWN'}: {raw_amt!r}")
                continue
            try:
                num_amt = float(raw_amt if raw_amt is not None else 0.0)
            except (TypeError, ValueError, OverflowError):
                discrepancies.append(f"Non-numeric remote position on {sym or 'UNKNOWN'}: {raw_amt!r}")
                continue
            if not math.isfinite(num_amt):
                discrepancies.append(f"Non-finite remote position on {sym or 'UNKNOWN'}")
                continue
            raw_side = str(rp.get("side") or "").strip().upper()
            if raw_side in {"LONG", "BUY"}:
                signed_amt = abs(num_amt)
            elif raw_side in {"SHORT", "SELL"}:
                signed_amt = -abs(num_amt)
            else:
                signed_amt = num_amt
            if sym and abs(signed_amt) > 0.0:
                remote_pos_map[sym] = remote_pos_map.get(sym, 0.0) + signed_amt

        all_symbols = set(norm_local_positions.keys()).union(set(remote_pos_map.keys()))
        pos_diffs = {}
        for s in all_symbols:
            loc = norm_local_positions.get(s, 0.0)
            rem = remote_pos_map.get(s, 0.0)
            diff = round(abs(loc - rem), 6)
            if diff > 1e-4:
                pos_diffs[s] = {"local": loc, "remote": rem, "discrepancy": diff}
                discrepancies.append(f"Position mismatch on {s}: local={loc}, remote={rem}")

        def _map_remote_order_state(raw_status: str) -> OrderState:
            st = str(raw_status or "").strip().lower()
            if st in ("closed", "filled"):
                return OrderState.FILLED
            if st in ("rejected",):
                return OrderState.REJECTED
            _p340_marker = "P340_BITUNIX_PART_FILLED_CANCELED"
            if st in ("canceled", "cancelled", "expired", "part_filled_canceled", "partially_canceled"):
                return OrderState.CANCELLED
            if st in ("partially_filled", "partially filled", "partial_filled", "part_filled"):
                return OrderState.PARTIALLY_FILLED
            if st in ("open", "new", "accepted", "pending", "acknowledged"):
                return OrderState.ACKNOWLEDGED
            return OrderState.UNKNOWN

        remote_order_ids: dict[str, dict[str, Any]] = {}
        remote_by_cid: dict[str, dict[str, Any]] = {}
        cancel_results: list[_CoreCancelResult] = []
        for ro in (remote_orders or []):
            if not isinstance(ro, dict):
                discrepancies.append(f"Malformed remote order entry: {type(ro).__name__}")
                continue
            roid = str(ro.get("id") or ro.get("orderId") or "").strip()
            rcid = str(ro.get("clientOrderId") or ro.get("client_order_id") or "").strip()
            if roid:
                remote_order_ids[roid] = ro
            if rcid:
                remote_by_cid[rcid] = ro
            if _map_remote_order_state(str(ro.get("status") or "")) == OrderState.CANCELLED and roid:
                cancel_results.append(_CoreCancelResult(success=True, order_id=roid, status="CANCELLED", reason="remote_reconciled"))
        self._last_cancel_results = cancel_results

        inflight_states = {OrderState.SUBMITTING.value, OrderState.UNKNOWN.value}
        active_local_states = {
            OrderState.CREATED.value,
            OrderState.SUBMITTING.value,
            OrderState.ACKNOWLEDGED.value,
            OrderState.PARTIALLY_FILLED.value,
            OrderState.CANCEL_PENDING.value,
            OrderState.UNKNOWN.value,
        }
        terminal_mapped_states = {OrderState.FILLED, OrderState.REJECTED, OrderState.CANCELLED}

        order_diffs = []
        unresolved_unknown_count = 0
        for lo in (local_orders or []):
            if not isinstance(lo, dict):
                discrepancies.append(f"Malformed local order entry: {type(lo).__name__}")
                continue
            ex_id = str(lo.get("exchange_order_id") or "").strip()
            cid = str(lo.get("client_order_id") or "").strip()
            state = _norm_order_state_str(lo.get("state"))
            ro = remote_order_ids.get(ex_id) if ex_id else None
            if ro is None and cid:
                ro = remote_by_cid.get(cid)

            if state in inflight_states:
                if ro is not None:
                    r_status = str(ro.get("status") or "")
                    target_st = _map_remote_order_state(r_status)
                    resolved_ex_id = ex_id or str(ro.get("id") or ro.get("orderId") or "").strip() or None
                    if self.order_manager is not None and cid:
                        try:
                            self.order_manager.update_order_state(cid, target_st, exchange_order_id=resolved_ex_id)
                        except Exception as _upd_exc:
                            _logger.warning("Failed updating in-flight order %s to %s: %s", cid, target_st.value, _upd_exc)
                            discrepancies.append(f"Order state sync failed for {cid} -> {target_st.value}: {_upd_exc}")
                    if target_st == OrderState.UNKNOWN:
                        _p314_marker = "P314_RECON_UNKNOWN_ORDER_GUARD"
                        unresolved_unknown_count += 1
                        discrepancies.append(
                            f"In-flight order {lo.get('client_order_id')} returned unmapped remote status {r_status!r}"
                        )
                    order_diffs.append(
                        {
                            "client_order_id": cid or lo.get("client_order_id"),
                            "resolved_state": ro.get("status"),
                            "mapped_state": target_st.value,
                        }
                    )
                else:
                    unresolved_unknown_count += 1
                    discrepancies.append(f"In-flight order {lo.get('client_order_id')} not confirmed by exchange")
            elif state in active_local_states and ro is not None:
                r_status = str(ro.get("status") or "")
                target_st = _map_remote_order_state(r_status)
                if target_st == OrderState.UNKNOWN:
                    _p372_recon_tag = "P372_RECON_ACTIVE_UNKNOWN_GUARD"
                    unresolved_unknown_count += 1
                    discrepancies.append(
                        f"Active order {cid or ex_id or 'UNKNOWN'} returned unmapped remote status {r_status!r}"
                    )
                if (
                    target_st in terminal_mapped_states
                    or (target_st == OrderState.PARTIALLY_FILLED and state != OrderState.PARTIALLY_FILLED.value)
                    or (target_st == OrderState.ACKNOWLEDGED and state in {OrderState.CREATED.value, OrderState.CANCEL_PENDING.value})
                ):
                    resolved_ex_id = ex_id or str(ro.get("id") or ro.get("orderId") or "").strip() or None
                    if self.order_manager is not None and cid:
                        try:
                            self.order_manager.update_order_state(cid, target_st, exchange_order_id=resolved_ex_id)
                        except Exception as _upd_exc:
                            _logger.warning("Failed updating active order %s to %s: %s", cid, target_st.value, _upd_exc)
                            discrepancies.append(f"Order state sync failed for {cid} -> {target_st.value}: {_upd_exc}")
                    order_diffs.append(
                        {
                            "client_order_id": cid or lo.get("client_order_id"),
                            "resolved_state": ro.get("status"),
                            "mapped_state": target_st.value,
                        }
                    )
            elif state in active_local_states and ro is None:
                discrepancies.append(
                    f"Local active order {cid or ex_id or 'UNKNOWN'} ({state}) missing from exchange orders"
                )

        local_active_ex_ids = {
            str(lo.get("exchange_order_id") or "").strip()
            for lo in (local_orders or [])
            if isinstance(lo, dict) and lo.get("exchange_order_id") and (
                _norm_order_state_str(lo.get("state")) in active_local_states or not _norm_order_state_str(lo.get("state"))
            )
        }
        local_active_cids = {
            str(lo.get("client_order_id") or "").strip()
            for lo in (local_orders or [])
            if isinstance(lo, dict) and lo.get("client_order_id") and (
                _norm_order_state_str(lo.get("state")) in active_local_states or not _norm_order_state_str(lo.get("state"))
            )
        }
        terminal_remote_statuses = {
            "filled",
            "closed",
            "canceled",
            "cancelled",
            "rejected",
            "expired",
            "part_filled_canceled",
            "partially_canceled",
        }
        orphan_remote_orders: list[dict[str, Any]] = []
        for ro in (remote_orders or []):
            if not isinstance(ro, dict):
                continue
            r_status_l = str(ro.get("status") or "").strip().lower()
            if r_status_l in terminal_remote_statuses:
                continue
            roid = str(ro.get("id") or ro.get("orderId") or "").strip()
            rcid = str(ro.get("clientOrderId") or ro.get("client_order_id") or "").strip()
            if (roid and roid in local_active_ex_ids) or (rcid and rcid in local_active_cids):
                continue
            sym_ro = _normalize_recon_symbol(str(ro.get("symbol") or ""))
            orphan_info = {
                "exchange_order_id": roid,
                "client_order_id": rcid,
                "symbol": sym_ro,
                "status": ro.get("status") or "OPEN",
            }
            orphan_remote_orders.append(orphan_info)
            discrepancies.append(
                f"Orphan remote open order detected: {roid or rcid or 'UNKNOWN_ID'} ({sym_ro} {orphan_info['status']})"
            )

        exchange_risk_events: list[dict[str, Any]] = []
        for ro in (remote_orders or []):
            if not isinstance(ro, dict):
                continue
            cid = str(ro.get("clientOrderId") or ro.get("client_order_id") or "")
            if is_exchange_risk_event_order(cid):
                sym_ev = _normalize_recon_symbol(str(ro.get("symbol") or ""))
                st_ev = str(ro.get("status") or "UNKNOWN")
                exchange_risk_events.append(
                    {
                        "client_order_id": cid,
                        "exchange_order_id": str(ro.get("id") or ro.get("orderId") or ""),
                        "symbol": sym_ev,
                        "status": st_ev,
                    }
                )
                discrepancies.append(f"Exchange risk event order detected: {cid} ({sym_ev} {st_ev})")

        bal_diff: float | None = None
        try:
            if isinstance(local_balance, bool) or isinstance(remote_balance, bool):
                raise ValueError("boolean balance")
            lb = float(local_balance)
            rb = float(remote_balance)
            if not (math.isfinite(lb) and math.isfinite(rb)):
                raise ValueError("non-finite balance")
            bal_diff = round(abs(lb - rb), 2)
            if bal_diff > 1.0:
                discrepancies.append(f"Balance mismatch: local={lb}, remote={rb}")
        except (TypeError, ValueError, OverflowError):
            bal_diff = None
            discrepancies.append(f"Invalid balance values: local={local_balance!r}, remote={remote_balance!r}")

        with self._lock:
            self._last_cancel_results = cancel_results
            self.is_reconciled = len(discrepancies) == 0
            self.last_reconciled_time = datetime.now(timezone.utc).isoformat()
            self.reconciliation_report = {
                "is_reconciled": self.is_reconciled,
                "timestamp": self.last_reconciled_time,
                "discrepancy_count": len(discrepancies),
                "unknown_order_count": unresolved_unknown_count,
                "orphan_order_count": len(orphan_remote_orders),
                "orphan_remote_orders": orphan_remote_orders,
                "discrepancies": discrepancies,
                "position_diffs": pos_diffs,
                "order_resolutions": order_diffs,
                "exchange_risk_events": exchange_risk_events,
                "exchange_risk_event_count": len(exchange_risk_events),
                "balance_discrepancy": bal_diff,
                "allowed_actions": "ALL" if self.is_reconciled else "REDUCE_ONLY",
            }
            return dict(self.reconciliation_report)


def reconcile_sqlite_ledger(
    db_path: str | Path,
    *,
    pnl_status_path: str | Path | None = None,
    exchange_income: dict[str, Any] | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    import json
    import sqlite3
    from pathlib import Path as _Path

    target = _Path(db_path)
    if not target.is_file():
        return {"ok": False, "error": f"Database not found: {target}"}

    inc = dict(exchange_income) if isinstance(exchange_income, dict) else {}
    if not inc and pnl_status_path is not None:
        sp = _Path(pnl_status_path)
        if sp.is_file():
            try:
                raw_st = json.loads(sp.read_text(encoding="utf-8-sig", errors="ignore"))
                if isinstance(raw_st, dict):
                    ex_blk = raw_st.get("exchange")
                    if isinstance(ex_blk, dict) and isinstance(ex_blk.get("exchange_income"), dict):
                        inc = dict(ex_blk["exchange_income"])
            except Exception as exc:
                _logger.debug("reconcile_sqlite_ledger status read warning: %s", exc)

    if not apply:
        try:
            conn = sqlite3.connect(f"{target.resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
        except sqlite3.OperationalError:
            conn = sqlite3.connect(str(target), timeout=10.0)
    else:
        conn = sqlite3.connect(str(target), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA busy_timeout=10000")
        tables = {
            str(r[0])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        has_orders = "orders" in tables
        has_idem = "idempotent_orders" in tables
        has_trades = "trade_logs" in tables

        existing_keys: set[str] = set()
        if "ledger_reconciliation_log" in tables:
            existing_keys = {
                str(r[0])
                for r in conn.execute("SELECT reconcile_key FROM ledger_reconciliation_log").fetchall()
            }

        mismatches: list[dict[str, Any]] = []
        if has_orders and has_idem:
            rows = conn.execute(
                """
                SELECT o.id AS ord_id, o.exchange_order_id, o.symbol, o.side,
                       o.amount AS ord_amt, o.status AS ord_status, o.fee AS ord_fee,
                       o.timestamp AS ord_ts,
                       i.client_order_id, i.amount AS idem_amt, i.state AS idem_state
                FROM orders o
                INNER JOIN idempotent_orders i
                  ON o.exchange_order_id = i.exchange_order_id
                WHERE o.exchange_order_id IS NOT NULL
                  AND o.exchange_order_id != ''
                  AND i.amount IS NOT NULL
                  AND o.amount IS NOT NULL
                  AND ABS(o.amount - i.amount) > 1e-6
                ORDER BY o.id DESC
                """
            ).fetchall()
            for r in rows:
                ord_amt = _safe_finite_float(r["ord_amt"], 0.0)
                idem_amt = _safe_finite_float(r["idem_amt"], 0.0)
                ord_st = str(r["ord_status"] or "").upper()
                idem_st = str(r["idem_state"] or "").upper()
                is_partial_fix = ord_amt + 1e-6 < idem_amt
                already_aligned = is_partial_fix and ord_st == "PARTIALLY_FILLED" and idem_st == "PARTIALLY_FILLED"
                if already_aligned:
                    continue
                mismatches.append(
                    {
                        "exchange_order_id": str(r["exchange_order_id"]),
                        "client_order_id": str(r["client_order_id"] or ""),
                        "symbol": str(r["symbol"] or ""),
                        "side": str(r["side"] or ""),
                        "orders_amount": round(ord_amt, 8),
                        "idempotent_amount": round(idem_amt, 8),
                        "orders_status": ord_st,
                        "idempotent_state": idem_st,
                        "timestamp": str(r["ord_ts"] or ""),
                        "recommended_action": "MARK_PARTIALLY_FILLED" if is_partial_fix else "MANUAL_REVIEW",
                        "reconcile_key": f"partial_fill:{r['exchange_order_id']}",
                    }
                )

        missing_eoid_closes = 0
        sqlite_realized_pnl = 0.0
        sqlite_closes = 0
        if has_trades:
            t_cols = {
                str(c[1]).lower()
                for c in conn.execute("PRAGMA table_info(trade_logs)").fetchall()
                if c and len(c) > 1 and c[1]
            }
            t_wheres = ["UPPER(COALESCE(action, '')) LIKE 'CLOSE%'", "timestamp >= '2026-12-11 15:42:00'"]
            if "reason" in t_cols:
                t_wheres.append("LOWER(COALESCE(reason, '')) != 'unit_test'")
            if "exchange_order_id" in t_cols:
                t_wheres.append("UPPER(COALESCE(exchange_order_id, '')) NOT LIKE 'PAPER_%'")
            t_row = conn.execute(
                f"""
                SELECT COUNT(*),
                       COALESCE(SUM(COALESCE(pnl, 0.0)), 0.0),
                       SUM(CASE WHEN exchange_order_id IS NULL OR exchange_order_id='' THEN 1 ELSE 0 END)
                FROM trade_logs
                WHERE {' AND '.join(t_wheres)}
                """
            ).fetchone()
            if t_row:
                sqlite_closes = _safe_nonneg_int(t_row[0], 0)
                sqlite_realized_pnl = round(_safe_finite_float(t_row[1], 0.0), 4)
                missing_eoid_closes = _safe_nonneg_int(t_row[2], 0)

        sqlite_fees = 0.0
        if has_orders:
            f_row = conn.execute(
                "SELECT COALESCE(SUM(COALESCE(fee, 0.0)), 0.0) FROM orders WHERE timestamp >= '2026-12-11 15:42:00'"
            ).fetchone()
            sqlite_fees = round(_safe_finite_float(f_row[0] if f_row else 0.0, 0.0), 4)

        booked_funding = 0.0
        if "ledger_reconciliation_log" in tables:
            bf_row = conn.execute(
                """
                SELECT COALESCE(SUM(CAST(json_extract(details_json, '$.funding_delta_usdt') AS REAL)), 0.0)
                FROM ledger_reconciliation_log
                WHERE action = 'BACKFILL_FUNDING'
                """
            ).fetchone()
            booked_funding = round(_safe_finite_float(bf_row[0] if bf_row else 0.0, 0.0), 4)

        ex_realized = _safe_finite_float(inc.get("realized_pnl_usdt"), 0.0)
        ex_comm = _safe_finite_float(inc.get("commission_usdt"), 0.0)
        _raw_funding = inc.get("funding_fee_usdt") if "funding_fee_usdt" in inc else None
        _parsed_funding = _safe_finite_float(_raw_funding, float("nan")) if _raw_funding is not None else float("nan")
        has_ex_funding = math.isfinite(_parsed_funding)
        ex_funding = _parsed_funding if has_ex_funding else 0.0
        _raw_net = inc.get("net_income_usdt")
        ex_net = (
            _safe_finite_float(_raw_net, ex_realized + ex_comm + ex_funding)
            if _raw_net is not None
            else (ex_realized + ex_comm + ex_funding)
        )
        funding_delta = round(ex_funding - booked_funding, 4) if has_ex_funding else 0.0

        applied_actions: list[dict[str, Any]] = []
        already_applied_count = 0
        now_utc = datetime.now(timezone.utc).isoformat()
        if apply:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ledger_reconciliation_log (
                    reconcile_key TEXT PRIMARY KEY,
                    action TEXT NOT NULL,
                    exchange_order_id TEXT,
                    details_json TEXT,
                    applied_at_utc TEXT NOT NULL
                )
                """
            )
            for m in mismatches:
                rk = m["reconcile_key"]
                if m["recommended_action"] != "MARK_PARTIALLY_FILLED":
                    continue
                eoid = m["exchange_order_id"]
                conn.execute(
                    "UPDATE orders SET status = 'PARTIALLY_FILLED' WHERE exchange_order_id = ? AND UPPER(COALESCE(status, '')) IN ('FILLED', 'CLOSED') AND amount + 1e-6 < ?",
                    (eoid, m["idempotent_amount"]),
                )
                idem_cols = {
                    str(c[1]).lower()
                    for c in conn.execute("PRAGMA table_info(idempotent_orders)").fetchall()
                    if c and len(c) > 1 and c[1]
                }
                if "updated_at" in idem_cols:
                    conn.execute(
                        "UPDATE idempotent_orders SET state = 'PARTIALLY_FILLED', updated_at = ? WHERE exchange_order_id = ? AND UPPER(COALESCE(state, '')) IN ('FILLED', 'CLOSED')",
                        (now_utc, eoid),
                    )
                else:
                    conn.execute(
                        "UPDATE idempotent_orders SET state = 'PARTIALLY_FILLED' WHERE exchange_order_id = ? AND UPPER(COALESCE(state, '')) IN ('FILLED', 'CLOSED')",
                        (eoid,),
                    )
                if rk in existing_keys:
                    already_applied_count += 1
                    continue
                conn.execute(
                    "INSERT INTO ledger_reconciliation_log (reconcile_key, action, exchange_order_id, details_json, applied_at_utc) VALUES (?, ?, ?, ?, ?)",
                    (rk, "MARK_PARTIALLY_FILLED", eoid, json.dumps(m, ensure_ascii=False), now_utc),
                )
                existing_keys.add(rk)
                applied_actions.append({"reconcile_key": rk, "action": "MARK_PARTIALLY_FILLED", "exchange_order_id": eoid})

            if has_ex_funding and abs(funding_delta) >= 0.0001 and inc:
                win_tag = str(inc.get("window_start_utc") or "rolling1000")
                fk = f"funding_delta:{win_tag}:{round(ex_funding, 4):.4f}"
                if fk in existing_keys:
                    already_applied_count += 1
                else:
                    payload = {
                        "funding_delta_usdt": funding_delta,
                        "exchange_funding_fee_usdt": round(ex_funding, 4),
                        "previously_booked_funding_usdt": booked_funding,
                        "window_records": _safe_nonneg_int(inc.get("records_count"), 0),
                    }
                    conn.execute(
                        "INSERT INTO ledger_reconciliation_log (reconcile_key, action, exchange_order_id, details_json, applied_at_utc) VALUES (?, ?, ?, ?, ?)",
                        (fk, "BACKFILL_FUNDING", "", json.dumps(payload, ensure_ascii=False), now_utc),
                    )
                    existing_keys.add(fk)
                    applied_actions.append({"reconcile_key": fk, "action": "BACKFILL_FUNDING", "funding_delta_usdt": funding_delta})
                    booked_funding = round(booked_funding + funding_delta, 4)
                    funding_delta = 0.0
            conn.commit()

        return {
            "ok": True,
            "mode": "APPLY" if apply else "DRY_RUN",
            "db_path": str(target),
            "partial_fill_mismatch_count": len(mismatches),
            "mismatches": mismatches,
            "sqlite_closes_post_p170": sqlite_closes,
            "missing_eoid_closes": missing_eoid_closes,
            "sqlite_realized_pnl_usdt": sqlite_realized_pnl,
            "sqlite_fees_usdt": sqlite_fees,
            "exchange_realized_pnl_usdt": round(ex_realized, 4),
            "exchange_commission_usdt": round(ex_comm, 4),
            "exchange_funding_fee_usdt": round(ex_funding, 4),
            "exchange_net_income_usdt": round(ex_net, 4),
            "exchange_window_truncated": _parse_bool_flag(inc.get("truncated"), False),
            "booked_funding_usdt": booked_funding,
            "funding_delta_usdt": funding_delta,
            "applied_count": len(applied_actions),
            "already_applied_count": already_applied_count,
            "applied_actions": applied_actions,
        }
    finally:
        conn.close()
