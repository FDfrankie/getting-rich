import logging
import math
import threading
from datetime import datetime, timezone
from typing import Any

from crypto_trading.order_execution_service import is_exchange_risk_event_order
from crypto_trading.order_manager import OrderManager, OrderState

_logger = logging.getLogger(__name__)


def _norm_order_state_str(raw_state: Any) -> str:
    if raw_state is None:
        return ""
    val = getattr(raw_state, "value", raw_state)
    return str(val or "").strip().upper()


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
        for k, v in (local_positions or {}).items():
            nk = _normalize_recon_symbol(str(k))
            if not nk:
                continue
            if isinstance(v, bool):
                discrepancies.append(f"Non-numeric local position on {nk}: {v!r}")
                continue
            try:
                fv = float(v if v is not None else 0.0)
            except (TypeError, ValueError):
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
            if isinstance(raw_amt, bool):
                discrepancies.append(f"Non-numeric remote position on {sym or 'UNKNOWN'}: {raw_amt!r}")
                continue
            try:
                num_amt = float(raw_amt if raw_amt is not None else 0.0)
            except (TypeError, ValueError):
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
        terminal_remote_statuses = {"filled", "closed", "canceled", "cancelled", "rejected", "expired"}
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
        except (TypeError, ValueError):
            bal_diff = None
            discrepancies.append(f"Invalid balance values: local={local_balance!r}, remote={remote_balance!r}")

        with self._lock:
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
