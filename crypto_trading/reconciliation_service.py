import logging
from datetime import datetime, timezone
from typing import Any

from crypto_trading.order_execution_service import is_exchange_risk_event_order
from crypto_trading.order_manager import OrderManager, OrderState

_logger = logging.getLogger(__name__)


def _normalize_recon_symbol(symbol: str) -> str:
    s = (symbol or "").strip().upper().replace(":USDT", "").replace(":USDC", "").replace("_", "/")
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
        self.is_reconciled = False
        self.last_reconciled_time: str | None = None
        self.reconciliation_report: dict[str, Any] = {}

    def get_latest_result(self) -> dict[str, Any] | None:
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

        # 1. 持倉對帳 (正規化幣對格式，如 BTCUSDT -> BTC/USDT)
        norm_local_positions: dict[str, float] = {}
        for k, v in (local_positions or {}).items():
            nk = _normalize_recon_symbol(str(k))
            norm_local_positions[nk] = norm_local_positions.get(nk, 0.0) + float(v or 0.0)

        remote_pos_map: dict[str, float] = {}
        for rp in remote_positions:
            sym = _normalize_recon_symbol(str(rp.get("symbol", "")))
            amt = abs(float(rp.get("contracts", 0.0) or 0.0))
            side = str(rp.get("side", "LONG")).upper()
            signed_amt = amt if side in {"LONG", "BUY"} else -amt
            if sym:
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

        # 2. 訂單狀態與未結清掛單比對
        def _map_remote_order_state(raw_status: str) -> OrderState:
            st = str(raw_status or "").strip().lower()
            if st in ("closed", "filled"):
                return OrderState.FILLED
            if st in ("rejected",):
                return OrderState.REJECTED
            if st in ("canceled", "cancelled", "expired"):
                return OrderState.CANCELLED
            if st in ("partially_filled",):
                return OrderState.PARTIALLY_FILLED
            if st in ("open", "new", "accepted", "pending", "acknowledged"):
                return OrderState.ACKNOWLEDGED
            return OrderState.UNKNOWN

        remote_order_ids: dict[str, dict[str, Any]] = {}
        remote_by_cid: dict[str, dict[str, Any]] = {}
        for ro in (remote_orders or []):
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
            ex_id = str(lo.get("exchange_order_id") or "").strip()
            cid = str(lo.get("client_order_id") or "").strip()
            state = lo.get("state")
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
                if target_st in terminal_mapped_states:
                    resolved_ex_id = ex_id or str(ro.get("id") or ro.get("orderId") or "").strip() or None
                    if self.order_manager is not None and cid:
                        try:
                            self.order_manager.update_order_state(cid, target_st, exchange_order_id=resolved_ex_id)
                        except Exception as _upd_exc:
                            _logger.warning("Failed updating active order %s to %s: %s", cid, target_st.value, _upd_exc)
                    order_diffs.append(
                        {
                            "client_order_id": cid or lo.get("client_order_id"),
                            "resolved_state": ro.get("status"),
                            "mapped_state": target_st.value,
                        }
                    )

        # 2a. 偵測孤兒遠端掛單 (遠端仍為開放狀態，但不在本地 OrderManager active/submitted 集合中)
        local_active_ex_ids = {
            str(lo.get("exchange_order_id") or "").strip()
            for lo in (local_orders or [])
            if lo.get("exchange_order_id") and (lo.get("state") in active_local_states or not lo.get("state"))
        }
        local_active_cids = {
            str(lo.get("client_order_id") or "").strip()
            for lo in (local_orders or [])
            if lo.get("client_order_id") and (lo.get("state") in active_local_states or not lo.get("state"))
        }
        terminal_remote_statuses = {"filled", "closed", "canceled", "cancelled", "rejected", "expired"}
        orphan_remote_orders: list[dict[str, Any]] = []
        for ro in (remote_orders or []):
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

        # 2b. 偵測交易所強制平倉 / ADL / 結算風險事件單 (Binance autoclose-/adl_autoclose)
        exchange_risk_events: list[dict[str, Any]] = []
        for ro in (remote_orders or []):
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

        # 3. 餘額比對
        bal_diff = round(abs(local_balance - remote_balance), 2)
        if bal_diff > 1.0:
            discrepancies.append(f"Balance mismatch: local={local_balance}, remote={remote_balance}")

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
        return self.reconciliation_report
