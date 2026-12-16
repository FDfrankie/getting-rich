#!/usr/bin/env python3
"""Unit tests for P301 control routes, order execution, reconciliation, alpha vault, and submit api hardening."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crypto_trading.order_execution_service import OrderExecutionService, OrderIntent
from crypto_trading.reconciliation_service import ReconciliationService
from worldquant_brain.alpha_vault import AlphaVault
from worldquant_brain.submit_api import BrainSubmitAPIMixin


class _DummyManualController:
    def is_symbol_locked(self, symbol: str) -> bool:
        return "BTC" in symbol


class _DummyOrderManager:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.updates: list[tuple] = []

    def execute_with_idempotency(self, **kwargs):
        self.calls.append(kwargs)
        return {"success": True, "exchange_order_id": "ex-1"}

    def update_order_state(self, cid, target_st, exchange_order_id=None):
        self.updates.append((cid, target_st.value, exchange_order_id))


class _DummyClient:
    def fetch_positions(self):
        return [
            {"symbol": "BTC/USDT", "contracts": True},
            {"symbol": "ETH/USDT", "contracts": -2.0, "side": ""},
        ]


class TestP301Hardening(unittest.TestCase):
    def test_control_routes_signed_position_and_bot_guard(self) -> None:
        src = Path(__file__).resolve().parent.parent / "web_ui" / "control_routes.py"
        text = src.read_text(encoding="utf-8")
        self.assertIn("def _parse_signed_position_amount", text)
        self.assertIn("if bot is not None:", text)
        self.assertIn('"SHORT" if signed_amt < 0 else "LONG"', text)

    def test_order_execution_service_caller_norm_bool_guard_and_tag(self) -> None:
        om = _DummyOrderManager()
        svc = OrderExecutionService(order_manager=om, manual_controller=_DummyManualController())
        blocked = svc.submit(
            OrderIntent(symbol="BTC/USDT", side="BUY", order_type="MARKET", quantity=0.1, caller=" bot "),
            client=_DummyClient(),
            mark_price=50000.0,
        )
        self.assertEqual(blocked["status"], "BLOCKED_BY_MANUAL_OVERRIDE")
        res = svc.emergency_flatten(_DummyClient())
        self.assertEqual(res["status"], "COMPLETE")
        self.assertEqual(len(om.calls), 1)
        self.assertEqual(om.calls[0]["side"], "BUY")
        self.assertIn("_BUY_", om.calls[0]["client_tag"])

    def test_reconciliation_service_empty_symbol_and_ack_promotion(self) -> None:
        om = _DummyOrderManager()
        svc = ReconciliationService(order_manager=om)
        report = svc.reconcile(
            local_positions={"": 1.0, "BTC/USDT": 0.0},
            remote_positions=[],
            local_orders=[{"client_order_id": "c1", "exchange_order_id": "e1", "state": "CREATED"}],
            remote_orders=[{"id": "e1", "clientOrderId": "c1", "status": "open"}],
            local_balance=1000.0,
            remote_balance=1000.0,
        )
        self.assertTrue(report["is_reconciled"])
        self.assertEqual(om.updates, [("c1", "ACKNOWLEDGED", "e1")])

    def test_alpha_vault_percentage_and_bool_guard(self) -> None:
        self.assertFalse(AlphaVault.passes_qualification(True, 1.5, 0.2))
        self.assertTrue(AlphaVault.passes_qualification(1.5, 1.2, 15.0))
        self.assertFalse(AlphaVault.passes_qualification(1.8, 1.3, 1.50))
        src = Path(__file__).resolve().parent.parent / "worldquant_brain" / "alpha_vault.py"
        text = src.read_text(encoding="utf-8")
        self.assertIn("WHERE expression_hash = ?", text)

    def test_submit_api_finite_guard_and_turnover_norm(self) -> None:
        class _DummySubmit(BrainSubmitAPIMixin):
            def __init__(self, db_path: Path) -> None:
                self._db_path = str(db_path)

            def _quota_db(self) -> str:
                return self._db_path

            def _is_consultant_reserve(self, sharpe: float, fitness: float) -> bool:
                return False

        with tempfile.TemporaryDirectory() as tmpdir:
            client = _DummySubmit(Path(tmpdir) / "quota.db")
            self.assertEqual(client.archive_qualified_alpha("a1", "rank(close)", float("nan"), 1.2, 0.2), "SKIPPED")
            self.assertEqual(client.archive_qualified_alpha("a2", "rank(close)", True, 1.2, 0.2), "SKIPPED")
        src = Path(__file__).resolve().parent.parent / "worldquant_brain" / "submit_api.py"
        text = src.read_text(encoding="utf-8")
        self.assertIn("1.0 <= to <= 100.0", text)
        self.assertIn("1.0 <= a_to <= 100.0", text)
        self.assertIn("1.0 <= to <= 70.0", text)


if __name__ == "__main__":
    unittest.main()
