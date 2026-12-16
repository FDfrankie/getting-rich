from __future__ import annotations

import math
import sys
from pathlib import Path


def test_p372_crypto_exec_recon_safety() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from crypto_trading.order_execution_service import OrderExecutionService
    from crypto_trading.paper_broker import PaperBrokerMixin, passes_net_edge_hurdle
    from crypto_trading.reconciliation_service import ReconciliationService

    class _DummyClient:
        def fetch_positions(self):
            return [None, "bad_row", {"symbol": "BTC/USDT", "contracts": 0.0}]

    svc = OrderExecutionService()
    res = svc.emergency_flatten(_DummyClient(), symbol="BTC/USDT")
    assert res["status"] == "COMPLETE"
    assert res["closed"] == []
    assert res["failed"] == []

    recon = ReconciliationService()
    rep = recon.reconcile(
        local_positions={},
        remote_positions=[],
        local_orders=[
            {
                "client_order_id": "cid-1",
                "exchange_order_id": "ex-1",
                "state": "ACKNOWLEDGED",
            }
        ],
        remote_orders=[
            {
                "id": "ex-1",
                "clientOrderId": "cid-1",
                "status": "WEIRD_UNKNOWN_STATUS",
            }
        ],
        local_balance=1000.0,
        remote_balance=1000.0,
    )
    assert rep["is_reconciled"] is False
    assert rep["unknown_order_count"] == 1
    assert rep["allowed_actions"] == "REDUCE_ONLY"

    class _DummyBot(PaperBrokerMixin):
        def __init__(self) -> None:
            self.balance_usdt = 1000.0
            self.position_side = "LONG"
            self.entry_price = float("nan")
            self.position = 1.0

    bot = _DummyBot()
    eq = bot.get_equity(50000.0)
    assert math.isfinite(eq) and eq == 1000.0
    assert bot.get_equity(True) == 1000.0

    assert passes_net_edge_hurdle(True, 1.0) is False
    assert passes_net_edge_hurdle(10.0, -1.0) is False
    assert passes_net_edge_hurdle(10.0, 2.0, hurdle_mult=0.0) is False
    assert passes_net_edge_hurdle(10.0, 2.0, hurdle_mult=2.5) is True
