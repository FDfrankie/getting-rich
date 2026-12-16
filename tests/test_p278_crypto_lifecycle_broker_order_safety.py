"""Unit tests for P278 (P289 audit) crypto lifecycle, paper broker, and order manager safety."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace

from crypto_trading.order_manager import OrderManager, OrderState, generate_idempotency_key
from crypto_trading.paper_broker import PaperBroker, PaperBrokerMixin
from crypto_trading.position_lifecycle import PositionLifecycleMixin


class _DummyRisk:
    def calculate_position_size(self, price: float, atr: float) -> dict[str, float]:
        return {
            "stop_loss_long": price * 0.99,
            "take_profit_long": price * 1.02,
            "stop_loss_short": 0.0,
            "take_profit_short": price * 0.98,
        }


class _DummyBot(PositionLifecycleMixin, PaperBrokerMixin):
    def __init__(self) -> None:
        self.strategy = SimpleNamespace(
            max_stop_loss_pct=float("nan"),
            sl_atr_mult=float("nan"),
            tp_atr_mult=float("nan"),
            trail_atr_mult=float("nan"),
        )
        self.max_stop_loss_pct = 0.015
        self.risk_manager = _DummyRisk()
        self.active_stop_loss = 0.0
        self.active_take_profit = 0.0
        self.entry_price = 100.0
        self.pyramid_managed_stop = True
        self._peak_favorable_px = 0.0
        self.exchange_adapter = None
        self.position_side = "LONG"
        self.position = 1.0
        self.balance_usdt = 1000.0
        self.symbol = "BTC/USDT"
        self.total_funding_usdt = 0.0

    def log(self, msg: str) -> None:
        pass


def test_p278_position_lifecycle_nan_and_short_pyramid_sl() -> None:
    bot = _DummyBot()
    bot._init_or_ratchet_stops("SHORT", 100.0, 2.0)
    assert bot.active_stop_loss > 100.0
    bot.apply_structural_chart_brackets("LONG", float("inf"), 1.0, {"sr_support": 99.0})
    bot.ratchet_trendline_stop("LONG", float("nan"), 1.0, {"tl_up_support": 101.0})


def test_p278_paper_broker_non_finite_safety() -> None:
    bot = SimpleNamespace(
        position=float("nan"),
        entry_price=float("inf"),
        balance_usdt=None,
        position_side="LONG",
        symbol="BTC/USDT",
    )
    pb = PaperBroker(bot)
    assert pb.fetch_positions(Decimal("100")) == ()
    acc = pb.account_snapshot(())
    assert acc.wallet_balance == Decimal("10000.0")

    mixin_bot = _DummyBot()
    assert mixin_bot._accrue_paper_funding_if_due(datetime.now(timezone.utc), float("inf")) == 0.0
    assert mixin_bot.balance_usdt == 1000.0


def test_p278_order_manager_nonfinite_and_reconcile_empty_status() -> None:
    key = generate_idempotency_key("BTC/USDT", "BUY", "LIMIT", float("nan"), float("inf"))
    assert len(key) == 64

    om = OrderManager(db_path=":memory:")
    res = om.execute_with_idempotency(
        client=SimpleNamespace(),
        symbol="BTC/USDT",
        side="BUY",
        order_type="LIMIT",
        amount=1.0,
        price=float("nan"),
    )
    assert res["success"] is False
    assert res["state"] == OrderState.REJECTED.value

    claim = om.claim_order("BTC/USDT", "BUY", "LIMIT", 1.0, 100.0, client_tag="p278_test")
    cid = claim["client_order_id"]
    om.update_order_state(cid, OrderState.UNKNOWN, error_message="timeout")
    summary = om.reconcile_open_orders([], symbol="BTC/USDT", fetch_order_fn=lambda _id, _s: None)
    assert summary["resolved_cancelled"] == 0
    assert om.get_order(cid)["state"] == OrderState.UNKNOWN.value
