from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from crypto_trading.order_execution_service import (
    OrderExecutionService,
    OrderIntent,
    build_binance_futures_order_params,
)
from crypto_trading.order_manager import OrderManager
from crypto_trading.position_lifecycle import PositionLifecycleMixin


class _DummyLifecycleBot(PositionLifecycleMixin):
    def __init__(self) -> None:
        self.position = 0.0
        self.position_side = "FLAT"
        self.entry_price = 0.0
        self.entry_fee_usdt = 0.0
        self.active_stop_loss = 0.0
        self.active_take_profit = 0.0
        self.partial_tp_taken = False
        self.pyramided = False
        self._bars_held = 0
        self._entry_bar_ts = None
        self._peak_favorable_px = 0.0
        self._last_funding_slot = None
        self.pending_limit_order = None
        self._pyramid_state = None
        self.pyramid_level = 0
        self.pyramid_last_trigger_px = 0.0
        self.pyramid_initial_equity = 0.0
        self.pyramid_managed_stop = False
        self.max_stop_loss_pct = 0.015
        self.exchange_adapter = None
        self.strategy = SimpleNamespace(max_stop_loss_pct=float("nan"), sl_atr_mult="bad")
        self.orders: list[tuple[str, float, float]] = []

    def execute_order(self, side: str, qty: float, price: float, **kwargs) -> bool:
        self.orders.append((side, qty, price))
        return True


def test_order_execution_rejects_invalid_side_and_order_type(tmp_path: Path) -> None:
    svc = OrderExecutionService(order_manager=OrderManager(db_path=str(tmp_path / "orders.db")))
    res_side = svc.submit(
        OrderIntent(symbol="BTC/USDT", side="HOLD", order_type="MARKET", quantity=0.01),
        client=None,
        mark_price=50000.0,
    )
    assert res_side["success"] is False
    assert res_side["status"] == "INVALID_SIDE"

    res_otype = svc.submit(
        OrderIntent(symbol="BTC/USDT", side="buy", order_type="   ", quantity=0.01),
        client=None,
        mark_price=50000.0,
    )
    assert res_otype["success"] is False
    assert res_otype["status"] == "INVALID_ORDER_TYPE"


def test_build_binance_futures_order_params_normalizes_and_validates() -> None:
    ep, params = build_binance_futures_order_params(
        symbol="btc/usdt:usdt",
        side=" buy ",
        order_type=" limit ",
        quantity=0.01,
        price=50000.0,
        hedge_mode=True,
    )
    assert ep == "/fapi/v1/order"
    assert params["symbol"] == "BTCUSDT"
    assert params["side"] == "BUY"
    assert params["type"] == "LIMIT"
    assert params["positionSide"] == "LONG"

    with pytest.raises(ValueError):
        build_binance_futures_order_params(
            symbol="BTC/USDT",
            side="SHORT",
            order_type="MARKET",
            quantity=0.01,
        )

    with pytest.raises(ValueError):
        build_binance_futures_order_params(
            symbol="BTC/USDT",
            side="BUY",
            order_type="  ",
            quantity=0.01,
        )


def test_position_lifecycle_guards_flat_side_and_non_finite_brackets() -> None:
    bot = _DummyLifecycleBot()
    bot.position = 1.0
    assert bot._manage_open_position(
        side="FLAT",
        current_price=50000.0,
        bar_high=50100.0,
        bar_low=49900.0,
        atr=200.0,
        min_qty=0.001,
        partial_tp_mult=2.0,
        use_intrabar=True,
    ) is False
    assert bot.orders == []

    bot.position = float("nan")
    assert bot._manage_open_position(
        side="LONG",
        current_price=50000.0,
        bar_high=50100.0,
        bar_low=49900.0,
        atr=200.0,
        min_qty=0.001,
        partial_tp_mult=2.0,
        use_intrabar=True,
    ) is False

    bot.active_stop_loss = 49000.0
    bot.active_take_profit = 51000.0
    bot.apply_structural_chart_brackets(
        "LONG",
        50000.0,
        200.0,
        {"sr_support": 49700.0, "fib_ext_1272_long": 52000.0},
    )
    assert math.isfinite(bot.active_stop_loss)
    assert bot.active_stop_loss >= 49250.0
