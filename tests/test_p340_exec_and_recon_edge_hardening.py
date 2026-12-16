from __future__ import annotations

import math
from pathlib import Path

import pytest

from crypto_trading.order_execution_service import build_binance_futures_order_params
from crypto_trading.order_manager import OrderState
from crypto_trading.position_lifecycle import PositionLifecycleMixin
from crypto_trading.reconciliation_service import ReconciliationService


class _DummyRiskManager:
    def calculate_position_size(self, price: float, atr: float) -> dict[str, float]:
        return {
            "stop_loss_long": price - max(2.0 * atr, price * 0.005),
            "take_profit_long": price + max(4.0 * atr, price * 0.01),
            "stop_loss_short": price + max(2.0 * atr, price * 0.005),
            "take_profit_short": price - max(4.0 * atr, price * 0.01),
        }


class _DummyStrategy:
    max_stop_loss_pct = 0.015
    sl_atr_mult = 2.0
    tp_atr_mult = 4.0
    trail_atr_mult = 0.0
    max_hold_bars = 20
    enable_crash_short_pyramider = False


class _HarnessBot(PositionLifecycleMixin):
    def __init__(self) -> None:
        self.exec_timeframe = "15m"
        self.risk_manager = _DummyRiskManager()
        self.strategy = _DummyStrategy()
        self.exchange_adapter = object()
        self.position = 1.0
        self.position_side = "LONG"
        self.entry_price = 100.0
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
        self._post_exit_cooldown = 0
        self._locked_dir_until_reset = 0
        self.executed_orders: list[dict[str, object]] = []

    def execute_order(
        self,
        side: str,
        qty: float,
        price: float,
        *,
        reason: str = "",
        reduce_only: bool = False,
        prefer_maker: bool = False,
    ) -> bool:
        self.executed_orders.append(
            {
                "side": side,
                "qty": qty,
                "price": price,
                "reason": reason,
                "reduce_only": reduce_only,
                "prefer_maker": prefer_maker,
            }
        )
        return True


def test_p340_binance_stop_limit_and_closing_position_side() -> None:
    ep, params = build_binance_futures_order_params(
        symbol="BTC/USDT",
        side="SELL",
        order_type="STOP",
        quantity=0.05,
        price=42000.0,
        reduce_only=True,
        hedge_mode=True,
        closing_position_side=" long ",
    )
    assert ep == "/fapi/v1/algoOrder"
    assert params["price"] == 42000.0
    assert params["timeInForce"] == "GTC"
    assert params["positionSide"] == "LONG"

    with pytest.raises(ValueError, match="closing_position_side"):
        build_binance_futures_order_params(
            symbol="BTC/USDT",
            side="SELL",
            order_type="MARKET",
            quantity=0.05,
            hedge_mode=True,
            closing_position_side="BOTH",
        )


def test_p340_position_lifecycle_normalizes_lowercase_side() -> None:
    bot = _HarnessBot()
    closed = bot._manage_open_position(
        side=" long ",
        current_price=100.5,
        bar_high=101.0,
        bar_low=99.8,
        atr=1.0,
        min_qty=0.1,
        partial_tp_mult=0.0,
        use_intrabar=False,
    )
    assert closed is False
    assert math.isfinite(bot.active_stop_loss) and bot.active_stop_loss > 0.0
    assert bot.active_take_profit > 100.0

    bot.apply_structural_chart_brackets(
        " long ",
        100.0,
        1.0,
        {"sr_support": 99.0, "fib_ext_1272_long": 105.0},
    )
    assert bot.active_stop_loss >= 98.5

    bot2 = _HarnessBot()
    bot2.active_stop_loss = 98.5
    closed2 = bot2._manage_open_position(
        side="long",
        current_price=98.0,
        bar_high=99.0,
        bar_low=97.9,
        atr=1.0,
        min_qty=0.1,
        partial_tp_mult=0.0,
        use_intrabar=False,
    )
    assert closed2 is True
    assert bot2._locked_dir_until_reset == 1


def test_p340_reconciliation_handles_bitunix_part_filled_canceled() -> None:
    svc = ReconciliationService()
    report = svc.reconcile(
        local_positions={},
        remote_positions=[],
        local_orders=[
            {
                "client_order_id": "cid_bitunix_1",
                "exchange_order_id": "ex_bitunix_1",
                "state": OrderState.UNKNOWN.value,
            }
        ],
        remote_orders=[
            {
                "id": "ex_bitunix_1",
                "clientOrderId": "cid_bitunix_1",
                "symbol": "BTC/USDT",
                "status": "PART_FILLED_CANCELED",
            }
        ],
        local_balance=1000.0,
        remote_balance=1000.0,
    )
    assert report["is_reconciled"] is True
    assert report["unknown_order_count"] == 0
    assert report["orphan_order_count"] == 0
    assert report["order_resolutions"][0]["mapped_state"] == OrderState.CANCELLED.value


def test_p340_target_files_exist() -> None:
    root = Path(__file__).resolve().parent.parent
    assert (root / "crypto_trading" / "order_execution_service.py").is_file()
    assert (root / "crypto_trading" / "position_lifecycle.py").is_file()
    assert (root / "crypto_trading" / "reconciliation_service.py").is_file()
