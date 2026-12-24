from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from crypto_trading.bot_runner import CryptoTradingBot
from crypto_trading.risk_manager import RiskManager


def test_risk_manager_allows_same_symbol_rebalance_at_max_positions() -> None:
    rm = RiskManager(initial_capital=5000.0)
    rm.max_open_positions = 3
    rm.max_leverage = 2.5
    dec_new = rm.evaluate_order(
        symbol="XRP/USDT",
        side="SELL",
        order_type="LIMIT",
        amount=100.0,
        price=1.0,
        context={
            "open_positions_count": 3,
            "is_existing_position": False,
            "total_exposure_notional": 2500.0,
            "effective_equity_usdt": 5000.0,
            "reconciliation_fresh": True,
        },
    )
    assert not dec_new.allowed
    assert any("Max open positions count reached" in r for r in dec_new.reasons)

    dec_rebal = rm.evaluate_order(
        symbol="LINK/USDT",
        side="SELL",
        order_type="LIMIT",
        amount=100.0,
        price=7.6,
        context={
            "open_positions_count": 3,
            "is_existing_position": True,
            "total_exposure_notional": 2700.0,
            "effective_equity_usdt": 5000.0,
            "reconciliation_fresh": True,
        },
    )
    assert not any("Max open positions count reached" in r for r in dec_rebal.reasons)


def test_pending_order_fill_does_not_double_count_after_exchange_sync() -> None:
    bot = CryptoTradingBot.__new__(CryptoTradingBot)
    bot.symbol = "LINK/USDT"
    bot.position_side = "SHORT"
    bot.position = 157.19
    bot.entry_price = 7.633
    bot.balance_usdt = 4970.0
    bot.entry_fee_usdt = 0.0
    bot.active_stop_loss = 8.4
    bot.active_take_profit = 0.0
    bot._bars_held = 0
    bot._maker_fills_count = 0
    bot._taker_fills_count = 0
    bot._filled_notional_usdt = 0.0
    bot._filled_fee_usdt = 0.0
    bot.order_manager = MagicMock()
    bot.sync = MagicMock()
    bot.sync.has_order.return_value = False
    bot.exchange_adapter = MagicMock()
    bot.taker_fee_rate = 0.0005
    bot.maker_fee_rate = 0.0002

    pend = {
        "symbol": "LINK/USDT",
        "side": "SELL",
        "amount": 157.19,
        "limit_price": 7.633,
        "reduce_only": False,
        "reason": "CONTINUOUS_MAKER_REBALANCE",
        "pre_order_pos": 0.0,
        "pre_order_side": "FLAT",
    }
    remote = {
        "id": "1088855515",
        "status": "filled",
        "filled": 157.19,
        "average": 7.633,
        "side": "sell",
        "maker": True,
        "fee": {"cost": 0.24, "currency": "USDT"},
    }
    handled, _ = bot._apply_remote_pending_order_status(pend, remote, cid="c1", ex_oid="1088855515")
    assert handled is True
    assert bot.position == pytest.approx(157.19)
    assert bot.entry_price == pytest.approx(7.633)


def test_pending_reduce_only_logs_full_fill_qty_after_exchange_sync() -> None:
    bot = CryptoTradingBot.__new__(CryptoTradingBot)
    bot.symbol = "LINK/USDT"
    bot.position_side = "SHORT"
    bot.position = 28.87
    bot.entry_price = 7.633
    bot.balance_usdt = 4970.0
    bot.entry_fee_usdt = 0.24
    bot.active_stop_loss = 8.4
    bot.active_take_profit = 0.0
    bot.partial_tp_taken = False
    bot._maker_fills_count = 0
    bot._taker_fills_count = 0
    bot._filled_notional_usdt = 0.0
    bot._filled_fee_usdt = 0.0
    bot.order_manager = MagicMock()
    bot.sync = MagicMock()
    bot.sync.has_order.return_value = False
    bot.risk_manager = MagicMock()
    bot.exchange_adapter = MagicMock()
    bot.taker_fee_rate = 0.0005
    bot.maker_fee_rate = 0.0002

    pend = {
        "symbol": "LINK/USDT",
        "side": "BUY",
        "amount": 128.32,
        "limit_price": 7.633,
        "reduce_only": True,
        "reason": "CONTINUOUS_MAKER_REBALANCE",
        "pre_order_pos": 157.19,
        "pre_order_side": "SHORT",
    }
    remote = {
        "id": "1088856580",
        "status": "filled",
        "filled": 128.32,
        "average": 7.633,
        "side": "buy",
        "maker": True,
        "fee": {"cost": 0.19589, "currency": "USDT"},
    }
    handled, _ = bot._apply_remote_pending_order_status(pend, remote, cid="c2", ex_oid="1088856580")
    assert handled is True
    assert bot.position == pytest.approx(28.87)
    assert bot.sync.record_order.call_args.kwargs["amount"] == pytest.approx(128.32)
    assert bot.sync.record_trade_log.call_args.kwargs["amount"] == pytest.approx(128.32)
