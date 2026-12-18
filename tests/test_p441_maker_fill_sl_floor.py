"""Real-object unit tests for P441 Maker Limit entry fill stop-loss initialization."""

from __future__ import annotations

import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from crypto_trading.bot_runner import CryptoTradingBot


class _DummyOrderManager:
    def __init__(self) -> None:
        self.updates: list[tuple[str, object, object]] = []

    def update_order_state(self, cid: str, state: object, exchange_order_id: object = None) -> None:
        self.updates.append((cid, state, exchange_order_id))


class _DummySync:
    def __init__(self) -> None:
        self.orders: list[dict] = []
        self.logs: list[dict] = []
        self.positions: list[dict] = []

    def record_order(self, **kwargs) -> None:
        self.orders.append(kwargs)

    def record_trade_log(self, **kwargs) -> None:
        self.logs.append(kwargs)

    def update_position(self, **kwargs) -> None:
        self.positions.append(kwargs)


def _make_minimal_bot(symbol: str = "APT/USDT") -> CryptoTradingBot:
    bot = CryptoTradingBot.__new__(CryptoTradingBot)
    bot.symbol = symbol
    bot.position = 0.0
    bot.position_side = "FLAT"
    bot.entry_price = 0.0
    bot.entry_fee_usdt = 0.0
    bot.balance_usdt = 5000.0
    bot.active_stop_loss = 0.0
    bot.active_take_profit = 0.0
    bot.partial_tp_taken = False
    bot.pyramided = False
    bot.pyramid_managed_stop = False
    bot._bars_held = 0
    bot._entry_bar_ts = None
    bot._last_bar_ts = "2026-12-18T20:00:00+00:00"
    bot._peak_favorable_px = 0.0
    bot.pending_limit_order = None
    bot.max_stop_loss_pct = 0.015
    bot.maker_fee_pct = 0.0002
    bot.taker_fee_pct = 0.0005
    bot.strategy = types.SimpleNamespace(max_stop_loss_pct=0.015)
    bot.order_manager = _DummyOrderManager()
    bot.sync = _DummySync()
    bot.logs = []
    bot.log = lambda msg: bot.logs.append(str(msg))
    return bot


def test_maker_limit_short_entry_fill_initializes_sl_floor() -> None:
    bot = _make_minimal_bot("APT/USDT")
    pend = {
        "side": "SELL",
        "amount": 2000.0,
        "limit_price": 0.35,
        "reduce_only": False,
        "reason": "Fib 0.382 limit short",
    }
    remote = {"status": "closed", "average": 0.35, "filled": 2000.0, "side": "sell", "id": "ord-1"}
    handled, skip_bar = bot._apply_remote_pending_order_status(pend, remote, cid="cid-1", ex_oid="ord-1")
    assert handled is True
    assert skip_bar is False
    assert bot.position_side == "SHORT"
    assert bot.entry_price == 0.35
    assert bot.active_stop_loss > 0.35
    assert bot.active_stop_loss <= round(0.35 * 1.015, 8) + 1e-8


def test_maker_limit_long_entry_fill_initializes_sl_floor() -> None:
    bot = _make_minimal_bot("LINK/USDT")
    pend = {
        "side": "BUY",
        "amount": 100.0,
        "limit_price": 7.50,
        "reduce_only": False,
        "reason": "CondProbRL limit long",
    }
    remote = {"status": "filled", "average": 7.50, "filled": 100.0, "side": "buy", "id": "ord-2"}
    handled, skip_bar = bot._apply_remote_pending_order_status(pend, remote, cid="cid-2", ex_oid="ord-2")
    assert handled is True
    assert skip_bar is False
    assert bot.position_side == "LONG"
    assert bot.entry_price == 7.50
    assert bot.active_stop_loss > 0.0
    assert bot.active_stop_loss < 7.50
    assert bot.active_stop_loss >= round(7.50 * 0.985, 8) - 1e-8


def test_maker_limit_reduce_only_exit_does_not_leave_stale_sl() -> None:
    bot = _make_minimal_bot("XRP/USDT")
    bot.position = 1000.0
    bot.position_side = "SHORT"
    bot.entry_price = 0.76
    bot.active_stop_loss = 0.7714
    bot._cooldown_bars_for_timeframe = lambda: 0
    pend = {
        "side": "BUY",
        "amount": 1000.0,
        "limit_price": 0.75,
        "reduce_only": True,
        "reason": "Maker TP Exit",
    }
    remote = {"status": "closed", "average": 0.75, "filled": 1000.0, "side": "buy", "id": "ord-3"}
    handled, skip_bar = bot._apply_remote_pending_order_status(pend, remote, cid="cid-3", ex_oid="ord-3")
    assert handled is True
    assert skip_bar is False
    assert bot.position_side == "FLAT"
    assert bot.active_stop_loss == 0.0
