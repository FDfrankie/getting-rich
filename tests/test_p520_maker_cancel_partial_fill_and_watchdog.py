from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from crypto_trading.bot_runner import CryptoTradingBot


class _StubSync:
    def __init__(self) -> None:
        self.orders: list[dict] = []
        self.trade_logs: list[dict] = []
        self.positions: list[dict] = []

    def has_order(self, oid: str) -> bool:
        return False

    def record_order(self, **kwargs) -> None:
        self.orders.append(kwargs)

    def record_trade_log(self, **kwargs) -> None:
        self.trade_logs.append(kwargs)

    def update_position(self, **kwargs) -> None:
        self.positions.append(kwargs)


class _StubOrderMgr:
    def __init__(self) -> None:
        self.updates: list[tuple] = []

    def update_order_state(self, cid: str, state, **kwargs) -> None:
        self.updates.append((cid, state, kwargs))


def test_timeout_cancel_books_partial_fill_and_resets_zero_fill_partial_tp() -> None:
    class _PartialCancelAdapter:
        def fetch_order(self, oid, sym):
            return {"id": oid, "status": "open", "filled": 0.0}

        def cancel_order(self, oid, sym):
            return {"id": oid, "status": "canceled", "filled": 0.25, "average": 1550.0}

    bot = CryptoTradingBot.__new__(CryptoTradingBot)
    bot.symbol = "ETH/USDT"
    bot.strategy = SimpleNamespace(limit_timeout_minutes=1.0, max_stop_loss_pct=0.015)
    bot.strategy_execution_mode = "CONTINUOUS_REBALANCE_MAKER"
    bot.exchange_adapter = _PartialCancelAdapter()
    bot.sync = _StubSync()
    bot.order_manager = _StubOrderMgr()
    bot.balance_usdt = 5000.0
    bot.position = 0.0
    bot.position_side = "FLAT"
    bot.entry_price = 0.0
    bot.entry_fee_usdt = 0.0
    bot.active_stop_loss = 0.0
    bot.partial_tp_taken = False
    bot._last_bar_ts = "2026-12-20T16:00:00+00:00"
    bot.log = lambda msg: None
    bot._compute_order_fee = lambda notional, order_type="limit", post_only=True: notional * 0.0002
    bot.pending_limit_order = {
        "client_order_id": "cid-1",
        "exchange_order_id": "ex-1",
        "side": "SELL",
        "reduce_only": False,
        "limit_price": 1550.0,
        "created_at": "2020-01-01T00:00:00+00:00",
        "reason": "CONTINUOUS_MAKER_REBALANCE",
    }

    skip = bot._reconcile_pending_limit_order()
    assert skip is False
    assert bot.pending_limit_order is None
    assert bot.position_side == "SHORT"
    assert bot.position == 0.25
    assert bot.entry_price == 1550.0
    assert len(bot.sync.orders) == 1
    assert bot.sync.orders[0]["status"] == "PARTIALLY_FILLED"

    class _ZeroCancelAdapter:
        def fetch_order(self, oid, sym):
            return {"id": oid, "status": "open", "filled": 0.0}

        def cancel_order(self, oid, sym):
            return {"id": oid, "status": "canceled", "filled": 0.0}

    bot.exchange_adapter = _ZeroCancelAdapter()
    bot.partial_tp_taken = True
    bot.pending_limit_order = {
        "client_order_id": "cid-2",
        "exchange_order_id": "ex-2",
        "side": "BUY",
        "reduce_only": True,
        "limit_price": 1500.0,
        "created_at": "2020-01-01T00:00:00+00:00",
        "reason": "分批止盈 50%",
    }
    bot._reconcile_pending_limit_order()
    assert bot.pending_limit_order is None
    assert bot.partial_tp_taken is False


def test_watchdog_picks_freshest_brain_status_and_respects_standby() -> None:
    ps1 = (Path(__file__).resolve().parents[1] / "scripts" / "watchdog_check.ps1").read_text(encoding="utf-8")
    assert "$brainStatusCandidates" in ps1
    assert "Sort-Object LastWriteTime -Descending" in ps1
    assert "DAILY_SIM_LIMIT_STANDBY|AUTH_STANDBY_WAITING_RESET" in ps1
