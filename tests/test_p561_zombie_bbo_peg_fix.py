from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from crypto_trading.bot_runner import CryptoTradingBot


def _make_bot(symbol: str, bid: float, ask: float, bid_sz: float = 10.0, ask_sz: float = 10.0) -> CryptoTradingBot:
    bot = CryptoTradingBot.__new__(CryptoTradingBot)
    bot.symbol = symbol
    adapter = MagicMock()
    adapter.fetch_ticker.return_value = {
        "bid": bid,
        "ask": ask,
        "bidVolume": bid_sz,
        "askVolume": ask_sz,
    }
    bot.exchange_adapter = adapter
    return bot


def test_passive_bbo_sell_does_not_anchor_to_stale_high_prev_close(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CRYPTO_DPEG_PASSIVE_REPRICE_ENABLED", "true")
    monkeypatch.setenv("CRYPTO_DPEG_IMBALANCE_THRESHOLD", "0.25")
    bot = _make_bot("LINK/USDT", bid=7.716, ask=7.717, bid_sz=50.0, ask_sz=50.0)
    px = bot._compute_passive_bbo_price(order_side="SELL", fallback_price=7.874, tick_size=0.001)
    assert px == pytest.approx(7.717)
    assert px < 7.75


def test_passive_bbo_sell_dpeg_steps_one_tick_from_live_ask_not_stale_close(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CRYPTO_DPEG_PASSIVE_REPRICE_ENABLED", "true")
    monkeypatch.setenv("CRYPTO_DPEG_IMBALANCE_THRESHOLD", "0.25")
    bot = _make_bot("SUI/USDT", bid=0.5643, ask=0.5644, bid_sz=100.0, ask_sz=20.0)
    px = bot._compute_passive_bbo_price(order_side="SELL", fallback_price=0.5776, tick_size=0.0001)
    assert px == pytest.approx(0.5645)
    assert px > 0.5643
    assert px < 0.57


def test_passive_bbo_buy_does_not_anchor_to_stale_low_prev_close(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CRYPTO_DPEG_PASSIVE_REPRICE_ENABLED", "false")
    bot = _make_bot("ETH/USDT", bid=1600.0, ask=1600.5, bid_sz=10.0, ask_sz=10.0)
    px = bot._compute_passive_bbo_price(order_side="BUY", fallback_price=1550.0, tick_size=0.1)
    assert px == pytest.approx(1600.0)

