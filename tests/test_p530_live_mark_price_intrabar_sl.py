from types import SimpleNamespace

from crypto_trading.bot_runner import CryptoTradingBot
from crypto_trading.settings import TradingMode


class _FakeAdapter:
    def __init__(self, ticker):
        self._ticker = ticker

    def fetch_ticker(self, symbol: str):
        if isinstance(self._ticker, Exception):
            raise self._ticker
        return self._ticker


def _make_stub_bot(mode: TradingMode, adapter) -> CryptoTradingBot:
    bot = CryptoTradingBot.__new__(CryptoTradingBot)
    bot.symbol = "ETH/USDT"
    bot.trading_mode = mode
    bot.exchange_adapter = adapter
    return bot


def test_p530_fetch_live_mark_price_updates_in_testnet_and_skips_in_paper():
    paper_bot = _make_stub_bot(TradingMode.LOCAL_PAPER, _FakeAdapter({"last": 1520.0}))
    assert paper_bot._fetch_live_mark_price(1540.74) == 1540.74

    live_bot = _make_stub_bot(TradingMode.BINANCE_TESTNET, _FakeAdapter({"last": 1520.0}))
    assert live_bot._fetch_live_mark_price(1540.74) == 1520.0

    mid_bot = _make_stub_bot(TradingMode.BINANCE_TESTNET, _FakeAdapter({"bid": 1519.0, "ask": 1521.0}))
    assert mid_bot._fetch_live_mark_price(1540.74) == 1520.0

    err_bot = _make_stub_bot(TradingMode.BINANCE_TESTNET, _FakeAdapter(RuntimeError("network")))
    assert err_bot._fetch_live_mark_price(1540.74) == 1540.74

    outlier_bot = _make_stub_bot(TradingMode.BINANCE_TESTNET, _FakeAdapter({"last": 99999.0}))
    assert outlier_bot._fetch_live_mark_price(1540.74) == 1540.74


def test_p530_step_wires_live_mark_price_after_closed_bar_signals():
    from pathlib import Path

    src = Path("crypto_trading/bot_runner.py").read_text(encoding="utf-8")
    assert "_closed_bar_px = float(_live_bar_raw[\"Close\"])" in src
    assert "current_price = self._fetch_live_mark_price(_closed_bar_px)" in src
    assert "bar_high = max(float(_live_bar_raw.get(\"High\", _closed_bar_px)), current_price)" in src
    assert "bar_low = min(float(_live_bar_raw.get(\"Low\", _closed_bar_px)), current_price)" in src
