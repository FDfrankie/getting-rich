"""P143 tests: headless_crypto_bot BINANCE_TESTNET / BITUNIX_LIVE adapter & reconciliation wiring."""
from __future__ import annotations

import logging
from types import SimpleNamespace

from crypto_trading.multi_symbol_runner import MultiSymbolBotManager
from crypto_trading.settings import Settings, TradingMode
from scripts.headless_crypto_bot import _build_headless_exchange_context, _sync_headless_reconciliation


def test_local_paper_returns_no_exchange_adapter() -> None:
    s = Settings({"TRADING_MODE": "LOCAL_PAPER"})
    adapter, recon = _build_headless_exchange_context(s, logging.getLogger("test_p143"))
    assert adapter is None
    assert recon is None


def test_binance_testnet_builds_adapter_and_reconciles_remote_state() -> None:
    s = Settings(
        {
            "TRADING_MODE": "BINANCE_TESTNET",
            "BINANCE_TESTNET_API_KEY": "test_key_123",
            "BINANCE_TESTNET_API_SECRET": "test_sec_456",
        }
    )
    adapter, recon = _build_headless_exchange_context(s, logging.getLogger("test_p143"))
    assert adapter is not None
    assert recon is not None
    assert recon.is_ready_for_trading() is False

    mgr = MultiSymbolBotManager(
        symbols=["ETH/USDT", "BTC/USDT"],
        exchange_adapter=adapter,
        reconciliation_service=recon,
        exec_timeframe="4h",
    )

    # Stub live network methods for deterministic unit test
    adapter.is_connected = True
    adapter.mock_mode = False
    adapter.fetch_balance = lambda: {"mode": "OFFICIAL_BINANCE_TESTNET", "total_equity": 15432.5}
    adapter.fetch_positions = lambda: [
        {"symbol": "ETHUSDT", "side": "LONG", "contracts": 0.25, "entry_price": 2450.0}
    ]
    adapter.fetch_open_orders = lambda sym: []

    ok = _sync_headless_reconciliation(mgr, adapter, recon, str(TradingMode.BINANCE_TESTNET), logging.getLogger("test_p143"))
    assert ok is True
    assert recon.is_ready_for_trading() is True
    assert mgr.bots["ETH/USDT"].balance_usdt == 15432.5
    assert mgr.bots["ETH/USDT"].position_side == "LONG"
    assert mgr.bots["ETH/USDT"].position == 0.25
    assert mgr.bots["ETH/USDT"].entry_price == 2450.0
    assert mgr.bots["BTC/USDT"].position_side == "FLAT"


def test_binance_testnet_without_keys_fails_closed() -> None:
    s = Settings({"TRADING_MODE": "BINANCE_TESTNET"})
    adapter, recon = _build_headless_exchange_context(s, logging.getLogger("test_p143"))
    assert adapter is not None
    assert recon is not None
    mgr = MultiSymbolBotManager(symbols=["ETH/USDT"], exchange_adapter=adapter, reconciliation_service=recon)
    ok = _sync_headless_reconciliation(mgr, adapter, recon, str(TradingMode.BINANCE_TESTNET), logging.getLogger("test_p143"))
    assert ok is False
    assert recon.is_ready_for_trading() is False


def test_secondary_cta_uses_calibrated_p142_defaults() -> None:
    mgr = MultiSymbolBotManager(
        symbols=["ETH/USDT"],
        secondary_profiles=[{"symbol": "ETH/USDT", "timeframe": "4h", "strategy": "cta_trend_4h"}],
    )
    sec_bot = mgr.bots["ETH/USDT@4h:cta_trend_4h"]
    assert sec_bot.strategy.max_leverage_scale == 0.82
    assert sec_bot.strategy.target_ann_vol == 0.17
    assert sec_bot.strategy.enable_pyramiding is False


def test_per_symbol_optimal_profile_routing_mounts_mixed_families(monkeypatch) -> None:
    monkeypatch.setenv(
        "CRYPTO_SYMBOL_PROFILES",
        "ETH/USDT:cta_trend_4h:4h,XRP/USDT:condprob_3m:3m,DOGE/USDT:condprob_1m:1m",
    )
    monkeypatch.setenv(
        "CRYPTO_SYMBOL_TIMEFRAMES",
        "ETH/USDT:4h,XRP/USDT:3m,DOGE/USDT:1m",
    )
    from scripts.headless_crypto_bot import resolve_default_interval_sec

    mgr = MultiSymbolBotManager(symbols=["ETH/USDT", "XRP/USDT", "DOGE/USDT"])
    assert type(mgr.bots["ETH/USDT"].strategy).__name__ == "DonchianTrend4hStrategy"
    assert mgr.bots["ETH/USDT"].exec_timeframe == "4h"
    assert type(mgr.bots["XRP/USDT"].strategy).__name__ == "ConditionalProbRLStrategy"
    assert mgr.bots["XRP/USDT"].exec_timeframe == "3m"
    assert type(mgr.bots["DOGE/USDT"].strategy).__name__ == "ConditionalProbRLStrategy"
    assert mgr.bots["DOGE/USDT"].exec_timeframe == "1m"
    assert resolve_default_interval_sec("cta_trend_4h") == 15.0
