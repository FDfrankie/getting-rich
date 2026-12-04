"""Backward-compatibility alias for crypto_trading.instrument_registry."""
from __future__ import annotations

from crypto_trading.instrument_registry import (
    AVAX_USDT_BINANCE_TESTNET,
    BNB_USDT_BINANCE_TESTNET,
    BTC_USDT_BINANCE_TESTNET,
    DOGE_USDT_BINANCE_TESTNET,
    ETH_USDT_BINANCE_TESTNET,
    INSTRUMENT_SPECS,
    LINK_USDT_BINANCE_TESTNET,
    SOL_USDT_BINANCE_TESTNET,
    XRP_USDT_BINANCE_TESTNET,
    InstrumentSpec,
    get_instrument_spec,
)

__all__ = [
    "AVAX_USDT_BINANCE_TESTNET",
    "BNB_USDT_BINANCE_TESTNET",
    "BTC_USDT_BINANCE_TESTNET",
    "DOGE_USDT_BINANCE_TESTNET",
    "ETH_USDT_BINANCE_TESTNET",
    "INSTRUMENT_SPECS",
    "LINK_USDT_BINANCE_TESTNET",
    "SOL_USDT_BINANCE_TESTNET",
    "XRP_USDT_BINANCE_TESTNET",
    "InstrumentSpec",
    "get_instrument_spec",
]
