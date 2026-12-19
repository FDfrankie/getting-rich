from __future__ import annotations

from pathlib import Path
from typing import Any

from crypto_trading.multi_symbol_runner import MultiSymbolBotManager
from web_ui.telemetry_reader import TelemetryReader


class _StubBot:
    def __init__(self, symbol: str, balance_usdt: float, unrealized_pnl: float = 0.0) -> None:
        self.symbol = symbol
        self.balance_usdt = balance_usdt
        self.last_price = 10.0
        self.entry_price = 10.0
        self.position = 1.0 if unrealized_pnl != 0.0 else 0.0
        self.position_side = "LONG" if unrealized_pnl != 0.0 else "FLAT"
        self._unrl = unrealized_pnl

    def get_equity(self, price: float) -> float:
        return self.balance_usdt + self._unrl


class _StubAllocator:
    def __init__(self) -> None:
        self.last_equity: float | None = None

    def update_equity(self, eq: float) -> None:
        self.last_equity = eq

    def evaluate_allocation(self, **kwargs: Any) -> dict[str, Any]:
        return {"approved": True, "kwargs": kwargs}


def test_evaluate_portfolio_gate_preserves_full_unrealized_pnl_with_exchange_adapter() -> None:
    mgr = object.__new__(MultiSymbolBotManager)
    mgr.exchange_adapter = object()
    mgr.bots = {
        "ETH/USDT": _StubBot("ETH/USDT", 5000.0, 0.0),
        "SOL/USDT": _StubBot("SOL/USDT", 5000.0, 0.0),
        "BTC/USDT": _StubBot("BTC/USDT", 5000.0, 0.0),
        "LINK/USDT": _StubBot("LINK/USDT", 5000.0, -350.0),
    }
    mgr.external_positions_notional = {}
    mgr.statarb_symbols = set()
    alloc = _StubAllocator()
    mgr.portfolio_allocator = alloc

    mgr.evaluate_portfolio_gate("ETH/USDT", 500.0)
    assert alloc.last_equity == 4650.0


def test_crypto_guardrails_derives_live_leverage_and_funding_from_open_positions() -> None:
    reader = object.__new__(TelemetryReader)

    def _fake_read(path: Path) -> dict[str, Any]:
        if path.name == "crypto_bot_heartbeat.json":
            return {
                "total_equity_usdt": 4948.68,
                "symbols": [
                    {"symbol": "ETH/USDT", "position_side": "FLAT", "position": 0.0, "entry_price": 0.0},
                    {"symbol": "LINK/USDT", "position_side": "LONG", "position": 260.51, "entry_price": 7.979},
                ],
            }
        return {
            "active_strategies": [
                "ConditionalProbRLStrategy",
                "CrossSectionalStatArbRunner",
                "DonchianTrend4hStrategy",
                "FibCondProbKLineStrategy",
            ],
            "sqlite": {"total_fees_usdt": 17.1306},
            "exchange": {
                "connected": True,
                "total_equity_usdt": 4948.6774,
                "open_positions": [
                    {
                        "symbol": "LINK/USDT:USDT",
                        "side": "LONG",
                        "size": 260.51,
                        "entry_price": 7.979,
                        "mark_price": 7.974,
                    }
                ],
                "exchange_income": {"funding_fee_usdt": 1.25},
            },
        }

    reader._read_json_file_safe = _fake_read
    gr = reader.get_crypto_guardrails_telemetry()
    assert gr["current_leverage"] == 0.42
    assert gr["funding_pnl_usdt"] == 1.25
    assert gr["fees_usdt"] == 17.1306
    assert gr["net_carry_usdt"] == -15.8806
