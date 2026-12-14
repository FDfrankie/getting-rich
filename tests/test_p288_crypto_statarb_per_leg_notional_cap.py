from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_trading.strategies.cross_sectional_crypto_alpha import CrossSectionalStatArbRunner


class _DummyAdapter:
    mock_mode = False
    is_connected = True

    def __init__(self, positions, tickers):
        self._positions = positions
        self._tickers = tickers
        self.orders = []

    def fetch_positions(self):
        return list(self._positions)

    def fetch_ticker(self, sym):
        return dict(self._tickers.get(sym, {}))

    def place_order(self, **kwargs):
        self.orders.append(dict(kwargs))
        return {"id": "ord_1", "status": "closed", "filled": kwargs.get("amount"), "average": self._tickers.get(kwargs["symbol"], {}).get("markPrice", 1.0)}


def test_p288_oversized_xrp_leg_auto_trims(tmp_path) -> None:
    runner = CrossSectionalStatArbRunner(
        universe=("XRP/USDT", "ADA/USDT", "ARB/USDT"),
        state_path=tmp_path / "sa_state.json",
    )
    adapter = _DummyAdapter(
        positions=[
            {
                "symbol": "XRP/USDT:USDT",
                "side": "SHORT",
                "contracts": 5629.2,
                "entryPrice": 0.7758,
                "markPrice": 0.7667,
            },
            {
                "symbol": "ADA/USDT:USDT",
                "side": "SHORT",
                "contracts": 2472.0,
                "entryPrice": 0.1232,
                "markPrice": 0.1206,
            },
        ],
        tickers={
            "XRP/USDT": {"markPrice": 0.7667},
            "ADA/USDT": {"markPrice": 0.1206},
        },
    )
    cuts = runner.check_and_cut_losers(
        adapter=adapter,
        account_equity=4931.65,
        mode_str="BINANCE_TESTNET",
    )
    assert len(cuts) == 1
    assert cuts[0]["symbol"] == "XRP/USDT"
    assert cuts[0]["trigger"] == "oversized_trim"
    assert cuts[0]["side"] == "BUY"
    assert len(adapter.orders) == 1
    assert adapter.orders[0]["reduce_only"] is True
    remaining_notional = (5629.2 - float(adapter.orders[0]["amount"])) * 0.7667
    assert remaining_notional <= 4931.65 * runner.max_leg_notional_pct * 1.05


def test_p288_rebalance_prefers_live_ticker_and_caps_per_leg(tmp_path) -> None:
    runner = CrossSectionalStatArbRunner(
        universe=("XRP/USDT", "ADA/USDT", "ARB/USDT"),
        gross_sleeve_pct=0.60,
        state_path=tmp_path / "sa_state2.json",
    )
    idx = pd.date_range("2026-11-01", periods=140, freq="4h")
    panel = {}
    for sym, base in (("XRP/USDT", 2.40), ("ADA/USDT", 0.50), ("ARB/USDT", 0.30)):
        close = np.linspace(base * 0.9, base, 140)
        panel[sym] = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": np.full(140, 1000.0)}, index=idx)

    runner.engine.compute_target_weights = lambda p: {"XRP/USDT": -0.90, "ADA/USDT": 0.05, "ARB/USDT": 0.05}
    adapter = _DummyAdapter(
        positions=[],
        tickers={
            "XRP/USDT": {"markPrice": 0.7667, "bid": 0.7666, "ask": 0.7668},
            "ADA/USDT": {"markPrice": 0.1206, "bid": 0.1205, "ask": 0.1207},
            "ARB/USDT": {"markPrice": 0.1008, "bid": 0.1007, "ask": 0.1009},
        },
    )
    runner.maybe_rebalance(
        adapter=adapter,
        account_equity=5000.0,
        mode_str="BINANCE_TESTNET",
        ohlcv_map=panel,
    )
    xrp_orders = [o for o in adapter.orders if o["symbol"] == "XRP/USDT"]
    assert len(xrp_orders) == 1
    placed_notional = float(xrp_orders[0]["amount"]) * 0.7667
    assert placed_notional <= 5000.0 * runner.max_leg_notional_pct * 1.05
