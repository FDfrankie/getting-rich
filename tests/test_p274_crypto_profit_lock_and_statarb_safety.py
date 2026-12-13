"""P274 tests: StatArb per-leg take-profit lock, tightened 5% SL, NaN guard, and positionAmt fallback."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from crypto_trading.strategies.cross_sectional_crypto_alpha import CrossSectionalStatArbRunner


class _StubAdapter:
    mock_mode = False
    is_connected = True

    def __init__(self, positions: list[dict[str, Any]]) -> None:
        self._positions = positions
        self.orders: list[dict[str, Any]] = []

    def fetch_positions(self) -> list[dict[str, Any]]:
        return list(self._positions)

    def place_order(self, **kwargs: Any) -> dict[str, Any]:
        self.orders.append(dict(kwargs))
        return {
            "success": True,
            "order_id": f"ORD_{len(self.orders)}",
            "average": kwargs.get("price") or 100.0,
            "fee": {"cost": 0.1},
        }


def test_take_profit_and_stop_loss_and_nan_guard(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(tmp_path))
    runner = CrossSectionalStatArbRunner(
        state_path=tmp_path / "statarb_state.json",
        leg_stop_loss_pct=0.05,
        leg_take_profit_pct=0.10,
    )
    adapter = _StubAdapter([
        # Winner +10.7% -> must bank profit (SELL)
        {"symbol": "LTC/USDT:USDT", "side": "LONG", "contracts": 6.0, "entryPrice": 35.74, "markPrice": 39.57},
        # Loser -5.6% -> must cut loss (SELL)
        {"symbol": "ADA/USDT:USDT", "side": "LONG", "contracts": 1675.0, "entryPrice": 0.1283, "markPrice": 0.1211},
        # NaN markPrice -> must NOT trigger false stop-loss or take-profit
        {"symbol": "SUI/USDT:USDT", "side": "LONG", "contracts": 337.0, "entryPrice": 0.5919, "markPrice": float("nan")},
        # Short loser via Binance native positionAmt < 0 (-6.0%) -> must cut loss (BUY)
        {"symbol": "UNI/USDT:USDT", "positionAmt": -55.0, "entryPrice": 3.85, "markPrice": 4.081},
        # Normal open position (+2%) -> untouched
        {"symbol": "NEAR/USDT:USDT", "side": "SHORT", "contracts": 61.0, "entryPrice": 2.69, "markPrice": 2.636},
    ])

    actions = runner.check_and_cut_losers(adapter=adapter, mode_str="BINANCE_TESTNET")
    by_sym = {a["symbol"]: a for a in actions}
    assert set(by_sym.keys()) == {"LTC/USDT", "ADA/USDT", "UNI/USDT"}
    assert by_sym["LTC/USDT"]["trigger"] == "take_profit"
    assert by_sym["LTC/USDT"]["side"] == "SELL"
    assert by_sym["ADA/USDT"]["trigger"] == "stop_loss"
    assert by_sym["ADA/USDT"]["side"] == "SELL"
    assert by_sym["UNI/USDT"]["trigger"] == "stop_loss"
    assert by_sym["UNI/USDT"]["side"] == "BUY"
