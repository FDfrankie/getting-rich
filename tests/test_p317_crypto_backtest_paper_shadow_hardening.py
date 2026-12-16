from __future__ import annotations

import gc
import math
import shutil
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from crypto_trading.backtest_engine import BacktestEngine, FeeSchedule
from crypto_trading.paper_broker import PaperBroker
from crypto_trading.shadow_trading import ShadowTradingService


class TestP317CryptoBacktestPaperShadowHardening(unittest.TestCase):
    def test_backtest_enforces_causal_delay_and_positive_capital(self) -> None:
        df = pd.DataFrame(
            {
                "Close": [100.0, 110.0, 121.0, 133.1],
                "signal": [1.0, 1.0, 0.0, 0.0],
            }
        )
        eng = BacktestEngine(initial_capital=0.0, fee_schedule=FeeSchedule(delay_bars=0))
        res = eng.run(df, timeframe="1h")
        self.assertEqual(res["signal_delay"], 1)
        self.assertTrue(math.isfinite(res["net_return_pct"]))

    def test_paper_broker_sanitizes_invalid_mark_price(self) -> None:
        bot = SimpleNamespace(symbol="BTC/USDT", position=0.5, entry_price=40000.0, position_side="LONG")
        broker = PaperBroker(bot)
        snaps_nan = broker.fetch_positions(Decimal("NaN"))
        self.assertEqual(len(snaps_nan), 1)
        self.assertIsNone(snaps_nan[0].mark_price)
        self.assertIsNone(snaps_nan[0].unrealized_pnl)

        snaps_neg = broker.fetch_positions(Decimal("-10"))
        self.assertIsNone(snaps_neg[0].mark_price)

    def test_shadow_trading_blocks_non_finite_input_and_nan_realized_price(self) -> None:
        td = Path(tempfile.mkdtemp(prefix="p317_shadow_"))
        svc = None
        try:
            db_path = td / "shadow.db"
            svc = ShadowTradingService(db_path)
            bad_intent = svc.create_order_intent(
                strategy="StatArb",
                model_version="v1",
                symbol="BTC/USDT",
                features={"z": 1.5},
                signal=float("nan"),
                confidence=0.8,
                target_position=0.5,
                current_price=50000.0,
            )
            self.assertEqual(bad_intent.risk_decision, "BLOCKED_INVALID_INPUT")
            self.assertEqual(bad_intent.signal, 0.0)
            self.assertEqual(bad_intent.target_position, 0.0)

            ok_intent = svc.create_order_intent(
                strategy="StatArb",
                model_version="v1",
                symbol="ETH/USDT",
                features={"z": 2.0},
                signal=1.0,
                confidence=0.9,
                target_position=0.5,
                current_price=3000.0,
                next_realized_price=float("nan"),
            )
            self.assertEqual(ok_intent.risk_decision, "SHADOW_APPROVED")
            self.assertEqual(ok_intent.counterfactual_pnl, 0.0)
        finally:
            if svc is not None:
                del svc
            gc.collect()
            shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
