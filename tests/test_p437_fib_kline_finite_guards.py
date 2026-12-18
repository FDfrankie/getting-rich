"""Real-object unit tests for P437 FibCondProbKLineStrategy non-finite guards."""

from __future__ import annotations

import unittest

import numpy as np

from crypto_trading.strategies.fib_condprob_kline_strategy import (
    FibCondProbKLineStrategy,
    compute_causal_fibonacci_grid,
    detect_kline_patterns,
)


class TestP437FibKlineFiniteGuards(unittest.TestCase):
    def test_fibonacci_grid_handles_nan_and_inf_without_leakage(self) -> None:
        high = np.array([110.0, float("nan"), 120.0, float("inf"), 115.0], dtype=np.float64)
        low = np.array([90.0, 95.0, float("nan"), 92.0, 94.0], dtype=np.float64)
        close = np.array([100.0, float("nan"), 102.0, 98.0, float("-inf")], dtype=np.float64)
        retr, zones, fib618, fib382 = compute_causal_fibonacci_grid(high, low, close, swing_window=0)
        self.assertEqual(len(zones), 5)
        self.assertTrue(np.all(np.isfinite(retr)))
        self.assertTrue(np.all(np.isfinite(fib618)))
        self.assertTrue(np.all(np.isfinite(fib382)))
        self.assertTrue(np.all((retr >= 0.0) & (retr <= 1.0)))

    def test_detect_kline_patterns_survives_nan_atr_and_ohlc(self) -> None:
        open_ = np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64)
        high = np.array([101.0, 101.0, 101.0, float("nan")], dtype=np.float64)
        low = np.array([99.0, 99.0, 94.0, 95.0], dtype=np.float64)
        close = np.array([100.5, 100.2, 100.5, 100.0], dtype=np.float64)
        volume = np.array([10.0, 10.0, float("nan"), 10.0], dtype=np.float64)
        atr = np.array([1.0, 1.0, float("nan"), 1.0], dtype=np.float64)
        patterns, dirs = detect_kline_patterns(open_, high, low, close, volume, atr)
        self.assertEqual(len(patterns), 4)
        self.assertEqual(patterns[2], "BULL_HIKKAKE_SWEEP")
        self.assertEqual(int(dirs[2]), 1)
        self.assertEqual(patterns[3], "NONE")
        self.assertEqual(int(dirs[3]), 0)

    def test_strategy_instance_initializes_with_positive_sl_atr_mult(self) -> None:
        strat = FibCondProbKLineStrategy(timeframe="15m")
        self.assertGreater(strat.sl_atr_mult, 0.0)


if __name__ == "__main__":
    unittest.main()
