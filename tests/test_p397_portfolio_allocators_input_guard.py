"""Unit tests for P397 portfolio allocators fail-closed container and input guards."""
from __future__ import annotations

import unittest

import pandas as pd

from portfolio.multi_engine_allocator import (
    compute_inverse_vol_hrp_weights,
    optimize_multi_engine_portfolio,
)
from portfolio.risk_allocator import (
    PortfolioRiskAllocator,
    apply_correlation_discount,
)


class TestP397PortfolioAllocatorsInputGuard(unittest.TestCase):
    def test_apply_correlation_discount_guards_non_mapping_inputs(self) -> None:
        res_corr = apply_correlation_discount("BTC/USDT", 1000.0, {"ETH/USDT": 500.0}, ["invalid"])
        self.assertEqual(res_corr.get("error"), "INVALID_CORR_MATRIX")
        self.assertEqual(res_corr["adjusted_notional"], 0.0)

        res_pos = apply_correlation_discount("BTC/USDT", 1000.0, ["invalid"], {"BTC/USDT": {"ETH/USDT": 0.9}})
        self.assertEqual(res_pos.get("error"), "INVALID_ACTIVE_POSITIONS")
        self.assertEqual(res_pos["adjusted_notional"], 0.0)

    def test_evaluate_allocation_guards_non_mapping_positions_and_corr(self) -> None:
        alloc = PortfolioRiskAllocator(total_equity_usdt=10000.0)
        d_pos = alloc.evaluate_allocation("BTC/USDT", 500.0, ["not-a-mapping"])
        self.assertFalse(d_pos.allowed)
        self.assertEqual(d_pos.reason, "INVALID_ACTIVE_POSITIONS")

        d_corr = alloc.evaluate_allocation("BTC/USDT", 500.0, {}, corr_matrix=["not-a-mapping"])
        self.assertFalse(d_corr.allowed)
        self.assertEqual(d_corr.reason, "INVALID_CORR_MATRIX")

    def test_multi_engine_allocator_guards_non_df_and_scalar_series(self) -> None:
        self.assertEqual(compute_inverse_vol_hrp_weights(None), {})
        self.assertEqual(compute_inverse_vol_hrp_weights(["not-a-df"]), {})

        empty_stats = optimize_multi_engine_portfolio({"a": 0.01, "b": None, "c": "bad"})
        self.assertEqual(empty_stats.weights, {})
        self.assertEqual(empty_stats.gross_leverage, 0.0)

        valid_s = pd.Series([0.002, -0.001, 0.003, 0.001, -0.0005] * 6)
        mixed_stats = optimize_multi_engine_portfolio({"trend": valid_s, "bad_scalar": 1.23, "bad_df": pd.DataFrame({"x": [1, 2]})})
        self.assertEqual(mixed_stats.weights, {"trend": 1.0})
        self.assertGreater(mixed_stats.gross_leverage, 0.0)


if __name__ == "__main__":
    unittest.main()
