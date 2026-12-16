from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crypto_trading.order_execution_service import build_binance_futures_order_params
from worldquant_brain.candidate_utility import UtilityResult
from worldquant_brain.daily_candidate_selector import _is_pool_safe_for_reserve, select_daily_candidates


class TestP307SelectorAndOrderParamHardening(unittest.TestCase):
    def test_pool_safe_for_reserve_rejects_nan_and_bool_corr(self) -> None:
        util = SimpleNamespace(submission_utility=1.5)
        self.assertFalse(_is_pool_safe_for_reserve({"self_correlation": float("nan")}, util))
        self.assertFalse(_is_pool_safe_for_reserve({"self_correlation": True}, util))
        self.assertTrue(_is_pool_safe_for_reserve({"self_correlation": 0.35}, util))

    def test_exploit_fallback_respects_similarity_guard(self) -> None:
        cands = [
            {
                "alpha_id": "A1",
                "sharpe": 2.1,
                "fitness": 1.4,
                "turnover": 0.15,
                "self_correlation": 0.20,
                "dataset_id": "ds1",
                "expression": "rank(ts_mean(close, 10) - close)",
            },
            {
                "alpha_id": "A2_DUP",
                "sharpe": 2.0,
                "fitness": 1.3,
                "turnover": 0.15,
                "self_correlation": 0.22,
                "dataset_id": "ds1",
                "expression": "rank(ts_mean(close, 10) - close)",
            },
            {
                "alpha_id": "A3_DIFF",
                "sharpe": 1.8,
                "fitness": 1.2,
                "turnover": 0.12,
                "self_correlation": 0.18,
                "dataset_id": "ds2",
                "expression": "ts_rank(volume / adv20, 20)",
            },
        ]
        batch = select_daily_candidates(cands, top_k=2, formal_submission_count=3)
        ids = [s.alpha_id for s in batch.selected]
        self.assertEqual(ids, ["A1", "A3_DIFF"])

    def test_build_binance_futures_order_params_rejects_bool_and_bad_price(self) -> None:
        with self.assertRaises(ValueError):
            build_binance_futures_order_params(
                symbol="BTC/USDT",
                side="BUY",
                order_type="MARKET",
                quantity=True,
            )
        with self.assertRaises(ValueError):
            build_binance_futures_order_params(
                symbol="BTC/USDT",
                side="BUY",
                order_type="LIMIT",
                quantity=0.1,
                price=True,
            )
        ep, params = build_binance_futures_order_params(
            symbol="BTC/USDT:USDT",
            side="SELL",
            order_type="LIMIT",
            quantity=0.25,
            price=95000.0,
            reduce_only=True,
            post_only=True,
        )
        self.assertEqual(ep, "/fapi/v1/order")
        self.assertEqual(params["timeInForce"], "GTX")
        self.assertEqual(params["reduceOnly"], "true")


if __name__ == "__main__":
    unittest.main()
