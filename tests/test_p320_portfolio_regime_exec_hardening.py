from __future__ import annotations

from pathlib import Path
import sys
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from portfolio.risk_allocator import (
    PortfolioRiskAllocator,
    compute_conformal_var_leverage_cap,
    compute_hrp_herc_weights,
)
from quant_core.regime_overlay import causal_mtf_align
from crypto_trading.execution_cost_filter import (
    CentralRateLimitBudget,
    OrderRecord,
    OrderState,
)


class TestP320PortfolioRegimeExecHardening(unittest.TestCase):
    def test_risk_allocator_slot_exempt_str_and_var_cap_and_non_positive(self) -> None:
        alloc = PortfolioRiskAllocator(
            total_equity_usdt=1000.0,
            max_open_positions=1,
            max_total_exposure_pct=5.0,
            max_single_symbol_pct=5.0,
        )
        dec_zero = alloc.evaluate_allocation("ETH/USDT", 0.0, {})
        self.assertFalse(dec_zero.allowed)
        self.assertEqual(dec_zero.reason, "NON_POSITIVE_REQUEST")

        dec_exempt = alloc.evaluate_allocation(
            "ETH/USDT",
            200.0,
            {"BTC/USDT": 500.0},
            slot_exempt_symbols="ETH/USDT",
        )
        self.assertTrue(dec_exempt.allowed)
        self.assertEqual(dec_exempt.approved_notional_usdt, 200.0)

        returns = [-0.04] * 10
        cvar_info = compute_conformal_var_leverage_cap(returns, max_leverage=3.0)
        cap_total = 1000.0 * float(cvar_info["leverage_cap"])
        dec_var = alloc.evaluate_allocation(
            "BTC/USDT",
            cap_total,
            {"BTC/USDT": cap_total * 0.75},
            returns_series=returns,
        )
        self.assertTrue(dec_var.allowed)
        self.assertLessEqual(dec_var.approved_notional_usdt, round(cap_total * 0.25, 2) + 0.01)

        w = compute_hrp_herc_weights(
            {"A": [0.01, -0.02, 0.01, 0.02, -0.01], "B": [0.02, -0.01, 0.01, -0.02, 0.01]},
            shrinkage=float("nan"),
            min_weight=float("nan"),
            max_weight=float("nan"),
        )
        self.assertAlmostEqual(sum(w.values()), 1.0, places=5)

    def test_causal_mtf_align_handles_mixed_timezones_and_empty_ltf(self) -> None:
        htf_idx = pd.date_range("2026-01-01", periods=4, freq="4h")
        htf = pd.DataFrame({"trend": [1.0, 2.0, 3.0, 4.0]}, index=htf_idx)
        ltf_idx = pd.date_range("2026-01-01 00:00", periods=6, freq="1h", tz="UTC")
        aligned = causal_mtf_align(ltf_idx, htf, shift_bars=1)
        self.assertEqual(len(aligned), 6)
        self.assertTrue(pd.isna(aligned.iloc[0]["trend"]))
        self.assertEqual(float(aligned.iloc[4]["trend"]), 1.0)

        empty_ltf = pd.DatetimeIndex([], tz="UTC")
        aligned_empty = causal_mtf_align(empty_ltf, htf, shift_bars=1)
        self.assertEqual(len(aligned_empty), 0)

    def test_execution_cost_filter_fsm_timeout_and_budget_status_coercion(self) -> None:
        rec = OrderRecord(client_order_id="cid-1", symbol="BTC/USDT", side="BUY", qty=0.01)
        rec.on_timeout("-1007")
        self.assertEqual(rec.state, OrderState.UNKNOWN)
        rec.on_timeout("-1007")
        self.assertEqual(rec.state, OrderState.UNKNOWN)
        rec.begin_reconciliation()
        self.assertEqual(rec.state, OrderState.RECONCILING)
        rec.begin_reconciliation()
        self.assertEqual(rec.state, OrderState.RECONCILING)

        budget = CentralRateLimitBudget(None)
        self.assertEqual(budget.exchange, "UNKNOWN")
        budget.record_response(status_code="429", retry_after_seconds=5.0, now=100.0)
        ok, wait_s = budget.can_spend(1, now=101.0)
        self.assertFalse(ok)
        self.assertGreater(wait_s, 3.0)


if __name__ == "__main__":
    unittest.main()
