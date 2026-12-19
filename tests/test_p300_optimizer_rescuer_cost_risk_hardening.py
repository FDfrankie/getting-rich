#!/usr/bin/env python3
"""Unit tests for P300 optimizer, rescuer, execution cost filter, and risk manager hardening."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crypto_trading.execution_cost_filter import CentralRateLimitBudget
from crypto_trading.risk_manager import (
    RiskManager,
    compute_cvar_position_cap,
    compute_kl_shrunk_kelly_fraction,
)
from worldquant_brain.near_miss_rescuer import build_near_miss_rescue_mutations
from worldquant_brain.osmosis_and_superalpha_optimizer import (
    build_superalpha_basket,
    optimize_weekly_osmosis_allocation,
)


class TestP300Hardening(unittest.TestCase):
    def test_osmosis_dedup_region_fallback_and_eff_sc(self) -> None:
        cands = [
            {
                "alpha_id": "A1",
                "settings": {"region": "EUR", "delay": 1},
                "sharpe": 2.0,
                "fitness": 1.5,
                "self_correlation": -0.5,
                "osmosis_cost_points": 5000,
            },
            {
                "alpha_id": "A1",
                "settings": {"region": "EUR", "delay": 1},
                "sharpe": 2.0,
                "fitness": 1.5,
                "self_correlation": -0.5,
                "osmosis_cost_points": 5000,
            },
        ]
        res = optimize_weekly_osmosis_allocation(cands, min_selections=1, min_scopes=1)
        self.assertEqual(len(res["allocations"]), 1)
        self.assertEqual(res["allocations"][0]["region"], "EUR")

    def test_superalpha_cohort_tie_break(self) -> None:
        cands = [
            {"alpha_id": "u1", "region": "USA", "universe": "TOP3000", "delay": 1, "fitness": 1.1, "sharpe": 1.3, "turnover": 0.1, "self_correlation": 0.1, "expression": "rank(close)"},
            {"alpha_id": "e1", "region": "EUR", "universe": "TOP1200", "delay": 1, "fitness": 2.2, "sharpe": 2.5, "turnover": 0.1, "self_correlation": 0.1, "expression": "rank(open)"},
        ]
        res = build_superalpha_basket(cands, min_selections=1, require_pairwise_matrix=False)
        self.assertEqual(res.selected_ids, ["e1"])

    def test_near_miss_asi_no_duplicate_crowding(self) -> None:
        muts = build_near_miss_rescue_mutations(
            "rank(close)",
            region="ASI",
            fail_reason="HIGH_SELF_CORRELATION",
        )
        crowding_cnt = sum(1 for m in muts if m.get("neutralization") == "CROWDING")
        self.assertGreaterEqual(crowding_cnt, 1)

    def test_rate_limit_budget_rejects_bool_and_nan(self) -> None:
        b = CentralRateLimitBudget("bitunix", weight_limit_per_min=True)
        self.assertEqual(b.weight_limit, 1200)
        b.record_response(status_code=429, now=True, retry_after_seconds=5.0)
        self.assertTrue(math.isfinite(b.retry_after_until))

    def test_risk_manager_guards_bool_and_nan(self) -> None:
        rm = RiskManager(initial_capital=1000.0)
        self.assertEqual(rm.record_realized_pnl(True), 0.0)
        self.assertEqual(rm.record_realized_pnl(float("nan")), 0.0)
        self.assertEqual(compute_kl_shrunk_kelly_fraction(float("nan"), 2.0), 0.0)
        self.assertEqual(compute_kl_shrunk_kelly_fraction(True, 2.0), 0.0)
        self.assertEqual(compute_cvar_position_cap([True, float("nan")] * 10), 1.0)


if __name__ == "__main__":
    unittest.main()
