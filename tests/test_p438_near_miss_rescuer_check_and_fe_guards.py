"""Real-object unit tests for P438 Near-Miss Rescuer check and FE18/FE20 guards."""

from __future__ import annotations

import unittest

from worldquant_brain.fastexpr_linter import has_nested_turnover_wrapper
from worldquant_brain.near_miss_rescuer import _safe_float, build_near_miss_rescue_mutations


class TestP438NearMissRescuerGuards(unittest.TestCase):
    def test_safe_float_rejects_booleans(self) -> None:
        self.assertEqual(_safe_float(True, 0.25), 0.25)
        self.assertEqual(_safe_float(False, 0.25), 0.25)
        self.assertEqual(_safe_float("1.75", 0.0), 1.75)

    def test_low_2y_sharpe_and_robust_universe_trigger_check_mutations(self) -> None:
        m_2y = build_near_miss_rescue_mutations(
            "rank(close)",
            sharpe=1.45,
            fitness=0.95,
            turnover=0.18,
            fail_reason="LOW_2Y_SHARPE",
            region="USA",
        )
        strats_2y = {m["strategy"] for m in m_2y}
        self.assertIn("check_ladder_decay8", strats_2y)
        self.assertIn("check_subuniv_gauss", strats_2y)

        m_rob = build_near_miss_rescue_mutations(
            "vector_neut(rank(close), rank(adv20))",
            sharpe=1.50,
            fitness=1.05,
            turnover=0.18,
            fail_reason="LOW_ROBUST_UNIVERSE_SHARPE",
            region="USA",
        )
        rob_entries = [m for m in m_rob if m["strategy"] == "check_robust_winsor_rank"]
        self.assertEqual(len(rob_entries), 1)
        self.assertNotIn("rank((vector_neut(", rob_entries[0]["expression"])

    def test_high_turnover_existing_hump_never_emits_nested_turnover_wrapper(self) -> None:
        expr = "hump(rank(ts_delta(close, 3)), hump=0.01)"
        muts = build_near_miss_rescue_mutations(
            expr,
            sharpe=1.65,
            fitness=0.90,
            turnover=0.92,
            fail_reason="HIGH_TURNOVER",
            region="USA",
        )
        for m in muts:
            self.assertFalse(has_nested_turnover_wrapper(m["expression"]), msg=m["expression"])


if __name__ == "__main__":
    unittest.main()
