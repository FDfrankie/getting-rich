"""Real-object unit tests for P436 FastExpr linter and GP alpha synthesizer hardening."""

from __future__ import annotations

import random
import sqlite3
import unittest

from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.gp_alpha_synthesizer import (
    _wrap_atom,
    apply_survey_regional_guardrails,
    record_gp_elite,
)


class TestP436FastExprAndGPSynthesizerHardening(unittest.TestCase):
    def test_misordered_parentheses_rejected_by_fe10(self) -> None:
        res = lint_fastexpr(")rank(close)(", {"region": "USA", "delay": 1}, consultant_mode=True)
        self.assertFalse(res["ok"])
        self.assertIn("FE10", res["rules_triggered"])

    def test_invalid_decay_and_delay_rejected_by_fe11(self) -> None:
        res_neg_decay = lint_fastexpr("rank(close)", {"region": "USA", "decay": -3, "delay": 1}, consultant_mode=True)
        self.assertFalse(res_neg_decay["ok"])
        self.assertIn("FE11", res_neg_decay["rules_triggered"])

        res_bad_delay = lint_fastexpr("rank(close)", {"region": "USA", "decay": 4, "delay": 2}, consultant_mode=True)
        self.assertFalse(res_bad_delay["ok"])
        self.assertIn("FE11", res_bad_delay["rules_triggered"])

        res_ok = lint_fastexpr("rank(close)", {"region": "USA", "decay": 4, "delay": 1}, consultant_mode=True)
        self.assertTrue(res_ok["ok"])

    def test_ts_target_tvr_decay_exempt_from_fe12_warning(self) -> None:
        expr = "ts_target_tvr_decay(rank(ts_delta(close, 3)), lambda_min=0, lambda_max=1, target_tvr=0.1)"
        res = lint_fastexpr(expr, {"region": "USA", "decay": 0, "delay": 1}, consultant_mode=True)
        self.assertNotIn("FE12", res["rules_triggered"])

    def test_gp_guardrails_sanitize_nan_truncation_and_negative_decay(self) -> None:
        out = apply_survey_regional_guardrails("USA", {"truncation": float("nan"), "decay": -5})
        self.assertEqual(out["truncation"], 0.05)
        self.assertEqual(out["decay"], 0)

    def test_record_gp_elite_rejects_non_finite_metrics(self) -> None:
        conn = sqlite3.connect(":memory:")
        try:
            self.assertFalse(
                record_gp_elite(
                    conn,
                    region="USA",
                    dataset_id="pv1",
                    expression="rank(close)",
                    sharpe=float("nan"),
                    fitness=1.5,
                    prod_corr=0.2,
                )
            )
            self.assertFalse(
                record_gp_elite(
                    conn,
                    region="USA",
                    dataset_id="pv1",
                    expression="rank(close)",
                    sharpe=2.1,
                    fitness=1.5,
                    prod_corr=float("nan"),
                )
            )
            self.assertTrue(
                record_gp_elite(
                    conn,
                    region="USA",
                    dataset_id="pv1",
                    expression="rank(close)",
                    sharpe=2.1,
                    fitness=1.5,
                    prod_corr=0.35,
                )
            )
        finally:
            conn.close()

    def test_wrap_atom_handles_uppercase_vec_prefix(self) -> None:
        rng = random.Random(42)
        wrapped = _wrap_atom("VEC:anl4_eps", rng)
        self.assertNotIn("VEC:", wrapped)
        self.assertTrue(wrapped.startswith("ts_backfill(vec_"))
        self.assertIn("(anl4_eps)", wrapped)


if __name__ == "__main__":
    unittest.main()
