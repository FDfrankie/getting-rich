from __future__ import annotations

import math
import unittest

import pandas as pd

from portfolio.multi_engine_allocator import (
    compute_inverse_vol_hrp_weights,
    evaluate_idle_margin_funding_carry,
)
from portfolio.risk_allocator import _safe_finite_float, compute_wasserstein_cvar_cap
from quant_core.turnover_control import (
    emit_brain_cusum_trade_when,
    hump_deadband,
    turnover_kink_penalty,
)
from scripts.build_regional_panel_caches import build_region_panel
from scripts.sweep_all_unsubmitted_alphas_v3 import _safe_float as sweep_safe_float


class P284SafetyTests(unittest.TestCase):
    def test_multi_engine_allocator_dirty_df_and_bool_carry(self) -> None:
        df = pd.DataFrame({"a": ["0.01", "bad", "0.02"], "b": [0.01, -0.01, 0.02]})
        w = compute_inverse_vol_hrp_weights(df)
        self.assertAlmostEqual(sum(w.values()), 1.0, places=3)

        carry = evaluate_idle_margin_funding_carry(True)
        self.assertFalse(carry["carry_attractive"])
        self.assertEqual(carry["funding_rate_8h"], 0.0)

    def test_risk_allocator_rejects_bool_in_safe_float_and_wcvar(self) -> None:
        self.assertEqual(_safe_finite_float(True, 0.25), 0.25)
        cap_only_bool = compute_wasserstein_cvar_cap([True] * 20)
        self.assertEqual(cap_only_bool, 1.0)

    def test_turnover_control_guards_bool_and_dirty_series(self) -> None:
        s = pd.Series(["0.10", "bad", "0.20"])
        out = hump_deadband(s, hump=True)
        self.assertEqual(len(out), 3)
        self.assertAlmostEqual(float(out.iloc[0]), 0.10)

        self.assertEqual(turnover_kink_penalty(True), 1.0)
        expr = emit_brain_cusum_trade_when("rank(close)", z_window=float("inf"), z_thresh=True)
        self.assertIn("abs(ts_zscore(returns, 20)) > 2.00", expr)

    def test_build_region_panel_empty_tickers_returns_none(self) -> None:
        self.assertIsNone(build_region_panel("USA", []))

    def test_sweep_safe_float_handles_bool_and_nan(self) -> None:
        self.assertEqual(sweep_safe_float(True, 5.0), 5.0)
        self.assertEqual(sweep_safe_float(float("nan"), 5.0), 5.0)


if __name__ == "__main__":
    unittest.main()
