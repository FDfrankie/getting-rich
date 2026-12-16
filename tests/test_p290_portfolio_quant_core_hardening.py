"""Unit tests for P290 hardening fixes."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class TestP290Hardening(unittest.TestCase):
    def test_multi_engine_constant_and_duplicate_cols(self) -> None:
        from portfolio.multi_engine_allocator import compute_inverse_vol_hrp_weights, optimize_multi_engine_portfolio

        df = pd.DataFrame({
            "a": [0.01, -0.005, 0.012, 0.004] * 6,
            "b": [0.0] * 24,
        })
        w = compute_inverse_vol_hrp_weights(df)
        self.assertAlmostEqual(sum(w.values()), 1.0, places=4)
        self.assertGreater(w["a"], 0.9)

        stats = optimize_multi_engine_portfolio(
            {"a": pd.Series([0.01, 0.02] * 12), "b": df["b"]},
            defensive_dd_trigger_pct=0.0,
        )
        self.assertEqual(stats.defensive_throttle_bars, 0)

    def test_risk_allocator_cvar_dirty_and_zero_reduce_only(self) -> None:
        from portfolio.risk_allocator import PortfolioRiskAllocator, compute_conformal_var_leverage_cap

        res = compute_conformal_var_leverage_cap([0.01, None, -0.02, "bad", -0.01, 0.02, -0.015, 0.01])
        self.assertEqual(res["sample_size"], 6)

        alloc = PortfolioRiskAllocator(total_equity_usdt=1000.0)
        dec = alloc.evaluate_allocation("BTC/USDT", 0.0, {"BTC/USDT": 100.0}, is_reduce_only=True)
        self.assertFalse(dec.allowed)
        self.assertEqual(dec.reason, "REDUCE_ONLY_NON_POSITIVE")

    def test_causal_mtf_align_unsorted_ltf(self) -> None:
        from quant_core.regime_overlay import causal_mtf_align

        htf_idx = pd.date_range("2026-01-01", periods=3, freq="1D")
        htf = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=htf_idx)
        ltf_idx = pd.DatetimeIndex(["2026-01-03", "2026-01-02"])
        out = causal_mtf_align(ltf_idx, htf, shift_bars=1)
        self.assertEqual(list(out.index), list(ltf_idx))
        self.assertEqual(float(out.loc[pd.Timestamp("2026-01-03"), "x"]), 2.0)

    def test_trade_when_mask_misaligned_index(self) -> None:
        from quant_core.turnover_control import trade_when_mask

        sig = pd.Series([1.0, 2.0, 3.0], index=[0, 1, 2])
        trig = pd.Series([True, False], index=[0, 2])
        exit_t = pd.Series([True], index=[2])
        out = trade_when_mask(trig, sig, exit_t)
        self.assertEqual(list(out), [1.0, 1.0, 0.0])

    def test_triple_barrier_unsorted_close(self) -> None:
        from quant_core.pre_screen import triple_barrier_outcomes

        idx = pd.DatetimeIndex(["2026-01-03", "2026-01-01", "2026-01-02"])
        close = pd.Series([110.0, 100.0, 101.0], index=idx)
        vol = pd.Series([0.02, 0.02, 0.02], index=idx)
        out = triple_barrier_outcomes(close, pd.DatetimeIndex(["2026-01-01"]), vol=vol, pt_mult=2.0, sl_mult=1.0, max_horizon=2)
        self.assertEqual(int(out.loc[pd.Timestamp("2026-01-01")]), 1)


if __name__ == "__main__":
    unittest.main()
